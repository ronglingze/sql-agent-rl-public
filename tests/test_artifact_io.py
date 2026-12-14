import hashlib
import json

import pytest

from sql_agent_rl.utils.artifact_io import atomic_json, atomic_text, file_sha256


def test_atomic_replace_preserves_json_bytes(tmp_path):
    path = tmp_path / "state.json"
    for value in ({"question": "问题"}, {"step": 2}):
        atomic_json(path, value)
        expected = json.dumps(value, ensure_ascii=False, allow_nan=False).encode("utf-8")
        assert path.read_bytes() == expected
        assert file_sha256(path) == hashlib.sha256(expected).hexdigest()
    assert list(tmp_path.iterdir()) == [path]


def test_exclusive_publication_does_not_overwrite(tmp_path):
    path = tmp_path / "state.json"
    with atomic_text(path, overwrite=False) as stream:
        stream.write("original")
    with pytest.raises(FileExistsError):
        with atomic_text(path, overwrite=False) as stream:
            stream.write("replacement")
    assert path.read_text() == "original"
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize("existing", [False, True])
def test_failed_publication_cleans_temporary_file(tmp_path, existing):
    path = tmp_path / "state.json"
    if existing:
        path.write_text("original")
    with pytest.raises(ValueError, match="abort"):
        with atomic_text(path) as stream:
            stream.write("partial")
            raise ValueError("abort")
    if existing:
        assert path.read_text() == "original"
        assert list(tmp_path.iterdir()) == [path]
    else:
        assert not list(tmp_path.iterdir())
