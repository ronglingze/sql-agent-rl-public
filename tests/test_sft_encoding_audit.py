import json
from pathlib import Path
import runpy
from types import SimpleNamespace

import pytest


_audit = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/02_sft/check_encoding.py"))


def test_bulk_encoding_matches_single_and_does_not_publish_partial(tmp_path):
    record = {"messages": [{"role": "assistant", "content": "foo"}], "tools": []}
    training = SimpleNamespace(encode=lambda _: {"input_ids": [1, 2], "labels": [-100, 2]})
    native = SimpleNamespace(render=lambda _: [1])
    src, out = tmp_path / "data.jsonl", tmp_path / "out.jsonl"
    good = json.dumps(record) + "\n"
    src.write_text(good + json.dumps({"gold_sql": "hidden"}) + "\n")
    with pytest.raises(ValueError, match="row 2"):
        _audit["audit_all"](src, out, training, native, revision="x")
    assert not out.exists() and sorted(tmp_path.iterdir()) == [src]

    src.write_text(good * 2)
    assert _audit["audit_all"](src, out, training, native, revision="x") == 2
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert rows == [_audit["audit_row"](record, training, native, revision="x", row=i) for i in (1, 2)]
    assert rows[0]["loss_weights"] == [0, 1]
    with pytest.raises(FileExistsError):
        _audit["audit_all"](src, out, training, native, revision="x")


def test_encoding_audit_uses_full_sft_template():
    options = _audit["load_config"](_audit["PROFILE"])["swift"]
    assert options["max_length"] == 16384
    assert options["model_type"] == options["template"] == "qwen3_5"
    assert options["preserve_thinking"] is True
    assert options["loss_scale"] == "default+ignore_empty_think"
