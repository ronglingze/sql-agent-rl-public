"""Local byte-progress and no-overwrite checks using tiny synthetic ZIPs."""
import hashlib
from pathlib import Path
import subprocess
import sys
import zipfile

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/00_env/asset_progress.py"


def run(*args):
    return subprocess.run([sys.executable, str(SCRIPT), *map(str, args)],
                          capture_output=True, text=True)


def test_hash_reports_progress_only_on_stderr(tmp_path):
    file = tmp_path / "asset"
    file.write_bytes(b"asset")
    result = run("hash", file)
    assert result.returncode == 0
    assert result.stdout.strip() == hashlib.sha256(b"asset").hexdigest()
    assert "100.0%" in result.stderr and "ETA" in result.stderr


def test_extract_reports_bytes_and_reuses_existing(tmp_path):
    archive = tmp_path / "test.zip"
    with zipfile.ZipFile(archive, "w") as zipped:
        zipped.writestr("train/a.sqlite", b"a" * 100)
        zipped.writestr("train/b.sqlite", b"b" * 200)
        zipped.writestr("other/c.sqlite", b"c")
    dest = tmp_path / "out"
    (dest / "train").mkdir(parents=True)
    (dest / "train/a.sqlite").write_bytes(b"x" * 100)
    result = run("extract", archive, dest, "train/*")
    assert result.returncode == 0, result.stderr
    assert "1 files to write, 1 reused" in result.stderr
    assert "100.0%" in result.stderr
    assert (dest / "train/a.sqlite").read_bytes() == b"x" * 100
    assert (dest / "train/b.sqlite").read_bytes() == b"b" * 200
    assert not (dest / "other").exists()
    assert not list(dest.rglob(".extract-*"))
    (dest / "train/b.sqlite").write_bytes(b"partial")
    result = run("extract", archive, dest)
    assert result.returncode != 0 and "existing file size mismatch" in result.stderr
    assert (dest / "train/b.sqlite").read_bytes() == b"partial"


def test_extract_rejects_traversal(tmp_path):
    archive = tmp_path / "bad.zip"
    with zipfile.ZipFile(archive, "w") as zipped:
        zipped.writestr("../escape", b"bad")
    result = run("extract", archive, tmp_path / "out")
    assert result.returncode != 0 and "unsafe ZIP member" in result.stderr
    assert not (tmp_path / "escape").exists()
