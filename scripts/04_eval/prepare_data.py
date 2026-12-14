#!/usr/bin/env python3
"""Extract only Spider 1.0 Dev databases from pinned official local archives."""

import argparse
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from sql_agent_rl.config import load_config
from sql_agent_rl.utils.artifact_io import file_sha256

ROOT = Path(__file__).resolve().parents[2]


def extract(archive, target, expected, *, suite=False):
    """Publish a new directory only after all selected members have been read."""
    if target.exists():
        raise FileExistsError(target)
    if file_sha256(archive) != expected["sha256"]:
        raise ValueError("archive SHA256 mismatch")
    target.parent.mkdir(exist_ok=True, parents=True)
    with ZipFile(archive) as source, TemporaryDirectory(dir=target.parent) as stage:
        output = Path(stage) / "extracted"
        output.mkdir()
        if not suite:
            (output / "dev.json").write_bytes(source.read("spider_data/dev.json"))
            (output / "tables.json").write_bytes(source.read("spider_data/tables.json"))
        dev = target.parent / "dev.json" if suite else output / "dev.json"
        if file_sha256(dev) != expected["tasks_sha256"]:
            raise ValueError("Spider task file differs from pinned Dev")
        rows = json.loads(dev.read_text(encoding="utf-8"))
        ids = {row["db_id"] for row in rows}
        if len(rows) != expected["count"] or len(ids) != expected["db_count"]:
            raise ValueError("unexpected Dev size")
        names = source.namelist()
        prefix = "database/" if suite else "spider_data/database/"
        for db_id in sorted(ids):
            if Path(db_id).name != db_id or db_id in {"", ".", ".."}:
                raise ValueError("invalid database ID")
            directory = prefix + db_id + "/"
            original = directory + db_id + ".sqlite"
            members = [name for name in names if name.startswith(directory) and name.endswith(".sqlite")
                       and "/" not in name[len(directory):]] if suite else [original]
            if original not in members or (suite and len(members) < 2):
                raise ValueError(f"missing original or variants for {db_id}")
            folder = (output if suite else output / "database") / db_id
            folder.mkdir(parents=True)
            for name in members:
                with source.open(name) as src, (folder / Path(name).name).open("xb") as dest:
                    shutil.copyfileobj(src, dest)
        if suite:
            snapshot = {p.relative_to(output).as_posix(): file_sha256(p)
                        for p in sorted(output.glob("*/*.sqlite"))}
            (output / "files.json").write_text(json.dumps(snapshot, indent=2) + "\n", encoding="utf-8")
        output.rename(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="spider_data.zip")
    parser.add_argument("--suite", type=Path, help="testsuitedatabases.zip")
    parser.add_argument("--output", type=Path, default=ROOT / "data/spider/dev")
    args = parser.parse_args()
    if not (args.archive or args.suite):
        parser.error("provide --archive, --suite or both")
    spec = load_config(ROOT / "configs/eval/default.toml")["spider"]
    if args.archive:
        extract(args.archive, args.output, spec)
    if args.suite:
        extract(args.suite, args.output / "test_suite", dict(spec, sha256=spec["suite_sha256"]), suite=True)


if __name__ == "__main__":
    main()
