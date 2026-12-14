#!/usr/bin/env python3
"""Byte-based progress for pinned asset hashing and ZIP extraction."""
import argparse
import fnmatch
import hashlib
import os
from pathlib import Path, PurePosixPath
import stat
import sys
import tempfile
import time
import zipfile

CHUNK = 4 * 1024 * 1024


def size(n):
    return f"{n / 1024**2:.1f} MiB"


class Progress:
    def __init__(self, label, total):
        self.label, self.total = label, total
        self.done = 0
        self.start = time.monotonic()
        self.last = self.start
        self.tty = sys.stderr.isatty()
        self.report(force=True)

    def report(self, force=False, finish=False):
        now = time.monotonic()
        if not force and now - self.last < 1:
            return
        self.last = now
        fraction = min(1, self.done / self.total) if self.total else 1
        elapsed = max(now - self.start, 0.001)
        speed = self.done / elapsed
        eta = f"{max(0, self.total - self.done) / speed:.0f}s" if speed else "--"
        filled = int(fraction * 24)
        line = (f"[{self.label}] [{'#' * filled}{'-' * (24 - filled)}] "
                f"{fraction:6.1%} {size(self.done)}/{size(self.total)} "
                f"{size(speed)}/s ETA {eta}")
        print(("\r\033[K" if self.tty else "") + line, file=sys.stderr,
              end="" if self.tty and not finish else "\n", flush=True)

    def advance(self, count):
        self.done += count
        self.report()

    def finish(self):
        self.report(force=True, finish=True)


def digest(path):
    progress = Progress(f"verify {path}", path.stat().st_size)
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(CHUNK):
            hasher.update(chunk)
            progress.advance(len(chunk))
    progress.finish()
    return hasher.hexdigest()


def extract(archive, dest, patterns):
    dest = dest.resolve()
    with zipfile.ZipFile(archive) as zipped:
        pending = []
        seen = set()
        reused = 0
        for info in zipped.infolist():
            if patterns and not any(fnmatch.fnmatchcase(info.filename, p) for p in patterns):
                continue
            name = PurePosixPath(info.filename)
            if (name.is_absolute() or ".." in name.parts or not name.parts
                    or stat.S_ISLNK(info.external_attr >> 16)):
                raise ValueError(f"unsafe ZIP member: {info.filename}")
            target = dest.joinpath(*name.parts)
            if target.resolve() != target or target in seen:
                raise ValueError(f"unsafe or duplicate ZIP target: {target}")
            seen.add(target)
            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            if target.exists():
                if not target.is_file() or target.stat().st_size != info.file_size:
                    raise ValueError(f"existing file size mismatch: {target}; inspect before retrying")
                reused += 1
                continue
            pending.append((info, target))
        if patterns and not seen:
            raise ValueError(f"no ZIP members match {patterns}")
        print(f"[extract] {archive}: {len(pending)} files to write, {reused} reused",
              file=sys.stderr, flush=True)
        progress = Progress(f"extract {archive}", sum(i.file_size for i, _ in pending))
        for info, target in pending:
            target.parent.mkdir(parents=True, exist_ok=True)
            # Publish only complete, CRC-checked members; never replace an existing file.
            with tempfile.NamedTemporaryFile(dir=target.parent, prefix=".extract-", delete=False) as out:
                temporary = Path(out.name)
                try:
                    with zipped.open(info) as stream:
                        while chunk := stream.read(CHUNK):
                            out.write(chunk)
                            progress.advance(len(chunk))
                    out.close()
                    os.link(temporary, target)
                finally:
                    temporary.unlink(missing_ok=True)
        progress.finish()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    hashing = sub.add_parser("hash")
    hashing.add_argument("file", type=Path)
    unpack = sub.add_parser("extract")
    unpack.add_argument("archive", type=Path)
    unpack.add_argument("dest", type=Path)
    unpack.add_argument("patterns", nargs="*")
    args = parser.parse_args()
    if args.command == "hash":
        print(digest(args.file))
    else:
        extract(args.archive, args.dest, args.patterns)


if __name__ == "__main__":
    main()
