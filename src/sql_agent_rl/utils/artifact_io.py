"""Shared file fingerprints and atomic publication of local run artifacts."""

from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile


def file_sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@contextmanager
def atomic_text(path, *, overwrite=True, sync=True):
    """Publish only a complete file; exclusive mode never replaces existing bytes."""
    path = Path(path)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                            prefix=".pending-", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            yield stream
            stream.flush()
            if sync:
                os.fsync(stream.fileno())
            if overwrite:
                os.replace(temporary, path)
            else:
                os.link(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def atomic_write(path, write):
    with atomic_text(path) as stream:
        write(stream)


def atomic_json(path, value):
    atomic_write(path, lambda stream: json.dump(value, stream, ensure_ascii=False, allow_nan=False))
