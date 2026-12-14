"""Pinned model and dataset identities, shared by runtime and engineering scripts."""

from pathlib import Path
from .config import load_config

_PINS = load_config(Path(__file__).with_name("revisions.toml"))
BASE_REVISION = _PINS["model"]["base_revision"]
RAW_TRAIN_SHA256 = _PINS["bird"]["raw_train_sha256"]
TRAIN_SHA256 = _PINS["bird"]["train_sha256"]
DEV_DATABASES = frozenset(_PINS["bird"]["dev_databases"])
DAPO_RECIPE_COMMIT = _PINS["rl"]["recipe_commit"]
