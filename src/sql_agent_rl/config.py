"""Read project configuration from an explicit TOML file."""

import tomllib
from pathlib import Path
from typing import Any


def load_config(path: str | Path) -> dict[str, Any]:
    """Load TOML and include the source path in any parse error."""
    path = Path(path)
    with path.open("rb") as config_file:
        try:
            return tomllib.load(config_file)
        except tomllib.TOMLDecodeError as exc:
            raise ValueError(f"Invalid TOML in {path}: {exc}") from exc
