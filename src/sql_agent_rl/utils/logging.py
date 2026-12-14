"""Logging setup for project entry points."""

import logging
from pathlib import Path
from typing import Optional, Union


def configure_logging(
    level: str = "INFO", log_file: Optional[Union[str, Path]] = None
) -> None:
    """Set up stderr or UTF-8 file logging if the process has no root handlers."""
    options = {}
    if log_file is not None:
        options.update(filename=log_file, encoding="utf-8", errors="backslashreplace")
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
        **options,
    )
