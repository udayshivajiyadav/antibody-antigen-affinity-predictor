from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

from loguru import logger


def configure_logging(log_path: Optional[Path] = None) -> None:
    logger.remove()
    logger.add(sys.stderr, level="INFO", enqueue=True, backtrace=False, diagnose=False)

    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        logger.add(str(log_path), level="INFO", enqueue=True, backtrace=False, diagnose=False, rotation="5 MB")


def get_logger():
    return logger
