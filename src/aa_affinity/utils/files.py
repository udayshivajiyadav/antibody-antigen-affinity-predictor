from __future__ import annotations

from pathlib import Path


def ensure_run_workspace(runs_dir: str, run_id: str) -> Path:
    run_dir = Path(runs_dir) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def safe_mkdir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
