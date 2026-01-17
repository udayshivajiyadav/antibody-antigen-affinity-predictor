from __future__ import annotations

import hashlib
import json
import platform
import sys
from typing import Any, Dict

import numpy as np
import pandas as pd

from aa_affinity import __version__


def sha256_bytes(data: bytes) -> str:
    h = hashlib.sha256()
    h.update(data)
    return h.hexdigest()


def canonical_params_json(params: Dict[str, Any]) -> str:
    # Stable JSON serialization for hashing
    return json.dumps(params, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def compute_run_id(receptor_bytes: bytes, ligand_bytes: bytes, params_json: str) -> str:
    h = hashlib.sha256()
    h.update(receptor_bytes)
    h.update(ligand_bytes)
    h.update(params_json.encode("utf-8"))
    return h.hexdigest()[:16]


def tool_versions() -> Dict[str, Any]:
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "aa_affinity": __version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
    }
