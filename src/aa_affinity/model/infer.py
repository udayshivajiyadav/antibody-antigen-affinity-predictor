from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from aa_affinity.logging import get_logger

logger = get_logger()


@dataclass
class ModelBundle:
    model: Any
    backend: str


def load_model_if_present(checkpoint_path: str) -> Optional[ModelBundle]:
    """
    Optional ML path. This repo does not ship a checkpoint.
    If you add one, implement loading here.

    Current behavior:
    - If file missing: return None
    - If present: attempt torch load (if torch installed)
    """
    ckpt = Path(checkpoint_path)
    if not ckpt.exists():
        return None

    try:
        import torch  # optional

        obj = torch.load(str(ckpt), map_location="cpu")
        return ModelBundle(model=obj, backend="torch")
    except Exception as e:
        logger.info(f"Checkpoint exists but could not be loaded; falling back. Error: {e}")
        return None


def predict_pose_log10kd(model_bundle: ModelBundle, features: dict) -> float:
    """
    Stub interface for future model integration.
    You can replace this with a real forward pass.

    For now, raise to force fallback unless you implement fully.
    """
    raise RuntimeError("ML inference is not implemented in this repository; use fallback proxy.")
