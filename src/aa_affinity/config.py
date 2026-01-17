from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import yaml
from pydantic import BaseModel, Field


class AppSection(BaseModel):
    remove_hetero: bool = True
    remove_waters: bool = True


class DockingSection(BaseModel):
    n_poses: int = 100
    top_k: int = 5
    random_seed: int = 1337
    steps: int = 200


class FeaturesSection(BaseModel):
    contact_cutoff_A: float = 10.0


class ProxySection(BaseModel):
    decay_A: float = 2.0
    proxy_a: float = -6.0
    proxy_b: float = 0.25
    clamp_min_log10KD: float = -14.0
    clamp_max_log10KD: float = 2.0


class ModelSection(BaseModel):
    checkpoint_path: str = "models/affinity_model.pt"


class ReproSection(BaseModel):
    runs_dir: str = "runs"
    cache_dir: str = "cache"
    fixed_seed_default: int = 1337


class AppConfig(BaseModel):
    app: AppSection = Field(default_factory=AppSection)
    docking: DockingSection = Field(default_factory=DockingSection)
    features: FeaturesSection = Field(default_factory=FeaturesSection)
    proxy: ProxySection = Field(default_factory=ProxySection)
    model: ModelSection = Field(default_factory=ModelSection)
    repro: ReproSection = Field(default_factory=ReproSection)


def load_config(path: Path) -> AppConfig:
    data: Dict[str, Any] = {}
    if path.exists():
        data = yaml.safe_load(path.read_text()) or {}
    return AppConfig.model_validate(data)
