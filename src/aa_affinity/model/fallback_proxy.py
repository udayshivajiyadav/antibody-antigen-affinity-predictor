from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
from Bio.PDB import PDBParser

from aa_affinity.config import ProxySection
from aa_affinity.features.interface import compute_contacts_ca, contact_score_exp


def map_score_to_log10kd(score: float, proxy_cfg: ProxySection) -> float:
    pred = float(proxy_cfg.proxy_a) - float(proxy_cfg.proxy_b) * float(score)
    pred = max(float(proxy_cfg.clamp_min_log10KD), min(float(proxy_cfg.clamp_max_log10KD), pred))
    return float(pred)


def compute_fallback_proxy_log10kd_for_pose(
    pose_pdb_path: Path,
    receptor_chain: str,
    ligand_chain: str,
    contact_cutoff_A: float,
    proxy_cfg: ProxySection,
) -> Tuple[float, Dict]:
    parser = PDBParser(QUIET=True)
    structure = parser.get_structure("pose", str(pose_pdb_path))

    contacts = compute_contacts_ca(structure, receptor_chain, ligand_chain, float(contact_cutoff_A))
    score = contact_score_exp(contacts, decay_A=proxy_cfg.decay_A)
    pred = map_score_to_log10kd(score, proxy_cfg=proxy_cfg)

    return pred, {"contact_score": float(score), "n_contacts": int(len(contacts))}


def ensemble_uncertainty_stats(values: np.ndarray) -> Dict:
    x = np.asarray(values, dtype=float)
    if x.size == 0:
        return {"mean": None, "std": None, "iqr": None}
    mean = float(np.mean(x))
    std = float(np.std(x, ddof=1)) if x.size > 1 else 0.0
    q25 = float(np.quantile(x, 0.25))
    q75 = float(np.quantile(x, 0.75))
    iqr = float(q75 - q25)
    return {"mean": mean, "std": std, "iqr": iqr, "q25": q25, "q75": q75}
