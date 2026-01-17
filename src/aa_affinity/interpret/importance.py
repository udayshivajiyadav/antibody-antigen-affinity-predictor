from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
from Bio.PDB import PDBParser

from aa_affinity.features.interface import compute_contacts_ca, per_residue_contributions


def _to_df(contrib: dict) -> pd.DataFrame:
    rows = []
    for (chain, resi, aa), val in contrib.items():
        rows.append({"chain": chain, "resi": int(resi), "aa": aa, "importance": float(val)})
    df = pd.DataFrame(rows)
    if df.empty:
        return pd.DataFrame(columns=["chain", "resi", "aa", "importance"])
    # Normalize to [0, 1] for UI coloring semantics; keep raw magnitude via relative scaling
    vmax = float(df["importance"].max()) if len(df) else 1.0
    if vmax <= 0:
        vmax = 1.0
    df["importance"] = df["importance"] / vmax
    df = df.sort_values("importance", ascending=False).reset_index(drop=True)
    return df


def compute_residue_importance_fallback(
    pose_pdb_path: Path,
    receptor_chain: str,
    ligand_chain: str,
    contact_cutoff_A: float,
    decay_A: float,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    parser = PDBParser(QUIET=True)
    structure = parser.get_structure("pose", str(pose_pdb_path))

    contacts = compute_contacts_ca(structure, receptor_chain, ligand_chain, float(contact_cutoff_A))
    rec_contrib, lig_contrib = per_residue_contributions(contacts, decay_A=float(decay_A))

    rec_df = _to_df(rec_contrib)
    lig_df = _to_df(lig_contrib)
    return rec_df, lig_df
