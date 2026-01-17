from __future__ import annotations

from typing import Dict, List, Tuple

import pandas as pd

from aa_affinity.features.interface import compute_contacts_ca


def build_contact_graph_df(pose_pdb_path, receptor_chain: str, ligand_chain: str, cutoff_A: float) -> pd.DataFrame:
    from Bio.PDB import PDBParser

    parser = PDBParser(QUIET=True)
    structure = parser.get_structure("pose", str(pose_pdb_path))

    contacts = compute_contacts_ca(structure, receptor_chain, ligand_chain, cutoff_A)
    rows = []
    for rk, lk, d in contacts:
        rows.append(
            {
                "receptor_chain": rk.chain,
                "receptor_resi": rk.resi,
                "receptor_aa": rk.aa,
                "ligand_chain": lk.chain,
                "ligand_resi": lk.resi,
                "ligand_aa": lk.aa,
                "distance_A": float(d),
            }
        )
    return pd.DataFrame(rows)
