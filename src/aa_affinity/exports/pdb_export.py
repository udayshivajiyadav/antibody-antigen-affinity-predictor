from __future__ import annotations

import io
from pathlib import Path

import pandas as pd
from Bio.PDB import PDBIO, PDBParser


def write_docked_pose_pdb(pose_pdb_path: Path, out_path: Path) -> None:
    out_path.write_bytes(pose_pdb_path.read_bytes())


def write_colored_pose_pdb(
    pose_pdb_path: Path,
    out_path: Path,
    importance_df: pd.DataFrame,
    receptor_chain: str,
    ligand_chain: str,
) -> None:
    """
    Encodes residue importance into B-factor for all atoms in that residue.
    importance_df columns: partner, pose_id, chain, resi, aa, importance
    """
    parser = PDBParser(QUIET=True)
    structure = parser.get_structure("pose", str(pose_pdb_path))

    imp = importance_df.copy()
    if imp.empty:
        out_path.write_bytes(pose_pdb_path.read_bytes())
        return

    imp_map = {(str(r["chain"]), int(r["resi"])): float(r["importance"]) for _, r in imp.iterrows()}

    for model in structure:
        for chain in model:
            for residue in chain:
                hetflag, resseq, icode = residue.id
                if hetflag.strip() != "":
                    continue
                key = (chain.id, int(resseq))
                b = imp_map.get(key, 0.0)
                for atom in residue.get_atoms():
                    atom.set_bfactor(float(b) * 100.0)  # expand for better visualization

    io_obj = PDBIO()
    io_obj.set_structure(structure)
    buf = io.StringIO()
    io_obj.save(buf)
    out_path.write_text(buf.getvalue())
