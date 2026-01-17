from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
from Bio.PDB import PDBParser
from Bio.PDB.Structure import Structure


@dataclass
class ResidueKey:
    chain: str
    resi: int
    aa: str


def _ca_coord(residue):
    if "CA" in residue:
        return residue["CA"].coord
    # fallback: first atom
    atoms = list(residue.get_atoms())
    if not atoms:
        return None
    return atoms[0].coord


def _iter_residues(structure: Structure, chain_id: str):
    for model in structure:
        for chain in model:
            if chain.id != chain_id:
                continue
            for residue in chain:
                hetflag, resseq, icode = residue.id
                if hetflag.strip() != "":
                    continue
                yield residue


def compute_contacts_ca(
    structure: Structure,
    receptor_chain: str,
    ligand_chain: str,
    cutoff_A: float,
) -> List[Tuple[ResidueKey, ResidueKey, float]]:
    contacts = []
    rec_res = []
    lig_res = []

    for r in _iter_residues(structure, receptor_chain):
        c = _ca_coord(r)
        if c is not None:
            rec_res.append((r, c))
    for r in _iter_residues(structure, ligand_chain):
        c = _ca_coord(r)
        if c is not None:
            lig_res.append((r, c))

    cutoff2 = float(cutoff_A) ** 2
    for rr, rc in rec_res:
        for lr, lc in lig_res:
            d2 = float(np.sum((rc - lc) ** 2))
            if d2 <= cutoff2:
                d = math.sqrt(d2)
                rk = ResidueKey(chain=receptor_chain, resi=int(rr.id[1]), aa=str(rr.get_resname()))
                lk = ResidueKey(chain=ligand_chain, resi=int(lr.id[1]), aa=str(lr.get_resname()))
                contacts.append((rk, lk, d))
    return contacts


def contact_score_exp(contacts: List[Tuple[ResidueKey, ResidueKey, float]], decay_A: float) -> float:
    decay = float(decay_A)
    if decay <= 0:
        decay = 2.0
    s = 0.0
    for _, _, d in contacts:
        s += math.exp(-float(d) / decay)
    return float(s)


def per_residue_contributions(
    contacts: List[Tuple[ResidueKey, ResidueKey, float]],
    decay_A: float,
) -> Tuple[Dict[Tuple[str, int, str], float], Dict[Tuple[str, int, str], float]]:
    """
    Returns contributions for receptor and ligand residues keyed by (chain, resi, aa).
    """
    decay = float(decay_A)
    rec: Dict[Tuple[str, int, str], float] = {}
    lig: Dict[Tuple[str, int, str], float] = {}

    for rk, lk, d in contacts:
        w = math.exp(-float(d) / decay)
        rec_key = (rk.chain, rk.resi, rk.aa)
        lig_key = (lk.chain, lk.resi, lk.aa)
        rec[rec_key] = rec.get(rec_key, 0.0) + w
        lig[lig_key] = lig.get(lig_key, 0.0) + w

    return rec, lig
