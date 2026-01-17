from __future__ import annotations

from typing import Dict, List, Optional, Tuple

from Bio.PDB.Structure import Structure


def enumerate_chains(structure: Structure) -> List[str]:
    chains = []
    for model in structure:
        for chain in model:
            if chain.id not in chains:
                chains.append(chain.id)
    return chains


def chain_residue_counts(structure: Structure) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for model in structure:
        for chain in model:
            n = 0
            for res in chain:
                hetflag, _, _ = res.id
                if hetflag.strip() != "":
                    continue
                n += 1
            counts[chain.id] = max(counts.get(chain.id, 0), n)
    return counts


def select_largest_chain_id(structure: Structure) -> Optional[str]:
    counts = chain_residue_counts(structure)
    if not counts:
        return None
    return sorted(counts.items(), key=lambda kv: kv[1], reverse=True)[0][0]
