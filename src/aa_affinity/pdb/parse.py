from __future__ import annotations

import io
from dataclasses import dataclass
from typing import List, Tuple

from Bio.PDB import PDBParser
from Bio.PDB.Structure import Structure

from aa_affinity.logging import get_logger

logger = get_logger()


class PDBValidationError(ValueError):
    pass


def validate_pdb_bytes(pdb_bytes: bytes, name: str = "input.pdb") -> None:
    text = pdb_bytes.decode("utf-8", errors="ignore")
    if "ATOM" not in text:
        raise PDBValidationError(f"{name}: no ATOM records found. Please upload a valid PDB containing ATOM lines.")


def parse_pdb_bytes(pdb_bytes: bytes, name: str = "input.pdb") -> Structure:
    validate_pdb_bytes(pdb_bytes, name=name)
    parser = PDBParser(QUIET=True)
    handle = io.StringIO(pdb_bytes.decode("utf-8", errors="ignore"))
    structure = parser.get_structure(name, handle)
    return structure
