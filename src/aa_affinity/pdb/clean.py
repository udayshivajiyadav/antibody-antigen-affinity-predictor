from __future__ import annotations

import io
from typing import Optional

from Bio.PDB import PDBIO, Select
from Bio.PDB.Structure import Structure

from aa_affinity.logging import get_logger

logger = get_logger()

# Common water residue names seen in PDB files
WATER_RESNAMES = {"HOH", "WAT", "H2O", "DOD", "TIP", "SOL"}


def _is_hydrogen(atom) -> bool:
    """
    Robust hydrogen detection across PDBs and Biopython versions.
    """
    # Preferred: element field
    try:
        el = (atom.element or "").strip().upper()
        if el == "H":
            return True
    except Exception:
        pass

    # Fallback: atom name heuristic
    try:
        name = atom.get_name().strip().upper()
        # Many PDB H atoms start with H (H, HA, HB2, etc.)
        if name.startswith("H"):
            return True
    except Exception:
        pass

    return False


class _CleanSelect(Select):
    def __init__(
        self,
        chain_id: Optional[str],
        remove_hetero: bool,
        remove_waters: bool,
        remove_hydrogens: bool,
        remove_oxt: bool,
    ) -> None:
        super().__init__()
        self.chain_id = chain_id
        self.remove_hetero = remove_hetero
        self.remove_waters = remove_waters
        self.remove_hydrogens = remove_hydrogens
        self.remove_oxt = remove_oxt

    def accept_chain(self, chain) -> bool:
        if self.chain_id is None:
            return True
        return chain.get_id() == self.chain_id

    def accept_residue(self, residue) -> bool:
        # Residue id tuple: (hetflag, resseq, icode)
        hetflag = residue.id[0]  # ' ' for standard, 'W' water sometimes, 'H_' hetero
        resname = (residue.get_resname() or "").strip().upper()

        # Remove waters
        if self.remove_waters:
            if resname in WATER_RESNAMES:
                return False
            # Some structures mark waters using hetflag 'W'
            if isinstance(hetflag, str) and hetflag.strip().upper() == "W":
                return False

        # Remove hetero residues (ligands, ions, etc.)
        # Biopython uses hetflag like 'H_' or 'H' for hetero, ' ' for standard residues
        if self.remove_hetero:
            if isinstance(hetflag, str) and hetflag.strip() not in {"", " "}:
                # keep only standard residues (hetflag blank)
                return False
            # Defensive: some hetero residues still have hetflag ' ' but are non-standard
            # We do NOT remove them here because it can remove valid modified residues.
            # The app's default is to remove hetero via hetflag; leave edge cases intact.

        return True

    def accept_atom(self, atom) -> bool:
        # Remove hydrogens (DFIRE scoring hates hydrogens)
        if self.remove_hydrogens and _is_hydrogen(atom):
            return False

        # Remove terminal OXT atoms (DFIRE scoring hates OXT)
        if self.remove_oxt:
            try:
                if atom.get_name().strip().upper() == "OXT":
                    return False
            except Exception:
                pass

        # Keep everything else
        return True


def clean_structure_to_pdb_bytes(
    structure: Structure,
    *,
    remove_hetero: bool = True,
    remove_waters: bool = True,
    chain_id: Optional[str] = None,
    remove_hydrogens: bool = True,
    remove_oxt: bool = True,
) -> bytes:
    """
    Clean a Biopython Structure and return PDB bytes.

    Key compatibility behavior for LightDock/DFIRE:
      - remove hydrogens
      - remove terminal OXT atoms

    Parameters
    ----------
    structure : Bio.PDB.Structure.Structure
        Parsed structure object.
    remove_hetero : bool
        Remove hetero residues (HETATM) by hetflag.
    remove_waters : bool
        Remove waters (HOH/WAT/etc).
    chain_id : Optional[str]
        If provided, keep only this chain id.
    remove_hydrogens : bool
        Remove H atoms.
    remove_oxt : bool
        Remove terminal OXT atoms.

    Returns
    -------
    bytes
        Cleaned PDB bytes.
    """
    sel = _CleanSelect(
        chain_id=chain_id,
        remove_hetero=remove_hetero,
        remove_waters=remove_waters,
        remove_hydrogens=remove_hydrogens,
        remove_oxt=remove_oxt,
    )

    io_buf = io.StringIO()
    io_obj = PDBIO()
    io_obj.set_structure(structure)
    io_obj.save(io_buf, select=sel)

    pdb_text = io_buf.getvalue()

    # Defensive: ensure output contains ATOM records (LightDock requires this)
    atom_lines = [ln for ln in pdb_text.splitlines() if ln.startswith("ATOM")]
    if len(atom_lines) == 0:
        raise ValueError(
            "Cleaned PDB contains no ATOM records. "
            "Input PDB may be invalid, empty, or fully filtered by cleaning options."
        )

    # Ensure file ends with newline
    if not pdb_text.endswith("\n"):
        pdb_text += "\n"

    logger.info(
        f"Cleaned structure: chain={chain_id or 'ALL'} "
        f"(remove_hetero={remove_hetero}, remove_waters={remove_waters}, "
        f"remove_hydrogens={remove_hydrogens}, remove_oxt={remove_oxt}) "
        f"=> ATOM lines: {len(atom_lines)}"
    )

    return pdb_text.encode("utf-8")
