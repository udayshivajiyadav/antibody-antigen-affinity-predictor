import pytest

from aa_affinity.pdb.parse import PDBValidationError, validate_pdb_bytes


def test_validate_pdb_requires_atom():
    with pytest.raises(PDBValidationError):
        validate_pdb_bytes(b"HEADER test\nTER\nEND\n", name="x.pdb")


def test_validate_pdb_accepts_atom():
    pdb = b"ATOM      1  N   ALA A   1      11.104  13.207   8.678  1.00 20.00           N\nEND\n"
    validate_pdb_bytes(pdb, name="ok.pdb")
