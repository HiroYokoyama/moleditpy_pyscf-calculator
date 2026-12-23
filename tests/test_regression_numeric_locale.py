"""XYZ numbers are parsed in Python, never by RDKit.

RDKit's Chem.MolFromXYZBlock parses numbers through the C runtime locale and
drops the fractional part under a comma-decimal one
(HiroYokoyama/python_molecular_editor#185). This suite has no RDKit, so what is
checked here is that the text never reaches an RDKit parser and that the full
values are handed over; tests_real/test_real_numeric_locale.py runs the real
RDKit under a comma-decimal locale.
"""

import sys
from types import SimpleNamespace

import pytest
from audit_helpers import load_module

ATOMS = "O 0.0000 0.0000 0.1173\nH 0.0000 0.7572 -0.4692\nH 0.5000 -0.7572 -0.4692"


@pytest.mark.parametrize("text", ["3\nwater\n" + ATOMS, ATOMS])
def test_xyz_numbers_are_not_parsed_by_rdkit(text, monkeypatch):
    utils = load_module(monkeypatch, "utils")
    placed = {}

    class Conformer:
        def __init__(self, n):
            assert n == 3

        def SetAtomPosition(self, idx, point):
            placed[idx] = point

    class RWMol:
        def __init__(self):
            self.symbols = []

        def AddAtom(self, symbol):
            self.symbols.append(symbol)
            return len(self.symbols) - 1

        def AddConformer(self, conf, assignId):
            pass

        def GetMol(self):
            return self

    # Anything else asked of Chem (MolFromXYZBlock, ...) raises AttributeError.
    monkeypatch.setattr(
        utils,
        "Chem",
        SimpleNamespace(Atom=lambda s: s, RWMol=RWMol, Conformer=Conformer),
    )
    sys.modules["rdkit.Geometry"].Point3D = lambda x, y, z: (x, y, z)
    mol = utils.mol_from_xyz_block(text)
    assert mol.symbols == ["O", "H", "H"]
    assert placed == {
        0: (0.0, 0.0, 0.1173),
        1: (0.0, 0.7572, -0.4692),
        2: (0.5, -0.7572, -0.4692),
    }
