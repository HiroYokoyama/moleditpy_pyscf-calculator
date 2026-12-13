"""Real PySCF tests for isotope-aware rotational symmetry numbers."""

import pytest

pyscf = pytest.importorskip("pyscf")
pytest.importorskip("PySide6.QtCore")

from conftest import load_plugin_modules
from pyscf import gto


def _water_mol(nucprop=None):
    mol = gto.M(
        atom="""
        O  0.000000  0.000000  0.117790
        H  0.000000  0.755480 -0.471161
        H  0.000000 -0.755480 -0.471161
        """,
        basis="sto-3g",
        verbose=0,
    )
    if nucprop:
        mol.nucprop = nucprop
    return mol


def _methane_mol(nucprop=None):
    mol = gto.M(
        atom="""
        C  0.000000  0.000000  0.000000
        H  0.629118  0.629118  0.629118
        H -0.629118 -0.629118  0.629118
        H -0.629118  0.629118 -0.629118
        H  0.629118 -0.629118 -0.629118
        """,
        basis="sto-3g",
        verbose=0,
    )
    if nucprop:
        mol.nucprop = nucprop
    return mol


def test_isotopologue_rotational_symmetry_numbers():
    worker = load_plugin_modules()["worker"]
    rsn = worker.rotational_symmetry_number

    assert rsn(_water_mol()) == 2
    assert rsn(_water_mol({2: {"mass": 2.0141}, 3: {"mass": 2.0141}})) == 2
    assert rsn(_water_mol({3: {"mass": 2.0141}})) == 1

    assert rsn(_methane_mol()) == 12
    assert rsn(_methane_mol({5: {"mass": 2.0141}})) == 3
    assert rsn(_methane_mol({4: {"mass": 2.0141}, 5: {"mass": 2.0141}})) == 2
