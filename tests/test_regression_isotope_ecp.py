"""An isotope label must not change the mass of an unlabeled ECP atom."""

import sys
import types
from types import SimpleNamespace

import pytest
from audit_helpers import load_module

_Z = {"H": 1, "N": 7, "Cl": 17, "I": 53}
_MASSES = [0.0] * 60
_MASSES[1], _MASSES[7], _MASSES[17], _MASSES[53] = 1.008, 14.007, 35.453, 126.904


@pytest.fixture
def worker(monkeypatch):
    module = load_module(monkeypatch, "worker")
    elements = types.ModuleType("pyscf.data.elements")
    elements.charge = lambda symb: _Z[symb]
    elements.MASSES = _MASSES
    data = types.ModuleType("pyscf.data")
    data.elements = elements
    monkeypatch.setitem(sys.modules, "pyscf.data", data)
    monkeypatch.setitem(sys.modules, "pyscf.data.elements", elements)
    return module


def _ecp_mol(symbols):
    # atom_charge is what an ECP lowers (Cl with lanl2dz: 17 - 10 = 7)
    return SimpleNamespace(
        natm=len(symbols),
        nucprop={},
        atom_symbol=lambda i: symbols[i],
        atom_charge=lambda i: {"Cl": 7, "I": 7}.get(symbols[i], _Z[symbols[i]]),
    )


def test_every_atom_gets_an_explicit_mass(worker):
    mol = _ecp_mol(["Cl", "H"])
    w = worker.PySCFWorker("", {"isotope_masses": {"1": 2.014}})
    w._log = lambda *a: None
    w._apply_isotopes(mol)
    assert mol.nucprop == {1: {"mass": 35.453}, 2: {"mass": 2.014}}


def test_masses_come_from_the_symbol_not_the_ecp_charge(worker):
    mol = _ecp_mol(["I", "H", "Cl"])
    full = worker.with_all_masses(mol, {2: {"mass": 2.014}})
    assert full == {1: {"mass": 126.904}, 2: {"mass": 2.014}, 3: {"mass": 35.453}}


def test_no_labels_leave_nucprop_alone(worker):
    mol = _ecp_mol(["Cl", "H"])
    w = worker.PySCFWorker("", {})
    w._apply_isotopes(mol)
    assert mol.nucprop == {}
