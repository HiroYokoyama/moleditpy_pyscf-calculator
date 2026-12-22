"""Frequencies and thermochemistry against plain PySCF, for the reference
types and options that were only checked through log text or not at all."""

import numpy as np
import pytest

pyscf = pytest.importorskip("pyscf")
pytest.importorskip("rdkit")
pytest.importorskip("PySide6.QtCore")

from conftest import XYZ_H2O, XYZ_OH, xyz_atoms
from pyscf import dft, gto, lib, scf
from pyscf.data import nist
from pyscf.hessian import thermo

T, P = 298.15, 101325.0
R_EH = nist.BOLTZMANN / nist.HARTREE2J
M_D = 2.014101778


def _reference(mf, sigma):
    """(freqs cm^-1, thermochemistry) of plain PySCF, with the rotational
    symmetry number sigma worked out by hand."""
    mf.conv_tol = 1e-10
    mf.run()
    assert mf.converged
    freq = thermo.harmonic_analysis(mf.mol, mf.Hessian().kernel())
    data = thermo.thermo(mf, freq["freq_au"], T, P)
    ref = {key: float(data[key][0]) for key in ("H_tot", "S_tot", "ZPE", "G_tot")}
    d_s = R_EH * np.log(data["sym_number"][0] / sigma)  # S_rot ~ -R ln(sigma)
    ref["S_tot"] += d_s
    ref["G_tot"] -= T * d_s
    # G = H - TS ties the reference itself together
    assert ref["G_tot"] == pytest.approx(ref["H_tot"] - T * ref["S_tot"], abs=1e-9)
    return np.real(freq["freq_wavenumber"]), ref


def _check(res, freqs, ref, sigma, freq_tol=0.5, tol=1e-6):
    assert not res.errors, res.errors
    np.testing.assert_allclose(res.results["freq_data"]["freqs"], freqs, atol=freq_tol)
    data = res.results["thermo_data"]
    assert float(data["sym_number"][0]) == sigma
    for key in ("H_tot", "ZPE", "G_tot"):
        assert data[key][0] == pytest.approx(ref[key], abs=tol), key
    # in Eh/K: the same tolerance once multiplied by T
    assert data["S_tot"][0] == pytest.approx(ref["S_tot"], abs=tol / T)


def test_uhf_doublet(run_job):
    """OH: a doublet also has the electronic entropy R ln 2."""
    res = run_job(XYZ_OH, job_type="Frequency", method="UHF", spin=2)
    mol = gto.M(atom=xyz_atoms(XYZ_OH), basis="sto-3g", spin=1, verbose=0)
    freqs, ref = _reference(scf.UHF(mol), sigma=1)
    assert len(freqs) == 1
    _check(res, freqs, ref, sigma=1)
    assert res.results["thermo_data"]["S_elec"][0] == pytest.approx(R_EH * np.log(2))


def test_dispersion_corrected_rks(run_job):
    """D3(BJ) enters the energy and the analytic Hessian."""
    pytest.importorskip("pyscf.dispersion")
    res = run_job(
        XYZ_H2O,
        job_type="Frequency",
        method="RKS",
        functional="pbe",
        dispersion="D3(BJ)",
    )
    mol = gto.M(atom=xyz_atoms(XYZ_H2O), basis="sto-3g", verbose=0)
    mf = dft.RKS(mol, xc="pbe")
    mf.disp = "d3bj"
    freqs, ref = _reference(mf, sigma=2)
    _check(res, freqs, ref, sigma=2)
    # and it is really there: without it the energies differ by more than that
    e_plain = dft.RKS(mol, xc="pbe").run(conv_tol=1e-10).e_tot
    assert abs(mf.e_tot - e_plain) > 1e-5


@pytest.mark.parametrize(
    "masses,sigma",
    [({"1": M_D}, 1), ({"1": M_D, "2": M_D}, 2)],
    ids=["HDO", "D2O"],
)
def test_isotopologues(masses, sigma, run_job):
    """HDO has lost the twofold axis (sigma 1), D2O keeps it."""
    res = run_job(XYZ_H2O, job_type="Frequency", isotope_masses=masses)
    mol = gto.M(atom=xyz_atoms(XYZ_H2O), basis="sto-3g", verbose=0)
    # PySCF counts atoms from 1
    mol.nucprop = {int(i) + 1: {"mass": m} for i, m in masses.items()}
    freqs, ref = _reference(scf.RHF(mol), sigma=sigma)
    _check(res, freqs, ref, sigma=sigma)


def test_optimization_then_numerical_hessian(run_job):
    """Finite differences at the optimized geometry against the analytic
    Hessian there."""
    pytest.importorskip("geometric")
    res = run_job(
        XYZ_H2O,
        job_type="Optimization + Frequency",
        hessian="Numerical (finite difference)",
    )
    assert not res.errors, res.errors
    assert "gradient evaluations" in res.log
    mol = lib.chkfile.load_mol(res.results["chkfile"])
    mol.verbose = 0
    freqs, ref = _reference(scf.RHF(mol), sigma=2)
    _check(res, freqs, ref, sigma=2, freq_tol=1.0, tol=5e-6)
