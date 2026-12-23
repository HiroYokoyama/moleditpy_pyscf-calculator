"""Real PySCF tests for rotational symmetry numbers and symmetric molecules."""

import os
import subprocess
import sys

import numpy as np
import pytest

pyscf = pytest.importorskip("pyscf")
pytest.importorskip("PySide6.QtCore")

from conftest import load_plugin_modules
from pyscf import gto, scf
from pyscf.data import nist
from pyscf.hessian import thermo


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
    worker, _ = load_plugin_modules()
    rsn = worker.rotational_symmetry_number

    assert rsn(_water_mol()) == 2
    assert rsn(_water_mol({2: {"mass": 2.0141}, 3: {"mass": 2.0141}})) == 2
    assert rsn(_water_mol({3: {"mass": 2.0141}})) == 1

    assert rsn(_methane_mol()) == 12
    assert rsn(_methane_mol({5: {"mass": 2.0141}})) == 3
    assert rsn(_methane_mol({4: {"mass": 2.0141}, 5: {"mass": 2.0141}})) == 2


# Tetrahedral, turned, 3 decimals: PySCF finds C3v here at 1e-2 Bohr
XYZ_CH4_ROUNDED = """5
methane
C 0.000 0.000 0.000
H 0.258 -0.648 0.831
H -1.055 0.247 0.048
H 0.210 -0.510 -0.935
H 0.588 0.910 0.056"""


def _ch4(half):
    """Exactly tetrahedral CH4; half is the C-H bond length / sqrt(3)."""
    rows = [(1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)]
    lines = [f"H {x * half:.6f} {y * half:.6f} {z * half:.6f}" for x, y, z in rows]
    return "\n".join(["5", "methane", "C 0.000000 0.000000 0.000000", *lines])


def test_rounded_methane_keeps_symmetry_number_12(run_job):
    """It came out as 3: G off by RT ln 4 (0.8 kcal/mol)."""
    res = run_job(XYZ_CH4_ROUNDED, job_type="Frequency")
    assert not res.errors, res.errors
    data = res.results["thermo_data"]
    assert data["sym_number"][0] == 12

    mol = gto.M(atom="\n".join(XYZ_CH4_ROUNDED.splitlines()[2:]), basis="sto-3g", verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1e-10)
    freq = thermo.harmonic_analysis(mol, mf.Hessian().kernel())
    ref = thermo.thermo(mf, freq["freq_au"], 298.15, 101325)
    rt = nist.BOLTZMANN / nist.HARTREE2J * 298.15
    expected = ref["G_tot"][0] + rt * np.log(12 / ref["sym_number"][0])
    assert data["G_tot"][0] == pytest.approx(expected, abs=1e-6)


def test_stretched_symmetric_methane_is_not_called_a_minimum(run_job):
    """With symmetry on, the gradient fails in Td; that counted as stationary."""
    res = run_job(_ch4(0.70), job_type="Frequency", symmetry=True)
    assert "Point-group symmetry: Td" in res.log
    assert res.results["freq_data"]["stationary"] is False
    assert "not a stationary point" in res.log
    assert "consistent with a minimum" not in res.log


@pytest.mark.parametrize("name", ["CH4", "NH3"])
def test_optimization_of_a_non_abelian_molecule_with_symmetry(run_job, name):
    """PySCF raised "Unable to identify input symmetry Td"."""
    pytest.importorskip("geometric")
    r, z, half = 0.94, -0.38, 0.62
    ring = [(r * np.cos(a), r * np.sin(a), z) for a in 2 * np.pi * np.arange(3) / 3]
    nh3 = ["4", "ammonia", "N 0 0 0"] + [f"H {x:.9f} {y:.9f} {w:.9f}" for x, y, w in ring]
    xyz = _ch4(half) if name == "CH4" else "\n".join(nh3)
    symm = run_job(xyz, job_type="Geometry Optimization", symmetry=True)
    assert not symm.errors, symm.errors
    assert symm.results["opt_converged"] is True
    assert "Point-group symmetry: " + ("Td" if name == "CH4" else "C3v") in symm.log

    def bonds(res):
        rows = [ln.split()[1:] for ln in res.results["optimized_xyz"].splitlines()[2:]]
        x = np.array(rows, dtype=float)
        return np.linalg.norm(x[1:] - x[0], axis=1)

    plain = run_job(xyz, job_type="Geometry Optimization")
    np.testing.assert_allclose(bonds(symm), bonds(plain), atol=2e-3)

    out_dir = symm.results["out_dir"]
    run = subprocess.run(
        [sys.executable, os.path.join(out_dir, "pyscf_input.py")],
        cwd=out_dir,
        capture_output=True,
        check=False,
        text=True,
        timeout=600,
    )
    assert run.returncode == 0, run.stderr[-2000:]
    assert "Optimization converged: True" in run.stdout
