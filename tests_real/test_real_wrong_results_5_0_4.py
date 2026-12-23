"""Regressions for wrong results fixed in 5.0.4, each checked against a
direct PySCF calculation.

Every case here used to finish without an error while reporting a number
that PySCF itself, set up as the user asked, does not give."""

import numpy as np
import pytest

pyscf = pytest.importorskip("pyscf")
pytest.importorskip("rdkit")
pytest.importorskip("PySide6.QtCore")

from conftest import XYZ_H2O, XYZ_H2O2, load_plugin_modules, xyz_atoms
from pyscf import dft, gto, scf

XYZ_HI = """2
hydrogen iodide
I 0.000000 0.000000 0.000000
H 0.000000 0.000000 1.609000"""

XYZ_H2_STRETCHED = """2
stretched hydrogen
H 0.000000 0.000000 0.000000
H 0.000000 0.000000 2.200000"""

# Water slightly off C2v, as an editor or optimizer leaves it.
XYZ_H2O_NEAR_C2V = """3
water
O 0.000000 0.000000 0.117790
H 0.000000 0.755480 -0.471161
H 0.000010 -0.755453 -0.471140"""


def _e_job(res):
    from pyscf.scf import chkfile

    return float(chkfile.load(res.results["chkfile"], "scf/e_tot"))


def _broken_symmetry_uhf(mol):
    mf = scf.UHF(mol)
    mf.conv_tol = 1e-10
    dm = np.array(mf.get_init_guess(key="minao"))
    a0, a1 = mol.aoslice_by_atom()[0][2:4]
    dm[1][a0:a1, a0:a1] = 0.0
    mf.kernel(dm0=dm)
    return mf


def _limit_geometric_steps(monkeypatch, maxsteps):
    from pyscf.geomopt import geometric_solver

    real = geometric_solver.kernel

    def limited(method, *args, **kwargs):
        kwargs["maxsteps"] = maxsteps
        return real(method, *args, **kwargs)

    monkeypatch.setattr(geometric_solver, "kernel", limited)


# --- ECP basis sets -------------------------------------------------------


@pytest.mark.parametrize("basis", ["def2-svp", "lanl2dz"])
def test_ecp_basis_runs_with_its_core_potential(run_job, basis):
    """def2 / LANL2DZ were run all-electron in a valence-only basis:
    HI/def2-svp gave -1996.9 Eh with 54 electrons instead of -297.2 Eh."""
    res = run_job(XYZ_HI, basis=basis)
    assert not res.errors, res.errors
    ref = scf.RHF(
        gto.M(atom=xyz_atoms(XYZ_HI), basis=basis, ecp=basis, verbose=0)
    ).run(conv_tol=1e-10)
    occupied = sum(o for o in res.results["mo_occ"] if o > 0)
    assert occupied == ref.mol.nelectron
    assert "Effective core potential" in res.log
    assert _e_job(res) == pytest.approx(ref.e_tot, abs=1e-7)


def test_light_atoms_stay_all_electron_with_def2(run_job):
    res = run_job(XYZ_H2O, basis="def2-svp")
    assert not res.errors, res.errors
    ref = scf.RHF(gto.M(atom=xyz_atoms(XYZ_H2O), basis="def2-svp", verbose=0)).run(
        conv_tol=1e-10
    )
    assert sum(o for o in res.results["mo_occ"] if o > 0) == 10
    assert _e_job(res) == pytest.approx(ref.e_tot, abs=1e-7)


# --- LDA ------------------------------------------------------------------


def test_lda_includes_vwn_correlation(run_job):
    """'lda' was Slater exchange alone (0.67 Eh above SVWN for water)."""
    res = run_job(XYZ_H2O, method="RKS", functional="lda")
    assert not res.errors, res.errors
    mol = gto.M(atom=xyz_atoms(XYZ_H2O), basis="sto-3g", verbose=0)
    svwn = dft.RKS(mol, xc="svwn").run(conv_tol=1e-10).e_tot
    slater = dft.RKS(mol, xc="lda").run(conv_tol=1e-10).e_tot
    assert abs(svwn - slater) > 0.1
    assert _e_job(res) == pytest.approx(svwn, abs=1e-6)


# --- Broken symmetry ------------------------------------------------------


def test_symmetry_does_not_undo_the_broken_symmetry_guess(run_job):
    """A symmetry-adapted UHF fell back onto the RHF solution (68 kcal/mol
    too high for H2 at 2.2 A)."""
    res = run_job(
        XYZ_H2_STRETCHED,
        method="UHF",
        basis="6-31g",
        symmetry=True,
        break_symmetry=True,
    )
    assert not res.errors, res.errors
    ref = _broken_symmetry_uhf(
        gto.M(atom=xyz_atoms(XYZ_H2_STRETCHED), basis="6-31g", verbose=0)
    )
    assert ref.spin_square()[0] > 0.5  # the reference really is broken
    assert "symmetry turned off" in res.log
    assert _e_job(res) == pytest.approx(ref.e_tot, abs=1e-6)


def test_rigid_scan_breaks_symmetry_past_the_coulson_fischer_point(run_job):
    """Only the first point got the broken-symmetry guess; the rest followed
    the RHF curve (114 kcal/mol too high for H2 at 3.0 A)."""
    params = {"type": "Dist", "atoms": [0, 1], "start": 0.8, "end": 3.0, "steps": 4}
    xyz_h2 = "2\nH2\nH 0 0 0\nH 0 0 0.8"
    res = run_job(
        xyz_h2,
        job_type="Rigid Scan",
        method="UHF",
        basis="6-31g",
        break_symmetry=True,
        scan_params=params,
    )
    assert not res.errors, res.errors
    last = res.results["scan_results"][-1]
    assert last["value"] == pytest.approx(3.0)
    ref = _broken_symmetry_uhf(
        gto.M(atom="H 0 0 0; H 0 0 3.0", basis="6-31g", verbose=0)
    )
    rhf = scf.RHF(ref.mol).run(conv_tol=1e-10).e_tot
    assert ref.e_tot < rhf - 0.1
    assert last["energy"] == pytest.approx(ref.e_tot, abs=1e-6)


# --- Optimizer convergence ------------------------------------------------


def test_unconverged_optimization_is_reported(run_job, monkeypatch):
    """geomeTRIC running out of steps was reported as an optimized structure
    and its frequencies as 'consistent with a minimum'."""
    _limit_geometric_steps(monkeypatch, 2)
    distorted = "3\nwater\nO 0 0 0\nH 0 0.9 0.5\nH 0 -0.7 -0.6"
    res = run_job(distorted, job_type="Optimization + Frequency")
    assert not res.errors, res.errors
    assert res.results["opt_converged"] is False
    assert "NOT CONVERGED" in res.results["optimized_xyz"].splitlines()[1]
    assert "did NOT converge" in res.log
    assert res.results["freq_data"]["stationary"] is False
    assert "consistent with a minimum" not in res.log


def test_converged_optimization_skips_the_gradient_check(run_job):
    res = run_job(XYZ_H2O, job_type="Optimization + Frequency")
    assert not res.errors, res.errors
    assert res.results["opt_converged"] is True
    assert res.results["freq_data"]["stationary"] is True
    assert "Gradient check" not in res.log


def test_relaxed_scan_flags_an_unrelaxed_point(run_job, monkeypatch):
    _limit_geometric_steps(monkeypatch, 1)
    params = {
        "type": "Dihedral",
        "atoms": [2, 0, 1, 3],
        "start": 100.0,
        "end": 180.0,
        "steps": 2,
    }
    res = run_job(XYZ_H2O2, job_type="Relaxed Scan", scan_params=params)
    assert not res.errors, res.errors
    points = res.results["scan_results"]
    assert points and not any(p["converged"] for p in points)
    assert "OPTIMIZATION NOT CONVERGED" in res.log


# --- Frequencies and thermochemistry ---------------------------------------


def test_frequency_at_a_non_stationary_geometry_is_flagged(run_job):
    res = run_job(XYZ_H2O, job_type="Frequency")
    assert not res.errors, res.errors
    assert res.results["freq_data"]["stationary"] is False
    assert "not a stationary point" in res.log
    assert "consistent with a minimum" not in res.log


def test_symmetry_number_of_a_nearly_symmetric_geometry(run_job):
    """sigma came out as 1 for any geometry not exactly symmetric, putting
    G off by RT ln 2 for water (RT ln 12 for methane)."""
    from pyscf.hessian import thermo

    worker, _ = load_plugin_modules()
    res = run_job(XYZ_H2O_NEAR_C2V, job_type="Frequency")
    assert not res.errors, res.errors
    t = res.results["thermo_data"]
    assert t["sym_number"][0] == 2

    # Same frequencies with sigma forced to 1 (what PySCF's tolerance gives):
    mol = gto.M(atom=xyz_atoms(XYZ_H2O_NEAR_C2V), basis="sto-3g", verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1e-10)
    freq = thermo.harmonic_analysis(mol, mf.Hessian().kernel())
    raw = thermo.thermo(mf, freq["freq_au"], 298.15, 101325)
    assert raw["sym_number"][0] == 1
    fixed = worker.apply_symmetry_number(raw, 2, 298.15)
    rt_ln2 = pyscf.data.nist.BOLTZMANN / pyscf.data.nist.HARTREE2J * 298.15 * np.log(2)
    assert raw["G_tot"][0] - fixed["G_tot"][0] == pytest.approx(-rt_ln2, rel=1e-9)
    assert t["G_tot"][0] == pytest.approx(fixed["G_tot"][0], abs=1e-6)


def test_numerical_hessian_leaves_the_reported_scf_in_the_checkpoint(
    run_job, load_result
):
    """The finite-difference scanner rewrote pyscf.chk at each displacement;
    reloading showed the last displaced geometry and its orbitals."""
    from pyscf.scf import chkfile

    res = run_job(XYZ_H2O, job_type="Frequency", hessian="Numerical (finite difference)")
    assert not res.errors, res.errors
    mol = gto.M(atom=xyz_atoms(XYZ_H2O), basis="sto-3g", verbose=0)
    ref = scf.RHF(mol).run(conv_tol=1e-10)
    saved_mol = chkfile.load_mol(res.results["chkfile"])
    assert np.allclose(saved_mol.atom_coords(), mol.atom_coords(), atol=1e-8)
    e_saved = chkfile.load(res.results["chkfile"], "scf/e_tot")
    assert e_saved == pytest.approx(ref.e_tot, abs=1e-8)


# --- Properties -----------------------------------------------------------


def test_ion_dipole_does_not_depend_on_position(run_job):
    """OH- gave 1.1 D at the origin and 48 D moved 10 A along x. The origin is
    the centre of mass, as PySCF gives it when asked."""
    from pyscf.data import elements

    here = "2\nOH-\nO 0 0 0\nH 0 0 0.97"
    there = "2\nOH-\nO 10 0 0\nH 10 0 0.97"
    a = run_job(here, charge=-1, basis="6-31g")
    b = run_job(there, charge=-1, basis="6-31g")
    assert not a.errors and not b.errors
    assert a.results["dipole_total_debye"] == pytest.approx(
        b.results["dipole_total_debye"], abs=1e-4
    )
    for xyz, res in ((here, a), (there, b)):
        mol = gto.M(atom=xyz_atoms(xyz), basis="6-31g", charge=-1, verbose=0)
        masses = np.array([elements.MASSES[8], elements.MASSES[1]])
        com = masses @ mol.atom_coords() / masses.sum()
        ref = scf.RHF(mol).run(conv_tol=1e-10)
        np.testing.assert_allclose(
            res.results["dipole_debye"],
            ref.dip_moment(unit="Debye", origin=com, verbose=0),
            atol=1e-4,
        )


# --- Dispersion -----------------------------------------------------------


def test_missing_dispersion_parameters_are_reported_before_the_job(run_job):
    pytest.importorskip("pyscf.dispersion")
    res = run_job(XYZ_H2O, method="RKS", functional="m06", dispersion="D3(BJ)")
    assert res.results is None
    assert len(res.errors) == 1
    assert "No D3(BJ) parameters for m06" in res.errors[0]
    assert "Traceback" not in res.errors[0]
