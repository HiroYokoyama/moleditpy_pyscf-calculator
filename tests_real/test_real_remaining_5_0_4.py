"""Regressions for the second batch of 5.0.4 fixes, each checked against a
direct PySCF calculation or an independent finite difference."""

import os
import subprocess
import sys

import numpy as np
import pytest

pyscf = pytest.importorskip("pyscf")
pytest.importorskip("rdkit")
pytest.importorskip("PySide6.QtCore")

from conftest import XYZ_H2O, XYZ_OH, load_plugin_modules, read_cube, xyz_atoms
from pyscf import dft, gto, lib, scf
from pyscf.hessian import thermo

# Water off its equilibrium and off C2v, so every IR mode has intensity.
XYZ_H2O_DISTORTED = """3
water
O 0.000000 0.000000 0.100000
H 0.000000 0.800000 -0.400000
H 0.100000 -0.750000 -0.450000"""


def _fd_dipole_derivatives(make_mf, mol, h=1e-3):
    coords = mol.atom_coords()
    out = np.zeros((mol.natm, 3, 3))
    for a in range(mol.natm):
        for x in range(3):
            d = []
            for sign in (1, -1):
                c = coords.copy()
                c[a, x] += sign * h
                m = mol.set_geom_(c, unit="Bohr", inplace=False)
                mf = make_mf(m)
                mf.conv_tol = 1e-12
                mf.kernel()
                d.append(mf.dip_moment(unit="au", verbose=0, origin=(0, 0, 0)))
            out[a, x] = (d[0] - d[1]) / (2 * h)
    return out


@pytest.mark.parametrize(
    "make_mf",
    [
        lambda m: scf.RHF(m),
        lambda m: dft.RKS(m, xc="b3lyp"),
        lambda m: dft.UKS(m, xc="pbe"),
    ],
    ids=["RHF", "RKS", "UKS"],
)
def test_analytic_dipole_derivatives_match_finite_differences(make_mf):
    worker, _ = load_plugin_modules()
    mol = gto.M(atom=xyz_atoms(XYZ_H2O_DISTORTED), basis="6-31g", verbose=0)
    mf = make_mf(mol)
    mf.conv_tol = 1e-12
    mf.kernel()
    analytic = worker.dipole_derivatives(mf)
    reference = _fd_dipole_derivatives(make_mf, mol)
    assert np.abs(analytic - reference).max() < 1e-4


def test_frequency_job_reports_ir_intensities(run_job):
    """The plugin read a key PySCF never sets, so intensities were always
    missing; now both Hessian routes give the same km/mol values."""
    analytic = run_job(XYZ_H2O_DISTORTED, job_type="Frequency")
    numeric = run_job(XYZ_H2O_DISTORTED, job_type="Frequency", hessian="Numerical")
    assert not analytic.errors and not numeric.errors
    ia = np.array(analytic.results["freq_data"]["intensities"])
    inum = np.array(numeric.results["freq_data"]["intensities"])
    assert ia.shape == (3,) and inum.shape == (3,)
    assert (ia > 0).all()
    np.testing.assert_allclose(ia, inum, rtol=0.02, atol=0.05)

    # The same value from first principles: |d mu / d Q|^2 in km/mol
    worker, _ = load_plugin_modules()
    mol = gto.M(atom=xyz_atoms(XYZ_H2O_DISTORTED), basis="sto-3g", verbose=0)
    mf = scf.RHF(mol)
    mf.conv_tol = 1e-10
    mf.kernel()
    freq = thermo.harmonic_analysis(mol, mf.Hessian().kernel())
    dmu_dq = np.einsum(
        "axy,iax->iy", _fd_dipole_derivatives(scf.RHF, mol), freq["norm_mode"]
    )
    np.testing.assert_allclose(
        ia, 974.8801 * (dmu_dq**2).sum(axis=1), rtol=0.01, atol=0.05
    )


def test_frequency_data_carries_the_geometry_the_modes_belong_to(run_job):
    res = run_job(XYZ_H2O, job_type="Optimization + Frequency")
    fd = res.results["freq_data"]
    opt = np.array(
        [
            [float(v) for v in line.split()[1:]]
            for line in res.results["optimized_xyz"].splitlines()[2:]
        ]
    )
    np.testing.assert_allclose(fd["coords_angstrom"], opt, atol=1e-5)
    assert fd["symbols"] == ["O", "H", "H"]


def test_isotope_masses_change_frequencies_and_thermo(run_job):
    h2o = run_job(XYZ_H2O, job_type="Frequency")
    d2o = run_job(
        XYZ_H2O,
        job_type="Frequency",
        isotope_masses={"1": 2.014101778, "2": 2.014101778},
    )
    f_h = np.array(h2o.results["freq_data"]["freqs"])
    f_d = np.array(d2o.results["freq_data"]["freqs"])
    # O-D stretches near 1/sqrt(2) of the O-H ones
    assert 0.70 < f_d[-1] / f_h[-1] < 0.76

    mol = gto.M(atom=xyz_atoms(XYZ_H2O), basis="sto-3g", verbose=0)
    mol.nucprop = {2: {"mass": 2.014101778}, 3: {"mass": 2.014101778}}
    mf = scf.RHF(mol)
    mf.conv_tol = 1e-10
    mf.kernel()
    ref = thermo.harmonic_analysis(mol, mf.Hessian().kernel())["freq_wavenumber"]
    np.testing.assert_allclose(f_d, ref, atol=0.5)


def test_optimization_with_symmetry_keeps_the_structure_in_place(run_job):
    """geomeTRIC with point-group symmetry translated the molecule, so the
    optimized structure jumped in the editor and cubes missed it."""
    res = run_job(XYZ_H2O, job_type="Optimization", symmetry=True)
    assert not res.errors
    opt = np.array(
        [
            [float(v) for v in line.split()[1:]]
            for line in res.results["optimized_xyz"].splitlines()[2:]
        ]
    )
    start = np.array([[float(v) for v in ln.split()[1:]] for ln in XYZ_H2O.splitlines()[2:]])
    assert np.abs(opt.mean(axis=0) - start.mean(axis=0)).max() < 1e-3
    assert np.abs(opt - start).max() < 0.1


def test_job_restores_the_global_timer_level(run_job):
    saved = lib.logger.TIMER_LEVEL
    lib.logger.TIMER_LEVEL = 3
    try:
        run_job(XYZ_H2O)
        assert lib.logger.TIMER_LEVEL == 3
    finally:
        lib.logger.TIMER_LEVEL = saved


def test_rohf_alpha_beta_orbital_energies_survive_reload(run_job, load_result):
    res = run_job(XYZ_OH, method="ROHF", spin=2)
    assert res.results["scf_type"] == "ROKS"
    mol = gto.M(atom=xyz_atoms(XYZ_OH), basis="sto-3g", spin=1, verbose=0)
    mf = scf.ROHF(mol)
    mf.conv_tol = 1e-10
    mf.kernel()
    ea, eb = res.results["mo_energy_ab"]
    np.testing.assert_allclose(ea, mf.mo_energy.mo_ea, atol=1e-6)
    np.testing.assert_allclose(eb, mf.mo_energy.mo_eb, atol=1e-6)
    loaded = load_result(res.results["chkfile"])
    np.testing.assert_allclose(loaded.results["mo_energy_ab"], [ea, eb], atol=1e-10)


def test_cubes_have_a_wide_shared_grid(run_job, run_properties):
    res = run_job(XYZ_H2O)
    props = run_properties(
        res.results["chkfile"], ["ESP", "HOMO"], res.results["out_dir"]
    )
    files = props.results["files"]
    esp = next(f for f in files if os.path.basename(f).startswith("esp"))
    dens = next(f for f in files if os.path.basename(f).startswith("density"))
    homo = next(f for f in files if f not in (esp, dens))
    shapes = [read_cube(p)[0].shape for p in (esp, dens, homo)]
    assert shapes[0] == shapes[1] == shapes[2]
    with open(dens) as fh:
        lines = fh.readlines()
    origin = np.array([float(v) for v in lines[2].split()[1:4]])
    mol = gto.M(atom=xyz_atoms(XYZ_H2O), basis="sto-3g", verbose=0)
    # 5 Bohr of margin: the density tail is no longer cut at the box faces
    assert (origin <= mol.atom_coords().min(axis=0) - 4.99).all()
    values, _ = read_cube(dens)
    assert np.abs(values[0]).max() < 1e-3


@pytest.mark.parametrize(
    "overrides",
    [
        {"job_type": "Optimization + Frequency", "hessian": "Numerical"},
        {"job_type": "TDDFT", "method": "RKS", "functional": "pbe"},
        {
            "job_type": "Relaxed Surface Scan",
            "scan_params": {
                "type": "Dist",
                "atoms": [0, 1],
                "start": 0.95,
                "end": 1.0,
                "steps": 2,
            },
        },
    ],
    ids=["optfreq", "tddft", "relaxed-scan"],
)
def test_input_script_reproduces_the_job(run_job, overrides):
    """pyscf_input.py only reproduced the SCF (and TDDFT); the optimization,
    frequencies, thermochemistry and scans were missing."""
    res = run_job(XYZ_H2O, **overrides)
    out_dir = res.results["out_dir"]
    script = os.path.join(out_dir, "pyscf_input.py")
    run = subprocess.run(
        [sys.executable, script],
        cwd=out_dir,
        capture_output=True,
        check=False,
        text=True,
        timeout=600,
    )
    assert run.returncode == 0, run.stderr[-2000:]
    job = overrides["job_type"]
    if "Frequency" in job:
        assert "Frequencies (cm-1)" in run.stdout
        assert "Gibbs free energy" in run.stdout
        assert "Optimization converged: True" in run.stdout
    if job == "TDDFT":
        assert "Excited State energies" in run.stdout or "Excitation energies" in run.stdout
    if "Scan" in job:
        table = run.stdout.split("Scan results (value, energy in Hartree):")[-1]
        e_script = [float(ln.split()[1]) for ln in table.strip().splitlines()]
        e_plugin = [float(r["energy"]) for r in res.results["scan_results"]]
        assert len(e_script) == 2
        np.testing.assert_allclose(e_script, e_plugin, atol=1e-6)
