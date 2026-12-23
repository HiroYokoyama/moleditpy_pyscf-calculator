"""Real PySCF tests for the wrong results fixed in 5.1.4: linear molecules
that are not exactly straight, solvated TDDFT, and the generated input script."""

import os
import re
import subprocess
import sys

import numpy as np
import pytest

pyscf = pytest.importorskip("pyscf")
pytest.importorskip("PySide6.QtCore")

from conftest import XYZ_H2, XYZ_H2O, load_plugin_modules, xyz_atoms
from pyscf import dft, gto, scf, tdscf
from pyscf.hessian import thermo

DEUTERIUM = 2.014101778


def _co2(bend_deg=0.0, r=1.187):
    """CO2 (near its RHF/STO-3G minimum), bent by bend_deg."""
    half = np.radians(bend_deg) / 2.0
    x, y = r * np.cos(half), r * np.sin(half)
    return f"3\nCO2\nC 0 0 0\nO {x:.8f} {y:.8f} 0\nO {-x:.8f} {y:.8f} 0"


def _run_script(res):
    out_dir = res.results["out_dir"]
    return subprocess.run(
        [sys.executable, os.path.join(out_dir, "pyscf_input.py")],
        cwd=out_dir,
        capture_output=True,
        check=False,
        text=True,
        timeout=600,
    )


def _script_value(stdout, name):
    """The Eh value of a dump_thermo row."""
    line = next(ln for ln in stdout.splitlines() if name in ln)
    return float(re.findall(r"-?\d+\.\d+", line)[-1])


@pytest.mark.parametrize("hessian", ["Analytic", "Numerical"])
@pytest.mark.parametrize("bend", [0.1, 1.0])
def test_slightly_bent_linear_molecule_is_a_linear_rotor(run_job, bend, hessian):
    """PySCF takes CO2 bent by 0.02 degrees for an asymmetric top: 3 modes
    instead of 4, and the wrong rotational entropy."""
    straight = run_job(_co2(), job_type="Frequency", hessian=hessian).results
    bent = run_job(_co2(bend), job_type="Frequency", hessian=hessian)
    assert "linear rotor" in bent.log
    bent = bent.results

    freqs = bent["freq_data"]["freqs"]
    assert len(freqs) == 3 * 3 - 5
    assert len(bent["freq_data"]["intensities"]) == len(freqs)
    np.testing.assert_allclose(freqs, straight["freq_data"]["freqs"], atol=2.0)
    assert freqs[0] == pytest.approx(freqs[1], abs=2.0)  # degenerate bend

    a, b = bent["thermo_data"], straight["thermo_data"]
    assert a["sym_number"][0] == b["sym_number"][0] == 2
    assert a["S_rot"][0] == pytest.approx(b["S_rot"][0], abs=1e-9)
    assert a["ZPE"][0] == pytest.approx(b["ZPE"][0], abs=5e-6)
    assert a["G_tot"][0] - a["E0"][0] == pytest.approx(
        b["G_tot"][0] - b["E0"][0], abs=2e-5
    )
    # The result keeps the job's own geometry, which the editor shows.
    ref = [[float(v) for v in ln.split()[1:]] for ln in _co2(bend).splitlines()[2:]]
    np.testing.assert_allclose(bent["freq_data"]["coords_angstrom"], ref, atol=1e-6)


def test_exactly_linear_and_bent_molecules_are_left_alone():
    worker, _ = load_plugin_modules()
    for xyz in (_co2(), _co2(10.0), XYZ_H2, XYZ_H2O):
        mol = gto.M(atom=xyz_atoms(xyz), basis="sto-3g", verbose=0)
        assert worker.linear_rotor(mol) == (mol, 0.0)


def test_linear_rotor_keeps_isotope_masses(run_job):
    """O-C-18O, bent: sigma is 1 and the heavier atom counts."""
    pytest.importorskip("rdkit")
    kw = {"job_type": "Frequency", "isotope_masses": {"1": 17.999}}
    straight = run_job(_co2(), **kw).results["thermo_data"]
    bent = run_job(_co2(0.5), **kw).results["thermo_data"]
    assert bent["sym_number"][0] == straight["sym_number"][0] == 1
    assert bent["S_rot"][0] == pytest.approx(straight["S_rot"][0], abs=1e-9)
    assert bent["S_trans"][0] == pytest.approx(straight["S_trans"][0], abs=1e-12)


@pytest.mark.parametrize("solvent", ["Toluene", "Chloroform", "Water"])
def test_solvated_tddft_uses_the_solvents_own_optical_eps(run_job, solvent):
    """Every solvent got water's 1.78, up to 40 meV off for toluene."""
    from pyscf.solvent import ddcosmo

    if not hasattr(ddcosmo.DDCOSMO(gto.M(atom="He", verbose=0)), "eps_optical"):
        pytest.skip("this PySCF has water's optical dielectric constant built in")
    xyz = "4\nCH2O\nC 0 0 -0.53\nO 0 0 0.68\nH 0 0.94 -1.12\nH 0 -0.94 -1.12"
    res = run_job(
        xyz,
        job_type="TDDFT",
        method="RKS",
        functional="b3lyp",
        solvent=solvent,
        nstates=3,
    )
    assert not res.errors, res.errors
    assert "eps_optical was not specified" not in res.log
    got = [r["excitation_energy_ev"] for r in res.results["tddft_data"]]

    mol = gto.M(atom=xyz_atoms(xyz), basis="sto-3g", verbose=0)
    ref = {}
    for named in (True, False):
        mf = dft.RKS(mol, xc="b3lyp").ddCOSMO()
        mf.with_solvent.solvent = solvent.lower()  # PySCF's own n^2
        if not named:
            mf.with_solvent.eps_optical = 1.78
        mf.conv_tol = 1e-10
        mf.kernel()
        td = tdscf.TDDFT(mf)
        td.nstates = 3
        td.kernel()
        ref[named] = np.asarray(td.e) * 27.211386
    # the plugin's static eps differs slightly from PySCF's
    np.testing.assert_allclose(got, ref[True], atol=2e-3)
    if solvent != "Water":
        assert np.abs(ref[True] - ref[False]).max() > 5e-3  # the check can tell


@pytest.mark.parametrize("job_type", ["Rigid Surface Scan", "Relaxed Surface Scan"])
def test_scan_script_follows_the_broken_symmetry_solution(run_job, job_type):
    """The script stayed on the restricted solution after the first point:
    0.18 Eh too high for H2 at 3 Angstrom."""
    pytest.importorskip("rdkit")
    if "Relaxed" in job_type:
        pytest.importorskip("geometric")
    res = run_job(
        XYZ_H2,
        job_type=job_type,
        method="UHF",
        break_symmetry=True,
        scan_params={"type": "Dist", "atoms": [0, 1], "start": 0.74, "end": 3.0, "steps": 3},
    )
    run = _run_script(res)
    assert run.returncode == 0, run.stderr[-2000:]
    table = run.stdout.split("Scan results (value, energy in Hartree):")[-1]
    e_script = [float(ln.split()[1]) for ln in table.strip().splitlines()]
    e_plugin = [float(r["energy"]) for r in res.results["scan_results"]]
    np.testing.assert_allclose(e_script, e_plugin, atol=1e-6)
    mol = gto.M(atom="H 0 0 0; H 0 0 3.0", basis="sto-3g", verbose=0)
    assert e_script[-1] < scf.RHF(mol).run().e_tot - 0.1


@pytest.mark.parametrize(
    "xyz, isotopes, sigma",
    [(XYZ_H2O, {"1": DEUTERIUM}, 1), (XYZ_H2O, {}, 2), (_co2(0.5), {}, 2)],
    ids=["HDO", "H2O", "bent-CO2"],
)
def test_frequency_script_gives_the_plugins_thermochemistry(
    run_job, xyz, isotopes, sigma
):
    """HDO got the symmetry number of H2O in the script (RT ln 2 in G)."""
    res = run_job(xyz, job_type="Frequency", isotope_masses=isotopes)
    data = res.results["thermo_data"]
    assert data["sym_number"][0] == sigma
    run = _run_script(res)
    assert run.returncode == 0, run.stderr[-2000:]
    assert _script_value(run.stdout, "Gibbs free energy [Eh]") == pytest.approx(
        data["G_tot"][0], abs=2e-5
    )


def test_solvated_frequency_script_ends_cleanly(run_job):
    """It ended in a traceback where the plugin skips the frequencies."""
    res = run_job(XYZ_H2O, job_type="Frequency", solvent="Water")
    run = _run_script(res)
    assert "Traceback" not in run.stderr
    if "freq_data" in res.results:
        assert "Frequencies (cm-1)" in run.stdout
    else:
        assert "Frequencies skipped" in run.stderr


HCN = "3\nHCN\nC 0 0 0\nN 0 0 1.153\nH 0 0 -1.07"


def test_symmetry_does_not_undo_the_finite_differences(run_job):
    """With symmetry on, the bending modes of an exactly linear molecule came
    out as ~10 cm^-1 (HCN) instead of 952 from the numerical Hessian."""
    kw = {"job_type": "Frequency", "hessian": "Numerical"}
    plain = run_job(HCN, **kw)
    symm = run_job(HCN, symmetry=True, **kw)
    assert "Point-group symmetry: Coov" in symm.log
    a, b = symm.results, plain.results
    np.testing.assert_allclose(a["freq_data"]["freqs"], b["freq_data"]["freqs"], atol=1.0)
    np.testing.assert_allclose(
        a["freq_data"]["intensities"], b["freq_data"]["intensities"], atol=0.5
    )
    assert a["freq_data"]["freqs"][0] > 500
    assert a["thermo_data"]["G_tot"][0] == pytest.approx(
        b["thermo_data"]["G_tot"][0], abs=1e-5
    )
    run = _run_script(symm)
    assert run.returncode == 0, run.stderr[-2000:]
    assert _script_value(run.stdout, "Gibbs free energy [Eh]") == pytest.approx(
        a["thermo_data"]["G_tot"][0], abs=2e-5
    )


def test_solvated_frequencies_of_a_linear_molecule_with_symmetry(run_job):
    """Solvated frequencies need the numerical Hessian."""
    res = run_job(
        HCN, job_type="Frequency", hessian="Numerical", symmetry=True, solvent="Toluene"
    )
    freqs = res.results["freq_data"]["freqs"]
    assert len(freqs) == 4
    assert freqs[0] > 500 and freqs[1] == pytest.approx(freqs[0], abs=2.0)


def _final_scf(mol, method, dm_opt, e_opt):
    """(mf, log) of the SCF after an optimization that ended with e_opt."""
    worker, _ = load_plugin_modules()
    w = worker.PySCFWorker("", {"method": method, "break_symmetry": False, "spin": 1})
    logs = []
    w.log_signal.connect(logs.append)
    w._opt_state = (np.asarray(dm_opt), e_opt)
    mf = scf.UHF(mol) if method == "UHF" else dft.RKS(mol, xc="pbe")
    w._run_final_scf(mf, mol, method)
    return mf, "".join(logs)


def test_final_scf_recovers_from_a_bad_seed(qcore):
    """The retry must not restart from the orbitals of the failed attempt."""
    mol = gto.M(atom="H 0 0 0; H 0 0 2.5", basis="sto-3g", verbose=0)
    ref = scf.UHF(mol).run()  # the default guess keeps the symmetric state
    dm = np.array(ref.get_init_guess(key="minao"))
    dm[1][:1, :1] = 0.0
    seed = scf.UHF(mol)
    seed.kernel(dm0=dm)
    assert seed.e_tot < ref.e_tot - 1e-3
    mf, log = _final_scf(mol, "UHF", seed.make_rdm1(), ref.e_tot)
    assert mf.e_tot == pytest.approx(ref.e_tot, abs=1e-7)
    assert "another electronic state" not in log


def test_final_scf_warns_about_another_state_but_not_about_the_grid(qcore):
    """Turning the frame back moves a coarse-grid energy by ~1e-3 Eh."""
    mol = gto.M(atom="H 0 0 0; H 0 0 0.74", basis="sto-3g", verbose=0)
    ref = dft.RKS(mol, xc="pbe").run()
    for shift, warned in ((1e-3, False), (1e-2, True)):
        _, log = _final_scf(mol, "RKS", ref.make_rdm1(), ref.e_tot - shift)
        assert ("another electronic state" in log) is warned


@pytest.mark.parametrize("break_symmetry", [False, True])
def test_final_scf_stays_on_the_optimized_solution(run_job, break_symmetry):
    """Singlet O2 has several UHF solutions; a fresh guess at the optimized
    geometry reported one that is 0.05 Eh away from the one optimized."""
    pytest.importorskip("geometric")
    res = run_job(
        "2\nO2\nO 0 0 0\nO 0 0 1.25",
        job_type="Optimization + Frequency",
        method="UHF",
        basis="6-31g",
        break_symmetry=break_symmetry,
    )
    e_opt = float(re.findall(r"cycle \d+: E = (-?[\d.]+)", res.log)[-1])
    chk = scf.chkfile.load(res.results["chkfile"], "scf")
    assert chk["e_tot"] == pytest.approx(e_opt, abs=1e-6)
    assert "another electronic state" not in res.log
    # so the geometry is a stationary point of the reported solution
    mf = scf.UHF(scf.chkfile.load_mol(res.results["chkfile"]))
    mf.verbose = 0
    dm = mf.make_rdm1(chk["mo_coeff"], chk["mo_occ"])
    mf.kernel(dm0=dm)
    assert np.abs(mf.nuc_grad_method().kernel()).max() < 5e-4

    run = _run_script(res)
    assert run.returncode == 0, run.stderr[-2000:]
    # The script may start on the other solution (the degenerate pi shell
    # makes the first guess arbitrary), but it ends on the one it optimized.
    e_opt = float(re.findall(r"cycle \d+: E = (-?[\d.]+)", run.stdout)[-1])
    energies = re.findall(r"converged SCF energy = (-?[\d.]+)", run.stdout)
    assert float(energies[-1]) == pytest.approx(e_opt, abs=1e-6)


def test_missing_ir_intensities_are_reported(run_job, monkeypatch):
    calls = []
    real = scf.hf.SCF.dip_moment

    def flaky(self, *args, **kwargs):
        calls.append(1)
        if len(calls) == 3:
            raise RuntimeError("no dipole here")
        return real(self, *args, **kwargs)

    monkeypatch.setattr(scf.hf.SCF, "dip_moment", flaky)
    res = run_job(XYZ_H2, job_type="Frequency", hessian="Numerical")
    assert res.results["freq_data"]["intensities"] is None
    assert res.log.count("IR intensities could not be computed") == 1
    assert "no dipole here" in res.log


def test_pyscf_still_needs_the_linear_rotor_fix():
    """If this fails, PySCF recognises nearly linear molecules itself."""
    mol = gto.M(atom=xyz_atoms(_co2(0.1)), basis="sto-3g", verbose=0)
    mf = scf.RHF(mol).run()
    freqs = thermo.harmonic_analysis(mol, mf.Hessian().kernel())["freq_wavenumber"]
    assert len(freqs) == 3
