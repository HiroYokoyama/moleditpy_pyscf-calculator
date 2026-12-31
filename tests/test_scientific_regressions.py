"""Regression tests for scientific accuracy and state-integrity fixes."""

import json
import math
import sys
import types
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
from audit_helpers import load_module

# ---------------------------------------------------------------------------
# 1. Rotational symmetry number: imperfect geometries, isotopes, point groups
# ---------------------------------------------------------------------------

BOHR = 0.529177210544


def _ring(n, r, z=0.0, start=0.0):
    angles = start + 2 * np.pi * np.arange(n) / n
    return [(r * np.cos(a), r * np.sin(a), z) for a in angles]


def _hexaaqua():
    """Mg(H2O)6 in Th: every water plane holds one coordinate axis."""
    symbols, xyz = ["Mg"], [np.zeros(3)]
    for i in range(3):
        u, v = np.eye(3)[i], np.eye(3)[(i + 1) % 3]
        for sign in (1, -1):
            o = sign * 2.05 * u
            symbols += ["O", "H", "H"]
            xyz += [o, o + sign * 0.59 * u + 0.77 * v, o + sign * 0.59 * u - 0.77 * v]
    return symbols, xyz


SF6 = [(1.56, 0, 0), (-1.56, 0, 0), (0, 1.56, 0), (0, -1.56, 0), (0, 0, 1.56), (0, 0, -1.56)]
MOLECULES = {  # symbols, Angstrom, symmetry number
    "H2O": ("OHH", [(0, 0, 0.117), (0, 0.757, -0.468), (0, -0.757, -0.468)], 2),
    "NH3": ("NHHH", [(0, 0, 0.38), *_ring(3, 0.94)], 3),
    "CH4": (
        "CHHHH",
        [(0, 0, 0)]
        + [tuple(0.6287 * np.array(s)) for s in ((1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1))],
        12,
    ),
    "benzene": ("C" * 6 + "H" * 6, _ring(6, 1.396) + _ring(6, 2.483), 12),
    "BF3": ("BFFF", [(0, 0, 0), *_ring(3, 1.31)], 6),
    "SF6": ("SFFFFFF", [(0, 0, 0), *SF6], 24),
    "ethane": (
        "CC" + "H" * 6,
        [(0, 0, 0.765), (0, 0, -0.765)] + _ring(3, 1.018, 1.163) + _ring(3, 1.018, -1.163, np.pi / 3),
        6,
    ),
    "Mg(H2O)6": (*_hexaaqua(), 12),
}


def _sigma(mod, symbols, angstrom, masses=None):
    masses = masses or [1.0] * len(symbols)
    mol = SimpleNamespace(
        atom_coords=lambda: np.asarray(angstrom, dtype=float) / BOHR,
        atom_mass_list=lambda isotope_avg=True: np.array(masses),
        atom_pure_symbol=lambda i: symbols[i],
    )
    return mod.rotational_symmetry_number(mol)


@pytest.mark.parametrize("name", MOLECULES)
def test_symmetry_number_of_rounded_coordinates(monkeypatch, name):
    """PySCF's point group detection gave 3 for CH4 and 2 for benzene here."""
    mod = load_module(monkeypatch, "worker")
    symbols, xyz, sigma = MOLECULES[name]
    assert _sigma(mod, symbols, xyz) == sigma
    rng = np.random.default_rng(0)
    for _ in range(20):
        turn = np.linalg.qr(rng.normal(size=(3, 3)))[0]
        assert _sigma(mod, symbols, np.round(np.array(xyz) @ turn, 3)) == sigma


def test_symmetry_number_is_not_raised_by_a_real_distortion(monkeypatch):
    mod = load_module(monkeypatch, "worker")

    octahedron = np.array([(0, 0, 0), *SF6])
    octahedron[5:, 2] *= 1.58 / 1.56
    assert _sigma(mod, "SFFFFFF", octahedron) == 8  # D4h
    one_long = np.array([(0, 0, 0), *_ring(3, 1.31)])
    one_long[1] *= 1.33 / 1.31
    assert _sigma(mod, "BFFF", one_long) == 2  # C2v

    symbols, xyz, _ = MOLECULES["ethane"]
    methyl = np.array(xyz)
    methyl[2:5] = _ring(3, 1.018, 1.163, 0.2)
    assert _sigma(mod, symbols, methyl) == 6  # D3 between D3d and D3h
    assert _sigma(mod, "CF" + "H" * 6, methyl) == 3

    dimer = [
        (-1.551, -0.1145, 0), (-1.9343, 0.7625, 0), (-0.5996, 0.0407, 0),
        (1.3506, 0.1115, 0), (1.6804, -0.3737, -0.7586), (1.6804, -0.3737, 0.7586),
    ]
    assert _sigma(mod, "OHHOHH", dimer) == 1


@pytest.mark.parametrize(
    "name,masses,sigma",
    [
        ("H2O", [16, 1, 2], 1),
        ("H2O", [16, 2, 2], 2),
        ("NH3", [14, 1, 1, 2], 1),
        ("CH4", [12, 1, 1, 1, 2], 3),
        ("CH4", [12, 1, 1, 2, 2], 2),
        ("CH4", [12, 2, 2, 2, 2], 12),
        ("benzene", [12] * 6 + [1] * 5 + [2], 2),
    ],
)
def test_symmetry_number_of_isotopologues(monkeypatch, name, masses, sigma):
    mod = load_module(monkeypatch, "worker")
    symbols, xyz, _ = MOLECULES[name]
    assert _sigma(mod, symbols, xyz, masses) == sigma


@pytest.mark.parametrize(
    "symbols,z,masses,sigma",
    [
        ("H", [0], None, 1),
        ("NN", [0, 1.1], None, 2),
        ("CO", [0, 1.1], None, 1),
        ("OCO", [-1.16, 0.002, 1.16], None, 2),
        ("NNO", [-1.1, 0, 1.2], None, 1),
        ("HCCH", [-1.66, -0.6, 0.6, 1.66], None, 2),
        ("HCCH", [-1.66, -0.6, 0.6, 1.66], [1, 12, 12, 2], 1),
    ],
)
def test_symmetry_number_of_atoms_and_linear_molecules(monkeypatch, symbols, z, masses, sigma):
    mod = load_module(monkeypatch, "worker")
    assert _sigma(mod, symbols, [(0, 0, v) for v in z], masses) == sigma


def test_symmetry_number_of_c60(monkeypatch):
    mod = load_module(monkeypatch, "worker")
    golden = (1 + 5**0.5) / 2
    corners = {
        tuple(np.round(np.roll(np.array(base) * signs, shift), 9) + 0.0)
        for base in (
            (0, 1, 3 * golden),
            (1, 2 + golden, 2 * golden),
            (golden, 2, 2 * golden + 1),
        )
        for signs in np.array(np.meshgrid(*[(1, -1)] * 3)).reshape(3, -1).T
        for shift in range(3)
    }
    assert len(corners) == 60
    xyz = 0.72 * np.array(sorted(corners))
    assert _sigma(mod, "C" * 60, np.round(xyz, 3)) == 60


# ---------------------------------------------------------------------------
# 2. Solvent resolution & predicate consistency
# ---------------------------------------------------------------------------


def test_solvent_resolution_case_insensitive_and_warns_on_unknown(monkeypatch):
    mod = load_module(monkeypatch, "worker")
    worker = mod.PySCFWorker("", {})
    logs = []
    worker._log = logs.append

    assert worker._resolve_solvent_eps("water") == pytest.approx(78.2)
    assert worker._resolve_solvent_eps("thf") == pytest.approx(7.58)
    assert not logs

    # Force ddcosmo lookup failure so unknown solvent falls back with warning
    fake_dd = types.SimpleNamespace()
    monkeypatch.setitem(sys.modules, "pyscf.solvent", types.SimpleNamespace(ddcosmo=fake_dd))
    eps = worker._resolve_solvent_eps("UnrecognizedSolventXYZ")
    assert eps == pytest.approx(78.2)
    assert any("Unknown solvent" in msg for msg in logs)


def test_use_solvent_predicate_consistent(monkeypatch):
    mod = load_module(monkeypatch, "worker")
    worker = mod.PySCFWorker("", {"solvent": "None"})
    assert worker._use_solvent() is False
    assert worker._use_solvent("") is False
    assert worker._use_solvent(None) is False
    assert worker._use_solvent("None (Vacuum)") is False
    assert worker._use_solvent("Water") is True


# ---------------------------------------------------------------------------
# 3. Standalone pyscf_input.py includes thermo tolerance & FD conv_tol_grad
# ---------------------------------------------------------------------------


def test_input_script_counts_the_symmetry_number_like_the_plugin(monkeypatch):
    mod = load_module(monkeypatch, "worker")
    cfg = {
        "job_type": "Frequency",
        "method": "RKS",
        "functional": "b3lyp",
        "basis": "sto-3g",
        "hessian": "Numerical (FD)",
    }
    worker = mod.PySCFWorker("", cfg)
    lines = worker._input_script_body("H 0 0 0\nH 0 0 0.74", "RKS", "b3lyp", SimpleNamespace(natm=2), 1, 0.0)
    script = "\n".join(lines)
    assert "mf.conv_tol_grad" in script

    start = script.index("_SYMMETRY_TOL =")
    end = script.index("thermo.rotational_symmetry_number =")
    assert end < script.index("td = thermo.thermo(")
    namespace = {"np": np}
    exec(script[start:end], namespace)  # noqa: S102 - nothing but numpy is needed
    symbols, xyz, sigma = MOLECULES["CH4"]
    from_script = SimpleNamespace(rotational_symmetry_number=namespace["rotational_symmetry_number"])
    assert _sigma(from_script, symbols, np.round(xyz, 3)) == sigma
    assert _sigma(from_script, symbols, xyz, [12, 1, 1, 1, 2]) == 3


@pytest.mark.parametrize("symmetry", [True, False])
@pytest.mark.parametrize("job_type", ["Geometry Optimization", "Relaxed Surface Scan"])
def test_input_script_optimizes_without_a_refused_point_group(monkeypatch, job_type, symmetry):
    mod = load_module(monkeypatch, "worker")
    scan = {"type": "Dist", "atoms": [0, 1], "start": 1.0, "end": 1.2, "steps": 2}
    cfg = {"job_type": job_type, "method": "RHF", "basis": "sto-3g", "scan_params": scan}
    mol = SimpleNamespace(natm=2, symmetry=symmetry, groupname="Td" if symmetry else "C1")
    lines = mod.PySCFWorker("", cfg)._input_script_body("H 0 0 0\nH 0 0 1", "RHF", "", mol, 1, 0.0)
    script = "\n".join(lines)
    compile(script, "pyscf_input.py", "exec")
    assert "last_step['g_scanner'].base.make_rdm1()" in script
    if "Scan" in job_type:
        assert "mol = make_mol(ATOMS, symmetry=False)" in script
    else:
        assert ("except PointGroupSymmetryError:" in script) is symmetry


# ---------------------------------------------------------------------------
# 4. TDDFT complex / NaN excitation energies (unstable ground state)
# ---------------------------------------------------------------------------


def test_tddft_rows_and_save_handle_complex_and_nan_roots(monkeypatch, tmp_path):
    mod = load_module(monkeypatch, "worker")
    worker = mod.PySCFWorker("", {})
    worker.out_dir = str(tmp_path)
    logs = []
    worker._log = logs.append

    td_obj = SimpleNamespace(
        e=[0.1 + 0.0j, 0.0 + 0.05j, float("nan")],
        e_tot=[-0.9, float("nan"), float("nan")],
        converged=[True, True, True],
        oscillator_strength=lambda: [0.2, 0.0, 0.0],
    )
    rows = worker._tddft_rows(td_obj, e_ground=-1.0)
    assert len(rows) == 3
    assert rows[0]["wavelength_nm"] is not None
    assert math.isnan(rows[1]["excitation_energy_ev"])
    assert rows[1]["wavelength_nm"] is None
    assert math.isnan(rows[2]["excitation_energy_ev"])
    assert rows[2]["wavelength_nm"] is None

    joined = "".join(logs)
    assert "negative or imaginary" in joined
    assert "zero or near-zero" not in joined

    worker._save_tddft(rows)
    json_path = tmp_path / "tddft_results.json"
    raw_text = json_path.read_text(encoding="utf-8")
    assert "NaN" not in raw_text
    parsed = json.loads(raw_text)
    assert parsed["tddft_data"][1]["excitation_energy_ev"] is None
    assert parsed["tddft_data"][2]["excitation_energy_ev"] is None


# ---------------------------------------------------------------------------
# 5. Broken-symmetry relaxed scan calls _scan_point_scf on optimized geometry
# ---------------------------------------------------------------------------


def test_relaxed_scan_final_energy_uses_scan_point_scf(monkeypatch, tmp_path):
    mod = load_module(monkeypatch, "worker")
    cfg = {
        "job_type": "Relaxed Surface Scan",
        "method": "UHF",
        "basis": "sto-3g",
        "spin": 1,
        "break_symmetry": True,
        "scan_params": {"type": "Dist", "atoms": [0, 1], "start": 1.0, "end": 1.0, "steps": 1},
    }
    worker = mod.PySCFWorker("H 0 0 0\nH 0 0 1.0", cfg)
    worker.out_dir = str(tmp_path)
    worker._log = lambda _msg: None

    mol0 = SimpleNamespace(
        natm=2,
        basis="sto-3g",
        ecp={},
        charge=0,
        spin=0,
        atom_coords=lambda unit="Bohr": np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.0]]),
        atom_symbol=lambda i: "H",
    )
    mol_eq = SimpleNamespace(
        natm=2,
        basis="sto-3g",
        ecp={},
        charge=0,
        spin=0,
        atom_coords=lambda unit="Bohr": np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.5]]),
        atom_symbol=lambda i: "H",
    )

    class _StepMF:
        def __init__(self):
            self.chkfile = ""
            self.verbose = 0
            self.e_tot = -1.1
            self.converged = True
            self.init_guess = "minao"

        def reset(self, mol):
            self.mol = mol
            return self

        def kernel(self, dm0=None):
            raise AssertionError("run_relaxed_scan must call _scan_point_scf, not raw kernel()")

        def make_rdm1(self):
            return np.zeros((2, 2, 2))

    step_mf = _StepMF()
    scan_point_calls = []

    def fake_scan_point_scf(mf_arg, mol_arg, method_arg, dm_prev_arg):
        scan_point_calls.append(mol_arg)
        mf_arg.e_tot = -1.2345
        mf_arg.converged = True

    worker._new_step_mf = lambda m, meth, func: step_mf
    worker._scan_point_scf = fake_scan_point_scf
    worker._align_to_start = lambda m_eq, m_ref: m_eq

    fake_geomopt = types.ModuleType("pyscf.geomopt.geometric_solver")
    fake_geomopt.kernel = lambda mf_arg, constraints=None, callback=None: (True, mol_eq)
    monkeypatch.setitem(sys.modules, "pyscf.geomopt", types.ModuleType("pyscf.geomopt"))
    monkeypatch.setitem(sys.modules, "pyscf.geomopt.geometric_solver", fake_geomopt)

    mf0 = SimpleNamespace(chkfile="", e_tot=-1.0)
    results = {}
    worker.run_relaxed_scan(mol0, mf0, cfg["scan_params"], results)

    # Called once before constrained opt (step_mol) and once on mol_eq
    assert len(scan_point_calls) == 2
    assert scan_point_calls[-1] is mol_eq
    assert results["scan_results"][0]["energy"] == pytest.approx(-1.2345)


# ---------------------------------------------------------------------------
# 6. LoadWorker handles checkpoint without "scf" group
# ---------------------------------------------------------------------------


def test_load_worker_handles_missing_scf_group(monkeypatch):
    mod = load_module(monkeypatch, "worker")
    lw = mod.LoadWorker("dummy.chk")
    lw._stop_requested = False

    mol = SimpleNamespace(
        natm=1,
        atom_coords=lambda unit="Ang": np.array([[0.0, 0.0, 0.0]]),
        atom_symbol=lambda i: "H",
    )
    fake_lib = SimpleNamespace(chkfile=SimpleNamespace(load_mol=lambda path: mol))
    fake_scf = SimpleNamespace(chkfile=SimpleNamespace(load=lambda path, key: None))

    out = lw._load_checkpoint(fake_lib, fake_scf)
    assert out is not None
    assert out["mo_energy"] == []
    assert out["mo_occ"] == []


# ---------------------------------------------------------------------------
# 7. Imaginary frequencies excluded from broadened IR spectrum curve
# ---------------------------------------------------------------------------


def test_spectrum_recalc_curve_excludes_imaginary_and_nonfinite_modes():
    from test_freq_vis_spectrum import _make_widget

    for use_gaussian in (True, False):
        w = _make_widget(
            freqs=[-10.0, -50.0, float("nan"), 1000.0],
            intensities=[500.0, 300.0, 100.0, 50.0],
            max_wn=2000.0,
            width_val=20.0,
            use_gaussian=use_gaussian,
        )
        # Value at 0 cm^-1 must come only from the 1000 cm^-1 real mode (near 0),
        # never from the -10 cm^-1 imaginary mode (which would add ~250 km/mol).
        assert w.curve_y[0] < 0.1
        assert np.max(w.curve_y) == pytest.approx(50.0, rel=1e-2)


# ---------------------------------------------------------------------------
# 8. Scan results _reference_energy ignores NaN
# ---------------------------------------------------------------------------


def test_scan_results_reference_energy_ignores_nan():
    from test_scan_results import sr_mod

    dlg = sr_mod.ScanResultDialog.__new__(sr_mod.ScanResultDialog)
    dlg.results = [
        {"step": 1, "value": 1.0, "energy": float("nan"), "converged": False},
        {"step": 2, "value": 1.5, "energy": -10.5, "converged": False},
        {"step": 3, "value": 2.0, "energy": -10.2, "converged": False},
    ]
    assert dlg._reference_energy() == pytest.approx(-10.5)

    dlg.results = [
        {"step": 1, "value": 1.0, "energy": float("nan"), "converged": True},
        {"step": 2, "value": 1.5, "energy": -9.0, "converged": True},
    ]
    assert dlg._reference_energy() == pytest.approx(-9.0)


# ---------------------------------------------------------------------------
# 9. SpinDensity cube detection in vis_tab._task_has_cube
# ---------------------------------------------------------------------------


def test_task_has_cube_matches_spin_density_cube():
    from test_vis_tab import VisTab

    assert VisTab._task_has_cube("SpinDensity", ["spin_density.cube"]) is True
    assert VisTab._task_has_cube("SpinDensity", ["density.cube"]) is False


# ---------------------------------------------------------------------------
# 10. GUI load_settings clears stale vis_tab state; save_custom_defaults omits scan_params
# ---------------------------------------------------------------------------


def test_load_settings_clears_stale_vis_tab_and_scan_params():
    from test_gui_coverage import _make_dialog_bare

    dlg = _make_dialog_bare()
    dlg.settings = {}
    dlg.calc_tab = MagicMock()
    dlg.calc_tab.scan_params = {"type": "Dist", "atoms": [0, 1]}
    dlg.vis_tab = MagicMock()
    dlg.vis_tab.optimized_xyz = "old xyz"
    dlg.vis_tab.chkfile_path = "/old/pyscf.chk"
    dlg.vis_tab.load_worker = None
    dlg.vis_tab.prop_worker = None
    dlg.vis_tab._load_generation = 1
    dlg.apply_defaults = MagicMock()

    dlg.load_settings()

    assert dlg.vis_tab.optimized_xyz is None
    assert dlg.vis_tab.chkfile_path is None
    assert dlg.calc_tab.scan_params is None
    dlg.vis_tab.btn_load_geom.setEnabled.assert_called_with(False)


def test_save_custom_defaults_omits_scan_params(monkeypatch):
    from unittest.mock import mock_open, patch

    from test_gui_coverage import _gui_mod, _make_dialog_bare

    dlg = _make_dialog_bare()
    dlg.calc_tab = MagicMock()
    dlg.calc_tab.out_dir_edit.text.return_value = "/out"
    dlg.calc_tab.scan_params = {"type": "Dist", "atoms": [0, 1]}
    dlg.log = MagicMock()
    dlg.cursor = MagicMock(return_value=MagicMock())

    captured = {}

    def fake_dump(data, _fp, indent=4):
        captured.update(data)

    with (
        patch("builtins.open", mock_open()),
        patch.object(_gui_mod.json, "dump", side_effect=fake_dump),
    ):
        dlg.save_custom_defaults()

    assert "scan_params" not in captured


# ---------------------------------------------------------------------------
# 11. Kabsch rotation invalidates misaligned dm_opt; _run_final_scf & frequency
#     stationarity checks require convergence and matched electronic state
# ---------------------------------------------------------------------------


def test_kabsch_alignment_rotation_vs_translation_handling(monkeypatch):
    mod = load_module(monkeypatch, "worker")
    w = mod.PySCFWorker("", {"method": "RHF"})
    start = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    mol_start = SimpleNamespace(atom_coords=lambda: start)

    # Pure translation: rotation is identity -> _alignment_rotated() is False
    mol_trans = MagicMock()
    mol_trans.atom_coords.return_value = start + np.array([2.0, -1.0, 3.0])
    w._align_to_start(mol_trans, mol_start)
    assert w._alignment_rotated() is False

    # 90-degree rotation: _alignment_rotated() is True
    rot90 = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    mol_rot = MagicMock()
    mol_rot.atom_coords.return_value = start @ rot90.T
    w._align_to_start(mol_rot, mol_start)
    assert w._alignment_rotated() is True


def test_run_final_scf_never_reverts_converged_fresh_to_unconverged_seeded(monkeypatch):
    mod = load_module(monkeypatch, "worker")
    w = mod.PySCFWorker("", {"method": "RHF"})
    w._log = MagicMock()
    w._opt_state = ("dm_opt", -10.0)

    calls = []
    mf = SimpleNamespace(e_tot=0.0, converged=False, mo_coeff="old", mo_occ="old")

    def fake_run_scf(mf_arg, _mol, _method, dm0=None, force=False):
        calls.append(dm0)
        if dm0 == "dm_opt":
            # Closer energy, but NOT converged!
            mf_arg.e_tot = -10.00001
            mf_arg.converged = False
        else:
            # Slightly further energy, but CONVERGED!
            mf_arg.e_tot = -9.95
            mf_arg.converged = True

    w._run_scf = fake_run_scf
    w._run_final_scf(mf, MagicMock(), "RHF")
    # Must NOT revert back to the unconverged seeded SCF
    assert calls == ["dm_opt", None]
    assert mf.converged is True
    assert mf.e_tot == pytest.approx(-9.95)
    assert w._final_scf_matched_opt is False


def test_run_frequency_checks_stationarity_when_final_scf_mismatched_or_unconverged(
    monkeypatch, tmp_path
):
    mod = load_module(monkeypatch, "worker")
    for mf_conv, matched in ((True, False), (False, True)):
        w = mod.PySCFWorker("", {"job_type": "Optimization + Frequency"})
        w.out_dir = str(tmp_path)
        w._log = MagicMock()
        w._final_scf_matched_opt = matched
        check_stat = MagicMock(return_value=False)
        w._check_stationary = check_stat
        w._hessian = MagicMock(return_value=np.zeros((1, 1, 3, 3)))
        w._report_imaginary_modes = MagicMock(return_value=0)
        thermo = MagicMock()
        thermo.harmonic_analysis.return_value = {
            "freq_wavenumber": np.array([500.0]),
            "freq_au": np.array([0.01]),
            "norm_mode": np.zeros((1, 1, 3)),
        }
        thermo.thermo.return_value = {}
        monkeypatch.setitem(sys.modules, "pyscf.hessian", SimpleNamespace(thermo=thermo))
        monkeypatch.setitem(sys.modules, "pyscf.hessian.thermo", thermo)
        mol = MagicMock()
        mol.natm = 1
        mol.atom_coords.return_value = np.zeros((1, 3))
        mol.atom_pure_symbol.return_value = "H"
        mf = SimpleNamespace(e_tot=-1.0, converged=mf_conv)
        results = {"opt_converged": True}
        w._run_frequency(mf, mol, "Optimization + Frequency", "RHF", results)
        check_stat.assert_called_once_with(mf)
        assert results["freq_data"]["stationary"] is False


# ---------------------------------------------------------------------------
# 12. _scan_point_scf accepts converged BS when symmetric SCF failed
# ---------------------------------------------------------------------------


def test_scan_point_scf_accepts_converged_bs_over_unconverged_symmetric(monkeypatch):
    mod = load_module(monkeypatch, "worker")
    w = mod.PySCFWorker("", {"method": "UHF", "spin": 1, "break_symmetry": True})
    w._log = MagicMock()
    dm_sym = np.array([np.eye(2), np.eye(2)])
    dm_bs = np.array([np.eye(2), np.zeros((2, 2))])
    w._broken_symmetry_guess = MagicMock(return_value=dm_bs)

    mf = SimpleNamespace(e_tot=0.0, converged=False, max_cycle=50)
    mf.make_rdm1 = lambda: dm_sym
    kernel_calls = []

    def kernel(dm0=None):
        kernel_calls.append(dm0)
        if len(kernel_calls) == 1:
            mf.e_tot = -1.5  # lower but NOT converged
            mf.converged = False
        else:
            mf.e_tot = -1.2  # higher, but CONVERGED!
            mf.converged = True

    mf.kernel = kernel
    w._scan_point_scf(mf, MagicMock(), "UHF", dm_prev=dm_sym)
    assert len(kernel_calls) == 2
    assert mf.converged is True
    assert mf.e_tot == pytest.approx(-1.2)


# ---------------------------------------------------------------------------
# 13. Relaxed scan: Coulson-Fischer re-optimization, fresh fallback,
#     last_good_chk, and zero-norm angle guard
# ---------------------------------------------------------------------------


def test_relaxed_point_scf_fresh_fallback_and_no_revert_to_unconverged(monkeypatch):
    mod = load_module(monkeypatch, "worker")
    w = mod.PySCFWorker("", {"method": "UHF"})
    w._log = MagicMock()
    mf = SimpleNamespace(e_tot=0.0, converged=False, mo_coeff="x", mo_occ="y")
    seeds = []

    def fake_scan_scf(mf_arg, _mol, _method, dm):
        seeds.append(dm)
        if dm in ("opt", "prev"):
            mf_arg.e_tot = -1.0
            mf_arg.converged = False
        else:
            mf_arg.e_tot = -1.0
            mf_arg.converged = True

    w._scan_point_scf = fake_scan_scf
    matched = w._relaxed_point_scf(mf, MagicMock(), "UHF", "prev", ("opt", -1.0))
    assert seeds == ["opt", "prev", None]
    assert matched is True
    assert mf.converged is True


def test_relaxed_scan_reoptimizes_on_lower_bs_solution_and_guards_unrelaxed(
    monkeypatch, tmp_path
):
    mod = load_module(monkeypatch, "worker")
    cfg = {
        "job_type": "Relaxed Surface Scan",
        "method": "UHF",
        "basis": "sto-3g",
        "spin": 1,
        "break_symmetry": True,
        "scan_params": {"type": "Dist", "atoms": [0, 1], "start": 2.5, "end": 2.5, "steps": 1},
    }
    w = mod.PySCFWorker("H 0 0 0\nH 0 0 2.5", cfg)
    w.out_dir = str(tmp_path)
    w._log = MagicMock()

    mol0 = SimpleNamespace(
        natm=2,
        basis="sto-3g",
        ecp={},
        charge=0,
        spin=0,
        atom_coords=lambda unit="Bohr": np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 2.5]]),
        atom_pure_symbol=lambda i: "H",
        atom_symbol=lambda i: "H",
    )
    mol_eq = SimpleNamespace(
        natm=2,
        basis="sto-3g",
        ecp={},
        charge=0,
        spin=0,
        atom_coords=lambda unit="Bohr": np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 2.5]]),
        atom_pure_symbol=lambda i: "H",
        atom_symbol=lambda i: "H",
    )

    step_mf = SimpleNamespace(
        chkfile="",
        verbose=0,
        e_tot=-0.9,
        converged=True,
        init_guess="minao",
        make_rdm1=lambda: np.zeros((2, 2, 2)),
    )
    step_mf.reset = lambda m: step_mf

    opt_calls = []

    def fake_optimize(mf_arg, constraints=None, callback=None):
        opt_calls.append(mf_arg.e_tot)
        base = SimpleNamespace(make_rdm1=lambda: np.zeros((2, 2, 2)))
        # First opt stayed on higher restricted state (-0.9); second opt relaxed on BS (-1.1)
        e_opt = -0.9 if len(opt_calls) == 1 else -1.1
        if callback:
            callback({"g_scanner": SimpleNamespace(base=base), "energy": e_opt})
        return True, mol_eq

    scf_calls = [0]

    def fake_scan_scf(mf_arg, _mol, _method, _dm):
        scf_calls[0] += 1
        # Pre-opt SCF = -0.9, post-first-opt SCF finds lower BS (-1.1), post-reopt SCF = -1.1
        mf_arg.e_tot = -0.9 if scf_calls[0] == 1 else -1.1
        mf_arg.converged = True

    w._new_step_mf = lambda m, meth, func: step_mf
    w._scan_point_scf = fake_scan_scf
    w._align_to_start = lambda m_eq, _ref: m_eq
    fake_geomopt = types.ModuleType("pyscf.geomopt.geometric_solver")
    fake_geomopt.kernel = fake_optimize
    monkeypatch.setitem(sys.modules, "pyscf.geomopt", types.ModuleType("pyscf.geomopt"))
    monkeypatch.setitem(sys.modules, "pyscf.geomopt.geometric_solver", fake_geomopt)

    results = {}
    w.run_relaxed_scan(mol0, SimpleNamespace(chkfile="", e_tot=-1.0, converged=True, make_rdm1=lambda: np.zeros((2, 2, 2))), cfg["scan_params"], results)
    assert len(opt_calls) == 2  # re-optimized once on the lower BS state!
    assert results["scan_results"][0]["converged"] is True
    assert results["scan_results"][0]["energy"] == pytest.approx(-1.1)


def test_relaxed_scan_zero_norm_angle_guard_and_last_good_chk(monkeypatch, tmp_path):
    mod = load_module(monkeypatch, "worker")
    cfg = {
        "job_type": "Relaxed Surface Scan",
        "method": "RHF",
        "basis": "sto-3g",
        "spin": 1,
        "scan_params": {"type": "Angle", "atoms": [0, 1, 2], "start": 100.0, "end": 110.0, "steps": 2},
    }
    w = mod.PySCFWorker("H 0 0 0\nO 1 0 0\nH 1 1 0", cfg)
    w.out_dir = str(tmp_path)
    w._log = MagicMock()

    # Coincident atoms (0 and 1 at same position) in mol_eq -> zero-norm angle guard
    mol0 = SimpleNamespace(
        natm=3, basis="sto-3g", ecp={}, charge=0, spin=0,
        atom_coords=lambda unit="Bohr": np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0]]),
        atom_pure_symbol=lambda i: ("H", "O", "H")[i],
        atom_symbol=lambda i: ("H", "O", "H")[i],
    )
    mol_eq = SimpleNamespace(
        natm=3, basis="sto-3g", ecp={}, charge=0, spin=0,
        atom_coords=lambda unit="Bohr": np.array([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0]]),
        atom_pure_symbol=lambda i: ("H", "O", "H")[i],
        atom_symbol=lambda i: ("H", "O", "H")[i],
    )
    init_chk = tmp_path / "pyscf.chk"
    init_chk.write_bytes(b"good-init")

    step_idx = [0]
    copied_sources = []
    orig_copyfile = mod.shutil.copyfile

    def track_copy(src, dst):
        copied_sources.append(src)
        return orig_copyfile(src, dst)

    monkeypatch.setattr(mod.shutil, "copyfile", track_copy)

    def new_step_mf(m, meth, func):
        step_idx[0] += 1
        mf_s = SimpleNamespace(chkfile="", verbose=0, e_tot=-1.0, converged=(step_idx[0] != 1), init_guess="minao", make_rdm1=lambda: np.eye(2))
        mf_s.reset = lambda _m: mf_s
        return mf_s

    def write_step_chk(mf_a, _m, _meth, _dm):
        if mf_a.chkfile:
            with open(mf_a.chkfile, "wb") as fh:
                fh.write(b"step-chk")

    w._new_step_mf = new_step_mf
    w._scan_point_scf = write_step_chk
    w._align_to_start = lambda m_eq, _ref: m_eq
    fake_geomopt = types.ModuleType("pyscf.geomopt.geometric_solver")
    # Step 1 does NOT converge; step 2 must NOT copy scan_step_0.chk!
    opt_conv_seq = iter([False, True])
    fake_geomopt.kernel = lambda mf_a, constraints=None, callback=None: (next(opt_conv_seq), mol_eq)
    monkeypatch.setitem(sys.modules, "pyscf.geomopt", types.ModuleType("pyscf.geomopt"))
    monkeypatch.setitem(sys.modules, "pyscf.geomopt.geometric_solver", fake_geomopt)

    results = {}
    mf0 = SimpleNamespace(chkfile=str(init_chk), e_tot=-1.0, converged=True, make_rdm1=lambda: np.eye(2))
    w.run_relaxed_scan(mol0, mf0, cfg["scan_params"], results)
    # Coincident atoms fell back to target angle instead of NaN
    assert math.isfinite(results["scan_results"][0]["value"])
    assert results["scan_results"][0]["value"] == pytest.approx(100.0)
    # Both steps seeded from init_chk because step 0 did not converge
    assert copied_sources == [str(init_chk), str(init_chk)]


# ---------------------------------------------------------------------------
# 14. TDDFT complex osc, negative exc -> osc None, scalar nstates=1, _json_safe
# ---------------------------------------------------------------------------


def test_tddft_scalar_nstates_complex_osc_and_json_safe(monkeypatch, tmp_path):
    mod = load_module(monkeypatch, "worker")
    assert mod._json_safe(complex(2.5, 0.0)) == pytest.approx(2.5)
    assert mod._json_safe(complex(2.5, 0.1)) is None
    assert mod._json_safe(complex(float("nan"), 0.0)) is None

    w = mod.PySCFWorker("", {})
    w.out_dir = str(tmp_path)
    w._log = MagicMock()

    # Scalar nstates=1 with complex/int values
    td_scalar = SimpleNamespace(
        e=np.float64(0.15),
        e_tot=np.float64(-0.85),
        converged=True,
        oscillator_strength=lambda: complex(0.25, 0.0),
    )
    rows1 = w._tddft_rows(td_scalar, e_ground=-1.0)
    assert len(rows1) == 1
    assert rows1[0]["oscillator_strength"] == pytest.approx(0.25)

    # Complex oscillator strength and negative excitation energy -> osc = None
    td_bad = SimpleNamespace(
        e=np.array([-0.1, 0.2, 0.1 + 0.05j]),
        e_tot=np.array([-1.1, -0.8, -0.9 + 0.05j]),
        converged=[True, True, True],
        oscillator_strength=lambda: [0.5, complex(0.1, 0.2), 0.3],
    )
    rows_bad = w._tddft_rows(td_bad, e_ground=-1.0)
    assert rows_bad[0]["oscillator_strength"] is None  # negative exc_ev
    assert rows_bad[1]["oscillator_strength"] is None  # complex osc
    assert rows_bad[2]["oscillator_strength"] is None  # non-finite exc_ev
    assert rows_bad[2]["energy_total"] is None
    w._save_tddft(rows_bad)
    txt = (tmp_path / "tddft_results.txt").read_text(encoding="utf-8")
    assert txt.count("n/a") >= 6


# ---------------------------------------------------------------------------
# 15. Miscellaneous worker.py fixes: job_status metadata, antipodal rotations,
#     _parse_spin_2s whitespace, _build_molecule single build, numerical Hessian
#     chkfile clearing, LoadWorker charge & atom_pure_symbol, cube_geometry_note
# ---------------------------------------------------------------------------


def test_job_status_includes_scf_converged_and_scan_all_converged(monkeypatch, tmp_path):
    mod = load_module(monkeypatch, "worker")
    w = mod.PySCFWorker("", {"method": "RHF"})
    w.out_dir = str(tmp_path)
    w._log = MagicMock()
    w.result_signal = MagicMock()
    w.finished_signal = MagicMock()
    mf = SimpleNamespace(
        mo_energy=np.array([-1.0, 0.5]),
        mo_occ=np.array([2.0, 0.0]),
        mo_coeff=None,
        converged=False,
    )
    results = {}
    w._finish(mf, str(tmp_path / "pyscf.chk"), results)
    assert results["scf_converged"] is False
    status = json.loads((tmp_path / "job_status.json").read_text(encoding="utf-8"))
    assert status["scf_converged"] is False

    # Scan job_status includes all_converged
    w_scan = mod.PySCFWorker(
        "",
        {
            "job_type": "Rigid Scan",
            "scan_params": {"type": "Dist", "atoms": [0, 1], "start": 1.0, "end": 2.0, "steps": 2},
        },
    )
    w_scan.out_dir = str(tmp_path / "scan")
    (tmp_path / "scan").mkdir()
    w_scan.result_signal = MagicMock()
    w_scan.finished_signal = MagicMock()
    w_scan.run_rigid_scan = lambda mol, mf, params, res: res.update(
        {"scan_results": [{"step": 1, "converged": True}, {"step": 2, "converged": False}]}
    )
    w_scan._run_scan_job(SimpleNamespace(natm=2), mf, "Rigid Scan")
    scan_status = json.loads((tmp_path / "scan" / "job_status.json").read_text(encoding="utf-8"))
    assert scan_status["status"] == "completed"
    assert scan_status["all_converged"] is False


def test_misc_worker_fixes_spin_rotations_build_hessian_load_and_cube_elements(monkeypatch):
    mod = load_module(monkeypatch, "worker")

    # _parse_spin_2s strips whitespace
    assert mod.PySCFWorker("", {"spin": "  3 (Triplet)  "})._parse_spin_2s() == 2
    assert mod.PySCFWorker("", {"spin": " 2 "})._parse_spin_2s() == 1

    # count_proper_rotations handles antipodal/collinear pairs without warnings/NaN
    import warnings

    coords = np.array(
        [[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, -1.0, 0.0]]
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        sigma = mod.count_proper_rotations(["H"] * 4, coords, 0.02)
    assert sigma == 8  # D4h square
    assert not caught

    # _build_molecule skips redundant mol.build() when gto.M returns _built=True
    built_mol = SimpleNamespace(
        _built=True,
        build=MagicMock(),
        symmetry=False,
        natm=2,
        nucprop={},
        stdout=None,
        verbose=4,
    )
    monkeypatch.setattr(mod.gto, "M", MagicMock(return_value=built_mol))
    w = mod.PySCFWorker("H 0 0 0\nH 0 0 1", {"basis": "sto-3g"})
    w._log = MagicMock()
    w._build_molecule(MagicMock())
    built_mol.build.assert_not_called()

    # _numerical_hessian_obj clears base.chkfile
    fd = MagicMock()
    monkeypatch.setitem(sys.modules, "pyscf.tools", SimpleNamespace(finite_diff=fd))
    monkeypatch.setitem(sys.modules, "pyscf.tools.finite_diff", fd)
    scan = SimpleNamespace(base=SimpleNamespace(chkfile="pyscf.chk", conv_tol=1e-9, conv_tol_grad=None))
    mf_fd = MagicMock()
    mf_fd.grids.level = 3
    mf_fd.nuc_grad_method.return_value.as_scanner.return_value = scan
    w._numerical_hessian_obj(mf_fd, SimpleNamespace(natm=2))
    assert scan.base.chkfile is None

    # LoadWorker emits charge and uses atom_pure_symbol
    lw = mod.LoadWorker("dummy.chk")
    lw._stop_requested = False
    mol_chk = SimpleNamespace(
        natm=1,
        charge=-2,
        atom_coords=lambda unit="Ang": np.array([[0.0, 0.0, 0.0]]),
        atom_pure_symbol=lambda i: "Fe",
        atom_symbol=lambda i: "Fe1",
    )
    out = lw._load_checkpoint(
        SimpleNamespace(chkfile=SimpleNamespace(load_mol=lambda _p: mol_chk)),
        SimpleNamespace(chkfile=SimpleNamespace(load=lambda _p, _k: {})),
    )
    assert out["charge"] == -2
    assert "Fe 0.000000" in out["loaded_xyz"]
    assert "Fe1" not in out["loaded_xyz"]

    # cube_geometry_note detects element mismatch when atomic_nums provided
    rd_mol = MagicMock()
    rd_mol.GetConformer.return_value.GetPositions.return_value = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    a1, a2 = MagicMock(), MagicMock()
    a1.GetAtomicNum.return_value = 6
    a2.GetAtomicNum.return_value = 8
    rd_mol.GetAtoms.return_value = [a1, a2]
    note = mod.cube_geometry_note(
        np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.0]]), rd_mol, atomic_nums=[7, 7]
    )
    assert note is not None and "elements" in note
    assert (
        mod.cube_geometry_note(
            np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.0]]), rd_mol, atomic_nums=[6, 8]
        )
        is None
    )
