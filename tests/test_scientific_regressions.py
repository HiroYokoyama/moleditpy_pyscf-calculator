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
