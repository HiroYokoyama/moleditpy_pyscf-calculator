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
# 1. Isotope-aware rotational symmetry number
# ---------------------------------------------------------------------------


def test_isotope_aware_symm_mol_relabels_hdo_but_keeps_h2o_and_d2o(monkeypatch):
    mod = load_module(monkeypatch, "worker")

    atoms = [
        ("O", np.array([0.0, 0.0, 0.0])),
        ("H", np.array([0.0, 1.4, -1.1])),
        ("H", np.array([0.0, -1.4, -1.1])),
    ]

    # Plain H2O (no nucprop) -> unchanged
    h2o = SimpleNamespace(
        _atom=atoms,
        nucprop={},
        atom_mass_list=lambda isotope_avg=True: [15.9949, 1.0078, 1.0078],
        atom_pure_symbol=lambda i: atoms[i][0],
    )
    assert mod._isotope_aware_symm_mol(h2o) is h2o

    # D2O (all H replaced identically) -> unchanged
    d2o = SimpleNamespace(
        _atom=atoms,
        nucprop={2: {"mass": 2.0141}, 3: {"mass": 2.0141}},
        atom_mass_list=lambda isotope_avg=True: [15.9949, 2.0141, 2.0141],
        atom_pure_symbol=lambda i: atoms[i][0],
    )
    assert mod._isotope_aware_symm_mol(d2o) is d2o

    # HDO (one H replaced by D) -> distinct symbols for the two hydrogens
    hdo = SimpleNamespace(
        _atom=atoms,
        nucprop={3: {"mass": 2.0141}},
        atom_mass_list=lambda isotope_avg=True: [15.9949, 1.0078, 2.0141],
        atom_pure_symbol=lambda i: atoms[i][0],
    )
    proxy = mod._isotope_aware_symm_mol(hdo)
    assert proxy is not hdo
    syms = [a[0] for a in proxy._atom]
    assert syms[0] == "O"
    assert syms[1] != syms[2]
    assert syms[2] not in {"O", "H"}


def test_isotope_aware_symm_mol_groups_ch2d2_pairs(monkeypatch):
    mod = load_module(monkeypatch, "worker")
    atoms = [
        ("C", np.zeros(3)),
        ("H", np.array([1.0, 1.0, 1.0])),
        ("H", np.array([-1.0, -1.0, 1.0])),
        ("H", np.array([1.0, -1.0, -1.0])),
        ("H", np.array([-1.0, 1.0, -1.0])),
    ]
    ch2d2 = SimpleNamespace(
        _atom=atoms,
        nucprop={4: {"mass": 2.0141}, 5: {"mass": 2.0141}},
        atom_mass_list=lambda isotope_avg=True: [12.0, 1.0078, 1.0078, 2.0141, 2.0141],
        atom_pure_symbol=lambda i: atoms[i][0],
    )
    proxy = mod._isotope_aware_symm_mol(ch2d2)
    syms = [a[0] for a in proxy._atom]
    assert syms[0] == "C"
    assert syms[1] == syms[2]
    assert syms[3] == syms[4]
    assert syms[1] != syms[3]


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


def test_input_script_frequency_includes_symm_tolerance_and_fd_grad_tol(monkeypatch):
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
    assert "symm_geom.TOLERANCE = 0.01" in script
    assert "mf.conv_tol_grad" in script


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
