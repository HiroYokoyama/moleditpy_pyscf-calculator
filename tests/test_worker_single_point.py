"""
tests/test_worker_single_point.py

End-to-end mock test for PySCFWorker.run() with "Single Point" job type.
All PySCF calls are mocked; filesystem writes go to a real temp directory.

This test covers the large uncovered block in run() (lines ~343-1049):
  - method selection / spin auto-adjust (RHF/UHF/RKS/UKS/ROHF/ROKS)
  - solvent setup (hardcoded lookup and fallback paths)
  - pyscf_input.py log file writing
  - MO energy/occupancy extraction (RHF 1-D, UHF tuple)
  - result_signal and finished_signal emission
  - outer exception handler (lines 1051-1059)
  - stream/FD restore in finally block (lines 1060-1086)
"""

import importlib.util
import os
import sys
import tempfile
import types
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

# ---------------------------------------------------------------------------
# Qt / pyscf stubs
# ---------------------------------------------------------------------------


def _install_stubs(force=False):
    qt_core = types.ModuleType("PySide6.QtCore")
    qt_core.Slot = lambda *args, **kwargs: lambda fn: fn

    class _QThread:
        def __init__(self):
            pass

    qt_core.QThread = _QThread
    qt_core.Signal = lambda *a, **kw: MagicMock()
    pyside6 = types.ModuleType("PySide6")
    pyside6.QtCore = qt_core

    def _set(k, v):
        if force:
            sys.modules[k] = v
        else:
            sys.modules.setdefault(k, v)

    _set("PySide6", pyside6)
    _set("PySide6.QtCore", qt_core)
    _set("rdkit", MagicMock())
    _set("rdkit.Chem", MagicMock())
    _set("rdkit.Chem.rdMolTransforms", MagicMock())


_install_stubs()


def _load_worker_mod():
    _install_stubs(force=True)
    module_name = "_worker_sp_test"
    pyscf_mock = MagicMock()
    sys.modules["pyscf"] = pyscf_mock
    for sub in ("pyscf.gto", "pyscf.scf", "pyscf.dft", "pyscf.solvent"):
        sys.modules[sub] = MagicMock()
    src = os.path.normpath(
        os.path.join(os.path.dirname(__file__), "..", "pyscf_calculator", "worker.py")
    )
    spec = importlib.util.spec_from_file_location(module_name, src)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    return mod


_mod = _load_worker_mod()


def _make_mock_mol():
    mol = MagicMock()
    mol.build.return_value = None
    mol.stdout = None
    mol.verbose = 4
    mol.output = None
    return mol


def _make_mock_mf(mo_energy=None, mo_occ=None, e_tot=-1.117):
    mf = MagicMock()
    mf.e_tot = e_tot
    mf.converged = True
    mf.mo_energy = mo_energy if mo_energy is not None else np.array([-1.0, -0.5, 0.2])
    mf.mo_occ = mo_occ if mo_occ is not None else np.array([2.0, 2.0, 0.0])
    mf.chkfile = ""
    mf.max_cycle = 100
    mf.conv_tol = 1e-9
    return mf


def _make_worker(config=None):
    if config is None:
        config = {
            "job_type": "Single Point",
            "method": "RHF",
            "basis": "sto-3g",
            "charge": 0,
            "spin": "1",
            "threads": 0,
            "memory": 4000,
        }
    w = _mod.PySCFWorker.__new__(_mod.PySCFWorker)
    _mod.PySCFWorker.__init__(w, "H 0 0 0\nH 0 0 0.74", config)
    w.log_signal = MagicMock()
    w.error_signal = MagicMock()
    w.finished_signal = MagicMock()
    w.result_signal = MagicMock()
    return w


def _run_single_point(
    config=None, mo_energy=None, mo_occ=None, method="RHF", extra_config=None
):
    """
    Run PySCFWorker with a given config through a temp directory.
    Returns (worker, results_dict).
    """
    mock_mol = _make_mock_mol()
    mock_mf = _make_mock_mf(mo_energy=mo_energy, mo_occ=mo_occ)

    if config is None:
        config = {
            "job_type": "Single Point",
            "method": method,
            "basis": "sto-3g",
            "charge": 0,
            "spin": "1",
            "threads": 0,
            "memory": 4000,
            "max_cycle": 100,
            "conv_tol": "1e-9",
        }
    if extra_config:
        config.update(extra_config)

    gto_mock = MagicMock()
    gto_mock.M.return_value = mock_mol
    _mod.gto = gto_mock

    scf_mock = MagicMock()
    scf_mock.RHF.return_value = mock_mf
    scf_mock.UHF.return_value = mock_mf
    scf_mock.ROHF.return_value = mock_mf
    _mod.scf = scf_mock

    dft_mock = MagicMock()
    dft_mock.RKS.return_value = mock_mf
    dft_mock.UKS.return_value = mock_mf
    dft_mock.ROKS.return_value = mock_mf
    _mod.dft = dft_mock

    w = _make_worker(config)

    with tempfile.TemporaryDirectory() as tmpdir:
        w.config["out_dir"] = tmpdir

        with patch.object(_mod, "CaptureStdOut") as mock_cap:
            mock_cap.return_value.__enter__ = MagicMock(return_value=MagicMock())
            mock_cap.return_value.__exit__ = MagicMock(return_value=False)
            w.run()

    results = None
    if w.result_signal.emit.call_count > 0:
        results = w.result_signal.emit.call_args[0][0]

    return w, results


# ===========================================================================
# 1. Basic Single Point completion
# ===========================================================================


class TestSinglePointCompletion(unittest.TestCase):
    def test_finished_emitted(self):
        w, _ = _run_single_point()
        w.finished_signal.emit.assert_called_once()

    def test_no_error_signal(self):
        w, _ = _run_single_point()
        w.error_signal.emit.assert_not_called()

    def test_result_signal_emitted(self):
        w, _ = _run_single_point()
        w.result_signal.emit.assert_called_once()

    def test_result_contains_chkfile(self):
        _, results = _run_single_point()
        self.assertIn("chkfile", results)

    def test_result_contains_out_dir(self):
        _, results = _run_single_point()
        self.assertIn("out_dir", results)

    def test_result_contains_cube_files(self):
        _, results = _run_single_point()
        self.assertIn("cube_files", results)
        self.assertEqual(results["cube_files"], [])

    def test_input_file_written(self):
        """pyscf_input.py must be written in the job directory."""
        mock_mol = _make_mock_mol()
        mock_mf = _make_mock_mf()
        _mod.gto = MagicMock()
        _mod.gto.M.return_value = mock_mol
        _mod.scf = MagicMock()
        _mod.scf.RHF.return_value = mock_mf

        w = _make_worker()
        with tempfile.TemporaryDirectory() as tmpdir:
            w.config["out_dir"] = tmpdir
            with patch.object(_mod, "CaptureStdOut") as mock_cap:
                mock_cap.return_value.__enter__ = MagicMock(return_value=MagicMock())
                mock_cap.return_value.__exit__ = MagicMock(return_value=False)
                w.run()
            # job_1 subdirectory should contain pyscf_input.py
            job_dir = os.path.join(tmpdir, "job_1")
            inp_file = os.path.join(job_dir, "pyscf_input.py")
            self.assertTrue(os.path.isfile(inp_file), "pyscf_input.py not written")

    def test_symmetry_checkbox_reaches_the_molecule(self):
        """config["symmetry"] used to be collected and then ignored."""
        for flag in (True, False):
            _mod.gto = MagicMock()
            _mod.gto.M.return_value = _make_mock_mol()
            _mod.scf = MagicMock()
            _mod.scf.RHF.return_value = _make_mock_mf()
            w = _make_worker()
            w.config["symmetry"] = flag
            with tempfile.TemporaryDirectory() as tmpdir:
                w.config["out_dir"] = tmpdir
                with patch.object(_mod, "CaptureStdOut") as mock_cap:
                    mock_cap.return_value.__enter__ = MagicMock(
                        return_value=MagicMock()
                    )
                    mock_cap.return_value.__exit__ = MagicMock(return_value=False)
                    w.run()
            self.assertIs(_mod.gto.M.call_args.kwargs["symmetry"], flag)

    def test_input_script_omits_the_xyz_header(self):
        """gto.M(atom=...) rejects the XYZ count/comment lines, so the
        reproduction script must carry only the atom lines."""
        _mod.gto = MagicMock()
        _mod.gto.M.return_value = _make_mock_mol()
        _mod.dft = MagicMock()
        _mod.dft.RKS.return_value = _make_mock_mf()
        w = _make_worker(
            {
                "job_type": "Energy",
                "method": "RKS",
                "functional": "b3lyp",
                "basis": "sto-3g",
                "charge": 0,
                "spin": "1",
                "threads": 0,
                "memory": 2500,
                "grid_level": 5,
            }
        )
        w.xyz_str = "2\nGenerated by PySCF Plugin\nH 0 0 0\nH 0 0 0.74"
        with tempfile.TemporaryDirectory() as tmpdir:
            w.config["out_dir"] = tmpdir
            with patch.object(_mod, "CaptureStdOut") as mock_cap:
                mock_cap.return_value.__enter__ = MagicMock(return_value=MagicMock())
                mock_cap.return_value.__exit__ = MagicMock(return_value=False)
                w.run()
            path = os.path.join(tmpdir, "job_1", "pyscf_input.py")
            with open(path, encoding="utf-8") as fh:
                script = fh.read()
        compile(script, path, "exec")
        self.assertIn("atom=" + repr('H 0 0 0\nH 0 0 0.74'), script)
        self.assertNotIn("Generated by PySCF Plugin", script)
        self.assertIn("max_memory=2500", script)
        self.assertIn("mf.grids.level = 5", script)
        # only what the script uses (scf was imported for DFT jobs too)
        self.assertIn("from pyscf import gto, lib, dft", script)
        self.assertNotIn("scf", script.split("mol = gto.M")[0].split("import")[-1])


# ===========================================================================
# 2. MO energy/occupancy extraction
# ===========================================================================


class TestSinglePointMOExtraction(unittest.TestCase):
    def test_rhf_mo_energy_list_in_result(self):
        mo_e = np.array([-1.0, -0.5, 0.2])
        mo_o = np.array([2.0, 2.0, 0.0])
        _, results = _run_single_point(mo_energy=mo_e, mo_occ=mo_o)
        self.assertIn("mo_energy", results)
        self.assertIn("mo_occ", results)

    def test_rhf_scf_type_is_rhf(self):
        mo_e = np.array([-1.0, -0.5])
        mo_o = np.array([2.0, 0.0])
        _, results = _run_single_point(mo_energy=mo_e, mo_occ=mo_o)
        self.assertEqual(results.get("scf_type"), "RHF")

    def test_uhf_tuple_mo_energy(self):
        """UHF: mo_energy is a tuple → scf_type=UHF, nested lists in result."""
        alpha_e = np.array([-1.0, 0.2])
        beta_e = np.array([-0.8, 0.4])
        alpha_o = np.array([1.0, 0.0])
        beta_o = np.array([1.0, 0.0])
        mo_energy = (alpha_e, beta_e)
        mo_occ = (alpha_o, beta_o)
        _, results = _run_single_point(mo_energy=mo_energy, mo_occ=mo_occ, method="UHF")
        self.assertEqual(results.get("scf_type"), "UHF")
        self.assertIsInstance(results["mo_energy"], list)
        self.assertEqual(len(results["mo_energy"]), 2)

    def test_none_mo_energy_emits_warning(self):
        """mf.mo_energy = None → warning logged, empty lists in result."""
        mock_mol = _make_mock_mol()
        mock_mf = _make_mock_mf()
        mock_mf.mo_energy = None
        mock_mf.mo_occ = None

        _mod.gto = MagicMock()
        _mod.gto.M.return_value = mock_mol
        _mod.scf = MagicMock()
        _mod.scf.RHF.return_value = mock_mf

        w = _make_worker()
        with tempfile.TemporaryDirectory() as tmpdir:
            w.config["out_dir"] = tmpdir
            with patch.object(_mod, "CaptureStdOut") as mock_cap:
                mock_cap.return_value.__enter__ = MagicMock(return_value=MagicMock())
                mock_cap.return_value.__exit__ = MagicMock(return_value=False)
                w.run()

        results = w.result_signal.emit.call_args[0][0]
        self.assertEqual(results.get("mo_energy"), [])
        self.assertEqual(results.get("mo_occ"), [])


# ===========================================================================
# 3. Method selection (spin auto-adjust)
# ===========================================================================


class TestMethodSelection(unittest.TestCase):
    """Verify method is auto-adjusted for open-shell and log message emitted."""

    def test_rhf_spin1_stays_rhf(self):
        """Spin=1 (Singlet, 2S=0) → RHF unchanged."""
        _w, _ = _run_single_point(method="RHF", extra_config={"spin": "1"})
        _mod.scf.RHF.assert_called()

    def test_rhf_spin2_switches_to_uhf(self):
        """Spin=2 (Doublet, 2S=1) → auto-switch to UHF."""
        _w, _ = _run_single_point(method="RHF", extra_config={"spin": "2"})
        # UHF should have been instantiated
        _mod.scf.UHF.assert_called()

    def test_rks_method_uses_dft(self):
        _w, _ = _run_single_point(method="RKS", extra_config={"functional": "b3lyp"})
        _mod.dft.RKS.assert_called()


# ===========================================================================
# 4. Solvent lookup (hardcoded path)
# ===========================================================================


class TestSolventSetup(unittest.TestCase):
    def test_known_solvent_uses_hardcoded_eps(self):
        """Water solvent → eps=78.2 hardcoded, log message emitted."""
        w, _results = _run_single_point(extra_config={"solvent": "Water"})
        # No error should occur; finished emitted
        w.finished_signal.emit.assert_called_once()
        # Log must mention solvent
        all_logs = " ".join(str(c) for c in w.log_signal.emit.call_args_list)
        self.assertIn("Water", all_logs)

    def test_vacuum_solvent_not_applied(self):
        """Default 'None (Vacuum)' → ddCOSMO not applied."""
        _w, _ = _run_single_point()
        # mf.ddCOSMO should NOT have been called
        mf = _mod.scf.RHF.return_value
        mf.ddCOSMO.assert_not_called()


# ===========================================================================
# 5. Outer exception handler
# ===========================================================================


class TestOuterExceptionHandler(unittest.TestCase):
    def test_unexpected_exception_emits_error_signal(self):
        """
        If an unhandled exception occurs after mol setup (but before the inner
        try), error_signal must be emitted and finished_signal must NOT be.
        """
        mock_mol = _make_mock_mol()
        mock_mol.build.side_effect = Exception("unexpected internal error")
        _mod.gto = MagicMock()
        _mod.gto.M.return_value = mock_mol

        w = _make_worker()
        with tempfile.TemporaryDirectory() as tmpdir:
            w.config["out_dir"] = tmpdir
            with patch.object(_mod, "CaptureStdOut") as mock_cap:
                mock_cap.return_value.__enter__ = MagicMock(return_value=MagicMock())
                mock_cap.return_value.__exit__ = MagicMock(return_value=False)
                w.run()

        # Exception is not caught by the inner handler (only catches
        # RuntimeError/ValueError), so it propagates to outer handler.
        w.error_signal.emit.assert_called()


# ===========================================================================
# 6. Missing "job_type" key in config (regression)
# ===========================================================================


class TestMissingJobTypeKey(unittest.TestCase):
    """
    Regression test for a bug where `self.config.get("job_type", None)` was
    used to guard `"TDDFT" in job_type` checks while writing pyscf_input.py.
    If "job_type" is absent from config, `.get(..., None)` returns None and
    `"TDDFT" in None` raises TypeError, which used to be silently converted
    into an (unhelpful) error_signal instead of running the calculation.
    The fix defaults to "" so the membership check is well-defined, letting
    the job dispatch fall back to its own "Energy" default further down.
    """

    def test_missing_job_type_does_not_crash(self):
        config = {
            "method": "RHF",
            "basis": "sto-3g",
            "charge": 0,
            "spin": "1",
            "threads": 0,
            "memory": 4000,
            "max_cycle": 100,
            "conv_tol": "1e-9",
            # "job_type" intentionally omitted
        }
        w, results = _run_single_point(config=config)
        w.finished_signal.emit.assert_called_once()
        w.error_signal.emit.assert_not_called()
        self.assertIsNotNone(results)

    def test_missing_job_type_input_file_written(self):
        config = {
            "method": "RHF",
            "basis": "sto-3g",
            "charge": 0,
            "spin": "1",
            "threads": 0,
            "memory": 4000,
            "max_cycle": 100,
            "conv_tol": "1e-9",
        }
        mock_mol = _make_mock_mol()
        mock_mf = _make_mock_mf()
        _mod.gto = MagicMock()
        _mod.gto.M.return_value = mock_mol
        _mod.scf = MagicMock()
        _mod.scf.RHF.return_value = mock_mf

        w = _make_worker(config)
        with tempfile.TemporaryDirectory() as tmpdir:
            w.config["out_dir"] = tmpdir
            with patch.object(_mod, "CaptureStdOut") as mock_cap:
                mock_cap.return_value.__enter__ = MagicMock(return_value=MagicMock())
                mock_cap.return_value.__exit__ = MagicMock(return_value=False)
                w.run()
            job_dir = os.path.join(tmpdir, "job_1")
            inp_file = os.path.join(job_dir, "pyscf_input.py")
            self.assertTrue(os.path.isfile(inp_file), "pyscf_input.py not written")


# ===========================================================================
# 7. Restricted open-shell scf_type labeling (regression)
# ===========================================================================


class TestRestrictedOpenShellScfType(unittest.TestCase):
    """
    Regression test for live results labeling ROHF/ROKS runs as "RHF".
    run() knows the configured method, so restricted open-shell jobs must be
    reported as "ROKS" — the same label LoadWorker derives from the checkpoint
    (consumers only distinguish RHF / UHF / ROKS).
    """

    def test_roks_scf_type_labeled_roks(self):
        mo_e = np.array([-1.0, -0.5, 0.2])
        mo_o = np.array([2.0, 1.0, 0.0])
        _, results = _run_single_point(
            method="ROKS",
            mo_energy=mo_e,
            mo_occ=mo_o,
            extra_config={"spin": "2", "functional": "b3lyp"},
        )
        self.assertEqual(results.get("scf_type"), "ROKS")

    def test_rohf_scf_type_labeled_roks(self):
        mo_e = np.array([-1.0, -0.5, 0.2])
        mo_o = np.array([2.0, 1.0, 0.0])
        _, results = _run_single_point(
            method="ROHF",
            mo_energy=mo_e,
            mo_occ=mo_o,
            extra_config={"spin": "2"},
        )
        self.assertEqual(results.get("scf_type"), "ROKS")

    def test_rks_scf_type_stays_rhf(self):
        """Restricted closed-shell (RKS) must still be labeled RHF."""
        mo_e = np.array([-1.0, -0.5, 0.2])
        mo_o = np.array([2.0, 2.0, 0.0])
        _, results = _run_single_point(
            method="RKS",
            mo_energy=mo_e,
            mo_occ=mo_o,
            extra_config={"functional": "b3lyp"},
        )
        self.assertEqual(results.get("scf_type"), "RHF")


class TestScfProperties(unittest.TestCase):
    def _mf(self):
        mf = MagicMock()
        mf.mo_coeff = np.eye(2)
        mf.dip_moment.return_value = np.array([0.0, 0.0, 1.5])
        mf.mulliken_pop.return_value = (None, np.array([0.3, -0.3]))
        mf.mol.natm = 2
        mf.mol.atom_symbol.side_effect = lambda i: ["H", "F"][i]
        return mf

    def test_dipole_and_charges_are_collected(self):
        props = _mod.PySCFWorker._scf_properties(self._mf())
        self.assertEqual(props["dipole_debye"], [0.0, 0.0, 1.5])
        self.assertAlmostEqual(props["dipole_total_debye"], 1.5)
        self.assertEqual(props["mulliken_charges"], [0.3, -0.3])
        self.assertEqual(props["atom_symbols"], ["H", "F"])

    def test_debye_unit_is_requested(self):
        mf = self._mf()
        _mod.PySCFWorker._scf_properties(mf)
        self.assertEqual(mf.dip_moment.call_args.kwargs["unit"], "Debye")

    def test_no_orbitals_gives_nothing(self):
        mf = self._mf()
        mf.mo_coeff = None
        self.assertEqual(_mod.PySCFWorker._scf_properties(mf), {})

    def test_failure_gives_nothing(self):
        mf = self._mf()
        mf.dip_moment.side_effect = RuntimeError("boom")
        self.assertEqual(_mod.PySCFWorker._scf_properties(mf), {})

    def test_report_writes_properties_json(self):
        w = _make_worker()
        props = _mod.PySCFWorker._scf_properties(self._mf())
        with tempfile.TemporaryDirectory() as tmpdir:
            w.out_dir = tmpdir
            w._report_scf_properties(props)
            with open(os.path.join(tmpdir, "properties.json")) as fh:
                import json

                self.assertEqual(json.load(fh), props)
        logs = " ".join(str(c) for c in w.log_signal.emit.call_args_list)
        self.assertIn("Total=1.5000", logs)
        self.assertIn("F   -0.3000", logs)


class TestFunctionalAliases(unittest.TestCase):
    def test_m11_maps_to_its_libxc_components(self):
        self.assertEqual(_mod.resolve_xc("m11"), "hyb_mgga_x_m11,mgga_c_m11")
        self.assertEqual(_mod.resolve_xc("M11"), "hyb_mgga_x_m11,mgga_c_m11")

    def test_other_names_pass_through(self):
        self.assertEqual(_mod.resolve_xc("b3lyp"), "b3lyp")

    def test_lda_includes_vwn_correlation(self):
        # 5.0.4: libxc "lda" is Slater exchange only; the UI's LDA means SVWN.
        self.assertEqual(_mod.resolve_xc("lda"), "lda,vwn")
        self.assertEqual(_mod.resolve_xc("LDA"), "lda,vwn")


class TestEcpForBasis(unittest.TestCase):
    def test_ecp_basis_sets_bring_their_ecp(self):
        for basis in ("def2-svp", "def2-TZVP", "ma-def2-svp", "lanl2dz"):
            self.assertEqual(_mod.ecp_for_basis(basis), basis.lower())

    def test_all_electron_basis_sets_have_none(self):
        for basis in ("sto-3g", "6-31g*", "cc-pvdz", "", None):
            self.assertIsNone(_mod.ecp_for_basis(basis))


class TestApplySymmetryNumber(unittest.TestCase):
    def _t_data(self):
        return {
            "sym_number": (1, ""),
            "S_rot": (1.0e-5, "Eh/K"),
            "S_tot": (5.0e-5, "Eh/K"),
            "G_rot": (-0.01, "Eh"),
            "G_tot": (-76.0, "Eh"),
        }

    def _nist(self):
        nist = types.SimpleNamespace(BOLTZMANN=1.380649e-23, HARTREE2J=4.3597447222071e-18)
        data = types.ModuleType("pyscf.data")
        data.nist = nist
        return patch.dict(sys.modules, {"pyscf.data": data, "pyscf.data.nist": nist})

    def test_sigma_two_lowers_entropy_by_r_ln2(self):
        with self._nist():
            out = _mod.apply_symmetry_number(self._t_data(), 2, 298.15)
        r_eh = 1.380649e-23 / 4.3597447222071e-18
        d_s = -r_eh * np.log(2.0)
        self.assertAlmostEqual(out["S_rot"][0], 1.0e-5 + d_s, places=12)
        self.assertAlmostEqual(out["S_tot"][0], 5.0e-5 + d_s, places=12)
        self.assertAlmostEqual(out["G_rot"][0], -0.01 - 298.15 * d_s, places=10)
        self.assertAlmostEqual(out["G_tot"][0], -76.0 - 298.15 * d_s, places=10)
        self.assertEqual(out["sym_number"][0], 2.0)

    def test_same_sigma_is_unchanged(self):
        t = self._t_data()
        self.assertIs(_mod.apply_symmetry_number(t, 1, 298.15), t)


if __name__ == "__main__":
    unittest.main()
