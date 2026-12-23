"""
tests/test_worker_frequency_coverage.py

Coverage for PySCFWorker.run() "Frequency" job type (worker.py ~735-887):
  - Successful Hessian + harmonic_analysis + thermo, real-valued and complex
    (imaginary) frequencies, JSON persistence
  - Solvent: solvent-aware analytic Hessian used, vacuum one skipped
  - 'Hessian: Numerical' option via pyscf.tools.finite_diff
  - Hessian raising an exception -> logged, calculation continues
  - Freq JSON save failure -> warning logged, no crash
"""

import importlib.util
import json
import os
import sys
import tempfile
import types
import unittest
from unittest.mock import MagicMock, patch

import numpy as np


def _install_stubs(force=False):
    qt_core = types.ModuleType("PySide6.QtCore")
    qt_core.Slot = lambda *args, **kwargs: lambda fn: fn

    class _QThread:
        def __init__(self):
            pass

        @staticmethod
        def msleep(ms):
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
    module_name = "_worker_freq_test"
    pyscf_mock = MagicMock()
    sys.modules["pyscf"] = pyscf_mock
    for sub in ("pyscf.gto", "pyscf.scf", "pyscf.dft", "pyscf.solvent"):
        sys.modules[sub] = MagicMock()
    sys.modules["pyscf.hessian"] = MagicMock()
    sys.modules["pyscf.hessian.thermo"] = MagicMock()
    src = os.path.normpath(
        os.path.join(os.path.dirname(__file__), "..", "pyscf_calculator", "worker.py")
    )
    spec = importlib.util.spec_from_file_location(module_name, src)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    return mod


_mod = _load_worker_mod()


class FakeMF:
    def __init__(self, e_tot=-1.117, converged=True):
        self.e_tot = e_tot
        self.converged = converged
        self.mo_energy = np.array([-1.0, -0.5, 0.2])
        self.mo_occ = np.array([2.0, 2.0, 0.0])
        self.chkfile = ""
        self.max_cycle = 100
        self.conv_tol = 1e-9
        self.xc = None
        self.grids = MagicMock()
        self.kernel_calls = []
        self._hessian_obj = MagicMock()

    def ddCOSMO(self):
        self.with_solvent = MagicMock()
        return self

    def kernel(self, dm0=None):
        self.kernel_calls.append(dm0)
        self.e_tot = -1.117
        return self.e_tot

    def Hessian(self):
        return self._hessian_obj

    def nuc_grad_method(self):
        return MagicMock()


def _make_mock_mol():
    mol = MagicMock()
    mol.build.return_value = None
    mol.stdout = None
    mol.verbose = 4
    mol.output = None
    mol.natm = 2
    return mol


def _base_config(extra=None):
    config = {
        "job_type": "Frequency",
        "method": "RHF",
        "basis": "sto-3g",
        "charge": 0,
        "spin": "1",
        "threads": 0,
        "memory": 4000,
        "max_cycle": 100,
        "conv_tol": "1e-9",
        "temperature": 298.15,
        "pressure": 101325,
    }
    if extra:
        config.update(extra)
    return config


def _make_worker(config):
    w = _mod.PySCFWorker.__new__(_mod.PySCFWorker)
    _mod.PySCFWorker.__init__(w, "H 0 0 0\nH 0 0 0.74", config)
    w.log_signal = MagicMock()
    w.error_signal = MagicMock()
    w.finished_signal = MagicMock()
    w.result_signal = MagicMock()
    return w


def _run(config, fake_mf, thermo_mock=None):
    mock_mol = _make_mock_mol()

    gto_mock = MagicMock()
    gto_mock.M.return_value = mock_mol
    _mod.gto = gto_mock

    scf_mock = MagicMock()
    scf_mock.RHF.return_value = fake_mf
    scf_mock.UHF.return_value = fake_mf
    _mod.scf = scf_mock

    dft_mock = MagicMock()
    dft_mock.RKS.return_value = fake_mf
    dft_mock.UKS.return_value = fake_mf
    _mod.dft = dft_mock

    if thermo_mock is not None:
        sys.modules["pyscf.hessian.thermo"] = thermo_mock
        # `from pyscf.hessian import thermo` resolves via getattr() on the
        # parent module first; since pyscf.hessian is itself a MagicMock its
        # attribute auto-vivifies, so it must be set explicitly too.
        sys.modules["pyscf.hessian"].thermo = thermo_mock

    w = _make_worker(config)

    tmpdir = tempfile.mkdtemp()
    w.config["out_dir"] = tmpdir
    with patch.object(_mod, "CaptureStdOut") as mock_cap:
        mock_cap.return_value.__enter__ = MagicMock(return_value=MagicMock())
        mock_cap.return_value.__exit__ = MagicMock(return_value=False)
        w.run()
    out_dir = os.path.join(tmpdir, "job_1")

    results = None
    if w.result_signal.emit.call_count > 0:
        results = w.result_signal.emit.call_args[0][0]
    return w, results, out_dir


def _make_thermo_mock(freqs, intensities=None):
    thermo_mock = MagicMock()
    thermo_mock.harmonic_analysis.return_value = {
        "freq_au": np.array([0.01] * len(freqs)),
        "freq_wavenumber": np.array(freqs)
        if not any(isinstance(f, complex) for f in freqs)
        else freqs,
        "norm_mode": np.zeros((len(freqs), 2, 3)),
        "infra_red_intensity": np.array(intensities)
        if intensities is not None
        else None,
    }
    thermo_mock.thermo.return_value = {
        "E_tot": (1.0, "Eh"),
        "H_tot": (1.1, "Eh"),
        "G_tot": (0.9, "Eh"),
    }
    return thermo_mock


class TestFrequencySuccess(unittest.TestCase):
    def test_real_frequencies_stored(self):
        thermo_mock = _make_thermo_mock(
            [100.0, 200.0, 300.0], intensities=[1.0, 2.0, 3.0]
        )
        w, results, _out_dir = _run(_base_config(), FakeMF(), thermo_mock)
        w.finished_signal.emit.assert_called_once()
        self.assertIn("freq_data", results)
        self.assertEqual(results["freq_data"]["freqs"], [100.0, 200.0, 300.0])
        self.assertIn("thermo_data", results)

    def test_json_persisted_to_out_dir(self):
        thermo_mock = _make_thermo_mock([100.0, 200.0])
        _w, _results, out_dir = _run(_base_config(), FakeMF(), thermo_mock)
        json_path = os.path.join(out_dir, "freq_analysis.json")
        self.assertTrue(os.path.isfile(json_path))
        with open(json_path) as f:
            data = json.load(f)
        self.assertIn("freq_data", data)

    def test_complex_imaginary_frequency_becomes_negative_real(self):
        thermo_mock = _make_thermo_mock([complex(0, 50.0), 100.0])
        _w, results, _out_dir = _run(_base_config(), FakeMF(), thermo_mock)
        self.assertEqual(results["freq_data"]["freqs"][0], -50.0)

    def test_complex_zero_imag_uses_real_part(self):
        thermo_mock = _make_thermo_mock([complex(120.0, 0.0)])
        _w, results, _out_dir = _run(_base_config(), FakeMF(), thermo_mock)
        self.assertEqual(results["freq_data"]["freqs"][0], 120.0)

    def test_scf_runs_when_not_converged_yet(self):
        thermo_mock = _make_thermo_mock([100.0])
        fake_mf = FakeMF(e_tot=None)
        _w, _results, _out_dir = _run(_base_config(), fake_mf, thermo_mock)
        self.assertEqual(len(fake_mf.kernel_calls), 1)

    def test_not_converged_warning_logged(self):
        thermo_mock = _make_thermo_mock([100.0])
        fake_mf = FakeMF(converged=False)
        w, _results, _out_dir = _run(_base_config(), fake_mf, thermo_mock)
        all_logs = " ".join(str(c) for c in w.log_signal.emit.call_args_list)
        self.assertIn("did not converge", all_logs)


class TestFrequencySolventSkip(unittest.TestCase):
    def test_solvent_present_skips_frequency(self):
        thermo_mock = _make_thermo_mock([100.0])
        w, results, _out_dir = _run(
            _base_config(extra={"solvent": "Water"}), FakeMF(), thermo_mock
        )
        w.finished_signal.emit.assert_called_once()
        self.assertIn("mo_energy", results)
        self.assertIn("Hessian: Numerical", w.error_signal.emit.call_args[0][0])
        self.assertNotIn("freq_data", results or {})
        all_logs = " ".join(str(c) for c in w.log_signal.emit.call_args_list)
        self.assertIn("Solvent Not Supported", all_logs)


class _SolventHessian:
    """Stands in for pyscf.solvent.hessian.pcm.ddCOSMOHessian."""

    def kernel(self):
        return np.zeros((2, 3, 2, 3))


_SolventHessian.__module__ = "pyscf.solvent.hessian.pcm"


class TestFrequencyWithSolventHessian(unittest.TestCase):
    def test_solvent_aware_hessian_is_used(self):
        thermo_mock = _make_thermo_mock([100.0])
        fake_mf = FakeMF()
        fake_mf._hessian_obj = _SolventHessian()
        w, results, _out_dir = _run(
            _base_config(extra={"solvent": "Water"}), fake_mf, thermo_mock
        )
        w.error_signal.emit.assert_not_called()
        self.assertIn("freq_data", results)
        all_logs = " ".join(str(c) for c in w.log_signal.emit.call_args_list)
        self.assertNotIn("Solvent Not Supported", all_logs)


class TestNumericalHessianOption(unittest.TestCase):
    """'Hessian: Numerical' uses PySCF's own finite-difference Hessian."""

    def _run_numeric(self, extra=None):
        fd = types.ModuleType("pyscf.tools.finite_diff")
        h_obj = MagicMock()
        h_obj.kernel.return_value = np.zeros((2, 2, 3, 3))
        fd.Hessian = MagicMock(return_value=h_obj)
        tools = types.ModuleType("pyscf.tools")
        tools.finite_diff = fd
        fake_mf = FakeMF()
        cfg = {"hessian": "Numerical (finite difference)"}
        cfg.update(extra or {})
        with patch.dict(
            sys.modules, {"pyscf.tools": tools, "pyscf.tools.finite_diff": fd}
        ):
            w, results, _out_dir = _run(
                _base_config(extra=cfg), fake_mf, _make_thermo_mock([100.0])
            )
        return w, results, fd, fake_mf

    def test_numerical_choice_uses_finite_diff_not_analytic(self):
        _w, results, fd, fake_mf = self._run_numeric()
        fd.Hessian.assert_called_once()
        fake_mf._hessian_obj.kernel.assert_not_called()
        self.assertIn("freq_data", results)

    def test_numerical_choice_runs_in_solvent(self):
        w, results, _fd, _ = self._run_numeric({"solvent": "Water"})
        self.assertIn("freq_data", results)
        logs = " ".join(str(c) for c in w.log_signal.emit.call_args_list)
        self.assertNotIn("Solvent Not Supported", logs)
        self.assertIn("gradient evaluations", logs)

    def test_analytic_is_the_default(self):
        fake_mf = FakeMF()
        _run(_base_config(), fake_mf, _make_thermo_mock([100.0]))
        fake_mf._hessian_obj.kernel.assert_called_once()


class _BrokenSolventHessian:
    """PySCF 2.14's ddCOSMOHessian: solvent-typed, but kernel() fails."""

    def kernel(self):
        raise AttributeError("'ddCOSMO' object has no attribute 'surface'")


_BrokenSolventHessian.__module__ = "pyscf.solvent.hessian.pcm"


class TestBrokenSolventHessianSkipsCleanly(unittest.TestCase):
    def test_failure_becomes_a_skip_pointing_to_numerical(self):
        fake_mf = FakeMF()
        fake_mf._hessian_obj = _BrokenSolventHessian()
        w, results, _out_dir = _run(
            _base_config(extra={"solvent": "Water"}),
            fake_mf,
            _make_thermo_mock([100.0]),
        )
        w.error_signal.emit.assert_called_once()
        self.assertNotIn("freq_data", results)
        logs = " ".join(str(c) for c in w.log_signal.emit.call_args_list)
        self.assertIn("Hessian: Numerical", logs)
        self.assertNotIn("Frequency analysis failed", logs)


class TestImaginaryModeCheck(unittest.TestCase):
    def _check(self, freqs, job):
        w = _make_worker(_base_config(extra={"job_type": job}))
        n = w._report_imaginary_modes(freqs, job)
        return n, " ".join(str(c) for c in w.log_signal.emit.call_args_list)

    def test_minimum_without_imaginary_modes(self):
        n, logs = self._check([500.0, 1600.0, 3700.0], "Optimization + Frequency")
        self.assertEqual(n, 0)
        self.assertIn("consistent with a minimum", logs)

    def test_minimum_with_an_imaginary_mode_is_flagged(self):
        n, logs = self._check([-350.0, 1600.0], "Frequency")
        self.assertEqual(n, 1)
        self.assertIn("WARNING", logs)
        self.assertIn("350.0i", logs)

    def test_ts_needs_exactly_one(self):
        n, logs = self._check([-900.0, 1200.0], "TS Optimization + Frequency")
        self.assertIn("consistent with a transition state", logs)
        _, logs = self._check([900.0, 1200.0], "TS Optimization + Frequency")
        self.assertIn("WARNING", logs)
        _n, logs = self._check([-900.0, -400.0], "TS Optimization + Frequency")
        self.assertIn("WARNING", logs)

    def test_small_imaginary_modes_are_noise(self):
        n, logs = self._check([-8.0, 1600.0], "Frequency")
        self.assertEqual(n, 0)
        self.assertIn("consistent with a minimum", logs)
        self.assertIn("numerical noise", logs)
        self.assertIn("leave out the 1 imaginary", logs)

    def test_real_modes_have_no_thermochemistry_note(self):
        _n, logs = self._check([15.0, 1600.0], "Frequency")
        self.assertNotIn("leave out", logs)

    def test_noise_ends_at_20_wavenumbers(self):
        n, logs = self._check([-19.0, 1600.0], "Frequency")
        self.assertEqual(n, 0)
        self.assertIn("consistent with a minimum", logs)
        n, logs = self._check([-21.0, 1600.0], "Frequency")
        self.assertEqual(n, 1)
        self.assertIn("WARNING", logs)
        self.assertNotIn("numerical noise", logs)

    def test_count_is_stored_with_the_frequencies(self):
        _w, results, _ = _run(
            _base_config(), FakeMF(), _make_thermo_mock([complex(0, 300.0), 100.0])
        )
        self.assertEqual(results["freq_data"]["n_imaginary"], 1)


class TestFrequencyHessianFailure(unittest.TestCase):
    def test_hessian_kernel_exception_logged_not_fatal(self):
        fake_mf = FakeMF()
        fake_mf._hessian_obj.kernel.side_effect = RuntimeError("hessian blew up")
        w, results, _out_dir = _run(_base_config(), fake_mf)
        w.finished_signal.emit.assert_called_once()
        w.error_signal.emit.assert_called_once()
        self.assertIn("hessian blew up", w.error_signal.emit.call_args[0][0])
        all_logs = " ".join(str(c) for c in w.log_signal.emit.call_args_list)
        self.assertIn("Frequency analysis failed", all_logs)
        self.assertNotIn("freq_data", results or {})
        self.assertIn("mo_energy", results)  # the SCF result is kept

    def test_missing_analytic_hessian_points_to_the_numerical_one(self):
        """ROHF/ROKS with the default Hessian looked like a finished job."""
        fake_mf = FakeMF()
        fake_mf._hessian_obj.kernel.side_effect = NotImplementedError("Hessian")
        w, _results, _out_dir = _run(_base_config(), fake_mf)
        message = w.error_signal.emit.call_args[0][0]
        self.assertIn("Hessian: Numerical", message)
        self.assertIn("No frequencies or thermochemistry", message)


class PointGroupSymmetryError(RuntimeError):
    """Same name as PySCF's."""


class TestStationarityWithoutAGradient(unittest.TestCase):
    def _worker(self):
        return _make_worker(_base_config())

    def _logs(self, w):
        return " ".join(str(c) for c in w.log_signal.emit.call_args_list)

    def test_failed_gradient_is_not_a_minimum(self):
        """It counted as stationary, and the log confirmed a minimum."""
        w = self._worker()
        mf = MagicMock()
        mf.nuc_grad_method.return_value.kernel.side_effect = RuntimeError("no gradient")
        stationary = w._check_stationary(mf)
        self.assertIsNone(stationary)
        w._report_imaginary_modes([1500.0, 3000.0], "Frequency", stationary)
        self.assertIn("no gradient", self._logs(w))
        self.assertIn("not known", self._logs(w))
        self.assertNotIn("consistent with", self._logs(w))

    def test_gradient_that_pyscf_refuses_for_the_point_group(self):
        """CH4 with symmetry: PySCF cannot symmetrize a gradient in Td."""
        w = self._worker()
        mf, mf_c1 = MagicMock(), MagicMock()
        mf.nuc_grad_method.return_value.kernel.side_effect = PointGroupSymmetryError("Td")
        mf_c1.nuc_grad_method.return_value.kernel.return_value = np.full((5, 3), 0.05)
        w._without_symmetry = MagicMock(return_value=(mf_c1, MagicMock()))
        self.assertIs(w._check_stationary(mf), False)
        self.assertIn("not a stationary point", self._logs(w).replace('"\n"', ""))


class TestThermochemistry(unittest.TestCase):
    def test_symmetry_number_is_counted_by_the_plugin(self):
        """PySCF's own count raises for Th; it is replaced only for the call."""
        thermo = types.ModuleType("pyscf.hessian.thermo")

        def refuses(_mol):
            raise RuntimeError("symmetry group: Th")

        thermo.rotational_symmetry_number = refuses
        thermo.thermo = lambda mf, freq, temperature, pressure: {
            "sym_number": (thermo.rotational_symmetry_number(mf.mol), ""),
            "T": temperature,
            "P": pressure,
        }
        mf = MagicMock()
        mf.mol.atom_coords.return_value = np.array(
            [[0, 0, 0.2], [0, 1.43, -0.9], [0, -1.43, -0.9]]
        )
        mf.mol.atom_mass_list.return_value = np.array([16.0, 1.0, 1.0])
        mf.mol.atom_pure_symbol = lambda i: "OHH"[i]
        w = _make_worker(_base_config(extra={"temperature": 400, "pressure": 5e4}))
        hessian = types.ModuleType("pyscf.hessian")
        hessian.thermo = thermo
        with patch.dict(
            sys.modules, {"pyscf.hessian": hessian, "pyscf.hessian.thermo": thermo}
        ):
            data = w._thermochemistry(mf, np.array([0.01]))
        self.assertEqual(data, {"sym_number": (2, ""), "T": 400.0, "P": 5e4})
        self.assertIs(thermo.rotational_symmetry_number, refuses)
        log = str(w.log_signal.emit.call_args_list)
        self.assertIn("Rotational symmetry number: 2", log)
        self.assertIn("0.02 Bohr", log)


class TestFrequencyJsonSaveFailure(unittest.TestCase):
    def test_json_dump_failure_logged_as_warning(self):
        thermo_mock = _make_thermo_mock([100.0])
        with patch.object(_mod.json, "dump", side_effect=OSError("disk full")):
            w, _results, _out_dir = _run(_base_config(), FakeMF(), thermo_mock)
        all_logs = " ".join(str(c) for c in w.log_signal.emit.call_args_list)
        self.assertIn("Failed to save frequency JSON", all_logs)
        w.finished_signal.emit.assert_called_once()


if __name__ == "__main__":
    unittest.main()
