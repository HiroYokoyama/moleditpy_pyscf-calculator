"""
tests/test_worker_property_worker.py

Tests for PropertyWorker.run() — specifically the HOMO/LUMO detection logic
and the tasks dispatch loop.  All PySCF calls are mocked so no real quantum
chemistry is performed.

Coverage targets (worker.py):
  - pyscf=None guard (line 1742-1744)
  - HOMO/LUMO detection: tuple (UHF), 2D ndarray (ROKS), 1D ndarray (RHF),
    list fallback (lines 1786-1820)
  - lumo_idx == -1 guard: set to homo_idx + 1 (line 1823)
  - Empty tasks list → finished_signal emitted with {"files": []}
  - stop_requested during task loop → breaks early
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


def _load_worker_mod(pyscf_mock):
    _install_stubs(force=True)
    module_name = f"_worker_prop_{id(pyscf_mock)}"
    sys.modules["pyscf"] = pyscf_mock
    if pyscf_mock is not None:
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


def _make_property_worker(mod, tasks, out_dir, chkfile="/fake/run.chk"):
    pw = mod.PropertyWorker.__new__(mod.PropertyWorker)
    mod.PropertyWorker.__init__(pw, chkfile, tasks, out_dir)
    pw.log_signal = MagicMock()
    pw.error_signal = MagicMock()
    pw.finished_signal = MagicMock()
    pw.result_signal = MagicMock()
    return pw


def _mock_pyscf_checkpoint(mod, mo_occ, mo_coeff=None):
    """
    Configure mod.pyscf so that `from pyscf import lib, scf, tools` inside
    PropertyWorker.run() returns useful mocks with *mo_occ* / *mo_coeff*.
    """
    if mo_coeff is None:
        mo_coeff = np.eye(4)  # simple 4×4 identity as dummy

    mock_mol = MagicMock()
    mock_mol.output = None
    mock_mol.verbose = 4

    mod.pyscf.lib.chkfile.load_mol.return_value = mock_mol
    mod.pyscf.scf.chkfile.load.return_value = {
        "mo_coeff": mo_coeff,
        "mo_occ": mo_occ,
    }
    return mock_mol


def _run_with_tasks(mod, tasks, mo_occ, out_dir=None):
    """Helper: run PropertyWorker with given tasks and mo_occ, return worker."""
    if out_dir is None:
        out_dir = tempfile.mkdtemp()

    _mock_pyscf_checkpoint(mod, mo_occ)
    pw = _make_property_worker(mod, tasks, out_dir)

    with patch.object(mod, "CaptureStdOut") as mock_cap:
        mock_cap.return_value.__enter__ = MagicMock(return_value=MagicMock())
        mock_cap.return_value.__exit__ = MagicMock(return_value=False)
        pw.run()

    return pw


# ===========================================================================
# 1. pyscf=None guard
# ===========================================================================


class TestPropertyWorkerNoPySCF(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mod = _load_worker_mod(None)

    def test_error_when_pyscf_none(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            pw = _make_property_worker(self.mod, [], tmpdir)
            pw.run()
            pw.error_signal.emit.assert_called_once()

    def test_finished_not_emitted_when_pyscf_none(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            pw = _make_property_worker(self.mod, [], tmpdir)
            pw.run()
            pw.finished_signal.emit.assert_not_called()


# ===========================================================================
# 2. Empty tasks → finished with {"files": []}
# ===========================================================================


class TestPropertyWorkerEmptyTasks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mod = _load_worker_mod(MagicMock())
        cls.mod.pyscf = cls.mod.pyscf or MagicMock()

    def test_empty_tasks_emits_finished(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            mo_occ = np.array([2.0, 2.0, 0.0, 0.0])
            pw = _run_with_tasks(self.mod, [], mo_occ, out_dir=tmpdir)
            pw.finished_signal.emit.assert_called_once()

    def test_empty_tasks_result_has_files_key(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            mo_occ = np.array([2.0, 2.0, 0.0, 0.0])
            pw = _run_with_tasks(self.mod, [], mo_occ, out_dir=tmpdir)
            # results dict is emitted via result_signal; finished_signal takes no args
            result = pw.result_signal.emit.call_args[0][0]
            self.assertIn("files", result)
            self.assertEqual(result["files"], [])

    def test_empty_tasks_no_error(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            mo_occ = np.array([2.0, 2.0, 0.0, 0.0])
            pw = _run_with_tasks(self.mod, [], mo_occ, out_dir=tmpdir)
            pw.error_signal.emit.assert_not_called()


# ===========================================================================
# 3. HOMO/LUMO detection for different mo_occ formats
# ===========================================================================


class TestHomoLumoDetection(unittest.TestCase):
    """
    HOMO/LUMO tasks for each mo_occ format, checked on what is written: the
    coefficient column handed to cubegen and the cube's file name.
    """

    @classmethod
    def setUpClass(cls):
        cls.mod = _load_worker_mod(MagicMock())

    def _cubes(self, tasks, mo_occ, mo_coeff):
        """[(file name, coefficient column)] of the cubes made for *tasks*."""
        _mock_pyscf_checkpoint(self.mod, mo_occ, mo_coeff)
        made = []

        def orbital(_mol, path, coeff, **_grid):
            made.append((os.path.basename(path), coeff.tolist()))

        self.mod.pyscf.tools.cubegen.orbital = orbital
        with (
            tempfile.TemporaryDirectory() as tmpdir,
            # deferred relative import: this file loads worker.py on its own
            patch.object(self.mod.PropertyWorker, "_unique_path", lambda _self, p: p),
            patch.object(self.mod, "redirected_output"),
        ):
            pw = _make_property_worker(self.mod, tasks, tmpdir)
            pw.run()
            pw.error_signal.emit.assert_not_called()
            pw.finished_signal.emit.assert_called_once()
            files = pw.result_signal.emit.call_args[0][0]["files"]
        self.assertEqual([os.path.basename(f) for f in files], [n for n, _ in made])
        return made

    # Column i of the coefficients holds i (+10 for beta) in every row.
    ALPHA = np.tile(np.arange(4.0), (4, 1))
    BETA = ALPHA + 10.0

    def test_rhf_1d_ndarray(self):
        made = self._cubes(
            ["HOMO", "LUMO", "HOMO-1", "LUMO+1"],
            np.array([2.0, 2.0, 0.0, 0.0]),
            self.ALPHA,
        )
        self.assertEqual(
            made,
            [
                ("002_HOMO.cube", [1.0] * 4),
                ("003_LUMO.cube", [2.0] * 4),
                ("001_HOMO-1.cube", [0.0] * 4),
                ("004_LUMO+1.cube", [3.0] * 4),
            ],
        )

    def test_uhf_tuple(self):
        occ = (np.array([1.0, 1.0, 1.0, 0.0]), np.array([1.0, 0.0, 0.0, 0.0]))
        made = self._cubes(
            ["HOMO_A", "LUMO_A", "HOMO_B", "LUMO_B"], occ, (self.ALPHA, self.BETA)
        )
        self.assertEqual(
            made,
            [
                ("003a_HOMO.cube", [2.0] * 4),
                ("004a_LUMO.cube", [3.0] * 4),
                ("001b_HOMO.cube", [10.0] * 4),
                ("002b_LUMO.cube", [11.0] * 4),
            ],
        )

    def test_restricted_open_shell_1d(self):
        """PySCF writes one 0/1/2 array: HOMO is the highest doubly occupied
        orbital and SOMO is the singly occupied orbital, matching relative_label.

        Updated from the old test that expected task 'HOMO' to return '002_SOMO.cube':
        orbital_index now accepts occ and resolves 'HOMO' and 'SOMO' consistently
        with relative_label and the energy diagram.
        """
        made = self._cubes(
            ["HOMO", "SOMO", "LUMO"], np.array([2.0, 1.0, 0.0, 0.0]), self.ALPHA
        )
        self.assertEqual(
            made,
            [
                ("001_HOMO.cube", [0.0] * 4),
                ("002_SOMO.cube", [1.0] * 4),
                ("003_LUMO.cube", [2.0] * 4),
            ],
        )

    def test_somo_indexing_and_strict_mo_parsing(self):
        oi = self.mod.PropertyWorker.orbital_index
        occ_rohf = np.array([2.0, 2.0, 1.0, 1.0, 0.0])
        self.assertEqual(oi("SOMO", 3, 4, occ=occ_rohf), 3)
        self.assertEqual(oi("SOMO-1", 3, 4, occ=occ_rohf), 2)
        self.assertEqual(oi("SOMO+1", 3, 4, occ=occ_rohf), 4)
        self.assertEqual(oi("HOMO", 3, 4, occ=occ_rohf), 1)
        self.assertEqual(oi("HOMO-1", 3, 4, occ=occ_rohf), 0)
        # SOMO without singly occupied orbitals must raise, NEVER match "MO"
        with self.assertRaises(ValueError):
            oi("SOMO-1", 1, 2, occ=np.array([2.0, 2.0, 0.0, 0.0]))
        with self.assertRaises(ValueError):
            oi("SOMO-1", 1, 2, occ=None)

    def test_missing_scf_data_in_checkpoint_raises_clear_error(self):
        self.mod.pyscf.lib.chkfile.load_mol.return_value = MagicMock()
        self.mod.pyscf.scf.chkfile.load.return_value = None
        pw = _make_property_worker(self.mod, ["HOMO"], tempfile.mkdtemp())
        with self.assertRaisesRegex(ValueError, "no SCF orbital data"):
            pw._generate(MagicMock())

    def test_fractional_occ_spin_density_preserves_electrons(self):
        make_rdm1 = MagicMock(side_effect=lambda c, o: o.copy())
        self.mod.pyscf.scf.hf.make_rdm1 = make_rdm1
        sys.modules["pyscf.scf"].hf.make_rdm1 = make_rdm1
        occ = np.array([2.0, 0.6, 0.4, 0.0])
        dm_a, dm_b = self.mod.PropertyWorker._spin_density_matrices(np.eye(4), occ)
        np.testing.assert_allclose(dm_a, [1.0, 0.6, 0.4, 0.0])
        np.testing.assert_allclose(dm_b, [1.0, 0.0, 0.0, 0.0])
        np.testing.assert_allclose(dm_a + dm_b, occ)

    def test_2d_occupation_follows_alpha(self):
        occ = np.array([[1.0, 1.0, 1.0, 0.0], [1.0, 0.0, 0.0, 0.0]])
        made = self._cubes(["HOMO", "LUMO"], occ, self.ALPHA)
        self.assertEqual(
            made, [("003_HOMO.cube", [2.0] * 4), ("004_LUMO.cube", [3.0] * 4)]
        )

    def test_plain_list_occupation(self):
        made = self._cubes(["HOMO"], [2.0, 2.0, 0.0, 0.0], self.ALPHA)
        self.assertEqual(made, [("002_HOMO.cube", [1.0] * 4)])

    def test_all_occupied_has_no_lumo(self):
        made = self._cubes(["LUMO", "HOMO"], np.array([2.0] * 4), self.ALPHA)
        self.assertEqual(made, [("004_HOMO.cube", [3.0] * 4)])


# ===========================================================================
# 4. stop_requested during task loop
# ===========================================================================


class TestPropertyWorkerStop(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mod = _load_worker_mod(MagicMock())

    def test_stop_before_tasks_emits_no_result(self):
        pw = _make_property_worker(self.mod, ["HOMO"], tempfile.mkdtemp())
        pw._stop_requested = True
        pw.run()
        pw.result_signal.emit.assert_not_called()
        pw.error_signal.emit.assert_not_called()


if __name__ == "__main__":
    unittest.main()
