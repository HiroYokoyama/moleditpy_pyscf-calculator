"""
tests/test_worker_scan_dispatch_coverage.py

Coverage for PySCFWorker's "Scan" job-type dispatch and the
run_rigid_scan()/run_relaxed_scan() helper methods (worker.py ~578-595,
1138-1574). Owned exclusively by worker.py (not scan_dialog.py /
scan_results.py, which belong to other test suites).

All RDKit/PySCF calls are mocked; only real filesystem writes (CSV/XYZ) and
real numpy math (linalg.norm/arccos) are exercised.
"""

import builtins
import importlib.util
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
    module_name = "_worker_scan_test"
    pyscf_mock = MagicMock()
    sys.modules["pyscf"] = pyscf_mock
    for sub in ("pyscf.gto", "pyscf.scf", "pyscf.dft", "pyscf.solvent"):
        sys.modules[sub] = MagicMock()
    for sub in list(sys.modules):
        if sub.startswith("pyscf.geomopt"):
            del sys.modules[sub]
    src = os.path.normpath(
        os.path.join(os.path.dirname(__file__), "..", "pyscf_calculator", "worker.py")
    )
    spec = importlib.util.spec_from_file_location(module_name, src)
    mod = importlib.util.module_from_spec(spec)
    package = types.ModuleType('_worker_scan_test_package')
    package.__path__ = [os.path.dirname(src)]
    sys.modules[package.__name__] = package
    mod.__package__ = package.__name__
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    return mod


_mod = _load_worker_mod()


class _BlockImport:
    def __init__(self, blocked_names):
        self.blocked = set(blocked_names)
        self._orig = builtins.__import__

    def __enter__(self):
        orig = self._orig

        def fake_import(name, globals=None, locals=None, fromlist=(), level=0):
            if name in self.blocked:
                raise ImportError(f"blocked for test: {name}")
            return orig(name, globals, locals, fromlist, level)

        builtins.__import__ = fake_import
        return self

    def __exit__(self, *a):
        builtins.__import__ = self._orig


class FakeMF:
    """Mean-field stand-in for scan steps."""

    def __init__(self, e_tot=-1.0):
        self.e_tot = e_tot
        self.chkfile = ""
        self.verbose = 4
        self.max_cycle = 100
        self.conv_tol = 1e-9
        self.kernel_dm0 = []
        self.reset_with = []

    def reset(self, mol):
        self.reset_with.append(mol)
        return self

    def kernel(self, dm0=None):
        self.kernel_dm0.append(dm0)
        self.e_tot = -1.05
        return self.e_tot

    def make_rdm1(self):
        return f"dm@{len(self.kernel_dm0)}"

    def ddCOSMO(self):
        self.with_solvent = MagicMock()
        return self

    def nuc_grad_method(self):
        return MagicMock()


def _make_mock_mol(natm=2, basis="sto-3g", charge=0, spin=0):
    mol = MagicMock()
    mol.build.return_value = None
    mol.stdout = None
    mol.verbose = 4
    mol.output = None
    mol.natm = natm
    mol.basis = basis
    mol.charge = charge
    mol.spin = spin
    mol.atom_coords.return_value = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]])
    mol.atom_symbol.side_effect = lambda i: ["H", "H"][i]
    return mol


def _make_rd_stub(n_atoms=2, rd_mol_none=False):
    chem_mock = MagicMock()
    if rd_mol_none:
        chem_mock.MolFromXYZBlock.return_value = None
        return chem_mock, None, None

    rd_mol = MagicMock()
    chem_mock.MolFromXYZBlock.return_value = rd_mol

    rw_mol = MagicMock()
    rw_mol.GetBondBetweenAtoms.return_value = None
    chem_mock.RWMol.return_value = rw_mol
    chem_mock.BondType.SINGLE = "SINGLE"

    conf = MagicMock()
    pos = MagicMock()
    pos.x, pos.y, pos.z = 0.0, 0.0, 0.74
    conf.GetAtomPosition.return_value = pos
    rw_mol.GetConformer.return_value = conf
    rw_mol.GetNumAtoms.return_value = 4

    atoms = []
    for _ in range(n_atoms):
        a = MagicMock()
        a.GetSymbol.return_value = "H"
        atoms.append(a)
    rw_mol.GetAtoms.return_value = atoms

    return chem_mock, rw_mol, conf


def _base_config(job_type, scan_params, method="RHF", extra=None):
    config = {
        "job_type": job_type,
        "method": method,
        "basis": "sto-3g",
        "charge": 0,
        "spin": "1",
        "threads": 0,
        "memory": 4000,
        "max_cycle": 100,
        "conv_tol": "1e-9",
        "scan_params": scan_params,
    }
    if extra:
        config.update(extra)
    return config


def _make_worker(config, xyz="H 0 0 0\nH 0 0 0.74"):
    w = _mod.PySCFWorker.__new__(_mod.PySCFWorker)
    _mod.PySCFWorker.__init__(w, xyz, config)
    w.log_signal = MagicMock()
    w.error_signal = MagicMock()
    w.finished_signal = MagicMock()
    w.result_signal = MagicMock()
    return w


def _run(config, fake_mf=None, chem_mock=None, rdmt_mock=None, block_imports=None):
    mock_mol = _make_mock_mol()
    mock_mol.natm = max((config.get("scan_params") or {}).get("atoms", [0, 1])) + 1
    mock_mol.atom_symbol.side_effect = lambda i: "H"

    gto_mock = MagicMock()
    gto_mock.M.return_value = mock_mol
    _mod.gto = gto_mock

    if fake_mf is None:
        fake_mf = FakeMF()

    scf_mock = MagicMock()
    scf_mock.RHF.return_value = fake_mf
    scf_mock.UHF.return_value = fake_mf
    scf_mock.ROHF.return_value = fake_mf
    _mod.scf = scf_mock

    dft_mock = MagicMock()
    dft_mock.RKS.return_value = fake_mf
    dft_mock.UKS.return_value = fake_mf
    _mod.dft = dft_mock

    # Always reset (rather than only-if-passed) so a previous test's
    # side_effect/raising mock never leaks into the next test in this file.
    _mod.Chem = chem_mock if chem_mock is not None else MagicMock()
    _mod.rdMolTransforms = rdmt_mock if rdmt_mock is not None else MagicMock()

    w = _make_worker(config)

    tmpdir = tempfile.mkdtemp()
    w.config["out_dir"] = tmpdir
    # run_rigid_scan builds its RDKit molecule through utils.mol_from_xyz_block;
    # route that to the same Chem stub so each test still controls the result.
    utils_mod = importlib.import_module(_mod.__package__ + ".utils")
    xyz_reader = patch.object(
        utils_mod, "mol_from_xyz_block", _mod.Chem.MolFromXYZBlock
    )
    with xyz_reader, patch.object(_mod, "CaptureStdOut") as mock_cap:
        mock_cap.return_value.__enter__ = MagicMock(return_value=MagicMock())
        mock_cap.return_value.__exit__ = MagicMock(return_value=False)
        if block_imports:
            with _BlockImport(block_imports):
                w.run()
        else:
            w.run()
    out_dir = os.path.join(tmpdir, "job_1")

    results = None
    if w.result_signal.emit.call_count > 0:
        results = w.result_signal.emit.call_args[0][0]
    return w, results, out_dir


# ===========================================================================
# 1. Scan dispatch guard: missing scan_params
# ===========================================================================


class TestScanParamsMissing(unittest.TestCase):
    def test_missing_scan_params_emits_error_and_returns(self):
        config = {
            "job_type": "Rigid Scan",
            "method": "RHF",
            "basis": "sto-3g",
            "charge": 0,
            "spin": "1",
            "threads": 0,
            "memory": 4000,
            "max_cycle": 100,
            "conv_tol": "1e-9",
        }
        w, _results, _out_dir = _run(config)
        w.error_signal.emit.assert_called_once()
        self.assertIn("Scan parameters missing", w.error_signal.emit.call_args[0][0])
        w.finished_signal.emit.assert_not_called()


# ===========================================================================
# 2. Rigid scan
# ===========================================================================


class TestRigidScan(unittest.TestCase):
    def test_rdkit_mol_none_fails_the_job(self):
        """5.1.0: no RDKit molecule is a failure: no result, no finished."""
        chem_mock, _, _ = _make_rd_stub(rd_mol_none=True)
        scan_params = {
            "type": "Dist",
            "atoms": [0, 1],
            "start": 0.7,
            "end": 0.9,
            "steps": 2,
        }
        w, _results, _out_dir = _run(
            _base_config("Rigid Scan", scan_params), chem_mock=chem_mock
        )
        w.error_signal.emit.assert_called_once()
        self.assertIn(
            "Failed to create RDKit molecule", w.error_signal.emit.call_args[0][0]
        )
        w.finished_signal.emit.assert_not_called()
        w.result_signal.emit.assert_not_called()

    def test_dist_scan_success_writes_csv_and_trajectory(self):
        chem_mock, _rw_mol, _conf = _make_rd_stub()
        scan_params = {
            "type": "Dist",
            "atoms": [0, 1],
            "start": 0.7,
            "end": 0.9,
            "steps": 2,
        }
        w, results, out_dir = _run(
            _base_config("Rigid Scan", scan_params), chem_mock=chem_mock
        )
        w.finished_signal.emit.assert_called_once()
        w.error_signal.emit.assert_not_called()
        self.assertEqual(len(results["scan_results"]), 2)
        self.assertEqual(len(results["scan_trajectory"]), 2)
        self.assertTrue(os.path.isfile(os.path.join(out_dir, "scan_results.csv")))
        self.assertTrue(os.path.isfile(os.path.join(out_dir, "scan_trajectory.xyz")))

    def test_angle_scan_type(self):
        chem_mock, _rw_mol, _conf = _make_rd_stub()
        scan_params = {
            "type": "Angle",
            "atoms": [0, 1, 2],
            "start": 100.0,
            "end": 110.0,
            "steps": 2,
        }
        w, results, _out_dir = _run(
            _base_config("Rigid Scan", scan_params), chem_mock=chem_mock
        )
        w.finished_signal.emit.assert_called_once()
        self.assertEqual(len(results["scan_results"]), 2)

    def test_dihedral_scan_type(self):
        chem_mock, _rw_mol, _conf = _make_rd_stub()
        scan_params = {
            "type": "Dihedral",
            "atoms": [0, 1, 2, 3],
            "start": 0.0,
            "end": 30.0,
            "steps": 2,
        }
        w, results, _out_dir = _run(
            _base_config("Rigid Scan", scan_params), chem_mock=chem_mock
        )
        w.finished_signal.emit.assert_called_once()
        self.assertEqual(len(results["scan_results"]), 2)

    def test_stop_before_start_emits_no_result(self):
        params = {"type": "Dist", "atoms": [0, 1], "start": .7, "end": .9, "steps": 5}
        w = _make_worker(_base_config("Rigid Scan", params))
        w._stop_requested = True
        w.config["out_dir"] = tempfile.mkdtemp()
        w.run()
        w.result_signal.emit.assert_not_called()
        w.error_signal.emit.assert_not_called()

    def _read_saved(self, out_dir):
        with open(os.path.join(out_dir, "scan_results.csv")) as fh:
            rows = fh.read().splitlines()[1:]
        with open(os.path.join(out_dir, "scan_trajectory.xyz")) as fh:
            frames = fh.read().count("Step ")
        return rows, frames

    def test_failing_point_keeps_the_points_before_it(self):
        """An SCF exception at one point lost every point computed so far
        (the CSV and trajectory were written only after the loop)."""

        class FailingMF(FakeMF):
            def kernel(self, dm0=None):
                if len(self.kernel_dm0) == 2:
                    raise RuntimeError("SCF blew up")
                return super().kernel(dm0)

        chem_mock, _rw_mol, _conf = _make_rd_stub()
        params = {"type": "Dist", "atoms": [0, 1], "start": .7, "end": .9, "steps": 4}
        w, results, out_dir = _run(
            _base_config("Rigid Scan", params), fake_mf=FailingMF(), chem_mock=chem_mock
        )
        self.assertEqual(len(results["scan_results"]), 2)
        self.assertEqual(len(results["scan_trajectory"]), 2)
        rows, frames = self._read_saved(out_dir)
        self.assertEqual((len(rows), frames), (2, 2))
        logs = " ".join(str(c) for c in w.log_signal.emit.call_args_list)
        self.assertIn("step 3 failed: SCF blew up", logs)
        self.assertIn("Rigid scan incomplete: only 2 of 4", logs)

    def test_status_is_written_before_the_result_is_announced(self):
        """The viewer opens on the result signal and reads the status then."""
        seen = []
        emit = _mod.PySCFWorker._write_job_status

        def write(worker, status, *args, **kwargs):
            seen.append((status, worker.result_signal.emit.call_count))
            return emit(worker, status, *args, **kwargs)

        for steps, fail_at, expected in ((2, None, "completed"), (3, 1, "incomplete")):
            mf = FakeMF()
            kernel = mf.kernel

            def step(dm0=None, mf=mf, kernel=kernel, fail_at=fail_at):
                if len(mf.kernel_dm0) == fail_at:
                    raise RuntimeError("SCF blew up")
                return kernel(dm0)

            mf.kernel = step
            chem_mock, _rw_mol, _conf = _make_rd_stub()
            params = {
                "type": "Dist", "atoms": [0, 1], "start": .7, "end": .9, "steps": steps
            }
            seen.clear()
            with patch.object(_mod.PySCFWorker, "_write_job_status", write):
                _run(
                    _base_config("Rigid Scan", params), fake_mf=mf, chem_mock=chem_mock
                )
            self.assertIn((expected, 0), seen)

    def test_failure_at_the_first_point_is_an_error(self):
        class FailingMF(FakeMF):
            def kernel(self, dm0=None):
                raise RuntimeError("SCF blew up")

        chem_mock, _rw_mol, _conf = _make_rd_stub()
        params = {"type": "Dist", "atoms": [0, 1], "start": .7, "end": .9, "steps": 2}
        w, _results, _out_dir = _run(
            _base_config("Rigid Scan", params), fake_mf=FailingMF(), chem_mock=chem_mock
        )
        w.finished_signal.emit.assert_not_called()
        self.assertIn("step 1 failed", w.error_signal.emit.call_args[0][0])

    def test_stop_during_a_point_saves_the_points_before_it(self):
        """Stop raised InterruptedError out of the loop, so nothing was saved."""
        holder = {}

        class StoppingMF(FakeMF):
            def kernel(self, dm0=None):
                if len(self.kernel_dm0) == 1:
                    holder["w"]._stop_requested = True
                    raise InterruptedError("Calculation cancelled")
                return super().kernel(dm0)

        chem_mock, _rw_mol, _conf = _make_rd_stub()
        params = {"type": "Dist", "atoms": [0, 1], "start": .7, "end": .9, "steps": 3}
        real_make = _make_worker

        def _capture(config, xyz="H 0 0 0\nH 0 0 0.74"):
            holder["w"] = real_make(config, xyz)
            return holder["w"]

        with patch(f"{__name__}._make_worker", _capture):
            w, _results, out_dir = _run(
                _base_config("Rigid Scan", params), fake_mf=StoppingMF(), chem_mock=chem_mock
            )
        w.error_signal.emit.assert_not_called()
        rows, frames = self._read_saved(out_dir)
        self.assertEqual((len(rows), frames), (1, 1))

    def test_sanitize_exception_falls_back_to_partial_update(self):
        chem_mock, rw_mol, _conf = _make_rd_stub()
        chem_mock.SanitizeMol.side_effect = ValueError("bad valence")
        scan_params = {
            "type": "Dist",
            "atoms": [0, 1],
            "start": 0.7,
            "end": 0.9,
            "steps": 2,
        }
        w, _results, _out_dir = _run(
            _base_config("Rigid Scan", scan_params), chem_mock=chem_mock
        )
        w.finished_signal.emit.assert_called_once()
        rw_mol.UpdatePropertyCache.assert_called_once()
        chem_mock.GetSymmSSSR.assert_called_once()

    def test_geometry_set_exception_logs_and_continues(self):
        chem_mock, _rw_mol, _conf = _make_rd_stub()
        rdmt = MagicMock()
        rdmt.SetBondLength.side_effect = RuntimeError("bad geometry")
        scan_params = {
            "type": "Dist",
            "atoms": [0, 1],
            "start": 0.7,
            "end": 0.9,
            "steps": 2,
        }
        w, _results, _out_dir = _run(
            _base_config("Rigid Scan", scan_params), chem_mock=chem_mock, rdmt_mock=rdmt
        )
        # Both steps failed geometry set: an empty scan is an error, not a
        # silently empty profile.
        w.finished_signal.emit.assert_not_called()
        w.error_signal.emit.assert_called_once()
        self.assertIn("No scan point", w.error_signal.emit.call_args[0][0])
        all_logs = " ".join(str(c) for c in w.log_signal.emit.call_args_list)
        self.assertIn("Geometry set failed", all_logs)

    def test_solvent_applied_when_selected(self):
        chem_mock, _rw_mol, _conf = _make_rd_stub()
        scan_params = {
            "type": "Dist",
            "atoms": [0, 1],
            "start": 0.7,
            "end": 0.9,
            "steps": 2,
        }
        w, results, _out_dir = _run(
            _base_config("Rigid Scan", scan_params, extra={"solvent": "Water"}),
            chem_mock=chem_mock,
        )
        w.finished_signal.emit.assert_called_once()
        self.assertEqual(len(results["scan_results"]), 2)


# ===========================================================================
# 3. Relaxed scan
# ===========================================================================


def _install_geometric(mol_eq):
    sys.modules.setdefault("pyscf.geomopt", types.ModuleType("pyscf.geomopt"))
    m = types.ModuleType("pyscf.geomopt.geometric_solver")
    m.optimize = MagicMock(return_value=mol_eq)
    # The worker calls kernel(), which also returns the convergence flag.
    m.kernel = MagicMock(return_value=(True, mol_eq))
    sys.modules["pyscf.geomopt.geometric_solver"] = m
    return m.kernel


def _make_mol_eq(coords=None, symbols=("H", "H")):
    mol_eq = MagicMock()
    mol_eq.natm = len(symbols)
    if coords is None:
        coords = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.8]])
    mol_eq.atom_coords.return_value = coords
    mol_eq.atom_symbol.side_effect = lambda i: symbols[i]
    return mol_eq


class _Conformer:
    """Positions that a fake RDKit transform can move or spoil."""

    def __init__(self, xyz):
        self.xyz = [types.SimpleNamespace(x=x, y=y, z=z) for x, y, z in xyz]

    def GetAtomPosition(self, i):
        return self.xyz[i]

    def SetAtomPosition(self, i, pos):
        self.xyz[i] = pos


class TestRigidScanThatCannotMove(unittest.TestCase):
    def _scan(self, kind, xyz, transforms):
        chem_mock, rw_mol, _conf = _make_rd_stub(n_atoms=len(xyz))
        rw_mol.GetConformer.return_value = _Conformer(xyz)
        rw_mol.GetNumAtoms.return_value = len(xyz)
        params = {
            "type": kind,
            "atoms": list(range(len(xyz))),
            "start": 100.0,
            "end": 120.0,
            "steps": 3,
        }
        return _run(
            _base_config("Rigid Scan", params), chem_mock=chem_mock, rdmt_mock=transforms
        )

    def test_angle_of_a_linear_molecule_names_the_atoms(self):
        """The message blamed a ring."""
        transforms = MagicMock()
        transforms.SetAngleDeg.side_effect = ValueError("bad angle")
        w, _results, _out = self._scan(
            "Angle", [(0, 0, -1.2), (0, 0, 0), (0, 0, 1.2)], transforms
        )
        message = w.error_signal.emit.call_args[0][0]
        self.assertIn("atoms 1, 2 and 3 lie on one line", message)
        self.assertNotIn("ring", message)
        w.result_signal.emit.assert_not_called()

    def test_nan_coordinates_do_not_reach_pyscf(self):
        """RDKit writes NaN for the dihedral of a linear H-C-C-H."""

        def spoil(conf, *_args):
            nan = float("nan")
            conf.SetAtomPosition(3, types.SimpleNamespace(x=nan, y=nan, z=nan))

        transforms = MagicMock()
        transforms.SetDihedralDeg.side_effect = spoil
        w, _results, _out = self._scan(
            "Dihedral", [(0, 0, -1.7), (0, 0, -0.6), (0, 0, 0.6), (0, 0, 1.7)], transforms
        )
        self.assertIn("lie on one line", w.error_signal.emit.call_args[0][0])
        atoms = [str(c.kwargs.get("atom")) for c in _mod.gto.M.call_args_list]
        self.assertFalse(any("nan" in a for a in atoms))

    def test_each_point_starts_from_the_input_geometry(self):
        """One refused point must not spoil the later ones."""
        seen = []

        def move(conf, *_args):
            seen.append(conf.GetAtomPosition(2).x)
            bad = float("nan") if len(seen) == 1 else 1.0
            conf.SetAtomPosition(2, types.SimpleNamespace(x=bad, y=1.0, z=0.0))

        transforms = MagicMock()
        transforms.SetAngleDeg.side_effect = move
        w, results, _out = self._scan("Angle", [(1, 0, 0), (0, 0, 0), (0.1, 1, 0)], transforms)
        self.assertEqual(seen, [0.1, 0.1, 0.1])
        self.assertEqual([r["step"] for r in results["scan_results"]], [2, 3])
        logs = " ".join(str(c) for c in w.log_signal.emit.call_args_list)
        self.assertIn("Rigid scan incomplete", logs)


class TestRelaxedPointScf(unittest.TestCase):
    """The final SCF of a relaxed point follows the state it was optimized on."""

    def _run_point(self, energies, e_opt):
        w = _make_worker(_base_config("Relaxed Scan", {}))
        mf = MagicMock()
        seeds = []

        def scf(mf_, _mol, _method, dm):
            seeds.append(dm)
            mf_.e_tot = energies[dm]

        w._scan_point_scf = scf
        w._relaxed_point_scf(mf, MagicMock(), "UHF", "previous", ("optimizer", e_opt))
        logs = " ".join(str(c) for c in w.log_signal.emit.call_args_list)
        return seeds, mf.e_tot, logs

    def test_seeded_from_this_points_optimizer(self):
        seeds, e_tot, logs = self._run_point({"optimizer": -1.0, "previous": -0.9}, -1.0)
        self.assertEqual((seeds, e_tot), (["optimizer"], -1.0))
        self.assertNotIn("WARNING", logs)

    def test_another_state_is_retried_then_reported(self):
        seeds, e_tot, logs = self._run_point({"optimizer": -0.95, "previous": -0.9}, -1.0)
        self.assertEqual(seeds, ["optimizer", "previous", "optimizer"])
        self.assertEqual(e_tot, -0.95)
        self.assertIn("another solution", logs)

    def test_scan_passes_the_optimizers_state(self):
        mol_eq = _make_mol_eq()
        _install_geometric(mol_eq)
        base = MagicMock()
        base.make_rdm1.return_value = np.eye(2)

        def kernel(_mf, constraints=None, callback=None):
            callback({"g_scanner": types.SimpleNamespace(base=base), "energy": -1.05})
            return True, mol_eq

        sys.modules["pyscf.geomopt.geometric_solver"].kernel = kernel
        params = {"type": "Dist", "atoms": [0, 1], "start": 0.7, "end": 0.9, "steps": 2}
        fake_mf = FakeMF()
        _run(_base_config("Relaxed Scan", params), fake_mf=fake_mf)
        np.testing.assert_array_equal(fake_mf.kernel_dm0[-1], np.eye(2))


class TestRelaxedScan(unittest.TestCase):
    def test_missing_geometric_emits_error(self):
        scan_params = {
            "type": "Dist",
            "atoms": [0, 1],
            "start": 0.7,
            "end": 0.9,
            "steps": 2,
        }
        w, _results, _out_dir = _run(
            _base_config("Relaxed Scan", scan_params),
            block_imports=["pyscf.geomopt.geometric_solver"],
        )
        w.error_signal.emit.assert_called_once()
        self.assertIn("geometric", w.error_signal.emit.call_args[0][0])
        # 5.1.0: a failure, not an empty result followed by "finished"
        w.finished_signal.emit.assert_not_called()
        w.result_signal.emit.assert_not_called()

    def test_dist_relaxed_scan_success(self):
        mol_eq = _make_mol_eq()
        _install_geometric(mol_eq)
        step_mf = MagicMock()
        step_mf.kernel.return_value = -1.2
        scf_mock = MagicMock()
        scf_mock.RHF.return_value = step_mf
        scf_mock.UHF.return_value = step_mf
        _mod.scf = scf_mock
        _mod.dft = MagicMock()

        scan_params = {
            "type": "Dist",
            "atoms": [0, 1],
            "start": 0.7,
            "end": 0.9,
            "steps": 2,
        }
        w, results, out_dir = _run(
            _base_config("Relaxed Scan", scan_params), fake_mf=FakeMF()
        )
        w.finished_signal.emit.assert_called_once()
        self.assertEqual(len(results["scan_results"]), 2)
        self.assertTrue(os.path.isfile(os.path.join(out_dir, "scan_results.csv")))
        self.assertTrue(os.path.isfile(os.path.join(out_dir, "scan_trajectory.xyz")))

    def test_angle_relaxed_scan_success(self):
        mol_eq = _make_mol_eq(
            coords=np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0]]),
            symbols=("H", "H", "H"),
        )
        _install_geometric(mol_eq)
        step_mf = MagicMock()
        step_mf.kernel.return_value = -1.2
        scf_mock = MagicMock()
        scf_mock.RHF.return_value = step_mf
        _mod.scf = scf_mock
        _mod.dft = MagicMock()

        scan_params = {
            "type": "Angle",
            "atoms": [0, 1, 2],
            "start": 90.0,
            "end": 100.0,
            "steps": 2,
        }
        w, results, _out_dir = _run(
            _base_config("Relaxed Scan", scan_params), fake_mf=FakeMF()
        )
        w.finished_signal.emit.assert_called_once()
        self.assertEqual(len(results["scan_results"]), 2)

    def test_dihedral_relaxed_scan_success(self):
        mol_eq = _make_mol_eq(
            coords=np.array(
                [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [2.0, 1.0, 0.0]]
            ),
            symbols=("H", "H", "H", "H"),
        )
        _install_geometric(mol_eq)
        step_mf = MagicMock()
        step_mf.kernel.return_value = -1.2
        scf_mock = MagicMock()
        scf_mock.RHF.return_value = step_mf
        _mod.scf = scf_mock
        _mod.dft = MagicMock()

        chem_mock = MagicMock()
        rdmt = MagicMock()
        rdmt.GetDihedralDeg.return_value = 25.0

        scan_params = {
            "type": "Dihedral",
            "atoms": [0, 1, 2, 3],
            "start": 0.0,
            "end": 30.0,
            "steps": 2,
        }
        w, results, _out_dir = _run(
            _base_config("Relaxed Scan", scan_params),
            fake_mf=FakeMF(),
            chem_mock=chem_mock,
            rdmt_mock=rdmt,
        )
        w.finished_signal.emit.assert_called_once()
        self.assertEqual(len(results["scan_results"]), 2)
        self.assertEqual(results["scan_results"][0]["value"], 25.0)

    def test_stop_before_start_emits_no_result(self):
        params = {"type": "Dist", "atoms": [0, 1], "start": .7, "end": .9, "steps": 5}
        w = _make_worker(_base_config("Relaxed Scan", params))
        w._stop_requested = True
        w.config["out_dir"] = tempfile.mkdtemp()
        w.run()
        w.result_signal.emit.assert_not_called()
        w.error_signal.emit.assert_not_called()

    def test_step_optimization_exception_breaks_loop(self):
        mol_eq = _make_mol_eq()
        geo_optimize = _install_geometric(mol_eq)
        geo_optimize.side_effect = RuntimeError("optimizer diverged")

        scan_params = {
            "type": "Dist",
            "atoms": [0, 1],
            "start": 0.7,
            "end": 0.9,
            "steps": 3,
        }
        w, _results, _out_dir = _run(
            _base_config("Relaxed Scan", scan_params), fake_mf=FakeMF()
        )
        # 5.1.0: no point at all is an error, not an empty profile plot
        w.finished_signal.emit.assert_not_called()
        w.error_signal.emit.assert_called_once()
        self.assertIn("no point", w.error_signal.emit.call_args[0][0])
        all_logs = " ".join(str(c) for c in w.log_signal.emit.call_args_list)
        self.assertIn("Optimization step 1 failed", all_logs)


# ===========================================================================
# 4. Every scan point gets its own, fully configured mf
# ===========================================================================


_DIST = {"type": "Dist", "atoms": [0, 1], "start": 0.7, "end": 0.9, "steps": 3}


class TestScanPointMF(unittest.TestCase):
    def test_rigid_points_use_fresh_configured_mf(self):
        chem_mock, _, _ = _make_rd_stub()
        fake_mf = FakeMF()
        _run(
            _base_config("Rigid Scan", _DIST, extra={"max_cycle": 77}),
            fake_mf=fake_mf,
            chem_mock=chem_mock,
        )
        # one build for the job + one per point, no shallow copies
        self.assertEqual(_mod.scf.RHF.call_count, 1 + 3)
        self.assertEqual(fake_mf.max_cycle, 77)

    def test_rigid_points_are_seeded_from_the_previous_point(self):
        chem_mock, _, _ = _make_rd_stub()
        fake_mf = FakeMF()
        _run(_base_config("Rigid Scan", _DIST), fake_mf=fake_mf, chem_mock=chem_mock)
        self.assertEqual(fake_mf.kernel_dm0, [None, "dm@1", "dm@2"])

    def test_relaxed_final_scf_resets_to_optimized_geometry(self):
        mol_eq = _make_mol_eq()
        _install_geometric(mol_eq)
        fake_mf = FakeMF()
        _run(_base_config("Relaxed Scan", _DIST), fake_mf=fake_mf)
        # the optimized geometry, rigidly aligned back onto the step's frame
        self.assertEqual(len(fake_mf.reset_with), 3)
        for m in fake_mf.reset_with:
            self.assertIn(m, (mol_eq, mol_eq.set_geom_.return_value))

    def test_open_shell_relaxed_scan_keeps_the_uhf_switch(self):
        mol_eq = _make_mol_eq()
        _install_geometric(mol_eq)
        _run(
            _base_config("Relaxed Scan", _DIST, extra={"spin": "2"}),
            fake_mf=FakeMF(),
        )
        self.assertEqual(_mod.scf.UHF.call_count, 1 + 3)
        _mod.scf.RHF.assert_not_called()

    def test_relaxed_csv_records_convergence(self):
        mol_eq = _make_mol_eq()
        _install_geometric(mol_eq)
        _, _, out_dir = _run(_base_config("Relaxed Scan", _DIST), fake_mf=FakeMF())
        with open(os.path.join(out_dir, "scan_results.csv")) as fh:
            lines = fh.read().splitlines()
        self.assertEqual(lines[0], "Step,Value,Energy,Converged")
        self.assertTrue(lines[1].endswith(",yes"))


if __name__ == "__main__":
    unittest.main()
