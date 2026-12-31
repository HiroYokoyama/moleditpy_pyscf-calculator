"""What a job leaves behind: the host's logging as it was, a folder that says
how the job ended, and a pyscf.out that also covers a Stop."""
import functools
import json
import logging
import os

import pytest

pytest.importorskip("pyscf")
pytest.importorskip("rdkit")
pytest.importorskip("geometric")
pytest.importorskip("PySide6.QtCore")

from conftest import (
    XYZ_H2,
    XYZ_H2O,
    JobResult,
    _collect,
    base_config,
    load_plugin_modules,
)

STRETCHED_H2O = XYZ_H2O.replace("0.755453", "0.900000")


def _status(folder):
    with open(os.path.join(folder, "job_status.json"), encoding="utf-8") as fh:
        return json.load(fh)


def _run_and_stop(tmp_path, xyz, stop_when, **config):
    """Run a job and stop it, as the Stop button does, once stop_when(log)."""
    worker_mod, _ = load_plugin_modules()
    res = JobResult()
    worker = worker_mod.PySCFWorker(xyz, base_config(tmp_path, **config))
    _collect(worker, res)

    def watch(_text):
        if not worker._stop_requested and stop_when(res.log):
            worker._stop_requested = True
            worker._stream.close()

    worker.log_signal.connect(watch)
    worker.run()
    assert worker._stop_requested and res.results is None and not res.errors
    return worker.out_dir


def test_host_logging_survives_an_optimization(run_job, tmp_path):
    """geomeTRIC's fileConfig replaces the root handlers and closes them."""
    root = logging.getLogger()
    log = tmp_path / "host.log"
    handler = logging.FileHandler(log, encoding="utf-8")
    level, disabled = root.level, logging.getLogger("host.module").disabled
    root.addHandler(handler)
    root.setLevel(logging.WARNING)
    before = root.handlers[:]
    try:
        res = run_job(
            XYZ_H2, job_type="Geometry Optimization", out_dir=str(tmp_path / "jobs")
        )
        assert res.results and not res.errors
        assert "geomeTRIC started" in res.log  # its output is still captured
        assert root.handlers == before
        assert root.level == logging.WARNING
        assert logging.getLogger("host.module").disabled == disabled
        logging.getLogger("host.module").warning("after the job")
        assert "after the job" in log.read_text(encoding="utf-8")
    finally:
        root.removeHandler(handler)
        handler.close()
        root.setLevel(level)


def test_stopped_optimization_folder_says_so(tmp_path, load_result):
    folder = _run_and_stop(
        tmp_path,
        STRETCHED_H2O,
        lambda log: "Step    1" in log,  # geomeTRIC's second geometry
        job_type="Geometry Optimization",
    )
    assert _status(folder) == {"status": "stopped"}
    loaded = load_result(os.path.join(folder, "pyscf.chk"))
    assert loaded.results["job_status"] == {"status": "stopped"}
    # the checkpoint holds an intermediate geometry, still loadable
    ys = [float(ln.split()[2]) for ln in loaded.results["loaded_xyz"].splitlines()[2:]]
    assert abs(ys[1] - 0.900000) > 1e-3


@pytest.mark.parametrize("maxsteps, converged", [(1, False), (100, True)])
def test_folder_records_optimization_convergence(
    run_job, load_result, monkeypatch, maxsteps, converged
):
    from pyscf.geomopt import geometric_solver

    monkeypatch.setattr(
        geometric_solver,
        "kernel",
        functools.partial(geometric_solver.kernel, maxsteps=maxsteps),
    )
    res = run_job(STRETCHED_H2O, job_type="Geometry Optimization")
    # 5.1.8 records scf_converged alongside opt_converged so unconverged final
    # SCFs are not reloaded as clean completions.
    expected = {
        "status": "completed",
        "scf_converged": True,
        "opt_converged": converged,
    }
    assert res.results["opt_converged"] is converged
    assert _status(res.results["out_dir"]) == expected
    assert load_result(res.results["chkfile"]).results["job_status"] == expected


def test_failed_job_and_plain_job_status(run_job, tmp_path):
    res = run_job(XYZ_H2O, spin=2)  # impossible multiplicity
    assert res.errors
    assert _status(tmp_path / "job_1") == {"status": "failed"}
    res = run_job(XYZ_H2)
    assert _status(res.results["out_dir"]) == {
        "status": "completed",
        "scf_converged": True,
    }


def test_stop_during_a_scan_is_recorded(tmp_path):
    params = {"type": "Dist", "atoms": [0, 1], "start": 0.6, "end": 1.0, "steps": 8}
    folder = _run_and_stop(
        tmp_path,
        XYZ_H2,
        lambda log: "Step 3/8" in log,
        job_type="Rigid Surface Scan",
        scan_params=params,
    )
    assert _status(folder) == {"status": "stopped"}
    with open(os.path.join(folder, "pyscf.out"), encoding="utf-8") as fh:
        out = fh.read()
    assert "stopped" in out and "Scan results saved to" in out


def test_scan_with_missing_points_is_recorded(run_job, monkeypatch):
    worker, _ = load_plugin_modules()
    real = worker.PySCFWorker._scan_point_scf
    calls = []

    def fails_at_point_2(self, *args):
        calls.append(1)
        if len(calls) == 2:
            raise RuntimeError("no SCF here")
        return real(self, *args)

    monkeypatch.setattr(worker.PySCFWorker, "_scan_point_scf", fails_at_point_2)
    params = {"type": "Dist", "atoms": [0, 1], "start": 0.6, "end": 1.0, "steps": 3}
    res = run_job(XYZ_H2, job_type="Rigid Surface Scan", scan_params=params)
    assert len(res.results["scan_results"]) == 1
    # 5.1.8 records all_converged (whether every recorded point converged).
    assert _status(res.results["out_dir"]) == {
        "status": "incomplete",
        "all_converged": True,
    }


def test_has_atoms_of_xyz():
    from rdkit import Chem

    _, utils = load_plugin_modules()
    water = utils.mol_from_xyz_block(XYZ_H2O)
    assert utils.has_atoms_of_xyz(water, STRETCHED_H2O)  # coordinates may differ
    assert not utils.has_atoms_of_xyz(water, XYZ_H2)
    assert not utils.has_atoms_of_xyz(Chem.RenumberAtoms(water, [1, 0, 2]), XYZ_H2O)
    assert not utils.has_atoms_of_xyz(None, XYZ_H2O)
