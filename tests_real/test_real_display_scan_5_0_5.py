"""Scan jobs that cannot produce a profile must end as failures (5.0.5)."""

import os

import pytest

pytest.importorskip("pyscf")
pytest.importorskip("rdkit")
pytest.importorskip("PySide6.QtCore")

from conftest import XYZ_H2, load_plugin_modules

_DIST = {"type": "Dist", "atoms": [0, 1], "start": 0.6, "end": 1.0, "steps": 3}


def _job_dirs(tmp_path):
    return [p for p in tmp_path.iterdir() if p.is_dir() and p.name.startswith("job_")]


def test_relaxed_scan_with_no_point_is_an_error(run_job, tmp_path, monkeypatch):
    gs = pytest.importorskip("pyscf.geomopt.geometric_solver")

    def boom(*a, **k):
        raise RuntimeError("geomeTRIC failed (simulated)")

    monkeypatch.setattr(gs, "kernel", boom)
    res = run_job(XYZ_H2, job_type="Relaxed Surface Scan", scan_params=dict(_DIST))
    assert res.errors and "no point" in res.errors[0]
    assert "geomeTRIC failed (simulated)" in res.errors[0]
    assert not res.finished
    assert res.results is None  # no empty profile plot


def test_relaxed_scan_that_stops_early_warns(run_job, monkeypatch):
    gs = pytest.importorskip("pyscf.geomopt.geometric_solver")
    pytest.importorskip("geometric")
    real = gs.kernel
    calls = []

    def second_fails(*a, **k):
        calls.append(1)
        if len(calls) == 2:
            raise RuntimeError("diverged (simulated)")
        return real(*a, **k)

    monkeypatch.setattr(gs, "kernel", second_fails)
    res = run_job(XYZ_H2, job_type="Relaxed Surface Scan", scan_params=dict(_DIST))
    assert not res.errors, res.errors
    assert res.finished
    assert len(res.results["scan_results"]) == 1
    assert "WARNING: Relaxed scan incomplete: only 1 of 3" in res.log
    assert "diverged (simulated)" in res.log


def test_relaxed_scan_without_geometric_fails_without_scan_info(
    run_job, tmp_path, monkeypatch
):
    import builtins

    real_import = builtins.__import__

    def no_geometric(name, *a, **k):
        if name == "pyscf.geomopt.geometric_solver":
            raise ImportError("no geomeTRIC (simulated)")
        return real_import(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", no_geometric)
    res = run_job(XYZ_H2, job_type="Relaxed Surface Scan", scan_params=dict(_DIST))
    assert res.errors and "geometric" in res.errors[0]
    assert not res.finished and res.results is None
    (job,) = _job_dirs(tmp_path)
    assert not os.path.exists(job / "scan_info.json")


def test_rigid_scan_without_rdkit_molecule_fails(run_job, tmp_path, monkeypatch):
    _, utils = load_plugin_modules()
    monkeypatch.setattr(utils, "mol_from_xyz_block", lambda *_a, **_k: None)
    res = run_job(XYZ_H2, job_type="Rigid Surface Scan", scan_params=dict(_DIST))
    assert res.errors and "Failed to create RDKit molecule" in res.errors[0]
    assert not res.finished and res.results is None
    (job,) = _job_dirs(tmp_path)
    assert not os.path.exists(job / "scan_info.json")
