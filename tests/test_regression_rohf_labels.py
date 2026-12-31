"""Restricted open shell: doubly occupied orbitals below the SOMOs are named
from the highest of them (SOMO, SOMO-1, HOMO, HOMO-1, ...)."""

import numpy as np
import pytest
from audit_helpers import load_module


@pytest.fixture
def worker(monkeypatch):
    return load_module(monkeypatch, "worker")


def test_cube_label_of_doubly_occupied_orbitals_below_somos(worker):
    rl = worker.PropertyWorker.relative_label
    occ = np.array([2, 2, 2, 1, 1, 0], dtype=float)
    assert [rl(i, 4, 5, occ) for i in range(6)] == [
        "HOMO-2", "HOMO-1", "HOMO", "SOMO-1", "SOMO", "LUMO",
    ]


def test_closed_shell_and_uhf_labels_unchanged(worker):
    rl = worker.PropertyWorker.relative_label
    assert rl(2, 4, 5, np.array([2, 2, 2, 2, 2, 0.0])) == "HOMO-2"
    assert rl(2, 4, 5) == "HOMO-2"


def test_non_aufbau_hole_homo_lumo_and_labels(worker):
    pw = worker.PropertyWorker
    occ = np.array([2.0, 0.0, 2.0, 1.0, 0.0])
    homo_idx, lumo_idx = pw._find_homo_lumo_1d(occ)
    assert (homo_idx, lumo_idx) == (3, 1)
    assert [pw.relative_label(i, homo_idx, lumo_idx, occ) for i in range(5)] == [
        "HOMO-1",
        "LUMO",
        "HOMO",
        "SOMO",
        "LUMO+1",
    ]
