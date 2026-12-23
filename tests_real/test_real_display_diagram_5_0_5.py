"""Real-PySCF regressions for the 5.0.5 diagram / TDDFT display fixes."""
import json
import os
import types

import numpy as np
import pytest

pytest.importorskip("pyscf")
pytest.importorskip("PySide6.QtWidgets", exc_type=ImportError)  # or no libEGL

from conftest import XYZ_OH, atom_xyz, load_plugin_modules
from PySide6.QtCore import QEvent, QPointF, Qt
from PySide6.QtGui import QMouseEvent

N2 = "2\nn2\nN 0 0 0\nN 0 0 1.10"


def _dlg(r):
    from pyscf_calculator.energy_diag import EnergyDiagramDialog

    md = {"energies": r["mo_energy"], "occupations": r["mo_occ"], "type": r["scf_type"]}
    if r.get("mo_energy_ab"):
        md["energies_ab"] = r["mo_energy_ab"]
    d = EnergyDiagramDialog(md, None, result_dir=r["out_dir"])
    d.resize(450, 600)
    d.show()
    return d


def _click_all(d):
    got = []
    d.try_load_cube = lambda i, label, s="": got.append((i, label))
    for rect, *_ in d.hit_zones:
        c = QPointF(rect.center())
        d.mousePressEvent(
            QMouseEvent(
                QEvent.Type.MouseButtonPress, c, c, Qt.MouseButton.LeftButton,
                Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier,
            )
        )
    return got


def test_n2_degenerate_pi_levels_each_clickable(run_job):
    r = run_job(N2, method="RHF").results
    d = _dlg(r)
    d.grab()
    got = _click_all(d)
    assert [i for i, _l in got] == [z[1] for z in d.hit_zones]
    assert len({i for i, _l in got}) == len(d.hit_zones)
    d.close()


def test_rohf_somo_cube_name_matches_diagram(run_job, run_properties):
    r = run_job(XYZ_OH, method="ROHF", spin=2).results
    assert r["scf_type"] == "ROKS"
    d = _dlg(r)
    d.current_min, d.current_max = -1.0, 1.0
    d.grab()
    somo = [(idx, label) for _r, idx, label, _s in d.hit_zones if label == "SOMO"]
    assert {idx for idx, _l in somo} == {4}  # named SOMO in both columns
    assert len(somo) == 2
    d.close()

    res = run_properties(r["chkfile"], ["#4"], r["out_dir"])
    assert not res.errors
    names = [os.path.basename(f) for f in res.results["files"]]
    assert names == ["005_SOMO.cube"]

    # the diagram finds that cube again instead of asking to regenerate it
    loaded = []
    d = _dlg(r)
    d.parent = lambda: types.SimpleNamespace(load_file_by_path=loaded.append)
    d.try_load_cube(4, "SOMO", "")
    assert [os.path.basename(p) for p in loaded] == ["005_SOMO.cube"]
    d.close()


def test_tddft_rows_keep_convergence(qcore, tmp_path):
    worker, _ = load_plugin_modules()
    w = worker.PySCFWorker("1\nH\nH 0 0 0", {"out_dir": str(tmp_path)})
    td = types.SimpleNamespace(
        e_tot=np.array([-1.0, -0.9]), e=np.array([0.1, 0.2]),
        converged=np.array([True, False]),
        oscillator_strength=lambda: np.array([0.1, 0.2]),
    )
    rows = w._tddft_rows(td, -1.1)
    assert rows[0]["converged"] is True and rows[1]["converged"] is False


def test_tddft_convergence_survives_save_and_reload(run_job, load_result):
    res = run_job(XYZ_OH, method="UKS", spin=2, job_type="TDDFT", nstates=3, threads=1)
    rows = res.results["tddft_data"]
    assert all(isinstance(row["converged"], bool) for row in rows)
    out_dir = res.results["out_dir"]
    with open(os.path.join(out_dir, "tddft_results.json"), encoding="utf-8") as f:
        saved = json.load(f)["tddft_data"]
    assert [s["converged"] for s in saved] == [row["converged"] for row in rows]
    loaded = load_result(res.results["chkfile"]).results["tddft_data"]
    assert [s["converged"] for s in loaded] == [row["converged"] for row in rows]
    if not all(row["converged"] for row in rows):
        with open(os.path.join(out_dir, "tddft_results.txt"), encoding="utf-8") as f:
            assert "(not converged)" in f.read()


def test_uks_near_zero_roots_are_explained(run_job):
    # C atom 3P (UKS): rotations within the degenerate 2p shell give
    # ~0.01 eV roots, a degenerate ground state rather than an excitation
    res = run_job(atom_xyz("C"), method="UKS", spin=3, job_type="TDDFT", nstates=3, threads=1)
    rows = res.results["tddft_data"]
    near_zero = [r for r in rows if abs(r["excitation_energy_ev"]) < 0.05]
    assert near_zero
    assert all(r["wavelength_nm"] is None for r in near_zero)  # no 1e5 nm
    assert (
        "degenerate or unstable ground state; not a physical excitation" in res.log
    )
    assert "ground state is unstable (a lower-energy" not in res.log


def test_failed_tddft_is_reported_and_ground_state_kept(run_job, monkeypatch):
    # ROHF -> TDHF on a degenerate OH reference fails inside PySCF on some
    # machines (LinAlgError) and not on others, so make the failure certain:
    # the real TDHF object is built, then its solver raises the same error.
    import numpy as np
    from pyscf import tdscf

    real_tdhf = tdscf.TDHF

    def failing_tdhf(mf):
        td = real_tdhf(mf)

        def kernel(*args, **kwargs):
            raise np.linalg.LinAlgError("Eigenvalues did not converge")

        td.kernel = kernel
        return td

    monkeypatch.setattr(tdscf, "TDHF", failing_tdhf)
    res = run_job(XYZ_OH, method="ROHF", spin=2, job_type="TDDFT", nstates=3, threads=1)
    assert "TDDFT calculation failed" in res.log
    assert any("TDDFT calculation failed" in e for e in res.errors)
    assert res.finished
    assert res.results["mo_energy"] and res.results["scf_type"] == "ROKS"
    assert "tddft_data" not in res.results
    assert os.path.exists(res.results["chkfile"])
