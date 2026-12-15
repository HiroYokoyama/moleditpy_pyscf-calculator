"""Display regressions fixed in 5.0.5: orbital energy diagram and TDDFT table
(real Qt, synthetic data; no PySCF calculation)."""
import csv
import os
from types import SimpleNamespace

import numpy as np
import pytest

# N2-like RHF: two doubly degenerate pairs (pi at 4/5, pi* at 7/8)
N2 = {
    "type": "RHF",
    "energies": [-15.5, -15.4, -1.4, -0.75, -0.5712, -0.5712, -0.5389, 0.28, 0.28, 1.1],
    "occupations": [2, 2, 2, 2, 2, 2, 2, 0, 0, 0],
}

# O2-like ROKS with alpha/beta energies: degenerate SOMO pair (7, 8)
O2_ROKS = {
    "type": "ROKS",
    "energies": [-20.6, -20.6, -1.6, -1.0, -0.65, -0.55, -0.55, -0.20, -0.20, 0.9],
    "occupations": [2, 2, 2, 2, 2, 2, 2, 1, 1, 0],
    "energies_ab": [
        [-20.7, -20.7, -1.7, -1.1, -0.70, -0.60, -0.60, -0.1628, -0.1628, 0.85],
        [-20.5, -20.5, -1.5, -0.9, -0.36, -0.323, -0.323, 0.0397, 0.0397, 0.95],
    ],
}


def _diag(plugin, app, data, size=(450, 600), unit="eV"):
    dlg = plugin("energy_diag").EnergyDiagramDialog(data)
    dlg.unit_combo.setCurrentText(unit)
    dlg.resize(*size)
    dlg.show()
    app.processEvents()
    return dlg


def _texts(dlg):
    """Every drawText of one paint: (kind, x_left, x_right, text)."""
    from PySide6.QtCore import QRect
    from PySide6.QtGui import QPainter

    seen = []
    orig = QPainter.drawText

    def spy(painter, *a):
        text = a[-1]
        if isinstance(text, str):
            if isinstance(a[0], QRect):
                adv = painter.fontMetrics().horizontalAdvance(text)
                r = a[0]
                # right-aligned energies: the drawn text ends at r.right()
                seen.append(("rect", r.right() - adv, r.right(), text))
            elif len(a) == 3:
                adv = painter.fontMetrics().horizontalAdvance(text)
                seen.append(("pt", a[0], a[0] + adv, text))
            elif len(a) == 6:
                seen.append(("box", a[0], a[0] + a[2], text))
        return orig(painter, *a)

    QPainter.drawText = spy
    try:
        dlg.grab()
    finally:
        QPainter.drawText = orig
    return seen


def _click_every_zone(dlg):
    from PySide6.QtCore import QEvent, QPointF, Qt
    from PySide6.QtGui import QMouseEvent

    got = []
    dlg.try_load_cube = lambda i, label, s="": got.append((i, label, s))
    for rect, *_ in dlg.hit_zones:
        c = QPointF(rect.center())
        dlg.mousePressEvent(
            QMouseEvent(
                QEvent.Type.MouseButtonPress, c, c, Qt.MouseButton.LeftButton,
                Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier,
            )
        )
    return got


# --- 2: degenerate levels side by side, each clickable -----------------------


def test_degenerate_levels_side_by_side_each_clickable(plugin, app):
    dlg = _diag(plugin, app, N2)
    dlg.current_min, dlg.current_max = -0.7, 0.4
    dlg.grab()
    zones = {z[1]: z[0] for z in dlg.hit_zones}
    for a, b in ((4, 5), (7, 8)):
        assert zones[a].center().y() == zones[b].center().y()
        assert not zones[a].intersects(zones[b])  # side by side, not stacked
    got = _click_every_zone(dlg)
    assert sorted(i for i, *_ in got) == sorted(zones)
    labels = {i: label for i, label, _s in got}
    assert labels[4] == "HOMO-2" and labels[5] == "HOMO-1"
    assert labels[7] == "LUMO" and labels[8] == "LUMO+1"
    texts = [t for *_, t in _texts(dlg)]
    for name in ("HOMO-2", "HOMO-1", "LUMO", "LUMO+1"):
        assert name in texts  # each level keeps its own label
    dlg.close()


def test_degenerate_levels_two_columns_each_clickable(plugin, app):
    dlg = _diag(plugin, app, O2_ROKS)
    dlg.current_min, dlg.current_max = -0.75, 0.2
    dlg.grab()
    got = _click_every_zone(dlg)
    # a click on each zone reaches that zone's own orbital (alpha 7/8 and
    # beta 7/8 included), never a level drawn on top of it
    assert [i for i, *_ in got] == [z[1] for z in dlg.hit_zones]
    assert sum(1 for i, *_ in got if i in (7, 8)) == 4
    dlg.close()


# --- 3: tick / level decimals ------------------------------------------------


def test_zoomed_hartree_ticks_are_distinct(plugin, app):
    dlg = _diag(plugin, app, N2, unit="Hartree")
    dlg.current_min, dlg.current_max = -0.58, -0.56
    ticks = [t for kind, _l, _r, t in _texts(dlg) if kind == "box"]
    assert len(ticks) >= 3
    assert len(ticks) == len(set(ticks)), ticks
    dlg.close()


def test_tick_decimals_follow_step(plugin):
    dec = plugin("energy_diag").EnergyDiagramDialog._tick_decimals
    assert dec(2.0) == 2 and dec(0.05) == 2 and dec(0.01) == 2
    assert dec(0.005) == 3 and dec(0.002) == 3 and dec(0.001) == 3
    assert dec(0.0005) == 4


def test_hartree_level_energies_have_four_decimals(plugin, app):
    dlg = _diag(plugin, app, N2, unit="Hartree")
    dlg.current_min, dlg.current_max = -0.7, 0.4
    texts = [t for *_, t in _texts(dlg)]
    assert "-0.5712 Ha" in texts and "-0.5389 Ha" in texts
    dlg.unit_combo.setCurrentText("eV")
    texts = [t for *_, t in _texts(dlg)]
    assert any(t.endswith(" eV") and t.count(".") == 1 and len(t.split(".")[1]) == 5 for t in texts)
    dlg.close()


# --- 4: Save PNG without extension ------------------------------------------


def test_save_png_without_extension_appends_png(plugin, app, tmp_path, monkeypatch):
    mod = plugin("energy_diag")
    dlg = _diag(plugin, app, N2)
    target = tmp_path / "diagram"
    monkeypatch.setattr(mod.QFileDialog, "getSaveFileName", lambda *a, **k: (str(target), ""))
    errors = []
    monkeypatch.setattr(mod.QMessageBox, "critical", lambda *a, **k: errors.append(a))
    dlg.save_image()
    assert (tmp_path / "diagram.png").stat().st_size > 0
    assert not errors
    assert dlg.btn_save.isVisible()  # controls restored
    dlg.close()


def test_save_png_failure_is_reported(plugin, app, tmp_path, monkeypatch):
    mod = plugin("energy_diag")
    dlg = _diag(plugin, app, N2)
    target = tmp_path / "missing_dir" / "diagram.png"
    monkeypatch.setattr(mod.QFileDialog, "getSaveFileName", lambda *a, **k: (str(target), ""))
    errors = []
    monkeypatch.setattr(mod.QMessageBox, "critical", lambda *a, **k: errors.append(a))
    dlg.save_image()
    assert errors and not target.exists()
    assert dlg.btn_save.isVisible()
    dlg.close()


# --- 5: two-column layout without overlaps -----------------------------------


@pytest.mark.parametrize("data", [O2_ROKS, {
    "type": "UHF",
    "energies": [[-1.2, -0.62, -0.4134, -0.4134, 0.6865], [-1.1, -0.55, -0.4434, 0.2707, 0.7762]],
    "occupations": [[1, 1, 1, 1, 0], [1, 1, 1, 0, 0]],
}])
@pytest.mark.parametrize("unit", ["eV", "Hartree"])
def test_two_column_text_does_not_overlap(plugin, app, data, unit):
    dlg = _diag(plugin, app, data, unit=unit)
    dlg.current_min, dlg.current_max = -0.75, 0.9
    texts = _texts(dlg)
    ticks = [t for t in texts if t[0] == "box"]
    axis_x = max(r for _k, _l, r, _t in ticks) + 10  # tick boxes end 10 px left of it
    energies = [t for t in texts if t[0] == "rect" and t[3].endswith(("eV", "Ha"))]
    labels = [t for t in texts if t[0] == "pt" and t[3][:4] in ("HOMO", "LUMO", "SOMO")]
    assert energies and labels
    x_left = axis_x + 8
    mid = x_left + (dlg.width() - x_left - 10) / 2  # where the beta column starts
    alpha_e = [t for t in energies if t[1] < mid]
    beta_e = [t for t in energies if t[1] >= mid]
    alpha_l = [t for t in labels if t[1] < mid]
    assert alpha_e and beta_e and alpha_l
    assert min(t[1] for t in alpha_e) > axis_x  # nothing drawn over the axis
    assert max(t[2] for t in alpha_l) < min(t[1] for t in beta_e)
    dlg.close()


# --- 6: ROKS SOMO naming -----------------------------------------------------


def test_roks_somo_named_somo_in_both_columns_and_prompt(plugin, app):
    dlg = _diag(plugin, app, O2_ROKS)
    dlg.current_min, dlg.current_max = -0.75, 0.2
    dlg.grab()
    by_col = {}
    for rect, idx, label, _s in dlg.hit_zones:
        by_col.setdefault(idx, []).append(label)
    assert by_col[8] == ["SOMO", "SOMO"]  # alpha and beta column alike
    assert by_col[7] == ["SOMO-1", "SOMO-1"]
    # doubly occupied below the SOMOs count from the highest of them
    assert by_col[6] == ["HOMO", "HOMO"]
    got = _click_every_zone(dlg)
    assert ("SOMO" in {label for i, label, _s in got if i == 8})
    dlg.close()


def test_single_column_rohf_somo(plugin, app):
    data = {"type": "ROKS", "energies": [-1.0, -0.3, -0.2, 0.3], "occupations": [2, 2, 1, 0]}
    dlg = _diag(plugin, app, data)
    dlg.current_min, dlg.current_max = -1.2, 0.5
    dlg.grab()
    labels = {z[1]: z[2] for z in dlg.hit_zones}
    assert labels == {0: "HOMO-1", 1: "HOMO", 2: "SOMO", 3: "LUMO"}
    dlg.close()


def test_property_worker_names_somo_like_the_diagram(plugin):
    rl = plugin("worker").PropertyWorker.relative_label
    occ = np.array([2, 2, 2, 1, 1, 0], dtype=float)
    assert rl(4, 4, 5, occ) == "SOMO"
    assert rl(3, 4, 5, occ) == "SOMO-1"
    assert rl(2, 4, 5, occ) == "HOMO"
    assert rl(1, 4, 5, occ) == "HOMO-1"
    assert rl(5, 4, 5, occ) == "LUMO"
    # closed shell / UHF channel: unchanged
    assert rl(4, 4, 5, np.array([2, 2, 2, 2, 2, 0.0])) == "HOMO"
    assert rl(4, 4, 5) == "HOMO"


# --- 1: TDDFT convergence flags ---------------------------------------------


def _rows(plugin, conv):
    w = plugin("worker").PySCFWorker("1\nH\nH 0 0 0", {})
    logs = []
    w._log = logs.append
    td = SimpleNamespace(
        e_tot=np.array([-1.0, -0.9]),
        e=np.array([0.1, 0.2]),
        converged=conv,
        oscillator_strength=lambda: np.array([0.1, 0.2]),
    )
    return w._tddft_rows(td, -1.1), "".join(logs)


def test_tddft_rows_keep_per_state_convergence(plugin):
    rows, log = _rows(plugin, np.array([True, False]))
    assert rows[0]["converged"] is True and rows[1]["converged"] is False
    assert "unconverged: 2" in log
    rows, _ = _rows(plugin, None)
    assert all(r["converged"] is True for r in rows)


def test_tddft_near_zero_root_is_flagged(plugin):
    w = plugin("worker").PySCFWorker("1\nH\nH 0 0 0", {})
    logs = []
    w._log = logs.append
    td = SimpleNamespace(
        e_tot=np.array([-1.0, -0.9]),
        e=np.array([0.01 / 27.2114, 0.2]),  # 0.01 eV: degenerate ground state
        converged=np.array([True, True]),
        oscillator_strength=lambda: np.array([0.0, 0.2]),
    )
    rows = w._tddft_rows(td, -1.0)
    assert rows[0]["wavelength_nm"] is None
    assert rows[1]["wavelength_nm"] > 0
    log = "".join(logs)
    assert "zero or near-zero excitation energy" in log
    assert "degenerate or unstable ground state; not a physical excitation" in log


def _cell(table, row, col):
    return table.table.item(row, col)


def test_tddft_table_marks_unconverged_state(plugin, app):
    rows = [
        {"state": 1, "excitation_energy_ev": 5.0, "wavelength_nm": 248.0,
         "oscillator_strength": 0.1, "energy_total": -1.0, "converged": True},
        {"state": 2, "excitation_energy_ev": 6.0, "wavelength_nm": 206.6,
         "oscillator_strength": 0.2, "energy_total": -0.9, "converged": False},
    ]
    t = plugin("tddft_table").TddftTable(None, rows)
    headers = [t.table.horizontalHeaderItem(c).text() for c in range(t.table.columnCount())]
    assert "Converged" in headers
    col = headers.index("Converged")
    assert _cell(t, 0, col).text() == "Yes"
    assert _cell(t, 1, col).text() == "NO"
    assert "*" in _cell(t, 1, 0).text() and "*" not in _cell(t, 0, 0).text()
    assert "not converge" in _cell(t, 1, 1).toolTip()
    assert _cell(t, 0, 1).toolTip() == ""
    t.close()


def test_tddft_table_old_rows_without_flag(plugin, app, tmp_path, monkeypatch):
    mod = plugin("tddft_table")
    rows = [{"state": 1, "excitation_energy_ev": 5.0, "wavelength_nm": 248.0,
             "oscillator_strength": 0.1, "energy_total": -1.0}]
    t = mod.TddftTable(None, rows)
    assert _cell(t, 0, 5).text() == "-"
    assert _cell(t, 0, 0).text() == "1"
    out = tmp_path / "t.csv"
    monkeypatch.setattr(mod.QFileDialog, "getSaveFileName", lambda *a, **k: (str(out), ""))
    monkeypatch.setattr(mod.QMessageBox, "information", lambda *a, **k: None)
    t.save_csv()
    with open(out, newline="") as f:
        got = list(csv.DictReader(f))
    assert got[0]["converged"] == "" and got[0]["state"] == "1"
    t.close()


def test_tddft_csv_keeps_convergence(plugin, app, tmp_path, monkeypatch):
    mod = plugin("tddft_table")
    rows = [{"state": 1, "excitation_energy_ev": 5.0, "wavelength_nm": None,
             "oscillator_strength": 0.1, "energy_total": -1.0, "converged": False}]
    t = mod.TddftTable(None, rows)
    out = tmp_path / "t.csv"
    monkeypatch.setattr(mod.QFileDialog, "getSaveFileName", lambda *a, **k: (str(out), ""))
    errors = []
    monkeypatch.setattr(mod.QMessageBox, "information", lambda *a, **k: None)
    monkeypatch.setattr(mod.QMessageBox, "critical", lambda *a, **k: errors.append(a))
    t.save_csv()
    assert not errors and os.path.exists(out)
    with open(out, newline="") as f:
        got = list(csv.DictReader(f))
    assert got[0]["converged"] == "False"
    t.close()
