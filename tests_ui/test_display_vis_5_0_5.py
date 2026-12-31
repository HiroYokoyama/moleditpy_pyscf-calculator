"""Visualization tab display fixes (5.0.5): result loading, history,
analysis items, cube selection, frequency window, thermochemistry table
and ESP mapping, on real Qt widgets (offscreen)."""

import csv
import time
import types

import numpy as np
import pytest
from conftest import pump_until

pv = pytest.importorskip("pyvista")

XYZ_EDITED = "2\nedited\nH 0 0 0\nH 0 0 .80\n"
XYZ_RESULT = "3\nresult\nO 0 0 0.117\nH 0 0.757 -0.469\nH 0 -0.757 -0.469\n"


# ---------------------------------------------------------------- helpers
def _fake_load_worker(plugin, results):
    """A LoadWorker stand-in emitting results[chk] (a dict, or a str for an
    error) from a real QThread, through the tab's queued connections."""
    from PySide6.QtCore import QThread, Signal

    real = plugin("worker").LoadWorker

    class FakeLoadWorker(QThread):
        finished_signal = Signal(dict)
        error_signal = Signal(str)
        _load_scan_csv = staticmethod(real._load_scan_csv)
        load_scan_type = staticmethod(real.load_scan_type)

        def __init__(self, chkfile):
            super().__init__()
            self.chkfile = chkfile
            self._stop_requested = False

        def run(self):
            res = results[self.chkfile]
            if isinstance(res, str):
                self.error_signal.emit(res)
            else:
                self.finished_signal.emit(dict(res, chkfile=self.chkfile))

    return FakeLoadWorker


def _result_dir(tmp_path, name, job_type="Energy"):
    d = tmp_path / name
    d.mkdir()
    (d / "pyscf.chk").write_bytes(b"chk")
    (d / "pyscf_input.py").write_text(
        f"# PySCF Input\n# Plugin Version: test\n# Job Type: {job_type}\n",
        encoding="utf-8",
    )
    return d


def _rhf_result(xyz=XYZ_RESULT):
    return {
        "mo_energy": [-1.0, -0.5, 0.3, 0.6],
        "mo_occ": [2.0, 2.0, 0.0, 0.0],
        "scf_type": "RHF",
        "loaded_xyz": xyz,
    }


def _settle(app, tab, seconds=0.4):
    pump_until(app, lambda: tab.load_worker is None, 10)
    end = time.monotonic() + seconds  # the deferred geometry update / tab switch
    while time.monotonic() < end:
        app.processEvents()
        time.sleep(0.005)


@pytest.fixture
def loader(plugin, monkeypatch):
    results = {}
    monkeypatch.setattr(
        plugin("vis_tab"), "LoadWorker", _fake_load_worker(plugin, results)
    )
    return results


def _write_cube(path, func, n=21, origin=-4.0, step=0.4, datasets=None):
    """Gaussian cube (Bohr) of func(x, y, z) on an n^3 grid; with datasets
    (a list of (id, func)), a multi-dataset cube instead."""
    axis = origin + step * np.arange(n)
    x, y, z = np.meshgrid(axis, axis, axis, indexing="ij")
    funcs = [f for _, f in datasets] if datasets else [func]
    values = np.stack([f(x, y, z) for f in funcs], axis=-1)
    natoms = -1 if datasets else 1
    lines = ["synthetic", "cube"]
    lines.append(f"{natoms:5d} {origin:12.6f} {origin:12.6f} {origin:12.6f}")
    for vec in ((step, 0, 0), (0, step, 0), (0, 0, step)):
        lines.append(f"{n:5d} {vec[0]:12.6f} {vec[1]:12.6f} {vec[2]:12.6f}")
    lines.append("    8    8.000000    0.000000    0.000000    0.000000")
    if datasets:
        lines.append(f"{len(datasets)} " + " ".join(str(i) for i, _ in datasets))
    flat = values.reshape(-1)  # x slowest, z, then dataset fastest
    for s in range(0, len(flat), 6):
        lines.append(" ".join(f"{v:13.5E}" for v in flat[s : s + 6]))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _density(x, y, z):
    return np.exp(-(x**2 + y**2 + z**2))


def _esp(x, y, z):
    # mostly positive, negative lobe along -z: an asymmetric range
    return 0.08 * np.exp(-0.1 * (x**2 + y**2 + z**2)) - 0.08 * (z < -1.0)


@pytest.fixture
def plotter(context):
    p = pv.Plotter(off_screen=True)
    context.get_main_window().view_3d_manager = types.SimpleNamespace(plotter=p)
    yield p
    p.close()


def _add_files(tab, paths):
    from PySide6.QtWidgets import QListWidgetItem

    items = []
    for path in paths:
        item = QListWidgetItem(path.name)
        item.setToolTip(str(path))
        tab.file_list.addItem(item)
        items.append(item)
    return items


def _items(tab):
    from PySide6.QtCore import Qt

    out = []
    for i in range(tab.orb_list.count()):
        it = tab.orb_list.item(i)
        out.append(
            (
                it.text(),
                it.data(Qt.ItemDataRole.UserRole),
                bool(it.flags() & Qt.ItemFlag.ItemIsEnabled),
            )
        )
    return out


# ------------------------------------------------- 1. editor geometry
def test_single_point_finish_keeps_the_edited_structure(
    dialog, app, context, tmp_path, loader
):
    from rdkit import Chem

    d = _result_dir(tmp_path, "sp")
    loader[str(d / "pyscf.chk")] = _rhf_result()
    edited = Chem.MolFromXYZBlock(XYZ_EDITED)
    context.current_molecule = edited
    tab = dialog.vis_tab
    tab.on_calculation_finished({"out_dir": str(d)})  # no optimized_xyz
    _settle(app, tab)
    assert tab.chkfile_path == str(d / "pyscf.chk")
    assert context.current_molecule is edited
    assert not tab.btn_load_geom.isEnabled()


def test_optimization_finish_loads_the_optimized_structure(
    dialog, app, context, tmp_path, loader
):
    from rdkit import Chem

    d = _result_dir(tmp_path, "opt", "Geometry Optimization")
    loader[str(d / "pyscf.chk")] = _rhf_result()
    edited = Chem.MolFromXYZBlock(XYZ_RESULT.replace("0.757", "0.800"))
    context.current_molecule = edited
    tab = dialog.vis_tab
    tab.on_calculation_finished({"out_dir": str(d), "optimized_xyz": XYZ_RESULT})
    _settle(app, tab)
    assert context.current_molecule is not edited
    y = context.current_molecule.GetConformer().GetAtomPosition(1).y
    assert abs(y - 0.757) < 1e-6
    assert tab.btn_load_geom.isEnabled()
    assert "optimized from" in tab.lbl_struct_source.text()


def test_manual_load_shows_structure_but_offers_optimized_only_for_opt(
    dialog, app, context, tmp_path, loader
):
    from rdkit import Chem

    sp = _result_dir(tmp_path, "sp")
    opt = _result_dir(tmp_path, "opt", "Optimization + Frequency")
    for d in (sp, opt):
        loader[str(d / "pyscf.chk")] = _rhf_result()
    tab = dialog.vis_tab
    edited = Chem.MolFromXYZBlock(XYZ_EDITED)
    context.current_molecule = edited
    tab.load_result_folder(str(sp))  # explicit manual load
    _settle(app, tab)
    assert context.current_molecule is not edited  # the user asked for it
    assert not tab.btn_load_geom.isEnabled()
    tab.load_result_folder(str(opt), update_structure=False)  # project reopen
    _settle(app, tab)
    assert tab.btn_load_geom.isEnabled()


# ------------------------------------------------- 2./3./4. path & history
def test_failed_load_keeps_display_and_history_on_the_loaded_result(
    dialog, app, tmp_path, loader, monkeypatch
):
    from PySide6.QtWidgets import QMessageBox

    monkeypatch.setattr(QMessageBox, "critical", lambda *a, **k: None)
    a = _result_dir(tmp_path, "a")
    b = _result_dir(tmp_path, "b")
    loader[str(a / "pyscf.chk")] = _rhf_result()
    loader[str(b / "pyscf.chk")] = "corrupt checkpoint"
    tab = dialog.vis_tab
    tab.load_result_folder(str(a), update_structure=False)
    _settle(app, tab)
    tab.load_result_folder(str(b), update_structure=False)
    _settle(app, tab)
    assert tab.result_path_display.text() == str(a)
    assert tab.chkfile_path == str(a / "pyscf.chk")
    assert str(b) not in dialog.calc_history


def test_scan_finish_leaves_display_on_the_analysed_result(
    dialog, app, tmp_path, loader
):
    a = _result_dir(tmp_path, "a")
    loader[str(a / "pyscf.chk")] = _rhf_result()
    scan = tmp_path / "scan"
    scan.mkdir()
    (scan / "scan_results.csv").write_text(
        "Step,Value,Energy,Converged\n1,.7,-1,yes\n2,.9,-.9,yes", encoding="utf-8"
    )
    (scan / "scan_trajectory.xyz").write_text(
        "2\nfirst\nH 0 0 0\nH 0 0 .7\n2\nsecond\nH 0 0 0\nH 0 0 .9", encoding="utf-8"
    )
    tab = dialog.vis_tab
    tab.load_result_folder(str(a), update_structure=False)
    _settle(app, tab)
    tab.on_calculation_finished({"out_dir": str(scan)})
    _settle(app, tab, 0.1)
    try:
        assert tab.result_path_display.text() == str(a)
        assert tab.chkfile_path == str(a / "pyscf.chk")
        assert dialog.calc_history[-1] == str(scan)
    finally:
        if getattr(tab, "scan_dlg", None):
            tab.scan_dlg.close()


def test_reloaded_folder_becomes_the_newest_history_entry(
    dialog, app, tmp_path, loader
):
    a = _result_dir(tmp_path, "a")
    b = _result_dir(tmp_path, "b")
    for d in (a, b):
        loader[str(d / "pyscf.chk")] = _rhf_result()
    tab = dialog.vis_tab
    for d in (a, b, a):
        tab.load_result_folder(str(d), update_structure=False)
        _settle(app, tab, 0.05)
    assert dialog.calc_history == [str(b), str(a)]
    assert dialog.settings["calc_history"][-1] == str(a)  # what reopen loads


def test_history_is_capped_at_ten(dialog):
    tab = dialog.vis_tab
    dialog.calc_history = [f"/r{i}" for i in range(10)]
    tab._add_to_history("/r0")
    assert dialog.calc_history[-1] == "/r0" and len(dialog.calc_history) == 10
    tab._add_to_history("/new")
    assert len(dialog.calc_history) == 10
    assert dialog.calc_history[0] == "/r2" and dialog.calc_history[-1] == "/new"


# ------------------------------------------------- 5./6. analysis items
def test_uhf_orbital_items_greyed_per_spin(dialog):
    tab = dialog.vis_tab
    tab.mo_data = {
        "type": "UHF",
        "energies": [[-1, -0.8, -0.6, -0.4, -0.2, 0.1, 0.3]] * 2,
        "occupations": [[1, 1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 0, 0, 0]],
    }
    tab.populate_analysis_options()
    tab.disable_existing_analysis_items(
        ["/d/005a_HOMO.cube", "/d/006b_LUMO+1.cube", "/d/006a_LUMO.cube"]
    )
    state = {data: enabled for _, data, enabled in _items(tab)}
    assert state["MO 5_HOMO_A"] is False
    assert state["LUMO_A"] is False
    assert state["LUMO+1_B"] is False
    # the other spin's orbitals with the same label stay available
    assert state["LUMO_B"] is True
    assert state["LUMO+1_A"] is True
    assert state["MO 4_HOMO_B"] is True


def test_somo_cube_greys_the_somo_item(dialog):
    tab = dialog.vis_tab
    tab.mo_data = {
        "type": "ROKS",
        "energies": [-1, -0.8, -0.6, -0.4, -0.2, 0.1, 0.3],
        "occupations": [2, 2, 2, 1, 1, 0, 0],
    }
    tab.populate_analysis_options()
    tab.disable_existing_analysis_items(
        ["/d/005_SOMO.cube", "/d/004_SOMO-1.cube", "/d/006_LUMO.cube"]
    )
    state = {data: enabled for _, data, enabled in _items(tab)}
    assert state["MO 5_HOMO"] is False
    assert state["MO 4_HOMO-1"] is False
    assert state["LUMO"] is False
    assert state["MO 3_HOMO-2"] is True


def test_roks_items_have_distinct_somo_labels_and_capped_lumos(dialog):
    tab = dialog.vis_tab
    tab.mo_data = {
        "type": "ROKS",
        "energies": [-1, -0.8, -0.6, -0.4, -0.2, 0.1, 0.3],
        "occupations": [2, 2, 2, 1, 1, 0, 0],
    }
    tab.populate_analysis_options()
    texts = [t for t, _, _ in _items(tab)]
    assert texts.count("SOMO") == 1
    assert "SOMO-1" in texts
    # doubly occupied below the SOMOs: HOMO, HOMO-1, ... from the highest
    assert [t for t in texts if t.startswith("HOMO")] == ["HOMO", "HOMO-1", "HOMO-2"]
    assert [t for t in texts if t.startswith("LUMO")] == ["LUMO+1", "LUMO"]


def test_uhf_h_atom_offers_no_alpha_lumo(dialog):
    tab = dialog.vis_tab
    tab.mo_data = {
        "type": "UHF",
        "energies": [[-0.47], [0.2]],
        "occupations": [[1], [0]],
    }
    tab.populate_analysis_options()
    tasks = [d for _, d, _ in _items(tab)]
    assert not any(t.startswith("LUMO") and t.endswith("_A") for t in tasks)
    assert [t for t in tasks if t.startswith("LUMO")] == ["LUMO_B"]


# ------------------------------------------------- 7. one load per selection
def test_click_loads_a_cube_once_and_reclick_keeps_isovalue(
    dialog, app, tmp_path, plotter, plugin, monkeypatch
):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    tab = dialog.vis_tab
    a = _write_cube(tmp_path / "005_HOMO.cube", lambda x, y, z: z * _density(x, y, z))
    b = _write_cube(tmp_path / "006_LUMO.cube", lambda x, y, z: x * _density(x, y, z))
    _, item_b = _add_files(tab, [a, b])
    calls = []
    cls = plugin("vis").CubeVisualizer
    real = cls.load_file
    monkeypatch.setattr(
        cls, "load_file", lambda self, f: (calls.append(f), real(self, f))[1]
    )
    dialog.show()
    tab.show()
    app.processEvents()
    QTest.mouseClick(
        tab.file_list.viewport(),
        Qt.MouseButton.LeftButton,
        pos=tab.file_list.visualItemRect(item_b).center(),
    )
    app.processEvents()
    assert calls == [str(b)]
    tab.iso_spin.setValue(0.0123)
    QTest.mouseClick(
        tab.file_list.viewport(),
        Qt.MouseButton.LeftButton,
        pos=tab.file_list.visualItemRect(item_b).center(),
    )
    app.processEvents()
    assert calls == [str(b)]
    assert tab.iso_spin.value() == pytest.approx(0.0123)
    # a re-click redraws what was cleared, at the user's isovalue
    tab.clear_3d_actors()
    tab.file_list.itemClicked.emit(item_b)
    assert "pyscf_iso_p" in plotter.actors
    assert calls == [str(b)] and tab.iso_spin.value() == pytest.approx(0.0123)


def test_new_property_result_is_loaded_once(
    dialog, tmp_path, plotter, plugin, monkeypatch
):
    tab = dialog.vis_tab
    a = _write_cube(tmp_path / "005_HOMO.cube", lambda x, y, z: z * _density(x, y, z))
    tab.last_out_dir = str(tmp_path)
    calls = []
    cls = plugin("vis").CubeVisualizer
    real = cls.load_file
    monkeypatch.setattr(
        cls, "load_file", lambda self, f: (calls.append(f), real(self, f))[1]
    )
    tab.on_prop_results({"files": [str(a)]})
    assert calls == [str(a)]
    assert tab.file_list.currentItem().toolTip() == str(a)


# ------------------------------------------------- 8. frequency window
def test_update_geometry_closes_the_frequency_window(dialog, app, context):
    from unittest.mock import MagicMock

    from PySide6.QtWidgets import QDockWidget

    tab = dialog.vis_tab
    dock = QDockWidget("PySCF Frequencies", context.get_main_window())
    closed = []
    dock.destroyed.connect(lambda *_: closed.append(True))
    freq_vis = MagicMock()
    tab.freq_dock, tab.freq_vis = dock, freq_vis
    tab.update_geometry(XYZ_RESULT)
    assert tab.freq_dock is None and tab.freq_vis is None
    freq_vis.cleanup.assert_called()
    from PySide6.QtCore import QCoreApplication, QEvent

    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    app.processEvents()
    assert closed


# ------------------------------------------------- 9. thermochemistry
THERMO = {
    "E_tot": [-74.93444242547415, "Eh"],
    "H_tot": [-74.93349820991804, "Eh"],
    "G_tot": [-74.95490788762286, "Eh"],
    "ZPE": [0.02305489372541, "Eh"],
    "S_tot": [7.181049420253104e-05, "Eh/K"],
    "Cv_tot": [9.516430753665084e-06, "Eh/K"],
    "temperature": [298.15, "K"],
    "pressure": [101325, "Pa"],
    "sym_number": [2, ""],
}


def _thermo_table(tab, monkeypatch):
    from PySide6.QtWidgets import QDialog, QTableWidget

    shown = []
    monkeypatch.setattr(QDialog, "exec", lambda self: shown.append(self) or 0)
    tab.thermo_data = THERMO
    tab.show_thermo_data()
    table = shown[0].findChild(QTableWidget)
    rows = {
        table.item(r, 0).text(): (table.item(r, 1).text(), table.item(r, 2).text())
        for r in range(table.rowCount())
    }
    return table, rows


def test_thermo_table_units_digits_and_labels(dialog, monkeypatch):
    _, rows = _thermo_table(dialog.vis_tab, monkeypatch)
    value, unit = rows["Entropy S (S_tot)"]
    assert unit == "J/(mol K)"
    assert float(value) == pytest.approx(188.54, abs=0.01)
    value, unit = rows["Heat capacity Cv (Cv_tot)"]
    assert unit == "J/(mol K)" and float(value) == pytest.approx(24.985, abs=0.01)
    value, unit = rows["Internal energy E (E_tot)"]
    assert unit == "Eh" and value == "-74.93444243"
    assert "Zero-point energy (ZPE)" in rows


def test_thermo_csv_has_full_precision(dialog, monkeypatch, tmp_path):
    from PySide6.QtWidgets import QFileDialog, QMessageBox

    tab = dialog.vis_tab
    table, _ = _thermo_table(tab, monkeypatch)
    out = tmp_path / "thermo.csv"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **k: (str(out), ""))
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **k: None)
    tab.export_thermo_csv(table)
    with open(out, newline="", encoding="utf-8") as fh:
        rows = {r[0]: r for r in csv.reader(fh)}
    assert float(rows["Internal energy E (E_tot)"][1]) == -74.93444242547415
    s_tot = float(rows["Entropy S (S_tot)"][1])
    assert s_tot == pytest.approx(7.181049420253104e-05 * 2625499.6394798, rel=1e-12)


# ------------------------------------------------- 10.-12. ESP mapping
def _esp_tab(dialog, tmp_path, esp_func=_esp, esp_kwargs=None):
    tab = dialog.vis_tab
    dens = _write_cube(tmp_path / "density.cube", _density)
    esp = _write_cube(tmp_path / "esp.cube", esp_func, **(esp_kwargs or {}))
    _, item = _add_files(tab, [dens, esp])
    logs = []
    tab.log = logs.append
    tab.on_file_selected(item)
    return tab, logs


def test_esp_default_range_is_symmetric_with_units(dialog, tmp_path, plotter):
    tab, _ = _esp_tab(dialog, tmp_path)
    assert tab.mode == "mapped" and "pyscf_mapped" in plotter.actors
    p_min, p_max = tab.mapped_visualizer.get_mapped_range(0.004)
    bound = max(abs(p_min), abs(p_max))
    assert p_min < 0 < p_max and abs(p_min) != pytest.approx(p_max)
    assert tab.m_min_spin.value() == pytest.approx(-bound, abs=1e-4)
    assert tab.m_max_spin.value() == pytest.approx(bound, abs=1e-4)
    assert "ESP (a.u.)" in plotter.scalar_bars


def test_esp_fit_sets_values_outside_the_load_time_range(dialog, tmp_path, plotter):
    tab, _ = _esp_tab(dialog, tmp_path)
    load_max = tab.m_max_spin.maximum()
    # a property range far outside the one the spins were sized for at load
    tab.mapped_visualizer.grid_prop.point_data["values"] = (
        tab.mapped_visualizer.grid_prop.point_data["values"] * 40.0 + 5.0
    )
    tab.fit_mapped_range()
    p_min, p_max = tab.mapped_visualizer.get_mapped_range(tab.m_iso_spin.value())
    bound = max(abs(p_min), abs(p_max))
    assert p_min > 0 and bound > load_max
    assert tab.m_min_spin.value() == pytest.approx(-bound, abs=1e-3)
    assert tab.m_max_spin.value() == pytest.approx(bound, abs=1e-3)
    rng = plotter.actors["pyscf_mapped"].mapper.scalar_range
    assert tuple(rng) == pytest.approx((-bound, bound), abs=1e-3)


def test_reversed_min_max_is_drawn_sorted(dialog, tmp_path, plotter):
    tab, _ = _esp_tab(dialog, tmp_path)
    tab.m_min_spin.setValue(0.05)
    tab.m_max_spin.setValue(-0.02)
    rng = plotter.actors["pyscf_mapped"].mapper.scalar_range
    assert tuple(rng) == pytest.approx((-0.02, 0.05))


# ------------------------------------------------- 13./14. reporting
def test_unreadable_cube_is_reported(dialog, tmp_path, plotter):
    tab = dialog.vis_tab
    good = _write_cube(
        tmp_path / "005_HOMO.cube", lambda x, y, z: z * _density(x, y, z)
    )
    broken = tmp_path / "006_LUMO.cube"
    broken.write_text("\n".join(good.read_text().splitlines()[:200]), encoding="utf-8")
    item_good, item_broken = _add_files(tab, [good, broken])
    logs = []
    tab.log = logs.append
    tab.on_file_selected(item_good)
    assert tab.vis_controls.isEnabled()
    tab.on_file_selected(item_broken)
    assert any("006_LUMO.cube" in line for line in logs), logs
    assert not tab.vis_controls.isEnabled()
    assert "pyscf_iso_p" not in plotter.actors


def test_esp_not_covering_the_surface_is_reported(dialog, tmp_path, plotter):
    _, logs = _esp_tab(
        dialog, tmp_path, esp_kwargs={"n": 8, "origin": -1.5, "step": 0.4}
    )
    assert any("does not cover" in line for line in logs), logs
    assert "pyscf_mapped" not in plotter.actors


def test_failed_esp_pair_is_reported_and_falls_back(dialog, tmp_path, plotter):
    tab = dialog.vis_tab
    dens = tmp_path / "density.cube"
    dens.write_text("not a cube\n", encoding="utf-8")
    esp = _write_cube(tmp_path / "esp.cube", _esp)
    _, item = _add_files(tab, [dens, esp])
    logs = []
    tab.log = logs.append
    tab.on_file_selected(item)
    assert any("Could not map" in line for line in logs), logs
    assert tab.mode == "standard" and tab.mapped_group.isHidden()


def test_multi_dataset_cube_reports_the_dataset_shown(
    dialog, tmp_path, plotter, plugin
):
    tab = dialog.vis_tab
    cube = _write_cube(
        tmp_path / "multi.cube",
        None,
        datasets=[
            (5, lambda x, y, z: z * _density(x, y, z)),
            (6, lambda x, y, z: -x * _density(x, y, z)),
        ],
    )
    meta = plugin("vis").parse_cube_data(str(cube))
    assert meta["dataset_ids"] == [5, 6] and meta["n_datasets"] == 2
    (item,) = _add_files(tab, [cube])
    logs = []
    tab.log = logs.append
    tab.on_file_selected(item)
    assert any("dataset id 5 (1 of 2)" in line for line in logs), logs
    assert "pyscf_iso_p" in plotter.actors


# ------------------------------------------------- 14. cube off the molecule
def _xyz_mol(*coords):
    from rdkit import Chem

    body = "".join(f"O {x} {y} {z}\n" for x, y, z in coords)
    return Chem.MolFromXYZBlock(f"{len(coords)}\nx\n{body}")


@pytest.mark.parametrize(
    "coords, expected",
    [
        ([(0, 0, 0.01)], None),  # rounding of the files
        ([(0, 0, 1.0)], "out of place"),
        ([(0, 0, 0), (0, 0, 1.2)], "another molecule"),
        ([], None),
    ],
)
@pytest.mark.parametrize("mapped", [False, True])
def test_surface_off_the_molecule_is_reported(
    dialog, context, tmp_path, plotter, coords, expected, mapped
):
    context.current_molecule = _xyz_mol(*coords) if coords else None
    if mapped:
        _, logs = _esp_tab(dialog, tmp_path)
    else:
        logs = []
        dialog.vis_tab.log = logs.append
        path = _write_cube(tmp_path / "density.cube", _density)
        dialog.vis_tab.switch_to_standard_mode(str(path))
    warnings = [line for line in logs if "this surface" in line]
    assert len(warnings) == (1 if expected else 0)
    if expected:
        assert expected in warnings[0]
        assert expected in context.show_status_message.call_args[0][0]


def test_distorted_molecule_is_another_geometry(plugin):
    note = plugin("worker").cube_geometry_note(
        [(0, 0, 0), (0, 0, 1.2)], _xyz_mol((0, 0, 0), (0, 0, 1.5))
    )
    assert "another geometry" in note and "0.30" in note


# ------------------------------------------------- 15. typed orbital numbers
@pytest.mark.parametrize("scf_type", ["RHF", "UHF"])
def test_typed_orbital_must_exist(dialog, plugin, monkeypatch, scf_type):
    tab = dialog.vis_tab
    asked = []
    monkeypatch.setattr(
        plugin("vis_tab").QMessageBox, "warning", lambda *a: asked.append(a[-1])
    )
    occ = [2.0, 2.0, 0.0, 0.0]
    if scf_type == "UHF":
        occ = [[1.0, 1.0, 1.0, 0.0], [1.0, 0.0, 0.0, 0.0]]
    tab.mo_data = {"energies": occ, "occupations": occ, "type": scf_type}
    tab.orb_list.clear()
    refused = ["0", "5", "0a", "5b", "HOMO-3", "LUMO+4", "HOMO+3"]
    if scf_type == "RHF":
        refused += ["4b", "1a"]
    for text in refused:
        tab.mo_input.setText(text)
        tab.add_custom_mo()
    assert len(asked) == len(refused) and tab.orb_list.count() == 0
    good = ["1", "4", "HOMO-1", "LUMO"] if scf_type == "RHF" else ["1", "4", "4b", "1a", "HOMO-1", "LUMO"]
    for text in good:
        tab.mo_input.setText(text)
        tab.add_custom_mo()
    assert len(asked) == len(refused) and tab.orb_list.count() == len(good)
