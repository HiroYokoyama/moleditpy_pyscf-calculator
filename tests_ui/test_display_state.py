"""Real-Qt checks: re-clicking a cube whose surface the frequency viewer
removed, loading a scan folder over an open frequency window, typed orbitals of
a restricted open shell, malformed user defaults, spin box limits."""

import types

import numpy as np
import pytest

pv = pytest.importorskip("pyvista")


@pytest.fixture
def plotter(context):
    p = pv.Plotter(off_screen=True)
    context.get_main_window().view_3d_manager = types.SimpleNamespace(plotter=p)
    yield p
    p.close()


def _open_frequency_dock(plugin, context, tab):
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QDockWidget

    mw = context.get_main_window()
    vis = plugin("freq_vis").FreqVisualizer(
        mw, context.current_molecule, [100], np.ones((1, 2, 3)) * 0.1, context=context
    )
    dock = QDockWidget("PySCF Frequencies", mw)
    dock.setWidget(vis)
    mw.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, dock)
    tab.freq_vis, tab.freq_dock = vis, dock
    mw.show()
    return vis


def _p_orbital_cube(path, n=21, origin=-4.0, step=0.4):
    axis = origin + step * np.arange(n)
    x, y, z = np.meshgrid(axis, axis, axis, indexing="ij")
    values = (z * np.exp(-(x**2 + y**2 + z**2))).reshape(-1)
    lines = ["p orbital", "cube", f"1 {origin} {origin} {origin}"]
    lines += [f"{n} {step} 0 0", f"{n} 0 {step} 0", f"{n} 0 0 {step}", "8 8 0 0 0"]
    lines += [" ".join(f"{v:.5E}" for v in values[s : s + 6]) for s in range(0, len(values), 6)]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _select(tab, path):
    from PySide6.QtWidgets import QListWidgetItem

    item = QListWidgetItem(path.name)
    item.setToolTip(str(path))
    tab.file_list.addItem(item)
    tab.file_list.setCurrentItem(item)
    return item


def _atom(plugin, z):
    return plugin("utils").mol_from_xyz_block(f"1\nx\nO 0 0 {z}")


def test_reclick_redraws_after_a_mode_was_selected(
    plugin, context, dialog, app, tmp_path, plotter
):
    from PySide6.QtWidgets import QListWidgetItem

    tab = dialog.vis_tab
    item = QListWidgetItem("005_HOMO.cube")
    item.setToolTip(str(_p_orbital_cube(tmp_path / "005_HOMO.cube")))
    tab.file_list.addItem(item)
    tab.file_list.setCurrentItem(item)
    assert "pyscf_iso_p" in plotter.actors
    vis = _open_frequency_dock(plugin, context, tab)
    vis.list_freq.setCurrentItem(vis.list_freq.topLevelItem(0))
    assert "pyscf_iso_p" not in plotter.actors
    tab.file_list.itemClicked.emit(item)
    assert "pyscf_iso_p" in plotter.actors
    plotter.clear()  # what the host's molecule redraw does
    tab.file_list.itemClicked.emit(item)
    assert "pyscf_iso_p" in plotter.actors


def test_cube_over_a_playing_mode_redraws_the_equilibrium_atoms(
    plugin, context, dialog, app, tmp_path, plotter, monkeypatch
):
    tab = dialog.vis_tab
    mol = context.current_molecule
    vis = _open_frequency_dock(plugin, context, tab)
    vis.list_freq.setCurrentItem(vis.list_freq.topLevelItem(0))
    vis.toggle_play()
    vis.animate_frame()
    events = []
    context.draw_molecule_3d.side_effect = lambda m: events.append(m)
    cls = plugin("vis").CubeVisualizer
    draw_iso = cls.update_iso
    monkeypatch.setattr(
        cls, "update_iso", lambda *a: (events.append("surface"), draw_iso(*a))
    )
    _select(tab, _p_orbital_cube(tmp_path / "005_HOMO.cube"))
    assert not vis.is_playing
    assert events == [mol, "surface"]
    assert "pyscf_iso_p" in plotter.actors
    dialog.closing = True
    tab.clear_3d_actors()  # no redraw while the dialog closes
    assert len(events) == 2
    dialog.closing = False


@pytest.mark.parametrize("how", ["click", "isovalue"])
def test_surface_brought_back_over_moved_atoms_is_reported(
    plugin, context, dialog, app, tmp_path, plotter, how
):
    tab = dialog.vis_tab
    context.current_molecule = _atom(plugin, 0.0)
    logs = []
    tab.log = logs.append
    item = _select(tab, _p_orbital_cube(tmp_path / "005_HOMO.cube"))
    tab.iso_spin.setValue(0.05)
    assert not [line for line in logs if "this surface" in line]
    context.current_molecule = _atom(plugin, 0.8)
    plotter.clear()  # what the host's redraw does
    if how == "click":
        tab.file_list.itemClicked.emit(item)
    else:
        tab.iso_spin.setValue(0.06)
    assert "pyscf_iso_p" in plotter.actors
    tab.op_slider.setValue(70)  # reported once, not for every redraw
    assert len([line for line in logs if "this surface" in line]) == 1


def test_cubes_in_a_folder_with_brackets_are_found(
    plugin, context, dialog, app, tmp_path, plotter, monkeypatch
):
    tab = dialog.vis_tab
    folder = tmp_path / "[Ru(bpy)3]"
    folder.mkdir()
    path = _p_orbital_cube(folder / "005_HOMO.cube")
    tab.on_load_finished({"out_dir": str(folder)})
    assert tab.file_list.count() == 1
    tab.on_prop_results({"files": [str(path)]})
    assert tab.file_list.count() == 1 and "pyscf_iso_p" in plotter.actors

    diagram = plugin("energy_diag")
    monkeypatch.setattr(
        diagram.QMessageBox, "question", lambda *a: pytest.fail("cube not found")
    )
    loaded = []
    monkeypatch.setattr(tab, "load_file_by_path", loaded.append)
    data = {"type": "RHF", "energies": [-1.0, 0.1], "occupations": [2, 0]}
    dlg = diagram.EnergyDiagramDialog(data, parent=tab, result_dir=str(folder))
    dlg.try_load_cube(4, "HOMO")
    assert loaded == [str(path)]
    dlg.close()


def test_scan_folder_closes_an_animating_frequency_window(
    plugin, context, dialog, app, tmp_path
):
    (tmp_path / "scan_results.csv").write_text(
        "Step,Value,Energy,Converged\n1,.7,-1,yes\n2,.9,-.9,yes", encoding="utf-8"
    )
    (tmp_path / "scan_trajectory.xyz").write_text(
        "2\nfirst\nH 0 0 0\nH 0 0 .7\n2\nsecond\nH 0 0 0\nH 0 0 .9", encoding="utf-8"
    )
    tab = dialog.vis_tab
    old = context.current_molecule
    base = old.GetConformer().GetPositions().copy()
    vis = _open_frequency_dock(plugin, context, tab)
    app.processEvents()
    vis.list_freq.setCurrentItem(vis.list_freq.topLevelItem(0))
    vis.toggle_play()
    vis.animate_frame()
    drawn = context.draw_molecule_3d.call_args[0][0]
    assert not np.allclose(drawn.GetConformer().GetPositions(), base)

    tab.load_result_folder(str(tmp_path))
    app.processEvents()

    assert tab.freq_vis is None and tab.freq_dock is None
    assert not vis.timer.isActive()
    np.testing.assert_allclose(old.GetConformer().GetPositions(), base)
    scan = tab.scan_dlg
    assert context.current_molecule is scan.base_mol
    # the last molecule drawn is the scan's, not the restored old one
    assert context.draw_molecule_3d.call_args[0][0] is scan.base_mol
    np.testing.assert_allclose(
        scan.base_mol.GetConformer().GetPositions(), [[0, 0, 0], [0, 0, 0.7]]
    )
    scan.close()


def test_typed_roks_orbital_matches_the_list(dialog):
    from PySide6.QtCore import Qt

    tab = dialog.vis_tab
    tab.mo_data = {
        "type": "ROKS",
        "energies": [-1, -0.8, -0.6, -0.4, -0.2, 0.1, 0.3],
        "occupations": [2, 2, 2, 1, 1, 0, 0],
    }
    tab.populate_analysis_options()
    added = {}
    for text in ("HOMO", "SOMO-1", "5"):
        tab.mo_input.setText(text)
        tab.add_custom_mo()
        item = tab.orb_list.item(tab.orb_list.count() - 1)
        added[text] = (item.text(), item.data(Qt.ItemDataRole.UserRole))
    assert added == {
        "HOMO": ("HOMO (Index 3)", "MO 3_HOMO"),
        "SOMO-1": ("SOMO-1 (Index 4)", "MO 4_SOMO-1"),
        "5": ("SOMO (Index 5)", "MO 5_SOMO"),
    }
    tab.disable_existing_analysis_items(["/d/003_HOMO.cube"])
    enabled = {
        tab.orb_list.item(i).text()
        for i in range(tab.orb_list.count())
        if tab.orb_list.item(i).flags() & Qt.ItemFlag.ItemIsEnabled
    }
    assert "HOMO (Index 3)" not in enabled and "HOMO" not in enabled
    assert "SOMO (Index 5)" in enabled


@pytest.mark.parametrize("text", ["null", "[1, 2]", '{"check_symmetry": "false", "memory": 1e999}'])
def test_dialog_opens_with_malformed_user_defaults(
    plugin, context, app, tmp_path, monkeypatch, text
):
    path = tmp_path / "settings.json"
    path.write_text(text, encoding="utf-8")
    monkeypatch.setattr(plugin("gui"), "_defaults_path", lambda: str(path))
    dlg = plugin("gui").PySCFDialog(context.get_main_window(), context, settings={})
    assert dlg.calc_tab.method_combo.currentText() == "RKS"
    assert dlg.calc_tab.spin_memory.value() == 4000
    assert not dlg.calc_tab.check_symmetry.isChecked()
    dlg.close()
    dlg.deleteLater()


def test_freq_scale_cannot_be_zero(plugin, context, app):
    vis = plugin("freq_vis").FreqVisualizer(
        context.get_main_window(),
        context.current_molecule,
        [100],
        np.ones((1, 2, 3)),
        context=context,
    )
    vis.spin_freq_scale.setValue(0.0)
    assert vis.spin_freq_scale.value() == 0.5
    assert "unscaled" in vis.spin_freq_scale.toolTip()
