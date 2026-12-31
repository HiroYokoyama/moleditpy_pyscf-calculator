"""Frequency display fixes (5.0.5): IR spectrum grid/scale and default range,
editor/job atom mismatch, dock close redraw, Freq Scale rebuild, cleanup."""
import numpy as np
import pytest

# PySCF RHF/sto-3g frequency job for water (freq_analysis.json, rounded).
H2O = {
    "freqs": [2049.42, 4489.24, 4788.0],
    "intensities": [11.188, 37.897, 20.492],
    "symbols": ["O", "H", "H"],
    "coords_angstrom": [
        [0.0, 0.0, 0.11779],
        [0.0, 0.755453, -0.471161],
        [0.0, -0.755453, -0.471161],
    ],
    "modes": [
        [[0.0, 0.0, 0.067292], [0.0, -0.418225, -0.534026], [0.0, 0.418225, -0.534026]],
        [[0.0, 0.0, 0.049663], [0.0, 0.566674, -0.39413], [0.0, -0.566674, -0.39413]],
        [[0.0, -0.067399, 0.0], [0.0, 0.534881, -0.416993], [0.0, 0.534881, 0.416993]],
    ],
}


def _mol(order=(0, 1, 2)):
    from rdkit import Chem

    lines = [
        f"{H2O['symbols'][i]} {x} {y} {z}"
        for i, (x, y, z) in ((i, H2O["coords_angstrom"][i]) for i in order)
    ]
    return Chem.MolFromXYZBlock(f"{len(lines)}\nw\n" + "\n".join(lines) + "\n")


def _vis(plugin, context, mol, **kw):
    context.current_molecule = mol
    return plugin("freq_vis").FreqVisualizer(
        context.get_main_window(),
        mol,
        H2O["freqs"],
        H2O["modes"],
        intensities=H2O["intensities"],
        context=context,
        job_coords=H2O["coords_angstrom"],
        job_symbols=H2O["symbols"],
        **kw,
    )


# --- 1. narrow broadening ------------------------------------------------------


@pytest.mark.parametrize("width", [1.0, 3.0, 20.0])
def test_band_heights_do_not_depend_on_grid(plugin, app, width):
    dlg = plugin("freq_vis").SpectrumDialog(H2O["freqs"], H2O["intensities"])
    dlg.spin_max_wn.setValue(10000.0)
    dlg.spin_width.setValue(width)
    w = dlg.plot_widget
    cx, cy = np.asarray(w.curve_x), np.asarray(w.curve_y)
    assert np.diff(cx).max() <= width / 5 + 1e-9
    for f, i in zip(H2O["freqs"], H2O["intensities"]):
        near = np.abs(cx - f) <= width
        assert cy[near].max() == pytest.approx(i, rel=0.05)
    dlg.deleteLater()


def test_sticks_and_curve_share_the_plot_scale(plugin, app):
    dlg = plugin("freq_vis").SpectrumDialog(H2O["freqs"], H2O["intensities"])
    dlg.spin_width.setValue(1.0)
    w = dlg.plot_widget
    scale = w.y_scale()
    assert max(H2O["intensities"]) / scale <= 1.0 + 1e-9
    assert np.max(w.curve_y) / scale <= 1.0 + 1e-9
    w.resize(400, 300)
    w.grab()  # paints without raising
    dlg.deleteLater()


# --- 2. default range ------------------------------------------------------------


def test_default_range_shows_all_bands(plugin, app):
    dlg = plugin("freq_vis").SpectrumDialog(H2O["freqs"], H2O["intensities"])
    w = dlg.plot_widget
    assert w.max_wn == 5300.0  # 1.1 x 4788, rounded up
    assert all(0 <= f <= w.max_wn for f in H2O["freqs"])
    dlg.deleteLater()


def test_default_range_is_at_least_4000(plugin, app):
    dlg = plugin("freq_vis").SpectrumDialog([500.0, 1600.0], [1.0, 2.0])
    assert dlg.plot_widget.max_wn == 4000.0
    dlg.deleteLater()


# --- 3. editor atoms differ from the job's ------------------------------------------


def test_atom_order_mismatch_is_not_animated(plugin, context, app):
    from PySide6.QtWidgets import QLabel

    mol = _mol((1, 0, 2))  # H, O, H
    editor = mol.GetConformer().GetPositions().copy()
    vis = _vis(plugin, context, mol)
    assert not vis.can_animate
    assert "atom order" in vis.mismatch_note
    assert any("cannot be animated" in lb.text() for lb in vis.findChildren(QLabel))
    vis.list_freq.setCurrentItem(vis.list_freq.topLevelItem(1))
    vis.toggle_play()
    assert not vis.is_playing
    vis.is_playing = True
    vis.animate_frame()
    np.testing.assert_allclose(mol.GetConformer().GetPositions(), editor)
    assert vis.list_freq.topLevelItemCount() == 3  # frequencies still listed


def test_atom_count_mismatch_does_not_raise(plugin, context, app):
    vis = _vis(plugin, context, context.current_molecule)  # editor holds H2
    assert not vis.can_animate
    assert "2 atoms" in vis.mismatch_note and "3" in vis.mismatch_note
    vis.list_freq.setCurrentItem(vis.list_freq.topLevelItem(0))
    vis.toggle_play()
    assert not vis.is_playing


def test_matching_atoms_still_animate(plugin, context, app):
    mol = _mol()
    vis = _vis(plugin, context, mol)
    assert vis.can_animate and vis.mismatch_note is None
    vis.list_freq.setCurrentItem(vis.list_freq.topLevelItem(0))
    vis.toggle_play()
    assert vis.is_playing
    vis.animate_frame()
    frame = context.draw_molecule_3d.call_args[0][0]
    assert not np.allclose(frame.GetConformer().GetPositions(), vis.rest_coords)
    vis.cleanup()


# --- the document's molecule belongs to the user ----------------------------------------


def test_playing_leaves_the_document_alone(plugin, context, app, tmp_path, monkeypatch):
    mod = plugin("freq_vis")
    mol = _mol()
    editor = mol.GetConformer().GetPositions().copy()
    cache = []
    context.get_main_window().set_3d_atom_positions = cache.append
    vis = _vis(plugin, context, mol)
    seen = []
    context.draw_molecule_3d.side_effect = lambda m: seen.append(
        (m.GetConformer().GetPositions(), mol.GetConformer().GetPositions())
    )
    vis.list_freq.setCurrentItem(vis.list_freq.topLevelItem(1))
    vis.toggle_play()
    for _ in range(5):
        vis.animate_frame()
    vis.toggle_play()
    monkeypatch.setattr(mod.QDialog, "exec", lambda self: mod.QDialog.DialogCode.Accepted)
    monkeypatch.setattr(
        mod.QFileDialog, "getSaveFileName", lambda *a: (str(tmp_path / "x.gif"), "")
    )
    monkeypatch.setattr(mod.QMessageBox, "warning", lambda *a: None)
    vis.save_as_gif()
    assert len(seen) > 20
    assert max(np.abs(frame - editor).max() for frame, _ in seen) > 0.3
    for _, document in seen:
        np.testing.assert_array_equal(document, editor)
    # the host writes its position cache into the document after a drag
    assert len(cache) == len(seen)
    np.testing.assert_array_equal(cache, [editor] * len(cache))


def test_moving_atoms_stops_the_animation_and_shows_the_edit(plugin, context, app):
    from rdkit import Chem

    mol = _mol()
    vis, dock = _docked(plugin, context, app, mol)
    before = Chem.Mol(mol)
    mol.GetConformer().SetAtomPosition(1, (0.0, 1.5, -0.9))
    edited = mol.GetConformer().GetPositions().copy()
    context.draw_molecule_3d.reset_mock()
    vis.animate_frame()
    assert not vis.is_playing and vis.btn_play.text() == "Play"
    context.draw_molecule_3d.assert_called_once_with(mol)
    vis.toggle_play()  # may be started again
    vis.animate_frame()
    assert vis.is_playing
    context.current_molecule = before  # undo of the edit
    vis.animate_frame()
    assert vis.is_playing and vis.lbl_detached.isHidden()
    vis.select_none()
    assert context.draw_molecule_3d.call_args[0][0] is before
    dock.close()
    np.testing.assert_array_equal(mol.GetConformer().GetPositions(), edited)


# --- 4. closing the dock redraws the restored structure -------------------------------


def _docked(plugin, context, app, mol):
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QDockWidget

    mw = context.get_main_window()
    vis = _vis(plugin, context, mol)
    dock = QDockWidget("F", mw)
    dock.setWidget(vis)
    mw.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, dock)
    mw.show()
    app.processEvents()
    vis.list_freq.setCurrentItem(vis.list_freq.topLevelItem(0))
    vis.toggle_play()
    vis.animate_frame()
    vis.animate_frame()
    return vis, dock


def test_dock_close_redraws_restored_coordinates(plugin, context, app):
    mol = _mol()
    editor = mol.GetConformer().GetPositions().copy()
    context.current_molecule = mol
    vis, dock = _docked(plugin, context, app, mol)
    drawn = []
    context.draw_molecule_3d.side_effect = lambda m: drawn.append(
        m.GetConformer().GetPositions().copy()
    )
    dock.close()
    app.processEvents()
    assert len(drawn) == 1
    np.testing.assert_allclose(drawn[0], editor)
    assert vis.btn_play.text() == "Play"


def test_dock_close_does_not_draw_a_stale_molecule(plugin, context, app):
    mol = _mol()
    _, dock = _docked(plugin, context, app, mol)
    context.current_molecule = _mol()  # the editor now holds another molecule
    context.draw_molecule_3d.reset_mock()
    dock.close()
    app.processEvents()
    context.draw_molecule_3d.assert_not_called()


@pytest.mark.parametrize("new", ["none", "drawn", "moved_copy"])
def test_replaced_molecule_ends_the_animation(plugin, context, app, new):
    from rdkit import Chem

    mol = _mol()
    vis, dock = _docked(plugin, context, app, mol)
    other = None
    if new == "drawn":
        other = Chem.MolFromXYZBlock("2\nH2\nH 0 0 0\nH 0 0 .74\n")
    elif new == "moved_copy":
        other = _mol((0, 2, 1))
    context.current_molecule = other
    context.draw_molecule_3d.reset_mock()
    before = other and other.GetConformer().GetPositions().copy()
    vis.animate_frame()
    assert not vis.timer.isActive() and not vis.is_playing
    assert not vis.lbl_detached.isHidden()
    vis.toggle_play()
    vis.select_none()
    vis.list_freq.setCurrentItem(vis.list_freq.topLevelItem(1))
    vis.update_vectors()
    vis.save_as_gif()
    dock.close()
    app.processEvents()
    context.draw_molecule_3d.assert_not_called()
    if other is not None:
        np.testing.assert_array_equal(other.GetConformer().GetPositions(), before)


def test_harmless_edits_keep_the_animation(plugin, context, app):
    from rdkit import Chem

    mol = _mol()
    vis, dock = _docked(plugin, context, app, mol)
    mol.GetAtomWithIdx(0).SetProp("label", "x")  # restyled in place
    vis.animate_frame()
    copy = Chem.Mol(_mol())  # undo + redo: an equal copy
    context.current_molecule = copy
    context.draw_molecule_3d.reset_mock()
    vis.animate_frame()
    assert vis.is_playing and vis.lbl_detached.isHidden()
    context.draw_molecule_3d.assert_called_once()
    dock.close()
    assert context.draw_molecule_3d.call_args[0][0] is copy
    np.testing.assert_allclose(copy.GetConformer().GetPositions(), vis.base_coords)


def test_hidden_main_window_is_not_redrawn(plugin, context, app):
    mol = _mol()
    context.current_molecule = mol
    vis, _dock = _docked(plugin, context, app, mol)
    context.draw_molecule_3d.reset_mock()
    context.get_main_window().hide()
    app.processEvents()
    context.draw_molecule_3d.assert_not_called()
    np.testing.assert_allclose(
        mol.GetConformer().GetPositions(), vis.base_coords
    )


# --- 5. Freq Scale keeps the selection and playback -------------------------------------


def test_freq_scale_keeps_selection_and_playback(plugin, context, app):
    vis = _vis(plugin, context, _mol())
    vis.list_freq.setCurrentItem(vis.list_freq.topLevelItem(1))
    vis.toggle_play()
    vis.spin_freq_scale.setValue(0.9)
    assert vis.list_freq.indexOfTopLevelItem(vis.list_freq.currentItem()) == 1
    assert vis.list_freq.topLevelItem(1).text(1) == f"{H2O['freqs'][1] * 0.9:.2f}"
    vis.animate_frame()
    assert vis.is_playing
    vis.cleanup()


def test_freq_scale_without_selection_selects_nothing(plugin, context, app):
    vis = _vis(plugin, context, _mol())
    vis.spin_freq_scale.setValue(0.95)
    assert vis.list_freq.currentItem() is None


# --- 6. cleanup resets the Play button ------------------------------------------------


def test_cleanup_while_playing_resets_button(plugin, context, app):
    vis = _vis(plugin, context, _mol())
    vis.list_freq.setCurrentItem(vis.list_freq.topLevelItem(0))
    vis.toggle_play()
    assert vis.btn_play.text() == "Stop"
    vis.cleanup()
    assert not vis.is_playing
    assert vis.btn_play.text() == "Play"


def test_freq_scale_remains_enabled_when_animation_disabled(plugin, context, app):
    # Atom order mismatch disables 3D animation controls, but Freq Scale stays enabled
    vis = _vis(plugin, context, _mol(order=(1, 0, 2)))
    assert not vis.can_animate
    assert not vis.ctrl_group.isEnabled()
    assert vis.spin_freq_scale.isEnabled()
    vis.spin_freq_scale.setValue(0.95)
    assert vis.list_freq.topLevelItem(0).text(1) == f"{H2O['freqs'][0] * 0.95:.2f}"
