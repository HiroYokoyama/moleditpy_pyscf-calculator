import numpy as np
import pytest


def test_closing_dock_stops_animation_and_restores_coordinates(plugin, context, app):
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QDockWidget
    mw = context.get_main_window()
    mol = context.current_molecule
    base = mol.GetConformer().GetPositions().copy()
    vis = plugin("freq_vis").FreqVisualizer(mw, mol, [100], np.ones((1, 2, 3)) * .1, context=context)
    dock = QDockWidget("Frequencies", mw)
    dock.setWidget(vis)
    mw.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, dock)
    mw.show()
    app.processEvents()
    vis.list_freq.setCurrentItem(vis.list_freq.topLevelItem(0))
    vis.toggle_play()
    vis.animate_frame()
    drawn = context.draw_molecule_3d.call_args[0][0]
    assert not np.allclose(drawn.GetConformer().GetPositions(), base)
    dock.close()
    app.processEvents()
    assert not vis.timer.isActive()
    assert not vis.is_playing
    np.testing.assert_allclose(mol.GetConformer().GetPositions(), base)


@pytest.mark.parametrize("dock_closed", [False, True])
@pytest.mark.parametrize("edited", [False, True])
def test_run_with_a_frequency_viewer_submits_the_editor_geometry(edited, dock_closed, dialog, plugin, context, app, tmp_path, monkeypatch):
    """Neither a displaced frame nor the geometry before the user's edit."""
    from PySide6.QtCore import Qt, QThread, Signal
    from PySide6.QtWidgets import QDockWidget

    submitted = []

    class FakeWorker(QThread):
        log_signal = Signal(str)
        finished_signal = Signal()
        error_signal = Signal(str)
        result_signal = Signal(dict)

        def __init__(self, xyz, config):
            super().__init__()
            submitted.append(xyz)

        def start(self, *args):
            pass

    calc_tab_mod = plugin("calc_tab")
    monkeypatch.setattr(calc_tab_mod, "PySCFWorker", FakeWorker)
    mw = context.get_main_window()
    mol = context.current_molecule
    atoms = [a.GetSymbol() for a in mol.GetAtoms()]
    vis_tab = dialog.vis_tab
    vis = plugin("freq_vis").FreqVisualizer(mw, mol, [100], np.ones((1, 2, 3)) * .1, context=context)
    dock = QDockWidget("PySCF Frequencies", mw)
    dock.setWidget(vis)
    mw.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, dock)
    vis_tab.freq_vis, vis_tab.freq_dock = vis, dock
    mw.show()
    app.processEvents()
    vis.list_freq.setCurrentItem(vis.list_freq.topLevelItem(0))
    vis.toggle_play()
    vis.animate_frame()
    if dock_closed:
        dock.close()
        app.processEvents()
    if edited:  # the host's dialogs move the atoms of the same molecule object
        mol.GetConformer().SetAtomPosition(1, (0.0, 0.0, 1.1))
    editor = mol.GetConformer().GetPositions()
    editor_xyz = calc_tab_mod.rdkit_to_xyz(mol)

    tab = dialog.calc_tab
    tab.out_dir_edit.setText(str(tmp_path / "job"))
    monkeypatch.setattr(tab, "_confirm_charge", lambda m: True)
    monkeypatch.setattr(tab, "_confirm_hidden_hydrogens", lambda m: True)
    try:
        tab.run_calculation()
        assert submitted == [editor_xyz]
        rows = [line.split() for line in submitted[0].splitlines()[2:]]
        assert [r[0] for r in rows] == atoms
        np.testing.assert_allclose(
            np.array([r[1:] for r in rows], dtype=float), editor, atol=1e-6
        )
        assert vis_tab.freq_vis is None
        assert not vis.timer.isActive()
    finally:
        tab.worker = None
        tab.run_btn.setEnabled(True)
        tab.stop_btn.setEnabled(False)
