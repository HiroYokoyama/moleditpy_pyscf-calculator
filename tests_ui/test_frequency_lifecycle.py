import numpy as np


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
    assert not np.allclose(mol.GetConformer().GetPositions(), base)
    dock.close()
    app.processEvents()
    assert not vis.timer.isActive()
    assert not vis.is_playing
    np.testing.assert_allclose(mol.GetConformer().GetPositions(), base)


def test_run_with_animating_mode_submits_the_editor_geometry(dialog, plugin, context, app, tmp_path, monkeypatch):
    """The viewer moves the editor's atoms; Run read them while a frame was
    displaced and submitted that geometry."""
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
    editor = mol.GetConformer().GetPositions()
    editor_xyz = calc_tab_mod.rdkit_to_xyz(mol)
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
    assert calc_tab_mod.rdkit_to_xyz(mol) != editor_xyz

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
