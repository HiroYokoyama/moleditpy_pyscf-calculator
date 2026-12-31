import types

import pytest


@pytest.mark.parametrize("action", ["accept", "reject", "close"])
def test_every_exit_stops_selection_polling(plugin, context, app, action):
    dlg = plugin("scan_dialog").ScanDialog(context=context)
    dlg.show()
    app.processEvents()
    assert dlg.sel_timer.isActive()
    getattr(dlg, action)()
    app.processEvents()
    assert not dlg.sel_timer.isActive()


def test_accept_scan_keeps_measurement_mode_off_while_reject_restores_it(
    plugin, context, app
):
    mw = context.get_main_window()
    toggles = []
    e3d = types.SimpleNamespace(
        measurement_mode=True,
        selected_atoms_3d=set(),
        selected_atoms_for_measurement=[0, 1],
        toggle_measurement_mode=lambda active: toggles.append(active),
        update_3d_selection_display=lambda: None,
    )
    mw.edit_3d_manager = e3d

    # Reject restores measurement_mode=True
    dlg_cancel = plugin("scan_dialog").ScanDialog(
        context=context, initial_params={"atoms": [0, 1]}
    )
    dlg_cancel.show()
    app.processEvents()
    dlg_cancel.reject()
    app.processEvents()
    assert toggles == [True]
    assert e3d.selected_atoms_3d == set()

    # Accept turns measurement_mode OFF and does NOT restore True in done()
    toggles.clear()
    dlg_ok = plugin("scan_dialog").ScanDialog(
        context=context,
        initial_params={"atoms": [0, 1], "start": 0.74, "end": 1.5, "steps": 5},
    )
    dlg_ok.show()
    app.processEvents()
    dlg_ok.accept_scan()
    app.processEvents()
    assert toggles == [False]
    assert e3d.selected_atoms_3d == set()


def test_parent_close_and_reset_close_scan_config_dialog(dialog, app):
    tab = dialog.calc_tab
    tab.configure_scan()
    scan_dlg = tab._scan_config_dlg
    app.processEvents()
    assert scan_dlg.isVisible()

    dialog.on_document_reset()
    app.processEvents()
    assert not scan_dlg.isVisible()
    assert tab._scan_config_dlg is None

    tab.configure_scan()
    scan_dlg2 = tab._scan_config_dlg
    app.processEvents()
    assert scan_dlg2.isVisible()

    dialog.close()
    app.processEvents()
    assert not scan_dlg2.isVisible()
    assert tab._scan_config_dlg is None
