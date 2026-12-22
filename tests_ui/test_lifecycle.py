"""Closing, Esc, Stop and opening a project while a calculation runs, with real
Qt widgets and threads (stand-in version: tests/test_regression_lifecycle.py)."""
import threading
import time
from types import SimpleNamespace

import pytest
from conftest import _flush_widget_deletions, pump_until

XYZ_START = "3\nstart\nO 0 0 0.117\nH 0 0.800 -0.469\nH 0 -0.800 -0.469\n"
XYZ_RESULT = "3\nresult\nO 0 0 0.117\nH 0 0.757 -0.469\nH 0 -0.757 -0.469\n"
XYZ_OTHER = "4\nother\nN 0 0 0\nH 1 0 0\nH -0.5 0.87 0\nH -0.5 -0.87 0\n"


@pytest.fixture
def host(plugin, context, app, monkeypatch, tmp_path):
    """The plugin registered like the host does, with its dialog open."""
    init = plugin("__init__")
    init.PLUGIN_SETTINGS.clear()
    monkeypatch.setattr(
        plugin("gui"), "_defaults_path", lambda: str(tmp_path / "none.json")
    )
    windows = {}
    context.get_window.side_effect = windows.get
    context.register_window.side_effect = windows.__setitem__
    mw = context.get_main_window()
    mw.init_manager = SimpleNamespace(current_file_path=None, splitter=None)
    init.initialize(context)

    def open_project(data, path):
        # the order in MoleditPy's load_json_data()
        mw.init_manager.current_file_path = None
        h.reset()
        h.load(data)
        mw.init_manager.current_file_path = str(path)

    h = SimpleNamespace(
        reset=context.register_document_reset_handler.call_args[0][0],
        load=context.register_load_handler.call_args[0][0],
        save=context.register_save_handler.call_args[0][0],
        menu=context.add_menu_action.call_args[0][1],
        open_project=open_project,
        dialog=lambda: windows["dialog"],
    )
    h.menu()
    yield h
    dlg = h.dialog()
    dlg.close()
    pump_until(app, lambda: dlg.calc_tab.worker is None)
    dlg.deleteLater()
    _flush_widget_deletions(app)
    init.PLUGIN_SETTINGS.clear()


@pytest.fixture
def running(host, app):
    """A calculation in host's dialog that runs until gate is set."""
    from PySide6.QtCore import QThread, Signal

    gate = threading.Event()

    class Worker(QThread):
        log_signal = Signal(str)
        result_signal = Signal(dict)
        error_signal = Signal(str)
        finished_signal = Signal()
        _stop_requested = False
        _stream = None

        def run(self):
            gate.wait(5)

    tab = host.dialog().calc_tab
    worker = tab.worker = Worker()
    worker.finished.connect(tab._on_worker_stopped)
    worker.start()
    pump_until(app, worker.isRunning)
    yield SimpleNamespace(worker=worker, gate=gate)
    gate.set()
    assert worker.wait(3000)
    pump_until(app, lambda: tab.worker is None)


def test_esc_then_menu_keeps_the_calculation_running(host, running, app):
    from PySide6.QtCore import QEvent, Qt
    from PySide6.QtGui import QKeyEvent
    from PySide6.QtWidgets import QApplication

    dlg = host.dialog()
    esc = QKeyEvent(
        QEvent.Type.KeyPress, Qt.Key.Key_Escape, Qt.KeyboardModifier.NoModifier
    )
    QApplication.sendEvent(dlg, esc)
    assert not dlg.isVisible()
    host.menu()
    app.processEvents()
    assert host.dialog() is dlg and dlg.isVisible()
    assert dlg.closing is False
    assert running.worker._stop_requested is False


def test_esc_while_the_closing_dialog_waits_for_the_worker(host, running, app):
    dlg = host.dialog()
    assert dlg.close() is False
    dlg.reject()
    host.menu()
    assert host.dialog() is dlg and dlg.isVisible()
    running.gate.set()
    pump_until(app, lambda: dlg.calc_tab.worker is None)
    pump_until(app, lambda: not dlg.isVisible())  # closed itself


def test_project_opened_during_a_run_keeps_and_gets_its_settings(
    host, running, app, tmp_path
):
    dlg = host.dialog()
    stored = {"method": "UHF", "basis": "6-31g", "calc_history": [str(tmp_path / "job_9")]}
    host.open_project(dict(stored), tmp_path / "b.pmeprj")
    app.processEvents()
    assert running.worker._stop_requested
    assert host.save() == stored
    running.gate.set()
    pump_until(app, lambda: dlg.calc_tab.worker is None)
    assert dlg.calc_tab.method_combo.currentText() == "UHF"
    saved = host.save()
    assert {k: saved[k] for k in stored} == stored


def test_closed_dialog_opens_no_result_for_a_new_project(host, app, tmp_path):
    old = host.dialog()
    old.close()
    (tmp_path / "scan").mkdir()
    loaded = []
    old.vis_tab.load_result_folder = lambda *a, **k: loaded.append(a)
    stored = {"method": "UHF", "calc_history": [str(tmp_path / "scan")]}
    host.open_project(dict(stored), tmp_path / "b.pmeprj")
    end = time.monotonic() + 0.4
    while time.monotonic() < end:
        app.processEvents()
        time.sleep(0.01)
    assert not loaded
    assert host.save() == stored


@pytest.mark.parametrize("busy", ["load_worker", "prop_worker"])
def test_project_result_waits_for_the_previous_projects_worker(
    host, app, tmp_path, monkeypatch, plugin, busy
):
    vis = host.dialog().vis_tab
    boxes, loaded = [], []
    monkeypatch.setattr(
        plugin("vis_tab").QMessageBox, "warning", lambda *a: boxes.append(a[1:])
    )
    load = vis.load_result_folder

    def spy(path, **kwargs):
        loaded.append((path, getattr(vis, busy)))
        load(path, **kwargs)

    monkeypatch.setattr(vis, "load_result_folder", spy)
    folders = [tmp_path / "b", tmp_path / "c"]
    for folder in folders:
        folder.mkdir()  # holds no result: loading it only shows a warning
    setattr(vis, busy, SimpleNamespace(isRunning=lambda: False))
    for folder in folders:
        host.open_project({"calc_history": [str(folder)]}, tmp_path / "p.pmeprj")
        end = time.monotonic() + 0.5
        while time.monotonic() < end:
            app.processEvents()
            time.sleep(0.01)
    assert not loaded and not boxes
    setattr(vis, busy, None)
    pump_until(app, lambda: loaded)
    end = time.monotonic() + 0.3
    while time.monotonic() < end:
        app.processEvents()
        time.sleep(0.01)
    assert loaded == [(str(folders[1]), None)]  # only the last project's


def test_settings_survive_closing_and_reopening(host):
    host.dialog().calc_tab.method_combo.setCurrentText("UKS")
    first = host.dialog()
    first.close()
    host.menu()
    assert host.dialog() is not first
    assert host.dialog().calc_tab.method_combo.currentText() == "UKS"


def test_finished_signal_queued_before_stop_is_ignored(
    host, running, app, context, plugin
):
    tab = host.dialog().calc_tab
    plugin("_qt_callbacks").connect_queued(
        running.worker.finished_signal, tab.on_finished, tab
    )
    running.worker.finished_signal.emit()  # queued, not delivered yet
    tab.stop_calculation()
    app.processEvents()
    assert "Calculation Finished" not in tab.log_text.toPlainText()
    context.mark_project_modified.assert_not_called()


# ------------------------------------------- which results reach the editor


def _load(dialog, app, tmp_path, status=None, new_job=False):
    tab = dialog.vis_tab
    folder = tmp_path / "job_4"
    folder.mkdir()
    (folder / "pyscf_input.py").write_text("# Job Type: Geometry Optimization\n")
    result = {
        "out_dir": str(folder),
        "chkfile": str(folder / "pyscf.chk"),
        "loaded_xyz": XYZ_RESULT,
    }
    if status:
        result["job_status"] = status
    tab.loading_update_struct = True
    tab._pending_is_opt = new_job
    tab.on_load_finished(result)
    end = time.monotonic() + 0.3
    while time.monotonic() < end:
        app.processEvents()
        time.sleep(0.01)
    return tab


@pytest.mark.parametrize("editor, applied", [(XYZ_START, True), (XYZ_OTHER, False)])
def test_new_optimization_never_replaces_another_molecule(
    dialog, app, context, tmp_path, editor, applied
):
    from rdkit import Chem

    before = context.current_molecule = Chem.MolFromXYZBlock(editor)
    done = {"status": "completed", "opt_converged": True}
    tab = _load(dialog, app, tmp_path, done, new_job=True)
    assert (context.current_molecule is not before) == applied
    assert tab.btn_load_geom.isEnabled()
    assert tab.lbl_struct_source.text().startswith(
        "Structure Source: optimized from job_4"
        if applied
        else "Structure Source: Current Editor [job_4 not loaded"
    )


def test_stopped_optimization_folder_is_offered_not_applied(
    dialog, app, context, tmp_path, plugin, monkeypatch
):
    from rdkit import Chem

    before = context.current_molecule = Chem.MolFromXYZBlock(XYZ_START)
    tab = _load(dialog, app, tmp_path, {"status": "stopped"})
    assert context.current_molecule is before
    assert "STOPPED" in tab.lbl_struct_source.text()
    assert "STOPPED" in dialog.calc_tab.log_text.toPlainText()
    assert tab.btn_load_geom.isEnabled()
    monkeypatch.setattr(plugin("vis_tab").QMessageBox, "information", lambda *a: None)
    tab.btn_load_geom.click()
    assert context.current_molecule is not before
    assert "STOPPED" in dialog.struct_source


def test_optimization_folder_without_status_is_applied(dialog, app, context, tmp_path):
    before = context.current_molecule
    tab = _load(dialog, app, tmp_path)
    assert context.current_molecule is not before
    assert "optimized from job_4" in tab.lbl_struct_source.text()
