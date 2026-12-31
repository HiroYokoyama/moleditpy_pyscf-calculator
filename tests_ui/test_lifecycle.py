"""Closing, Esc, Stop and opening a project while a calculation runs, with real
Qt widgets and threads (stand-in version: tests/test_regression_lifecycle.py)."""
import subprocess
import sys
import threading
import time
from pathlib import Path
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


def _reload_plugin(host, plugin, context, monkeypatch, tmp_path):
    """What the host's "Reload plugins" does: new modules, same windows."""
    package = plugin("__init__").__package__
    for name in [n for n in sys.modules if n.startswith(f"{package}.")]:
        monkeypatch.delitem(sys.modules, name)  # put back after the test
    init = plugin("__init__")
    monkeypatch.setattr(
        plugin("gui"), "_defaults_path", lambda: str(tmp_path / "none.json")
    )
    init.initialize(context)
    host.reset = context.register_document_reset_handler.call_args[0][0]
    host.load = context.register_load_handler.call_args[0][0]
    host.save = context.register_save_handler.call_args[0][0]
    host.menu = context.add_menu_action.call_args[0][1]


@pytest.mark.parametrize("dialog_open", [False, True])
def test_reloading_the_plugin_keeps_the_projects_settings(
    host, plugin, context, app, monkeypatch, tmp_path, dialog_open
):
    if not dialog_open:
        host.dialog().close()
    stored = {"method": "UHF", "basis": "6-31g", "calc_history": [str(tmp_path / "job_9")]}
    host.open_project(dict(stored), tmp_path / "a.pmeprj")
    app.processEvents()

    _reload_plugin(host, plugin, context, monkeypatch, tmp_path)

    saved = host.save()
    assert {k: saved[k] for k in stored} == stored
    if dialog_open:  # it goes on working for the reloaded plugin
        host.dialog().calc_tab.basis_combo.setCurrentText("def2-svp")
        assert host.save()["basis"] == "def2-svp"
    host.open_project({"method": "ROHF", "basis": "cc-pvtz"}, tmp_path / "b.pmeprj")
    app.processEvents()
    if not dialog_open:
        host.menu()
    tab = host.dialog().calc_tab
    assert tab.method_combo.currentText() == "ROHF"
    assert tab.basis_combo.currentText() == "cc-pvtz"


def test_saving_with_the_dialog_closed_keeps_auto_detect_and_settings(
    host, app, context
):
    from rdkit import Chem

    host.dialog().calc_tab.basis_combo.setCurrentText("def2-svp")
    host.dialog().close()
    host.reset()  # File > New also resets the closed dialog's controls
    context.current_molecule = Chem.MolFromXYZBlock("1\nH\nH 0 0 0\n")
    saved = host.save()
    assert "charge" not in saved and "spin" not in saved
    tab = _reopen_after_auto_detect(host, app)
    assert tab.spin_input.currentText() == "2 (Doublet)"
    assert tab.basis_combo.currentText() == "def2-svp"


@pytest.mark.parametrize("dialog_open", [False, True])
def test_save_as_elsewhere_corrects_the_relative_history(
    host, app, context, tmp_path, dialog_open
):
    import os

    job = tmp_path / "a" / "results" / "job_1"
    job.mkdir(parents=True)
    if not dialog_open:
        host.dialog().close()
    host.open_project(
        {"out_dir": "results", "calc_history": [os.path.join("results", "job_1")]},
        tmp_path / "a" / "a.pmeprj",
    )
    app.processEvents()
    context.mark_project_modified.reset_mock()

    host.save()  # an ordinary save
    app.processEvents()
    context.mark_project_modified.assert_not_called()

    host.save()  # Save As: the host sets the path after the save handlers
    new_dir = tmp_path / "b"
    context.get_main_window().init_manager.current_file_path = str(new_dir / "b.pmeprj")
    app.processEvents()
    context.mark_project_modified.assert_called_once()
    saved = host.save()
    assert saved["calc_history"] == [os.path.join("..", "a", "results", "job_1")]
    assert not any(str(tmp_path) in str(value) for value in saved.values())

    host.open_project(dict(saved), new_dir / "b.pmeprj")
    if not dialog_open:
        host.menu()
    app.processEvents()
    assert host.dialog().calc_history == [str(job)]


def test_project_opened_right_after_a_save_keeps_its_own_history(
    host, app, context, tmp_path
):
    import os

    stored = {"out_dir": "results", "calc_history": [os.path.join("results", "job_1")]}
    host.open_project(dict(stored), tmp_path / "a" / "a.pmeprj")
    app.processEvents()
    host.save()  # "Save changes?" while opening the next project
    host.open_project(
        {**stored, "calc_history": list(stored["calc_history"])},
        tmp_path / "b" / "b.pmeprj",
    )
    app.processEvents()
    context.mark_project_modified.assert_not_called()
    assert host.dialog().calc_history == [str(tmp_path / "b" / "results" / "job_1")]


def test_missing_latest_result_is_reported(host, app, tmp_path):
    host.open_project({"calc_history": [str(tmp_path / "gone")]}, tmp_path / "b.pmeprj")
    app.processEvents()
    assert "latest result was not found" in host.dialog().calc_tab.log_text.toPlainText()


def test_charge_outside_the_list_survives_reopening(host, app, tmp_path):
    host.open_project({"charge": "6", "spin": "1 (Singlet)"}, tmp_path / "b.pmeprj")
    app.processEvents()
    assert host.dialog().calc_tab.charge_input.currentText() == "6"
    assert host.save()["charge"] == "6"


def test_new_document_keeps_the_scan_button_of_a_scan_default(host, plugin, tmp_path):
    tab = host.dialog().calc_tab
    tab.job_type_combo.setCurrentText("Relaxed Surface Scan")
    host.dialog().save_custom_defaults()
    host.reset()
    assert tab.job_type_combo.currentText() == "Relaxed Surface Scan"
    assert not tab.btn_scan_config.isHidden()


@pytest.mark.parametrize("signature", [{}, {"molecule_signature": "CCO"}])
def test_configuring_a_scan_forgets_the_previous_molecules_atoms(host, signature):
    tab = host.dialog().calc_tab
    tab.scan_params = {
        "type": "Dist", "atoms": [0, 8], "start": 1.0, "end": 2.0, "steps": 5, **signature
    }
    tab.configure_scan()  # the fixture's H2 has two atoms
    try:
        assert tab.scan_params is None
        assert tab._scan_config_dlg.selected_atoms == []
    finally:
        tab._scan_config_dlg.close()


def _reopen_after_auto_detect(host, app):
    """Close and reopen the dialog, with the Auto Detect run on opening."""
    host.dialog().close()
    host.menu()
    detected = time.monotonic() + 0.3
    pump_until(app, lambda: time.monotonic() > detected)
    return host.dialog().calc_tab


def test_auto_detect_on_opening_keeps_a_chosen_uks(host, app):
    # the fixture's H2 has an even number of electrons
    host.dialog().calc_tab.method_combo.setCurrentText("UKS")
    tab = _reopen_after_auto_detect(host, app)
    assert tab.method_combo.currentText() == "UKS"
    tab.btn_auto_detect.click()  # asked for: may change the method
    assert tab.method_combo.currentText() == "RKS"


@pytest.mark.parametrize("confirmed", [False, True])
def test_uks_set_for_a_radical_does_not_stick(host, app, context, confirmed):
    from rdkit import Chem

    h2 = context.current_molecule
    context.current_molecule = Chem.MolFromXYZBlock("1\nH\nH 0 0 0\n")
    tab = _reopen_after_auto_detect(host, app)
    assert tab.method_combo.currentText() == "UKS"
    if confirmed:  # picked again by the user: now their choice
        tab.method_combo.activated.emit(tab.method_combo.currentIndex())
    context.current_molecule = h2
    tab = _reopen_after_auto_detect(host, app)
    assert tab.method_combo.currentText() == ("UKS" if confirmed else "RKS")


def test_auto_detect_on_opening_is_silent_without_a_molecule(
    host, plugin, app, context, monkeypatch
):
    """The molecule can go between the opening and the Auto Detect run."""
    asked = []
    monkeypatch.setattr(
        plugin("calc_tab").QMessageBox, "warning", lambda *a: asked.append(a[-1])
    )
    host.dialog().close()
    host.menu()
    context.current_molecule = None
    detected = time.monotonic() + 0.3
    pump_until(app, lambda: time.monotonic() > detected)
    assert asked == []


_QUIT_SCRIPT = """
import atexit, faulthandler, sys, time, types
from unittest.mock import MagicMock
sys.path.insert(0, sys.argv[1])
import conftest
from PySide6.QtCore import QThread, QTimer, Signal
from PySide6.QtWidgets import QApplication, QMainWindow
from rdkit import Chem

package = types.ModuleType("_quit_plugin")
package.__path__ = [sys.argv[2]]
sys.modules["_quit_plugin"] = package
import _quit_plugin._qt_callbacks as callbacks
import _quit_plugin.calc_tab as calc_tab
import _quit_plugin.gui as gui

class Worker(QThread):  # one long step, deaf to Stop
    log_signal = Signal(str)
    result_signal = Signal(dict)
    error_signal = Signal(str)
    finished_signal = Signal()
    _stop_requested = False
    _stream = None
    def __init__(self, *args):
        super().__init__()
    def run(self):
        while not (self._stop_requested and sys.argv[4] == "obeys"):
            time.sleep(0.001)

if sys.argv[5] == "reloaded":  # after a run with the modules loaded first
    first = QThread()
    app = QApplication([])
    callbacks.guard_quit(first)
    for name in ("_qt_callbacks", "calc_tab", "vis_tab", "gui"):
        del sys.modules["_quit_plugin." + name]
        delattr(package, name)
    import _quit_plugin._qt_callbacks as callbacks
    import _quit_plugin.calc_tab as calc_tab
    import _quit_plugin.gui as gui

callbacks._QUIT_WAIT_S = 0.5
calc_tab.PySCFWorker = Worker
gui._defaults_path = lambda: sys.argv[3] + "/none.json"
app = QApplication.instance() or QApplication([])
mw = QMainWindow()
ctx = MagicMock()
ctx.get_main_window.return_value = mw
ctx.current_molecule = Chem.MolFromXYZBlock("2\\nH2\\nH 0 0 0\\nH 0 0 .74\\n")
dialog = gui.PySCFDialog(mw, ctx, settings={})
dialog.calc_tab.out_dir_edit.setText(sys.argv[3])
mw.show()
dialog.show()
def run_then_quit():
    dialog.calc_tab.run_calculation()
    assert dialog.calc_tab.worker.isRunning()
    print("RUNNING", flush=True)
    mw.close()  # the last window: quits like the host
atexit.register(print, "OTHER HANDLERS RUN")
faulthandler.dump_traceback_later(40, exit=True)
QTimer.singleShot(200, run_then_quit)
sys.exit(app.exec())
"""


@pytest.mark.parametrize("modules", ["first", "reloaded"])
@pytest.mark.parametrize("step", ["obeys", "outlasts"])
def test_quitting_the_host_during_a_run_exits_cleanly(tmp_path, step, modules):
    here = Path(__file__).resolve().parent
    result = subprocess.run(
        [
            sys.executable, "-X", "faulthandler", "-c", _QUIT_SCRIPT,
            str(here), str(here.parent / "pyscf_calculator"), str(tmp_path), step,
            modules,
        ],
        capture_output=True, text=True, encoding="utf-8", timeout=60, check=False,
    )
    assert "RUNNING" in result.stdout, result.stdout + result.stderr
    assert result.returncode == 0, (result.returncode, result.stderr)
    assert "Destroyed while" not in result.stderr
    assert "OTHER HANDLERS RUN" in result.stdout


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


def test_settings_window_survives_drop_hidden_windows_on_reload(
    host, plugin, context, app, monkeypatch, tmp_path
):
    """MoleditPy's _drop_hidden_windows() calls isVisible() on every registered
    window. PLUGIN_SETTINGS must report visible so reload never drops or crashes."""
    settings_win = context.get_window("settings")
    assert isinstance(settings_win, dict)
    assert settings_win.isVisible() is True

    host.open_project({"method": "UHF"}, tmp_path / "p.pmeprj")
    app.processEvents()
    _reload_plugin(host, plugin, context, monkeypatch, tmp_path)
    reloaded_settings = context.get_window("settings")
    assert isinstance(reloaded_settings, dict)
    assert reloaded_settings.isVisible() is True
    assert host.save()["method"] == "UHF"


def test_closing_dialog_updates_already_stored_charge_and_spin(
    host, app, tmp_path
):
    """When charge/spin were already stored (e.g. saved project), edits made
    before closing the dialog must survive reopening instead of reverting."""
    host.open_project(
        {"charge": "0", "spin": "1 (Singlet)"}, tmp_path / "charged.pmeprj"
    )
    app.processEvents()
    tab = host.dialog().calc_tab
    tab.charge_input.setCurrentText("-1")
    tab.spin_input.setCurrentText("2 (Doublet)")
    host.dialog().close()
    host.menu()
    app.processEvents()
    reopened = host.dialog().calc_tab
    assert reopened.charge_input.currentText() == "-1"
    assert reopened.spin_input.currentText() == "2 (Doublet)"


def test_hidden_dialog_auto_detects_after_document_reset_when_reshown(
    host, app, context
):
    from rdkit import Chem

    dlg = host.dialog()
    dlg.reject()  # Esc hides without closeEvent
    assert not dlg.isVisible()
    host.reset()
    context.current_molecule = Chem.MolFromXYZBlock("1\nH\nH 0 0 0\n")
    host.menu()
    app.processEvents()
    assert dlg.isVisible()
    assert dlg.calc_tab.spin_input.currentText() == "2 (Doublet)"
    assert dlg.calc_tab.method_combo.currentText() == "UKS"
