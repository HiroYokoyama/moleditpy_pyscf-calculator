"""Lifecycle regressions: project open / close / Esc / Stop while a job runs,
host logging around a job, and result folders of unfinished optimizations.

Qt is replaced by small stand-ins that keep state (visibility, widget values,
timers run on demand); tests_ui/test_lifecycle.py repeats the dialog cases with
real Qt widgets."""
import importlib
import json
import logging
import os
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

PKG = "_lifecycle_unit"


class _Widget:
    def __init__(self, *args, **kwargs):
        self._visible = False

    def isVisible(self):
        return self._visible

    def show(self):
        self._visible = True

    def hide(self):
        self._visible = False

    def raise_(self):
        pass

    def activateWindow(self):
        pass

    def deleteLater(self):
        pass

    def close(self):
        if not self._visible:
            return True  # as Qt: no closeEvent once the window is hidden
        event = MagicMock()
        self.closeEvent(event)
        if event.ignore.called:
            return False
        self._visible = False
        return True

    def reject(self):
        self._visible = False

    def closeEvent(self, event):
        pass


class _Field:
    """One input widget, whatever its kind."""

    def __init__(self, value):
        self.v = value

    def get(self):
        return self.v

    def set(self, value):
        self.v = value

    currentText = text = value = isChecked = get
    setCurrentText = setText = setValue = setChecked = set

    def findText(self, _text):
        return 0  # offers everything


class _Worker:
    def __init__(self, running=True):
        self.running = running
        self._stop_requested = False
        self._stream = None
        for name in ("log", "result", "error", "finished"):
            setattr(self, f"{name}_signal", MagicMock())

    def isRunning(self):
        return self.running


@pytest.fixture
def plugin(monkeypatch):
    """Load plugin modules against the stand-ins, leaking nothing."""
    core = types.ModuleType("PySide6.QtCore")
    timers = []
    core.QTimer = SimpleNamespace(singleShot=lambda ms, fn: timers.append(fn))
    core.Slot = lambda *a, **k: lambda fn: fn
    core.Signal = lambda *a, **k: MagicMock()
    core.QThread = core.QObject = type("QThread", (), {"__init__": lambda self, *a: None})
    core.Qt = core.QCoreApplication = MagicMock()
    widgets = types.ModuleType("PySide6.QtWidgets")
    widgets.__getattr__ = lambda name: MagicMock(name=name)
    widgets.QWidget = widgets.QDialog = _Widget
    root = types.ModuleType("PySide6")
    root.QtCore, root.QtWidgets = core, widgets
    monkeypatch.setitem(sys.modules, "PySide6", root)
    monkeypatch.setitem(sys.modules, "PySide6.QtCore", core)
    monkeypatch.setitem(sys.modules, "PySide6.QtWidgets", widgets)
    for name in ("PySide6.QtGui", "rdkit", "rdkit.Chem", "pyscf", "pyvista"):
        monkeypatch.setitem(sys.modules, name, MagicMock())
    package = types.ModuleType(PKG)
    package.__path__ = [str(Path(__file__).resolve().parents[1] / "pyscf_calculator")]
    monkeypatch.setitem(sys.modules, PKG, package)

    def load(name):
        module = importlib.import_module(f"{PKG}.{name}")
        return module

    def run_timers():
        while timers:
            timers.pop(0)()

    load.run_timers = run_timers
    yield load
    for name in [n for n in sys.modules if n.startswith(PKG + ".")]:
        del sys.modules[name]


@pytest.fixture
def host(plugin, monkeypatch, tmp_path):
    """The plugin registered with a host that keeps windows and the project
    path like MoleditPy does, with its dialog open."""
    init, gui = plugin("__init__"), plugin("gui")
    calc = plugin("calc_tab")
    init.PLUGIN_SETTINGS.clear()
    monkeypatch.setattr(gui, "_defaults_path", lambda: str(tmp_path / "none.json"))
    windows, mw = {}, MagicMock()
    mw.init_manager.current_file_path = None
    context = MagicMock()
    context.get_main_window.return_value = mw
    context.get_window.side_effect = windows.get
    context.register_window.side_effect = windows.__setitem__

    def build(parent, ctx, settings=None, version=None):
        dlg = gui.PySCFDialog.__new__(gui.PySCFDialog)
        _Widget.__init__(dlg)
        dlg.context, dlg.settings, dlg.version = ctx, settings, version
        dlg.closing = dlg.settings_pending = False
        dlg.struct_source, dlg.calc_history = "Current Editor", []
        tab = calc.CalcTab.__new__(calc.CalcTab)
        for key, attr, _kind, default in gui._FIELDS:
            setattr(tab, attr, _Field(default))
        tab.out_dir_edit = _Field("results")
        tab.scan_params = tab.worker = None
        tab.update_options = MagicMock()
        tab.lines = []
        tab.log = tab.lines.append
        tab.context, tab.parent_dialog = ctx, dlg
        for name in ("btn_scan_config", "run_btn", "stop_btn", "progress_bar"):
            setattr(tab, name, MagicMock())
        dlg.calc_tab = tab
        dlg.vis_tab = MagicMock(load_worker=None, prop_worker=None, _load_generation=0)
        dlg.load_settings()
        return dlg

    monkeypatch.setattr(init, "PySCFDialog", build)
    init.initialize(context)

    def open_project(data, path):
        """The order in MoleditPy's load_json_data()."""
        mw.init_manager.current_file_path = None
        h.reset()
        if data is not None:
            h.load(data)
        mw.init_manager.current_file_path = str(path)

    h = SimpleNamespace(
        reset=context.register_document_reset_handler.call_args[0][0],
        load=context.register_load_handler.call_args[0][0],
        save=context.register_save_handler.call_args[0][0],
        menu=context.add_menu_action.call_args[0][1],
        open_project=open_project,
        context=context,
        dialog=lambda: windows.get("dialog"),
        run_timers=plugin.run_timers,
    )
    h.menu()
    yield h
    init.PLUGIN_SETTINGS.clear()


# ----------------------------------------------- opening a project during a run


def test_save_after_opening_a_project_during_a_run_keeps_its_settings(host, tmp_path):
    dlg = host.dialog()
    worker = dlg.calc_tab.worker = _Worker()
    stored = {"method": "UHF", "basis": "6-31g", "calc_history": [str(tmp_path / "job_9")]}

    host.open_project(dict(stored), tmp_path / "b.pmeprj")

    assert worker._stop_requested
    assert host.save() == stored  # the worker is still exiting
    dlg.on_results({"out_dir": "/a/job_1"})  # queued before the stop
    dlg.calc_tab.on_finished()
    assert host.save() == stored
    host.context.mark_project_modified.assert_not_called()

    worker.running = False
    dlg.calc_tab._on_worker_stopped(worker)
    assert dlg.calc_tab.method_combo.currentText() == "UHF"
    assert dlg.calc_history == stored["calc_history"]
    saved = host.save()
    assert {k: saved[k] for k in stored} == stored


def test_result_queued_by_a_worker_that_just_ended_is_not_added_to_the_new_project(
    host, tmp_path
):
    dlg = host.dialog()
    dlg.calc_tab.worker = _Worker(running=False)  # its QThread.finished is queued
    host.open_project({"calc_history": []}, tmp_path / "b.pmeprj")
    dlg.on_results({"out_dir": "/a/job_1"})
    assert dlg.calc_history == []
    dlg.vis_tab.on_calculation_finished.assert_not_called()


def test_relative_history_is_resolved_against_the_opened_project(
    host, tmp_path, monkeypatch
):
    # tests/test_calc_tab.py replaces it for the whole session
    monkeypatch.setattr(os.path, "isabs", lambda p: str(p).startswith(os.sep))
    (tmp_path / "results" / "job_1").mkdir(parents=True)
    stored = {"out_dir": "results", "calc_history": [os.path.join("results", "job_1")]}
    host.open_project(dict(stored), tmp_path / "b.pmeprj")
    assert host.save()["calc_history"] == stored["calc_history"]
    host.run_timers()
    dlg = host.dialog()
    assert dlg.calc_history == [str(tmp_path / "results" / "job_1")]
    dlg.vis_tab.load_result_folder.assert_called_once()
    assert host.save()["calc_history"] == stored["calc_history"]


def test_new_document_ends_the_pending_state(host, tmp_path):
    dlg = host.dialog()
    dlg.calc_tab.worker = _Worker()
    host.open_project({"method": "UHF"}, tmp_path / "b.pmeprj")
    host.reset()
    assert host.save()["method"] == "RKS"  # the defaults now shown


# --------------------------------------------------------- closing and reopening


def test_menu_after_esc_shows_the_running_dialog_again(host):
    dlg = host.dialog()
    worker = dlg.calc_tab.worker = _Worker()
    dlg.reject()  # Esc: hides without a closeEvent
    assert not dlg.isVisible()
    host.menu()
    assert host.dialog() is dlg and dlg.isVisible()
    assert not dlg.closing and not worker._stop_requested


def test_esc_does_not_hide_a_dialog_waiting_for_its_worker(host):
    dlg = host.dialog()
    worker = dlg.calc_tab.worker = _Worker()
    assert dlg.close() is False
    dlg.reject()
    assert dlg.isVisible()  # its next close() attempt still gets a closeEvent
    worker.running = False
    assert dlg.close() is True and not dlg.isVisible()


def test_project_opened_while_hidden_is_applied_when_shown(host, tmp_path):
    dlg = host.dialog()
    dlg.hide()
    host.open_project({"method": "UHF"}, tmp_path / "b.pmeprj")
    host.run_timers()
    assert host.save() == {"method": "UHF"}
    host.menu()
    assert dlg.calc_tab.method_combo.currentText() == "UHF"


def test_closed_dialog_loads_nothing_when_a_project_is_opened(host, tmp_path):
    (tmp_path / "scan").mkdir()
    old = host.dialog()
    old.close()
    stored = {"method": "UHF", "calc_history": [str(tmp_path / "scan")]}
    host.open_project(dict(stored), tmp_path / "b.pmeprj")
    host.run_timers()
    old.vis_tab.load_result_folder.assert_not_called()
    assert host.save() == stored
    host.menu()
    new = host.dialog()
    assert new is not old
    assert new.calc_tab.method_combo.currentText() == "UHF"


def test_autoload_is_dropped_when_the_dialog_was_closed_meanwhile(host, tmp_path):
    dlg = host.dialog()
    dlg.settings["calc_history"] = [str(tmp_path)]
    dlg.load_settings()
    dlg.close()
    host.run_timers()
    dlg.vis_tab.load_result_folder.assert_not_called()


def test_settings_survive_closing_and_reopening(host):
    tab = host.dialog().calc_tab
    tab.method_combo.setCurrentText("UKS")
    tab.basis_combo.setCurrentText("def2-svp")
    tab.charge_input.setCurrentText("1")
    host.dialog().close()
    settings = host.dialog().settings
    host.menu()
    tab = host.dialog().calc_tab
    assert tab.method_combo.currentText() == "UKS"
    assert tab.basis_combo.currentText() == "def2-svp"
    # stored charge/spin would switch off detection for the next molecule
    assert "charge" not in settings and "spin" not in settings


# ------------------------------------------------------------------ after Stop


def test_signals_queued_before_stop_are_ignored(host, plugin, monkeypatch):
    dlg = host.dialog()
    box = MagicMock()
    monkeypatch.setattr(plugin("calc_tab"), "QMessageBox", box)
    dlg.calc_tab.worker = _Worker()
    dlg.calc_tab.stop_calculation()
    dlg.calc_tab.on_finished()
    dlg.calc_tab.on_error("late")
    assert not any("Calculation Finished" in line for line in dlg.calc_tab.lines)
    host.context.mark_project_modified.assert_not_called()
    box.critical.assert_not_called()


def test_failed_run_leaves_the_shown_optimized_structure_loadable(
    host, plugin, monkeypatch, tmp_path
):
    dlg, calc = host.dialog(), plugin("calc_tab")
    dlg.btn_load_geom = MagicMock()
    tab = dlg.calc_tab
    tab.nstates_input = _Field(3)
    tab.log_text = MagicMock()
    tab.out_dir_edit.setText(str(tmp_path))
    monkeypatch.setattr(calc, "PySCFWorker", lambda xyz, config: _Worker())
    monkeypatch.setattr(calc, "connect_queued", lambda *a, **k: None)
    monkeypatch.setattr(calc, "rdkit_to_xyz", lambda mol: "1\nx\nHe 0 0 0")
    monkeypatch.setattr(_Worker, "finished", MagicMock(), raising=False)
    monkeypatch.setattr(_Worker, "start", lambda self: None, raising=False)
    for name in ("_confirm_charge", "_confirm_hidden_hydrogens"):
        monkeypatch.setattr(tab, name, lambda mol: True, raising=False)
    monkeypatch.setattr(tab, "_isotope_masses", lambda mol: {}, raising=False)
    tab.run_calculation()
    assert isinstance(tab.worker, _Worker)
    # only the load of a new result decides about the button
    dlg.btn_load_geom.setEnabled.assert_not_called()


def test_worker_messages_reach_the_log_file_after_stop(plugin):
    mod = plugin("worker")
    signal, log_file = MagicMock(), MagicMock()
    worker = SimpleNamespace(log_signal=signal)
    worker._stream = mod.StreamToSignal(signal, target_stream=log_file)
    worker._stream.close()  # what Stop does
    mod._log_to_file(worker, "stopped.\n")
    log_file.write.assert_called_once_with("stopped.\n")
    signal.emit.assert_not_called()


# -------------------------------------------------------------- output capture


def test_capture_starts_without_standard_streams(plugin, monkeypatch, tmp_path):
    mod = plugin("worker")
    fake_os = SimpleNamespace(
        dup=lambda fd: 100 + fd, dup2=lambda a, b: None, close=lambda fd: None
    )
    monkeypatch.setattr(mod, "os", fake_os)
    monkeypatch.setattr(sys, "stdout", None)
    monkeypatch.setattr(sys, "stderr", None)
    with mod.CaptureStdOut(str(tmp_path / "out")) as fh:
        fh.write("x")
    assert (tmp_path / "out").read_text() == "x"


@pytest.mark.parametrize("job_reconfigures", [True, False])
def test_job_leaves_the_host_root_logger_alone(plugin, job_reconfigures):
    mod = plugin("worker")
    root = logging.getLogger()
    before, level = root.handlers[:], root.level
    ours, late, stream = MagicMock(level=0), MagicMock(level=0), MagicMock()
    try:
        root.addHandler(ours)
        root.setLevel(logging.WARNING)
        with mod._root_logging_kept(stream):
            if job_reconfigures:  # logging.config.fileConfig in geomeTRIC
                for h in root.handlers[:]:
                    root.removeHandler(h)
                root.addHandler(logging.StreamHandler(stream))
                root.setLevel(logging.INFO)
            root.addHandler(late)  # the host's own change during the job
        assert root.handlers == [*before, ours, late]
        assert root.level == logging.WARNING
        logging.getLogger("lifecycle").warning("after the job")
        ours.handle.assert_called_once()
        stream.write.assert_not_called()
    finally:
        for h in root.handlers[:]:
            root.removeHandler(h)
        for h in before:
            root.addHandler(h)
        root.setLevel(level)


# ------------------------------------------------------------ job_status.json


def _status(path):
    return json.loads((path / "job_1" / "job_status.json").read_text())


@pytest.mark.parametrize(
    "case, expected",
    [
        ("completed", {"status": "completed", "opt_converged": False}),
        ("stopped", {"status": "stopped"}),
        ("failed", {"status": "failed"}),
        ("raised", {"status": "failed"}),
    ],
)
def test_job_folder_records_how_the_job_ended(plugin, monkeypatch, tmp_path, case, expected):
    import contextlib

    mod = plugin("worker")

    @contextlib.contextmanager
    def output(worker, log_file):
        yield MagicMock()

    monkeypatch.setattr(mod, "redirected_output", output)
    worker = mod.PySCFWorker("H 0 0 0", {"out_dir": str(tmp_path)})
    seen = []

    def job(stream):
        seen.append(_status(tmp_path))
        if case == "completed":
            worker._write_job_status("completed", opt_converged=False)
        elif case == "stopped":
            worker._stop_requested = True
        elif case == "raised":
            raise RuntimeError("boom")

    monkeypatch.setattr(worker, "_run_job", job)
    worker.run()
    assert seen == [{"status": "running"}]  # what a killed process leaves
    assert _status(tmp_path) == expected


# ------------------------------------------- what reaches the editor afterwards

WATER, METHANE = ["O", "H", "H"], ["C", "H", "H", "H", "H"]


@pytest.fixture
def vis(plugin, monkeypatch, tmp_path):
    mod = plugin("vis_tab")
    # molecules are lists of symbols here; the real check is in tests_real
    monkeypatch.setattr(
        mod,
        "has_atoms_of_xyz",
        lambda mol, xyz: mol == [ln.split()[0] for ln in xyz.splitlines()[2:]],
        raising=False,
    )
    tab = mod.VisTab.__new__(mod.VisTab)
    for name in ["context", "parent_dialog", "visualizer", "mapped_visualizer", "btn_show_diagram", "btn_run_analysis", "btn_show_thermo", "btn_load_geom", "result_path_display", "lbl_struct_source", "vis_controls", "mapped_group", "file_list", "orb_list", "clear_3d_actors", "close_result_windows", "populate_analysis_options", "finalize_load", "update_geometry", "load_worker", "disable_existing_analysis_items"]:
        setattr(tab, name, MagicMock())
    tab.freq_vis = tab.freq_dock = None
    tab.parent_dialog.closing = tab.load_worker._stop_requested = False
    tab.parent_dialog.struct_source = "Current Editor"
    tab.lines = []
    tab.log = tab.lines.append
    tab.context.current_molecule = WATER
    folder = tmp_path / "job_4"
    folder.mkdir()
    (folder / "pyscf_input.py").write_text("# Job Type: Geometry Optimization\n")

    def load(status=None, new_job=False):
        tab.loading_update_struct = True
        tab._pending_is_opt = new_job
        result = {
            "out_dir": str(folder),
            "chkfile": str(folder / "pyscf.chk"),
            "loaded_xyz": "3\nx\nO 0 0 0\nH 0 0 1\nH 0 1 0",
        }
        if status:
            result["job_status"] = status
        tab.on_load_finished(result)
        plugin.run_timers()
        return tab.update_geometry.called

    tab.load = load
    tab.source = lambda: tab.lbl_struct_source.setText.call_args[0][0]
    return tab


def test_new_optimization_is_applied_to_the_submitted_molecule(vis):
    assert vis.load({"status": "completed", "opt_converged": True}, new_job=True)
    assert vis.parent_dialog.struct_source.startswith("optimized from job_4 (")


@pytest.mark.parametrize("editor", [METHANE, ["H", "O", "H"], None])
def test_new_optimization_does_not_replace_a_changed_molecule(vis, editor):
    vis.context.current_molecule = editor
    assert not vis.load({"status": "completed", "opt_converged": True}, new_job=True)
    vis.btn_load_geom.setEnabled.assert_called_with(True)
    assert vis.parent_dialog.struct_source == "Current Editor"
    assert any("changed during the run" in line for line in vis.lines)
    vis.finalize_load.assert_called_once()  # the rest of the result is shown
    vis.load_optimized_geometry()  # on request it is loaded
    assert vis.update_geometry.called
    assert vis.parent_dialog.struct_source.startswith("optimized from job_4")


@pytest.mark.parametrize(
    "status, text",
    [
        ({"status": "running"}, "DID NOT COMPLETE"),
        ({"status": "stopped"}, "STOPPED"),
        ({"status": "failed"}, "FAILED"),
        ({"status": "completed", "opt_converged": False}, "NOT CONVERGED"),
    ],
)
def test_unfinished_optimization_is_not_put_into_the_editor(vis, status, text):
    assert not vis.load(status)
    assert text in "".join(vis.lines) and text in vis.source()
    vis.btn_load_geom.setEnabled.assert_called_with(True)
    vis.finalize_load.assert_called_once()
    vis.load_optimized_geometry()
    assert text in vis.source() and "optimized from" not in vis.source()


@pytest.mark.parametrize("status", [None, {"status": "completed", "opt_converged": True}])
def test_finished_or_older_optimization_folder_loads_as_before(vis, status):
    vis.context.current_molecule = METHANE  # an explicit load replaces it
    assert vis.load(status)
    assert "optimized from job_4" in vis.source()


def test_new_unconverged_optimization_is_applied_but_labelled(vis):
    assert vis.load({"status": "completed", "opt_converged": False}, new_job=True)
    assert "NOT CONVERGED" in vis.source() and "optimized from" not in vis.source()
