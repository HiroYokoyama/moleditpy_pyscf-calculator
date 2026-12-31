import contextlib
import json
import logging
import os
import traceback

from PySide6.QtCore import QTimer, Slot
from PySide6.QtWidgets import (
    QDialog,
    QMessageBox,
    QTabWidget,
    QToolTip,
    QVBoxLayout,
    QWidget,
)

logger = logging.getLogger(__name__)

# Local Imports
try:
    from .calc_tab import CalcTab
    from .scan_dialog import ScanDialog
    from .scan_results import ScanResultDialog
    from .vis_tab import VisTab
    from .worker import LoadWorker, PropertyWorker, PySCFWorker
except ImportError:
    traceback.print_exc()
    PySCFWorker = None
    LoadWorker = None
    PropertyWorker = None
    ScanDialog = None
    ScanResultDialog = None
    CalcTab = None
    VisTab = None


# Every persisted Calculation-tab setting, once: (settings key, CalcTab
# widget attribute, widget kind, default). Saving, restoring and "Save as
# Default" all walk this table, so a new option cannot be half-persisted
# (Break Initial Guess Symmetry once was missing from three of the four
# hand-written lists).
_FIELDS = (
    ("job_type", "job_type_combo", "combo", "Optimization + Frequency"),
    ("method", "method_combo", "combo", "RKS"),
    ("functional", "functional_combo", "combo", "b3lyp"),
    ("nstates", "nstates_input", "int", 10),
    ("basis", "basis_combo", "combo", "sto-3g"),
    ("charge", "charge_input", "combo", "0"),
    ("spin", "spin_input", "combo", "1 (Singlet)"),
    ("threads", "spin_threads", "int", 0),
    ("memory", "spin_memory", "int", 4000),
    ("check_symmetry", "check_symmetry", "bool", False),
    ("break_symmetry", "check_break_sym", "bool", False),
    ("hessian", "hessian_combo", "combo", "Analytic"),
    ("dispersion", "dispersion_combo", "combo", "None"),
    ("temperature", "spin_temperature", "float", 298.15),
    ("pressure_atm", "spin_pressure", "float", 1.0),
    ("spin_cycles", "spin_cycles", "int", 100),
    ("conv_tol", "edit_conv", "line", "1e-9"),
    ("grid_level", "spin_grid_level", "int", 3),
    ("solvent", "solvent_combo", "combo", "None (Vacuum)"),
)
# Per-molecule, so not part of the user's global defaults.
_NOT_IN_DEFAULTS = ("charge", "spin")

_GETTERS = {
    "combo": lambda w: w.currentText(),
    "line": lambda w: w.text(),
    "int": lambda w: w.value(),
    "float": lambda w: w.value(),
    "bool": lambda w: w.isChecked(),
}


def _as_bool(value):
    """A stored on/off setting; a hand-edited "false" must not read as True."""
    if isinstance(value, str):
        text = value.strip().lower()
        if text in ("true", "false"):
            return text == "true"
    elif isinstance(value, (bool, int)):
        return bool(value)
    raise ValueError(f"not true or false: {value!r}")


_SETTERS = {
    "combo": lambda w, v: w.setCurrentText(str(v)),
    "line": lambda w, v: w.setText(str(v)),
    "int": lambda w, v: w.setValue(int(v)),
    "float": lambda w, v: w.setValue(float(v)),
    "bool": lambda w, v: w.setChecked(_as_bool(v)),
}


def _read_fields(calc_tab, keys=None):
    return {
        key: _GETTERS[kind](getattr(calc_tab, attr))
        for key, attr, kind, _ in _FIELDS
        if keys is None or key in keys
    }


def _same_value(kind, wanted, got):
    try:
        if kind == "int":
            return int(wanted) == int(got)
        if kind == "float":
            return abs(float(wanted) - float(got)) <= 1e-9 * max(1.0, abs(float(wanted)))
        if kind == "bool":
            return _as_bool(wanted) == bool(got)
    except (TypeError, ValueError, OverflowError):
        return False
    return str(wanted) == str(got)


def _offer_charge(combo, value):
    """Add a stored charge that the list does not offer, as Auto Detect does."""
    with contextlib.suppress(TypeError, ValueError):
        text = str(int(value))
        if combo.findText(text) == -1:
            combo.addItem(text)


def _write_fields(calc_tab, values):
    """Apply every known key present in values; a malformed stored value
    is logged and skipped instead of aborting the whole restore.

    Returns [(key, stored value, value now shown)] for every setting that
    did not come back as stored: a combo silently keeps its old choice for
    an option it does not have (renamed or removed), and a spin box clamps
    to its range, so a restored job could otherwise run with different
    settings than the ones saved."""
    mismatches = []
    for key, attr, kind, _ in _FIELDS:
        if key not in values:
            continue
        widget = getattr(calc_tab, attr)
        if key == "charge":
            _offer_charge(widget, values[key])
        try:
            _SETTERS[kind](widget, values[key])
        except (TypeError, ValueError, OverflowError) as exc:
            logger.warning("ignoring stored %s=%r: %s", key, values[key], exc)
        try:
            shown = _GETTERS[kind](widget)
        except (TypeError, ValueError, AttributeError, RuntimeError):
            continue
        if not _same_value(kind, values[key], shown):
            mismatches.append((key, values[key], shown))
    return mismatches


def _mismatch_message(mismatches, source):
    lines = [
        f"  {key}: saved {wanted!r}, using {got!r}" for key, wanted, got in mismatches
    ]
    return (
        f"WARNING: {len(mismatches)} {source} setting"
        f"{'s' if len(mismatches) != 1 else ''} could not be restored as saved "
        "(option no longer available or out of range):\n" + "\n".join(lines)
    )


def _defaults_path():
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "settings.json")


def _project_path(context):
    mw = context.get_main_window()
    return getattr(getattr(mw, "init_manager", None), "current_file_path", None)


def follow_save_as(context, settings):
    """Keep a relative result history right when this save is a Save As.

    The host sets the new path only after the save handlers, so the file just
    written counts from the old folder: correct the settings and ask to save again."""
    old_path = _project_path(context)
    history = settings.get("calc_history") or []
    if not old_path or all(os.path.isabs(str(h)) for h in history):
        return

    def rebase():
        new_path = _project_path(context)
        old_dir = os.path.dirname(os.path.abspath(old_path))
        new_dir = os.path.dirname(os.path.abspath(new_path or old_path))
        # another list: a project was opened right after the save
        if new_dir == old_dir or settings.get("calc_history") is not history:
            return
        rebased = []
        for entry in history:
            full = os.path.normpath(os.path.join(old_dir, str(entry)))
            try:
                rebased.append(os.path.relpath(full, new_dir))
            except ValueError:  # another drive on Windows
                rebased.append(full)
        settings["calc_history"] = rebased
        context.mark_project_modified()
        context.show_status_message(
            "The project is in another folder now. Save it once more to keep "
            "the links to its PySCF results.",
            10000,
        )

    QTimer.singleShot(0, rebase)


class PySCFDialog(QDialog):
    def __init__(self, parent=None, context=None, settings=None, version=None):
        super().__init__(parent)
        self.context = context
        self.settings = settings if settings is not None else {}
        self.closing = False
        # True while self.settings holds an opened project's settings that the
        # controls do not show yet; nothing may be written into it until then.
        self.settings_pending = False
        self._needs_auto_detect = False
        self.struct_source = "Current Editor"
        self.calc_history = []

        title = "PySCF Calculator"
        self.version = version
        if version:
            title += f" v{version}"
        self.setWindowTitle(title)

        self.resize(600, 700)

        # Load Settings (Pre-UI) to ensure defaults logic
        # But we need UI to populate.

        self.setup_ui()
        self.load_settings()
        # CalcTab.setup_ui() already schedules initial auto-detect for a fresh
        # dialog; only subsequent resets / project loads defer to showEvent.
        self._needs_auto_detect = False

    def setup_ui(self):
        main_layout = QVBoxLayout(self)
        self.tabs = QTabWidget()
        main_layout.addWidget(self.tabs)

        # === TAB 1: Calculation ===
        if CalcTab:
            self.calc_tab = CalcTab(self, self.context, self.settings)
            self.tabs.addTab(self.calc_tab, "Calculation")
        else:
            self.tabs.addTab(QWidget(), "Calc (Error)")

        # === TAB 2: Visualization ===
        if VisTab:
            self.vis_tab = VisTab(self, self.context)
            self.tabs.addTab(self.vis_tab, "Visualization")
        else:
            self.tabs.addTab(QWidget(), "Vis (Error)")

        # The tabs reach shared widgets through the dialog
        # (e.g. VisTab uses parent_dialog.out_dir_edit / progress_bar).
        self.update_proxies()

    def update_proxies(self):
        # Create proxies for properties that tabs might expect on parent
        # or that I want to expose for convenience.
        if getattr(self, "calc_tab", None) is not None:
            self.out_dir_edit = self.calc_tab.out_dir_edit
            self.progress_bar = self.calc_tab.progress_bar
            self.run_btn = self.calc_tab.run_btn
            self.stop_btn = self.calc_tab.stop_btn
            self.job_type_combo = self.calc_tab.job_type_combo
            self.method_combo = self.calc_tab.method_combo
            self.functional_combo = self.calc_tab.functional_combo
            self.basis_combo = self.calc_tab.basis_combo
            self.charge_input = self.calc_tab.charge_input
            self.spin_input = self.calc_tab.spin_input
            self.spin_threads = self.calc_tab.spin_threads
            self.spin_memory = self.calc_tab.spin_memory
            self.check_symmetry = self.calc_tab.check_symmetry
            self.check_break_sym = self.calc_tab.check_break_sym
            self.spin_cycles = self.calc_tab.spin_cycles
            self.edit_conv = self.calc_tab.edit_conv
            self.spin_grid_level = self.calc_tab.spin_grid_level

        if getattr(self, "vis_tab", None) is not None:
            self.btn_load_geom = self.vis_tab.btn_load_geom

    def log(self, message):
        if self.closing:
            return
        if getattr(self, "calc_tab", None) is not None:
            self.calc_tab.log(message)
        elif getattr(self, "vis_tab", None) is not None:
            logger.warning("%s", message)

    @Slot(dict)
    def on_results(self, result_data):
        if self.closing or getattr(getattr(getattr(self, "calc_tab", None), "worker", None), "_stop_requested", False) is True:
            return
        if getattr(self, "settings_pending", False) is True:
            self.log("Result not loaded: another project was opened during the calculation.")
            return
        # Called by CalcTab worker

        self.log("Processing results...")

        # Update History
        out_dir = result_data.get("out_dir", None)
        if out_dir:
            self.calc_history.append(out_dir)
            # Limit history
            if len(self.calc_history) > 10:
                self.calc_history.pop(0)
            self.update_internal_state()  # Save settings

        # Mark project as modified
        if self.context:
            self.context.mark_project_modified()
        # Delegate to VisTab
        if getattr(self, "vis_tab", None) is not None:
            self.vis_tab.on_calculation_finished(result_data)

    @Slot(str)
    def on_error(self, err_msg, worker=None):
        if getattr(self, "closing", False) is True:
            return
        if worker is not None and getattr(worker, "_stop_requested", False) is True:
            return
        self.log(f"\nERROR: {err_msg}")
        QMessageBox.critical(self, "Error", err_msg)

    def _safe_stop_worker(self, worker):
        if worker:
            # Also for one that has just ended: its queued result is stale now.
            worker._stop_requested = True
        if worker and worker.isRunning():
            if getattr(worker, "_stream", None):
                worker._stream.close()  # only sets a flag

            # Each signal on its own (LoadWorker has no log/result signal):
            # PySide6 raises TypeError for one with no connections, and a
            # single try used to leave every later signal connected.
            for name in (
                "finished_signal",
                "error_signal",
                "log_signal",
                "result_signal",
            ):
                sig = getattr(worker, name, None)
                if sig is not None:
                    with contextlib.suppress(TypeError, RuntimeError):
                        sig.disconnect()

    def _keep_settings_on_close(self):
        """Keep the controls' values for the next time the dialog is opened.

        Charge and spin are only updated when already stored: introducing them
        on a fresh dialog would stop the next dialog from detecting those of
        the molecule then in the editor, while leaving previously stored values
        untouched would revert user edits on reopen."""
        if (
            getattr(self, "settings_pending", False) is True
            or getattr(self, "calc_tab", None) is None
        ):
            return
        keys = [f[0] for f in _FIELDS if f[0] not in _NOT_IN_DEFAULTS]
        self.settings.update(_read_fields(self.calc_tab, keys))
        for key in _NOT_IN_DEFAULTS:
            if key in self.settings:
                self.settings[key] = _read_fields(self.calc_tab, [key])[key]
        self.settings["auto_method_from"] = self.calc_tab.auto_method_from
        self.settings["out_dir"] = self.calc_tab.out_dir_edit.text()
        self.settings["scan_params"] = getattr(self.calc_tab, "scan_params", None)

    def _close_scan_config_dialog(self):
        calc_tab = getattr(self, "calc_tab", None)
        dlg = getattr(calc_tab, "_scan_config_dlg", None)
        if dlg is not None:
            with contextlib.suppress(AttributeError, RuntimeError):
                dlg.close()
            calc_tab._scan_config_dlg = None

    def _run_deferred_auto_detect(self):
        if (
            not getattr(self, "_needs_auto_detect", False)
            or getattr(self, "settings_pending", False) is True
            or getattr(self, "closing", False) is True
        ):
            return
        if (
            self.context is not None
            and getattr(self.context, "current_molecule", None) is not None
            and getattr(self, "calc_tab", None) is not None
        ):
            self._needs_auto_detect = False
            self.calc_tab._auto_detect_on_open()

    def showEvent(self, event):
        super().showEvent(event)
        self._run_deferred_auto_detect()

    def _has_running_worker(self):
        workers = [
            getattr(getattr(self, "calc_tab", None), "worker", None),
            getattr(getattr(self, "vis_tab", None), "load_worker", None),
            getattr(getattr(self, "vis_tab", None), "prop_worker", None),
        ]
        return any(w is not None and w.isRunning() for w in workers)

    def reject(self):
        """Esc hides the dialog without a closeEvent. Not while it waits for
        a worker to exit: a hidden dialog's close() would not wait any more."""
        if self.closing and self._has_running_worker():
            return
        super().reject()

    def closeEvent(self, event):
        if not self.closing:
            self._keep_settings_on_close()
        self.closing = True
        self._close_scan_config_dialog()

        # Stop CalcTab Worker
        if getattr(self, "calc_tab", None) is not None:
            self.calc_tab.stop_calculation()

        # Cleanup VisTab Actors/Workers
        if getattr(self, "vis_tab", None) is not None:
            self._safe_stop_worker(self.vis_tab.load_worker)
            self._safe_stop_worker(self.vis_tab.prop_worker)

        if self._has_running_worker():
            event.ignore()
            # Retain the dialog and its workers until native calls return.
            QTimer.singleShot(100, self.close)
            return

        if getattr(self, "vis_tab", None) is not None:
            self.vis_tab.clear_3d_actors()
            self.vis_tab.close_freq_window()
            self.vis_tab.close_result_windows()

            # Close Dock
            if self.vis_tab.freq_dock:
                self.vis_tab.freq_dock.close()

        super().closeEvent(event)

    def on_document_reset(self):
        """Callback to reset plugin state when the document is reset (File -> New)."""
        self.settings_pending = False
        self._needs_auto_detect = True
        self._close_scan_config_dialog()
        # Abort workers
        if getattr(self, "calc_tab", None) is not None:
            self.calc_tab.stop_calculation()
            if self.calc_tab.worker is not None:
                # Also for one that has just ended: its queued result belongs
                # to the discarded document.
                self.calc_tab.worker._stop_requested = True

            # Clear any Scan configuration from the discarded document —
            # atom indices in scan_params refer to the old molecule and
            # would silently be reused (without re-prompting the user) if a
            # Scan job type is selected again after File -> New.
            self.calc_tab.scan_params = None

        self._clear_vis_tab_state()

        # Clear internal state
        self.struct_source = "Current Editor"
        self.calc_history = []
        if "calc_history" in self.settings:
            self.settings["calc_history"] = []

        if "associated_filename" in self.settings:
            del self.settings["associated_filename"]

        # Reset Defaults
        self.apply_defaults()
        if getattr(self, "calc_tab", None) is not None:
            self.calc_tab.update_options()

        if getattr(self, "vis_tab", None) is not None:
            self.vis_tab.lbl_struct_source.setText("")

        self.log("Document reset: Plugin state cleared.")

    def _clear_vis_tab_state(self):
        """Clear visualization state so a discarded/previous project cannot leak."""
        if getattr(self, "vis_tab", None) is None:
            return
        self._safe_stop_worker(self.vis_tab.load_worker)
        self._safe_stop_worker(self.vis_tab.prop_worker)
        self.vis_tab._load_generation = getattr(self.vis_tab, "_load_generation", 0) + 1

        self.vis_tab.clear_3d_actors()
        self.vis_tab.chkfile_path = None
        self.vis_tab.mo_data = None
        self.vis_tab.freq_data = None
        self.vis_tab.thermo_data = None
        self.vis_tab.orb_list.clear()
        self.vis_tab.file_list.clear()
        self.vis_tab.result_path_display.clear()
        self.vis_tab.btn_load_geom.setEnabled(False)
        self.vis_tab.btn_run_analysis.setEnabled(False)
        self.vis_tab.btn_show_diagram.setEnabled(False)
        self.vis_tab.btn_show_thermo.setEnabled(False)

        self.vis_tab.close_freq_window()
        self.vis_tab.close_result_windows()

        # Clear stale visualization state so the Isovalue/Opacity/ESP
        # controls (which stay enabled and connected to their update
        # slots) don't silently redraw a cube file or grid belonging to
        # the document that was just discarded.
        self.vis_tab.last_out_dir = None
        self.vis_tab.optimized_xyz = None
        self.vis_tab.loaded_file = None
        self.vis_tab.mode = "standard"
        self.vis_tab.visualizer = None
        self.vis_tab.mapped_visualizer = None
        if getattr(self.vis_tab, "vis_controls", None) is not None:
            self.vis_tab.vis_controls.setEnabled(False)
        if getattr(self.vis_tab, "mapped_group", None) is not None:
            self.vis_tab.mapped_group.hide()

    def save_custom_defaults(self):
        if getattr(self, "calc_tab", None) is None:
            return
        keys = [f[0] for f in _FIELDS if f[0] not in _NOT_IN_DEFAULTS]
        local_settings = _read_fields(self.calc_tab, keys)
        local_settings["root_path"] = self.calc_tab.out_dir_edit.text()
        try:
            with open(_defaults_path(), "w", encoding="utf-8") as f:
                json.dump(local_settings, f, indent=4)
            self.log("Default settings saved.")
            QToolTip.showText(self.cursor().pos(), "Defaults Saved!", self)
        except (OSError, TypeError) as e:
            self.log(f"Failed to save default settings: {e}")

    def apply_defaults(self):
        defaults = {key: default for key, _, _, default in _FIELDS}
        defaults["root_path"] = os.path.join(os.path.expanduser("~"), "PySCF_Results")
        defaults["scan_params"] = None

        # The user's "Save as Default" choices override the built-ins
        json_path = _defaults_path()
        if os.path.exists(json_path):
            try:
                with open(json_path, "r", encoding="utf-8") as f:
                    user_defaults = json.load(f)
                if not isinstance(user_defaults, dict):
                    raise TypeError(f"{json_path} is not a JSON object")
                defaults.update(user_defaults)
            except (OSError, ValueError, TypeError) as _e:
                logger.warning("user defaults not readable: %s", _e)

        if getattr(self, "calc_tab", None) is None:
            return
        bad = _write_fields(self.calc_tab, defaults)
        self.calc_tab.auto_method_from = None
        if bad:
            self.log(_mismatch_message(bad, "default"))
        self.calc_tab.out_dir_edit.setText(str(defaults["root_path"]))
        if defaults.get("scan_params"):
            self.calc_tab.scan_params = defaults["scan_params"]
            if "Scan" in str(defaults["job_type"]) and hasattr(
                self.calc_tab, "btn_scan_config"
            ):
                self.calc_tab.btn_scan_config.show()

    def on_project_loaded(self):
        """self.settings now holds an opened project's settings: show them.

        Not at once: the host sets the project path (the base of a relative
        history) only after the load handlers, and a calculation of the
        previous project may still be exiting."""
        self.settings_pending = True
        if self.closing or not self.isVisible():
            return  # applied when shown again, or by the next dialog
        if getattr(getattr(self, "calc_tab", None), "worker", None) is not None:
            self.log(
                "Project loaded while a calculation is still exiting; its "
                "settings are applied when the calculation has stopped."
            )
            return
        QTimer.singleShot(0, self.apply_pending_settings)

    def apply_pending_settings(self):
        if (
            not self.settings_pending
            or self.closing
            or not self.isVisible()
            or getattr(getattr(self, "calc_tab", None), "worker", None) is not None
        ):
            return
        self.settings_pending = False
        self.load_settings()

    def load_settings(self):
        # Clear any visualization state from a previously open project so an
        # open dialog never retains stale results or optimized_xyz when the
        # newly loaded project has no calculation history.
        self._close_scan_config_dialog()
        self._clear_vis_tab_state()
        self.apply_defaults()

        s = self.settings
        self._needs_auto_detect = "charge" not in s and "spin" not in s
        if getattr(self, "calc_tab", None) is not None:
            bad = _write_fields(self.calc_tab, s)
            self.calc_tab.auto_method_from = s.get("auto_method_from")
            if bad:
                self.log(_mismatch_message(bad, "saved"))
            if "out_dir" in s:
                self.calc_tab.out_dir_edit.setText(s["out_dir"])
            if "scan_params" in s:
                self.calc_tab.scan_params = s["scan_params"]
            else:
                self.calc_tab.scan_params = None

        raw_history = s.get("calc_history", [])
        self.calc_history = []

        project_dir = None
        if self.context:
            try:
                mw = self.context.get_main_window()
                current_path = getattr(
                    getattr(mw, "init_manager", None), "current_file_path", None
                )
                if current_path:
                    project_dir = os.path.dirname(os.path.abspath(current_path))
            except (AttributeError, RuntimeError) as _e:
                logger.warning("load_settings project_dir silenced: %s", _e)

        for h_path in raw_history:
            final_path = h_path
            try:
                if not os.path.isabs(h_path) and project_dir:
                    final_path = os.path.normpath(os.path.join(project_dir, h_path))
            except (TypeError, ValueError) as _e:
                logger.warning("load_settings relpath silenced: %s", _e)
            self.calc_history.append(final_path)

        loaded_source = s.get("struct_source", None)
        if loaded_source:
            self.struct_source = loaded_source

        if getattr(self, "vis_tab", None) is not None and self.struct_source:
            self.vis_tab.lbl_struct_source.setText(
                f"Structure Source: {self.struct_source}"
            )

        if self.calc_history:
            last_path = self.calc_history[-1]
            if os.path.exists(last_path) and os.path.isdir(last_path):
                self.log(f"Auto-loading latest result: {last_path}")
                if getattr(self, "vis_tab", None) is not None:
                    QTimer.singleShot(200, lambda: self._auto_load(last_path))
            else:
                self.log(f"WARNING: the latest result was not found: {last_path}")

    def _auto_load(self, path):
        """Load the opened project's latest result, once the result load or
        cube generation of the previous project has exited."""
        if (
            self.closing
            or self.calc_history[-1:] != [path]
            or getattr(getattr(self, "calc_tab", None), "worker", None) is not None
        ):
            return  # closed, another project opened, or a calculation is running
        if self.vis_tab.load_worker is not None or self.vis_tab.prop_worker is not None:
            QTimer.singleShot(200, lambda: self._auto_load(path))
            return
        self.vis_tab.load_result_folder(path, update_structure=False)

    def update_internal_state(self):
        # Syncs UI to self.settings for saving project
        if getattr(self, "settings_pending", False) is True:
            return  # the controls still show the previous project
        # A closed dialog stored its controls when it closed, without the
        # charge and spin that the next one is to detect.
        if (
            getattr(self, "calc_tab", None) is not None
            and getattr(self, "closing", False) is not True
        ):
            self.settings.update(_read_fields(self.calc_tab))
            self.settings["auto_method_from"] = self.calc_tab.auto_method_from
            self.settings["out_dir"] = self.calc_tab.out_dir_edit.text()
            self.settings["scan_params"] = getattr(self.calc_tab, "scan_params", None)

        self.settings["version"] = self.version

        # History
        history_to_save = self.calc_history
        if getattr(self, "calc_tab", None) is not None:
            out_dir_val = self.calc_tab.out_dir_edit.text().strip()
            is_relative_setting = not os.path.isabs(out_dir_val)
            if is_relative_setting:
                try:
                    mw = self.context.get_main_window()
                    current_path = getattr(
                        getattr(mw, "init_manager", None), "current_file_path", None
                    )
                    if current_path:
                        project_dir = os.path.dirname(os.path.abspath(current_path))
                        relative_history = []
                        for h_path in self.calc_history:
                            try:
                                rel = os.path.relpath(h_path, project_dir)
                                relative_history.append(rel)
                            except ValueError:  # e.g. another drive on Windows
                                relative_history.append(h_path)
                        history_to_save = relative_history
                except (AttributeError, RuntimeError, TypeError) as _e:
                    logger.warning("update_internal_state relpath silenced: %s", _e)

        self.settings["calc_history"] = history_to_save
        self.settings["struct_source"] = self.struct_source

        try:
            if self.context:
                mw = self.context.get_main_window()
                if hasattr(mw, "init_manager") and mw.init_manager.current_file_path:
                    self.settings["associated_filename"] = os.path.basename(
                        mw.init_manager.current_file_path
                    )
        except (AttributeError, RuntimeError, TypeError) as _e:
            logger.warning("update_internal_state associated_filename silenced: %s", _e)

    def save_settings(self):
        self.update_internal_state()
