import csv
import glob
import logging
import math
import os
import re

from PySide6.QtCore import Qt, QTimer, Slot
from PySide6.QtWidgets import (
    QAbstractItemView,
    QColorDialog,
    QComboBox,
    QDialog,
    QDockWidget,
    QDoubleSpinBox,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QSlider,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ._qt_callbacks import connect_queued, guard_quit

logger = logging.getLogger(__name__)

# What tearing down a Qt widget / pyvista actor can legitimately raise: the
# C++ object is already deleted (RuntimeError) or the host main window has
# no such manager (AttributeError). Neither is an error during cleanup.
_GONE = (RuntimeError, AttributeError)


def _teardown(action, what):
    """Run one cleanup call, tolerating an object that is already gone."""
    try:
        action()
    except _GONE as exc:
        logger.debug("%s skipped: %s", what, exc)


# Local Imports
try:
    from .energy_diag import EnergyDiagramDialog
    from .scan_results import ScanResultDialog
    from .utils import (
        default_isovalue,
        has_atoms_of_xyz,
        read_xyz_frames,
        update_molecule_from_xyz,
    )
    from .vis import CubeVisualizer, MappedVisualizer
    from .worker import (
        LoadWorker,
        PropertyWorker,
        cube_geometry_note,
        tddft_spin_note,
    )
except ImportError:
    LoadWorker = None
    PropertyWorker = None
    CubeVisualizer = None
    MappedVisualizer = None
    ScanResultDialog = None
    EnergyDiagramDialog = None
    update_molecule_from_xyz = None
    read_xyz_frames = None
    has_atoms_of_xyz = None
    default_isovalue = None
    cube_geometry_note = None
    tddft_spin_note = None

try:
    from .freq_vis import FreqVisualizer
except ImportError:
    FreqVisualizer = None


class VisTab(QWidget):
    def __init__(self, parent_dialog, context):
        super().__init__(parent_dialog)
        self.parent_dialog = parent_dialog
        self.context = context

        # Data
        self.chkfile_path = None
        self.mo_data = None
        self.freq_data = None
        self.thermo_data = None
        self.last_out_dir = None
        self.optimized_xyz = None
        self._geom_source = ""  # where optimized_xyz comes from
        self._loaded_charge = None

        # Visualizers
        self.visualizer = CubeVisualizer(self.context.get_main_window())
        self.mapped_visualizer = None
        self.freq_vis = None
        self.freq_dock = None
        self.mode = "standard"
        self.loaded_file = None
        self._selected_path = None
        self.color_p = "blue"
        self.color_n = "red"

        # Workers
        self.prop_worker = None
        self.load_worker = None
        self._load_generation = 0

        self.setup_ui()

    def setup_ui(self):
        layout = QVBoxLayout(self)

        # --- Result Path Section ---
        path_layout = QHBoxLayout()
        path_layout.addWidget(QLabel("Result Folder:"))
        self.result_path_display = QLineEdit()
        self.result_path_display.setReadOnly(True)
        self.result_path_display.setPlaceholderText("No result loaded")
        path_layout.addWidget(self.result_path_display)

        self.btn_load_result = QPushButton("Load Result Folder...")
        self.btn_load_result.clicked.connect(self.load_result_folder)
        path_layout.addWidget(self.btn_load_result)

        layout.addLayout(path_layout)

        # Result Actions
        self.btn_load_geom = QPushButton("Load Optimized Structure")
        self.btn_load_geom.clicked.connect(self.load_optimized_geometry)
        self.btn_load_geom.setEnabled(False)
        layout.addWidget(self.btn_load_geom)

        # Structure Source Label
        self.lbl_struct_source = QLabel("")
        self.lbl_struct_source.setStyleSheet("color: gray; font-style: italic;")
        layout.addWidget(self.lbl_struct_source)

        # --- Analysis Selection ---
        analysis_group = QGroupBox("Post-Calculation Analysis")
        self.analysis_layout = QVBoxLayout(analysis_group)

        # Orbital/Property List
        self.orb_list = QListWidget()
        self.orb_list.setFixedHeight(120)
        self.analysis_layout.addWidget(self.orb_list)

        # Manual MO Input
        mo_input_layout = QHBoxLayout()
        self.mo_input = QLineEdit()
        self.mo_input.setPlaceholderText("MO Index (e.g. 15)")
        self.btn_add_mo = QPushButton("Add")
        self.btn_add_mo.setFixedWidth(60)
        self.btn_add_mo.clicked.connect(self.add_custom_mo)
        mo_input_layout.addWidget(self.mo_input)
        mo_input_layout.addWidget(self.btn_add_mo)
        self.analysis_layout.addLayout(mo_input_layout)

        self.populate_analysis_options()

        # Button to run analysis
        self.btn_run_analysis = QPushButton("Generate & Visualize Selected")
        self.btn_run_analysis.clicked.connect(self.run_selected_analysis)
        self.btn_run_analysis.setEnabled(False)
        self.analysis_layout.addWidget(self.btn_run_analysis)

        # Energy Diagram Button
        self.btn_show_diagram = QPushButton("Show Orbital Energy Diagram")
        self.btn_show_diagram.clicked.connect(self.show_energy_diagram)
        self.btn_show_diagram.setEnabled(False)
        self.analysis_layout.addWidget(self.btn_show_diagram)

        # Thermo Button
        self.btn_show_thermo = QPushButton("Show Thermodynamic Properties")
        self.btn_show_thermo.clicked.connect(self.show_thermo_data)
        self.btn_show_thermo.setEnabled(False)
        self.analysis_layout.addWidget(self.btn_show_thermo)

        layout.addWidget(analysis_group)

        # File List (Results)
        layout.addWidget(QLabel("Visualization Files:"))
        self.file_list = QListWidget()
        # A new selection loads through currentItemChanged; a click only
        # redraws the file already selected (see _on_file_clicked).
        self.file_list.itemClicked.connect(self._on_file_clicked)
        self.file_list.currentItemChanged.connect(self.on_file_selected)
        layout.addWidget(self.file_list)

        # Controls Group
        self.vis_controls = QGroupBox("Visualization Controls")
        self.vis_controls.setEnabled(False)
        v_layout = QVBoxLayout(self.vis_controls)

        # Isovalue
        iso_layout = QHBoxLayout()
        iso_layout.addWidget(QLabel("Isovalue:"))
        self.iso_spin = QDoubleSpinBox()
        self.iso_spin.setRange(0.0001, 10.0)
        self.iso_spin.setDecimals(4)
        self.iso_spin.setSingleStep(0.001)
        self.iso_spin.setValue(0.04)
        self.iso_spin.valueChanged.connect(self._redraw_surface)
        iso_layout.addWidget(self.iso_spin)
        v_layout.addLayout(iso_layout)

        # Colors
        color_layout = QHBoxLayout()
        self.btn_color_p = QPushButton("Positive")
        self.btn_color_p.setStyleSheet("background-color: blue; color: white;")
        self.btn_color_p.clicked.connect(lambda: self.choose_color("p"))
        color_layout.addWidget(self.btn_color_p)

        self.btn_color_n = QPushButton("Negative")
        self.btn_color_n.setStyleSheet("background-color: red; color: white;")
        self.btn_color_n.clicked.connect(lambda: self.choose_color("n"))
        color_layout.addWidget(self.btn_color_n)
        v_layout.addLayout(color_layout)

        # Opacity
        op_layout = QHBoxLayout()
        op_layout.addWidget(QLabel("Opacity:"))
        self.op_slider = QSlider(Qt.Orientation.Horizontal)
        self.op_slider.setRange(0, 100)
        self.op_slider.setValue(40)
        self.op_slider.valueChanged.connect(self._redraw_surface)
        op_layout.addWidget(self.op_slider)
        v_layout.addLayout(op_layout)

        # --- Mapped Controls ---
        self.mapped_group = QGroupBox("ESP Mapping Controls")
        self.mapped_group.hide()
        m_layout = QVBoxLayout(self.mapped_group)

        # Surface Iso
        m_iso_layout = QHBoxLayout()
        m_iso_layout.addWidget(QLabel("Surface Iso:"))
        self.m_iso_spin = QDoubleSpinBox()
        self.m_iso_spin.setRange(0.0001, 10.0)
        self.m_iso_spin.setDecimals(4)
        self.m_iso_spin.setSingleStep(0.001)
        self.m_iso_spin.setValue(0.004)
        self.m_iso_spin.valueChanged.connect(self._redraw_surface)
        m_iso_layout.addWidget(self.m_iso_spin)
        m_layout.addLayout(m_iso_layout)

        # Min/Max Controls
        range_layout = QHBoxLayout()
        range_layout.addWidget(QLabel("Min/Max (a.u.):"))

        self.m_min_spin = QDoubleSpinBox()
        self.m_min_spin.setRange(-10.0, 10.0)
        self.m_min_spin.setDecimals(4)
        self.m_min_spin.setSingleStep(0.001)
        self.m_min_spin.setValue(-0.05)
        self.m_min_spin.valueChanged.connect(self._redraw_surface)
        range_layout.addWidget(self.m_min_spin)

        self.m_max_spin = QDoubleSpinBox()
        self.m_max_spin.setRange(-10.0, 10.0)
        self.m_max_spin.setDecimals(4)
        self.m_max_spin.setSingleStep(0.001)
        self.m_max_spin.setValue(0.05)
        self.m_max_spin.valueChanged.connect(self._redraw_surface)
        range_layout.addWidget(self.m_max_spin)

        self.btn_fit_range = QPushButton("Fit")
        self.btn_fit_range.clicked.connect(self.fit_mapped_range)
        self.btn_fit_range.setToolTip("Auto-fit Color Range to Surface Values")
        range_layout.addWidget(self.btn_fit_range)

        m_layout.addLayout(range_layout)

        # Colormap
        cmap_layout = QHBoxLayout()
        cmap_layout.addWidget(QLabel("Colormap:"))
        self.cmap_combo = QComboBox()
        self.cmap_combo.addItems(
            [
                "jet",
                "jet_r",
                "bwr",
                "bwr_r",
                "seismic",
                "seismic_r",
                "coolwarm",
                "coolwarm_r",
                "viridis",
                "viridis_r",
            ]
        )
        self.cmap_combo.setCurrentText("jet_r")
        self.cmap_combo.currentTextChanged.connect(self._redraw_surface)
        cmap_layout.addWidget(self.cmap_combo)
        m_layout.addLayout(cmap_layout)

        # Opacity for ESP Mapping
        m_op_layout = QHBoxLayout()
        m_op_layout.addWidget(QLabel("Opacity:"))
        self.m_op_slider = QSlider(Qt.Orientation.Horizontal)
        self.m_op_slider.setRange(0, 100)
        self.m_op_slider.setValue(40)
        self.m_op_slider.valueChanged.connect(self._redraw_surface)
        m_op_layout.addWidget(self.m_op_slider)
        m_layout.addLayout(m_op_layout)

        layout.addWidget(self.mapped_group)
        layout.addWidget(self.vis_controls)

    @Slot(str)
    def log(self, msg):
        self.parent_dialog.log(msg)

    _HISTORY_LIMIT = 10
    _AUX_RESULT_FILES = (
        "freq_analysis.json",
        "tddft_results.json",
        "properties.json",
        "scan_results.csv",
        "scan_info.json",
        "scan_trajectory.xyz",
    )

    def _add_to_history(self, d):
        """Make d the newest history entry: a project reopen auto-loads the
        last one, so a re-loaded folder moves to the end."""
        if not hasattr(self.parent_dialog, "calc_history"):
            self.parent_dialog.calc_history = []
        history = self.parent_dialog.calc_history
        if d not in history:
            history.append(d)
            self._history_changed = True
        elif history[-1] != d:
            history.remove(d)
            history.append(d)
            self._history_changed = True
        while len(history) > self._HISTORY_LIMIT:
            history.pop(0)
            self._history_changed = True
        self.parent_dialog.update_internal_state()

    def load_result_folder(
        self,
        path=None,
        update_structure=True,
        is_opt_job=False,
        allow_while_calculating=False,
    ):
        if not allow_while_calculating:
            calc_worker = getattr(
                getattr(self.parent_dialog, "calc_tab", None), "worker", None
            )
            if calc_worker is not None and calc_worker.isRunning():
                QMessageBox.warning(
                    self,
                    "Busy",
                    "A calculation is currently running. Wait for it to finish or "
                    "stop it before loading another folder.",
                )
                return
        if self.load_worker is not None or self.prop_worker is not None:
            QMessageBox.warning(
                self,
                "Busy",
                "Please wait for the current result or property worker to exit.",
            )
            return
        self._load_generation = getattr(self, "_load_generation", 0) + 1
        self.loading_update_struct = update_structure
        self._pending_is_opt = is_opt_job
        d = path
        if not d or isinstance(d, bool):
            d = QFileDialog.getExistingDirectory(self, "Select Result Directory")
        if not d:
            return

        d = os.path.abspath(d)

        # Check if this is a scan result folder (no checkpoint file needed)
        scan_csv = os.path.join(d, "scan_results.csv")
        scan_traj = os.path.join(d, "scan_trajectory.xyz")
        is_scan_result = os.path.exists(scan_csv) and os.path.exists(scan_traj)

        if is_scan_result:
            # Load scan results directly without checkpoint
            self.log(f"\nDetected scan results folder: {d}")
            # Do NOT update result_path_display for scans to keep primary result context
            # self.result_path_display.setText(d)

            # Load scan results; only a folder that loaded enters the history
            try:
                self.load_scan_results(d, update_structure=update_structure)
            except Exception as e:  # noqa: BLE001 -- Qt slot: an escaping exception aborts the host app (PySide6)
                self.log(f"Error loading scan results: {e}")
                QMessageBox.warning(self, "Error", f"Failed to load scan results: {e}")
                return
            self._add_to_history(d)
            if getattr(self, "_history_changed", False):
                if self.context:
                    self.context.mark_project_modified()
                self._history_changed = False
            return

        # Regular checkpoint-based loading (or auxiliary-only result folder)
        chk_path = os.path.join(d, "pyscf.chk")
        if not os.path.exists(chk_path):
            chk_path_alt = os.path.join(d, "checkpoint.chk")
            if os.path.exists(chk_path_alt):
                chk_path = chk_path_alt
            elif not any(
                os.path.exists(os.path.join(d, name))
                for name in self._AUX_RESULT_FILES
            ):
                QMessageBox.warning(
                    self,
                    "Error",
                    f"No checkpoint file (pyscf.chk) or result files found in {d}",
                )
                return

        # The path display and the history follow the result actually shown:
        # both are set in on_load_finished, so a failed load leaves them on
        # the previous (still loaded) result.
        self._pending_result_dir = d

        if LoadWorker is None:
            QMessageBox.critical(self, "Error", "LoadWorker not available.")
            return

        if self.load_worker and self.load_worker.isRunning():
            QMessageBox.warning(self, "Busy", "A result is already loading.")
            return

        worker = LoadWorker(chk_path)
        self.load_worker = worker
        connect_queued(
            worker.finished_signal,
            self.on_load_finished,
            self,
            (dict,),
            cleanup=(worker.finished,),
        )
        connect_queued(
            worker.error_signal,
            lambda err_msg, w=worker: self._on_worker_error(err_msg, w),
            self,
            (str,),
            cleanup=(worker.finished,),
        )
        worker.finished.connect(self._on_load_thread_finished)

        self.log(f"\nLoading result from: {d}...")
        self.parent_dialog.progress_bar.show()
        guard_quit(worker)
        worker.start()

    def _on_worker_error(self, err_msg, worker=None):
        if (
            getattr(self.parent_dialog, "closing", False) is True
            or getattr(worker, "_stop_requested", False) is True
        ):
            return
        try:
            self.parent_dialog.on_error(err_msg, worker=worker)
        except TypeError:
            self.parent_dialog.on_error(err_msg)

    def load_scan_results(self, result_dir, update_structure=True):
        """Load scan results from a folder without checkpoint file."""
        self.log("Loading scan results...")

        # Read CSV data
        csv_path = os.path.join(result_dir, "scan_results.csv")
        traj_path = os.path.join(result_dir, "scan_trajectory.xyz")

        # Same reader as LoadWorker, so the "converged" flag survives a reload.
        try:
            scan_results = LoadWorker._load_scan_csv(csv_path)
        except (OSError, ValueError) as e:
            raise RuntimeError(f"Failed to read scan CSV: {e}") from e
        try:
            trajectory = read_xyz_frames(traj_path)
        except (OSError, ValueError) as e:
            raise RuntimeError(f"Failed to read trajectory: {e}") from e
        if len(trajectory) != len(scan_results):
            raise ValueError(
                "Scan results and trajectory have different numbers of frames."
            )

        if not ScanResultDialog:
            raise RuntimeError("ScanResultDialog not available")
        # Close the frequency window while its molecule is still the
        # document's, so that it can show the molecule's own geometry again.
        self.close_freq_window()
        old_dialog = getattr(self, "scan_dlg", None)
        if old_dialog is not None:
            _teardown(old_dialog.close, "scan_dlg.close")
            _teardown(old_dialog.deleteLater, "scan_dlg.deleteLater")
        try:
            dlg = ScanResultDialog(
                scan_result_dir=result_dir,
                parent=self.context.get_main_window(),
                context=self.context,  # for 3D viewer updates
                results=scan_results,
                trajectory=trajectory,
                scan_type=LoadWorker.load_scan_type(result_dir) or "Coordinate",
                update_structure=update_structure,
            )
        except Exception as e:  # widget construction; re-raised with context
            raise RuntimeError(f"Failed to open scan dialog: {e}") from e
        problem = self._scan_problem(result_dir)
        if problem:
            dlg.setWindowTitle(f"{dlg.windowTitle()} ({problem})")
        dlg.show()
        self.scan_dlg = dlg  # keep a reference
        self.log(f"Scan results loaded: {len(scan_results)} steps")
        if problem:
            self.log(f"WARNING: {os.path.basename(result_dir)}: {problem}.")

        # Mark history as changed for saving
        if getattr(self, "_history_changed", False):
            if self.context:
                self.context.mark_project_modified()
            self._history_changed = False

    @Slot(dict)
    def on_load_finished(self, result_data):
        if (
            getattr(self.parent_dialog, "closing", False) is True
            or getattr(self.load_worker, "_stop_requested", False) is True
        ):
            return
        generation = getattr(self, "_load_generation", 0)
        self.log("Result loaded successfully.")
        self.parent_dialog.progress_bar.hide()

        loaded_dir = getattr(self, "_pending_result_dir", None)
        if not loaded_dir and result_data.get("chkfile"):
            loaded_dir = os.path.dirname(os.path.abspath(result_data["chkfile"]))
        self._pending_result_dir = None
        if loaded_dir:
            self.result_path_display.setText(loaded_dir)
            self._add_to_history(loaded_dir)

        if getattr(self, "_history_changed", False):
            if self.context:
                self.context.mark_project_modified()
            self._history_changed = False

        try:
            # Cleanup
            self.close_freq_window()
            self.clear_3d_actors()
            self.visualizer = None
            self.mapped_visualizer = None

        except _GONE as cleanup_err:
            self.log(f"Warning during initial cleanup: {cleanup_err}")

        self.chkfile_path = None
        self.last_out_dir = result_data.get("out_dir")
        self.mo_data = None
        self.freq_data = None
        self.thermo_data = None
        self.optimized_xyz = None
        self._loaded_charge = result_data.get("charge")
        self.parent_dialog.optimized_xyz = None
        for button in (
            self.btn_show_diagram,
            self.btn_run_analysis,
            self.btn_show_thermo,
            self.btn_load_geom,
        ):
            button.setEnabled(False)
        self.loaded_file = None
        self._selected_path = None
        self.vis_controls.setEnabled(False)
        self.mapped_group.hide()
        self.close_result_windows()

        if result_data.get("chkfile", None):
            self.chkfile_path = result_data["chkfile"]
            self.last_out_dir = os.path.dirname(self.chkfile_path)

        if result_data.get("mo_energy", None):
            self.mo_data = {
                "energies": result_data["mo_energy"],
                "occupations": result_data["mo_occ"],
                "type": result_data.get("scf_type", "RHF"),
            }
            if result_data.get("mo_energy_ab"):
                self.mo_data["energies_ab"] = result_data["mo_energy_ab"]
            self.btn_show_diagram.setEnabled(True)
            self.btn_run_analysis.setEnabled(True)

        # Only an optimization produces a structure worth putting back into
        # the editor; a single point / frequency / TDDFT result holds the
        # input geometry, and loading it would undo the user's edits.
        is_new_opt = getattr(self, "_pending_is_opt", False)  # just calculated
        is_opt = bool(
            result_data.get("optimized_xyz", None)
            or is_new_opt
            or self._is_optimization_folder(self.last_out_dir)
        )
        result_xyz = result_data.get("loaded_xyz", None) or result_data.get(
            "optimized_xyz", None
        )
        folder_name = where = "Result (Unknown)"
        if self.last_out_dir:
            full_path = os.path.abspath(self.last_out_dir)
            folder_name = os.path.basename(full_path)
            where = f"{folder_name} ({full_path})"
        self._geom_source = (
            f"optimized from {where}" if is_opt else f"loaded from {where}"
        )
        problem = self._job_problem(result_data.get("job_status"))
        if problem:
            self._geom_source = f"{where}, {problem}"
            self.log(f"\nWARNING: {folder_name}: {problem}.")
        if result_xyz:
            # Kept for an explicit manual load, which shows the result's
            # structure whatever the job was.
            self.optimized_xyz = result_xyz
            if is_opt:
                self.parent_dialog.optimized_xyz = result_xyz  # Expose to parent
                self.btn_load_geom.setEnabled(True)

        try:
            self.populate_analysis_options()
        except Exception as e:  # noqa: BLE001 -- Qt slot: an escaping exception aborts the host app (PySide6)
            self.log(f"ERROR populating analysis options: {e}")

        self.file_list.clear()
        d = self.last_out_dir
        cubes = []
        if d and os.path.exists(d):
            cubes = glob.glob(os.path.join(glob.escape(d), "*.cube"))
            cubes.sort()
            for c in cubes:
                name = os.path.basename(c)
                item = QListWidgetItem(name)
                item.setToolTip(c)
                self.file_list.addItem(item)
            self.log(f"Found {len(cubes)} existing visualization files.")
            self.disable_existing_analysis_items(cubes)

        dipole = result_data.get("dipole_total_debye")
        if dipole is not None:
            dip_txt = (
                f"{dipole:.4f} Debye"
                if isinstance(dipole, (int, float))
                and not isinstance(dipole, bool)
                and math.isfinite(dipole)
                else "n/a"
            )
            charges = result_data.get("mulliken_charges") or []
            symbols = result_data.get("atom_symbols") or ["?"] * len(charges)
            q_txt = ", ".join(
                f"{s}{i + 1} "
                + (
                    f"{q:+.3f}"
                    if isinstance(q, (int, float))
                    and not isinstance(q, bool)
                    and math.isfinite(q)
                    else "n/a"
                )
                for i, (s, q) in enumerate(zip(symbols, charges))
            )
            self.log(
                f"Dipole moment: {dip_txt}"
                + (f" | Mulliken: {q_txt}" if q_txt else "")
            )

        if result_data.get("thermo_data", None):
            self.thermo_data = result_data["thermo_data"]
            self.btn_show_thermo.setEnabled(True)

        self.parent_dialog.save_settings()

        should_update_geom = getattr(self, "loading_update_struct", True)
        if should_update_geom and self.optimized_xyz:
            not_applied = None
            if is_opt and is_new_opt:
                # update_geometry replaces a molecule with other atoms.
                if not has_atoms_of_xyz(
                    self.context.current_molecule, self.optimized_xyz
                ):
                    not_applied = "the molecule in the editor was changed during the run"
            elif problem:
                not_applied = problem
            if not_applied:
                should_update_geom = False
                if is_opt:
                    self.log(
                        f"The structure in the editor was kept: {not_applied}. Use "
                        "'Load Optimized Structure' to replace it with the geometry of "
                        "this result, which its orbitals and cubes belong to."
                    )
                else:
                    self.log(
                        f"The structure in the editor was kept: {not_applied}."
                    )
                self.lbl_struct_source.setText(
                    f"Structure Source: {self.parent_dialog.struct_source} "
                    f"[{folder_name} not loaded: {not_applied}]"
                )
        if should_update_geom and self.optimized_xyz:

            def update_and_finalize():
                if (
                    generation != getattr(self, "_load_generation", 0)
                    or getattr(self.parent_dialog, "closing", False) is True
                ):
                    return
                # Clear pending flag
                self._pending_is_opt = False

                self._show_geom_source()
                if is_opt:
                    # Ensure project is marked as modified so settings are saved
                    self.context.mark_project_modified()

                self.update_geometry(self.optimized_xyz)

                mw = self.context.get_main_window()
                uim = getattr(mw, "ui_manager", None)
                v3m = getattr(mw, "view_3d_manager", None)

                if v3m:
                    _teardown(self.context.reset_3d_camera, "reset_3d_camera")

                is_manual_load = getattr(self, "loading_update_struct", True)
                if is_manual_load and uim and hasattr(uim, "minimize_2d_panel"):
                    _teardown(uim.minimize_2d_panel, "minimize_2d_panel")

                # Qt slot: an escaping exception aborts the host app (PySide6)
                try:
                    self.finalize_load(result_data, cubes)
                except Exception as e:
                    self.log(f"Warning during finalize_load: {e}")
                    logger.exception("finalize_load error")

            self.log(
                "Optimized geometry loaded automatically."
                if is_opt
                else "Structure loaded automatically."
            )
            QTimer.singleShot(100, update_and_finalize)

        else:
            # Qt slot: an escaping exception aborts the host app (PySide6)
            try:
                self.finalize_load(result_data, cubes)
            except Exception as e:
                self.log(f"Warning during finalize_load: {e}")
                logger.exception("finalize_load error")

        QTimer.singleShot(
            150,
            lambda: (
                self.parent_dialog.tabs.setCurrentIndex(1)
                if generation == getattr(self, "_load_generation", 0)
                and not self.parent_dialog.closing
                else None
            ),
        )

    def _show_geom_source(self):
        """The editor now holds the loaded optimization's geometry."""
        self.parent_dialog.struct_source = self._geom_source
        self.lbl_struct_source.setText(f"Structure Source: {self._geom_source}")
        self.parent_dialog.save_settings()

    @classmethod
    def _scan_problem(cls, result_dir):
        """What is wrong with a scan folder, or None."""
        path = os.path.join(result_dir, "job_status.json")
        if not os.path.exists(path):
            return None
        try:
            status = LoadWorker._read_json(path)
        except (OSError, ValueError, TypeError) as exc:
            logger.warning("%s not readable: %s", path, exc)
            return None
        if cls._job_problem(status):
            return "scan INCOMPLETE: not all of its points were calculated"
        return None

    @staticmethod
    def _job_problem(job_status):
        """What is wrong with a job folder according to its job_status.json,
        or None (also for folders of older versions, which have none)."""
        if not job_status:
            return None
        status = job_status.get("status")
        if status != "completed":
            return {
                "stopped": "job STOPPED before it completed",
                "failed": "job FAILED before it completed",
            }.get(status, "job DID NOT COMPLETE (interrupted, or still running)")
        if job_status.get("opt_converged") is False:
            return "optimization NOT CONVERGED"
        return None

    @Slot()
    def _on_load_thread_finished(self):
        if self.sender() is not self.load_worker:
            return
        self.load_worker = None
        self.parent_dialog.progress_bar.hide()

    def finalize_load(self, result_data, cubes=None):
        self.close_freq_window()

        if getattr(self, "scan_dlg", None) is not None and self.scan_dlg:
            _teardown(self.scan_dlg.close, "scan_dlg.close")
        self.scan_dlg = None

        if getattr(self, "tddft_dlg", None) is not None and self.tddft_dlg:
            _teardown(self.tddft_dlg.close, "tddft_dlg.close")
        self.tddft_dlg = None

        if result_data.get("freq_data", None):
            self.log("Frequency data found in result.")
            self.freq_data = result_data["freq_data"]
            try:
                mol = self.context.current_molecule
                if mol:
                    self.log("Creating frequency visualizer...")
                    self.clear_3d_actors()
                    self.freq_vis = FreqVisualizer(
                        self.context.get_main_window(),
                        mol,
                        self.freq_data["freqs"],
                        self.freq_data["modes"],
                        intensities=self.freq_data.get("intensities", None),
                        context=self.context,
                        job_coords=self.freq_data.get("coords_angstrom"),
                        job_symbols=self.freq_data.get("symbols"),
                    )

                    mw = self.context.get_main_window()
                    self.freq_dock = QDockWidget("PySCF Frequencies", mw)
                    self.freq_dock.setWidget(self.freq_vis)
                    self.freq_dock.setAllowedAreas(
                        Qt.DockWidgetArea.RightDockWidgetArea
                    )
                    mw.addDockWidget(
                        Qt.DockWidgetArea.RightDockWidgetArea, self.freq_dock
                    )
                    self.freq_dock.show()
                    self.freq_dock.raise_()
            except Exception as e:  # noqa: BLE001 -- Qt slot: an escaping exception aborts the host app (PySide6)
                self.log(f"Error opening Frequency Visualizer: {e}")

        if result_data.get("tddft_data", None):
            try:
                from .tddft_table import TddftTable

                self.tddft_dlg = TddftTable(
                    self.context.get_main_window(),
                    result_data["tddft_data"],
                    note=tddft_spin_note(
                        result_data["tddft_data"],
                        result_data.get("scf_type"),
                    ),
                )
                self.tddft_dlg.show()
            except Exception as e:  # noqa: BLE001 -- Qt slot: an escaping exception aborts the host app (PySide6)
                self.log(f"Error opening TDDFT Results: {e}")

        if result_data.get("scan_results", None):
            self.log("Scan results found.")
            scan_res = result_data["scan_results"]
            traj_path = result_data.get("scan_trajectory_path", None)

            trajectory = []
            if traj_path and os.path.exists(traj_path):
                try:
                    trajectory = read_xyz_frames(traj_path)
                except (OSError, ValueError) as _e:
                    logger.warning("scan trajectory not readable: %s", _e)

            try:
                # Use trajectories from result_data if available (likely fresher)
                final_traj = trajectory
                if result_data.get("scan_trajectory", None):
                    final_traj = result_data["scan_trajectory"]

                dlg = ScanResultDialog(
                    scan_result_dir=result_data.get("out_dir", None),
                    parent=self.context.get_main_window(),
                    results=scan_res,
                    trajectory=final_traj,
                    context=self.context,
                    scan_type=result_data.get("scan_type") or "Coordinate",
                )
                dlg.show()
                self.scan_dlg = dlg  # Keep reference

            except Exception as e:  # noqa: BLE001 -- Qt slot: an escaping exception aborts the host app (PySide6)
                self.log(f"Error opening Scan Results: {e}")

        if cubes:
            self.disable_existing_analysis_items(cubes)

    def populate_analysis_options(self):
        self.orb_list.clear()

        # Add Standard Options
        item_esp = QListWidgetItem("ESP (Electrostatic Potential + Density)")
        item_esp.setFlags(item_esp.flags() | Qt.ItemFlag.ItemIsUserCheckable)
        item_esp.setCheckState(Qt.CheckState.Unchecked)
        item_esp.setData(Qt.ItemDataRole.UserRole, "ESP")
        self.orb_list.addItem(item_esp)

        is_uhf = False
        is_roks = False
        occ_a = []
        occ_b = []

        scf_type = self.mo_data.get("type", "RHF") if self.mo_data else "RHF"

        if scf_type in ["UHF", "UKS"]:
            is_uhf = True
            item_sd = QListWidgetItem("Spin Density")
            item_sd.setFlags(item_sd.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item_sd.setCheckState(Qt.CheckState.Unchecked)
            item_sd.setData(Qt.ItemDataRole.UserRole, "SpinDensity")
            self.orb_list.addItem(item_sd)

            try:
                energies = self.mo_data.get("energies", [])
                occupations = self.mo_data.get("occupations", [])

                def safe_occ(occ_list):
                    try:
                        if occ_list is None:
                            return []
                        if not isinstance(occ_list, (list, tuple)):
                            return [occ_list]
                        if not occ_list:
                            return []
                        first = occ_list[0]
                        if isinstance(first, (list, tuple)):
                            res = []
                            for x in occ_list:
                                if isinstance(x, (list, tuple)) and len(x) > 0:
                                    res.append(x[0])
                                else:
                                    res.append(0)
                            return res
                        return occ_list
                    except (TypeError, IndexError):
                        return []

                if len(energies) >= 2 and isinstance(energies[0], list):
                    occ_a = safe_occ(occupations[0])
                    occ_b = safe_occ(occupations[1])
                elif len(energies) == 2 and isinstance(energies, list):
                    if len(occupations) >= 2:
                        occ_a = safe_occ(occupations[0])
                        occ_b = safe_occ(occupations[1])
                    else:
                        occ_a = safe_occ(occupations)
                else:
                    occ_a = safe_occ(occupations)
            except (TypeError, IndexError, AttributeError) as _e:
                logger.warning("unexpected occupation layout: %s", _e)

        elif scf_type in ["ROKS", "ROHF"]:
            is_roks = True
            item_sd = QListWidgetItem("Spin Density")
            item_sd.setFlags(item_sd.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item_sd.setCheckState(Qt.CheckState.Unchecked)
            item_sd.setData(Qt.ItemDataRole.UserRole, "SpinDensity")
            self.orb_list.addItem(item_sd)
            try:
                occupations = self.mo_data.get("occupations", [])
                if isinstance(occupations, list) and occupations:
                    if isinstance(occupations[0], (list, tuple)):
                        occ_a = occupations[0]
                    elif hasattr(occupations[0], "tolist"):
                        occ_a = occupations[0].tolist()
                    else:
                        occ_a = occupations
                elif hasattr(occupations, "tolist"):
                    occ_a = occupations.tolist()
            except (TypeError, IndexError, AttributeError):
                occ_a = []

        else:
            occs = self.mo_data.get("occupations", []) if self.mo_data else []
            if occs and isinstance(occs, list) and len(occs) > 0:
                if isinstance(occs[0], (list, tuple)):
                    if len(occs) == 1:
                        occ_a = list(occs[0])
                    else:
                        occ_a = []
                        for x in occs:
                            if isinstance(x, (list, tuple)) and len(x) > 0:
                                occ_a.append(x[0])
                            else:
                                occ_a.append(x)
                else:
                    occ_a = occs
            else:
                occ_a = []

        def n_mo_for(spin):
            """Number of MOs of one spin channel (0 alpha, 1 beta), or None
            when no MO energies are known."""
            try:
                energies = self.mo_data.get("energies") if self.mo_data else None
                if energies is None or len(energies) == 0:
                    return None
                first = energies[0]
                if isinstance(first, (list, tuple)) or hasattr(first, "__len__"):
                    return len(energies[spin] if len(energies) > spin else first)
                return len(energies)
            except (TypeError, IndexError, AttributeError):
                return None

        def add_orb_items(
            suffix="",
            label_suffix="",
            range_lumo=range(5),
            range_homo=range(5),
            check_somo=False,
        ):
            if "Beta" in label_suffix:
                current_occ = occ_b
            else:
                current_occ = occ_a

            occ_threshold = 0.1
            my_homo_idx = -1
            if current_occ:
                for idx, o in enumerate(current_occ):
                    if o > occ_threshold:
                        my_homo_idx = idx

            # LUMOs -- only as many as there are virtual orbitals
            n_mo = n_mo_for(1 if "Beta" in label_suffix else 0)
            if current_occ:
                n_mo = max(n_mo or 0, len(current_occ))
            if n_mo is not None:
                n_virt = max(0, n_mo - (my_homo_idx + 1))
                range_lumo = [i for i in range_lumo if i < n_virt]
            for i in reversed(range_lumo):
                label = "LUMO" if i == 0 else f"LUMO+{i}"
                full_label = f"{label}{label_suffix}"
                task_str = f"{label}{suffix}"

                item = QListWidgetItem(full_label)
                item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
                item.setCheckState(Qt.CheckState.Unchecked)
                item.setData(Qt.ItemDataRole.UserRole, task_str)
                self.orb_list.addItem(item)

            # HOMOs; below the SOMOs of a restricted open shell, the doubly
            # occupied ones count from the highest of them: HOMO, HOMO-1, ...
            n_somo = 0
            n_double = 0
            for i in range_homo:
                target_idx = my_homo_idx - i
                if target_idx < 0:
                    continue
                if current_occ and target_idx >= len(current_occ):
                    continue

                label = "HOMO"
                is_roks_somo = False
                if not is_uhf and current_occ:
                    val = current_occ[target_idx]
                    if abs(val - 1.0) < 0.1:
                        is_roks_somo = True

                if is_roks_somo:
                    # one label per singly occupied orbital: SOMO, SOMO-1, ...
                    label = "SOMO" if n_somo == 0 else f"SOMO-{n_somo}"
                    n_somo += 1
                else:
                    label = "HOMO" if n_double == 0 else f"HOMO-{n_double}"
                    n_double += 1

                full_label = f"{label}{label_suffix}"
                worker_label = "HOMO" if i == 0 else f"HOMO-{i}"
                task_str = f"MO {target_idx + 1}_{worker_label}{suffix}"

                item = QListWidgetItem(full_label)
                item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
                item.setCheckState(Qt.CheckState.Unchecked)
                item.setData(Qt.ItemDataRole.UserRole, task_str)
                self.orb_list.addItem(item)

        if is_uhf:
            add_orb_items(suffix="_A", label_suffix=" (Alpha)", check_somo=True)
            add_orb_items(suffix="_B", label_suffix=" (Beta)", check_somo=False)
        elif is_roks:
            add_orb_items(check_somo=True)
        else:
            add_orb_items()

    def disable_existing_analysis_items(self, cube_files):
        if not cube_files:
            return
        basenames = [os.path.basename(f).lower() for f in cube_files]
        basename_set = set(basenames)
        has_esp_pair = any(
            (m := re.fullmatch(r"esp(_\d+)?\.cube", bn))
            and f"density{m.group(1) or ''}.cube" in basename_set
            for bn in basename_set
        )
        for i in range(self.orb_list.count()):
            item = self.orb_list.item(i)
            task_data = item.data(Qt.ItemDataRole.UserRole)
            should_disable = False

            if task_data == "ESP":
                if has_esp_pair:
                    should_disable = True
            elif task_data and task_data != "ESP":
                should_disable = self._task_has_cube(
                    task_data, basenames, mo_data=getattr(self, "mo_data", None)
                )

            if should_disable:
                item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEnabled)
                item.setCheckState(Qt.CheckState.Unchecked)

    # Orbital cubes are named <1-based index, 3 digits><a|b for UHF>_<label>
    # (e.g. 005_HOMO.cube, 005a_HOMO.cube, 006b_LUMO.cube, 005_SOMO.cube),
    # with "_<n>" appended when the name was already taken.
    _ORBITAL_CUBE = re.compile(r"^(\d+)([ab]?)_(.+?)(?:_\d+)?\.cube$")

    @staticmethod
    def _normalize_rel_label(text):
        """Canonicalize equivalent relative orbital labels:
        HOMO-0 / LUMO-1 -> HOMO, LUMO+0 / HOMO+1 -> LUMO, SOMO-0 -> SOMO, etc."""
        clean = text.upper().replace(" ", "")
        m = re.fullmatch(r"(HOMO|LUMO|SOMO)([+-]\d+)?", clean)
        if not m:
            return clean
        name = m.group(1)
        offset = int(m.group(2) or 0)
        if name == "SOMO":
            return "SOMO" if offset == 0 else f"SOMO{offset:+d}"
        if name == "HOMO":
            if offset == 0:
                return "HOMO"
            if offset < 0:
                return f"HOMO{offset}"
            return "LUMO" if offset == 1 else f"LUMO+{offset - 1}"
        # LUMO
        if offset == 0:
            return "LUMO"
        if offset > 0:
            return f"LUMO+{offset}"
        return "HOMO" if offset == -1 else f"HOMO{offset + 1}"

    @classmethod
    def _resolve_task_mo_index(cls, search_label, spin, mo_data):
        """Return 1-based MO index for a relative orbital label using mo_data, or None."""
        if not mo_data:
            return None
        occ = mo_data.get("occupations")
        if occ is None or len(occ) == 0:
            return None
        scf_type = mo_data.get("type", "RHF")
        if isinstance(occ[0], (list, tuple)):
            channel = 1 if spin == "b" and len(occ) > 1 else 0
            target = occ[channel]
        else:
            target = occ
        if not target:
            return None
        homo_idx = -1
        for i, o in enumerate(target):
            if o > 0.1:
                homo_idx = i
        lumo_idx = homo_idx + 1
        if scf_type in ("ROKS", "ROHF") and PropertyWorker is not None:
            try:
                labels = [
                    PropertyWorker.relative_label(i, homo_idx, lumo_idx, target)
                    for i in range(len(target))
                ]
            except (TypeError, ValueError, AttributeError):
                return None
            if search_label in labels:
                return labels.index(search_label) + 1
            return None
        norm = cls._normalize_rel_label(search_label)
        m = re.fullmatch(r"(HOMO|LUMO)([+-]\d+)?", norm)
        if not m:
            return None
        base = homo_idx if m.group(1) == "HOMO" else lumo_idx
        idx = base + int(m.group(2) or 0)
        return idx + 1 if 0 <= idx < len(target) else None

    @classmethod
    def _task_has_cube(cls, task_data, basenames, mo_data=None):
        """True when one of basenames (lower-case) is the cube of the orbital
        task task_data ("MO 5_HOMO_A", "LUMO+1_B", "LUMO", "SpinDensity"...)."""
        search_label = task_data.upper().replace(" ", "")
        spin = ""
        spin_match = re.search(r"_([AB])$", search_label)
        if spin_match:
            spin = spin_match.group(1).lower()
            search_label = search_label[: spin_match.start()]
        # Without a spin suffix the worker writes alpha for UHF, no letter
        # for a restricted result.
        spins = (spin,) if spin else ("", "a")
        mo_prefix_match = re.match(r"^MO(\d+)", search_label)
        hash_prefix_match = re.match(r"^#(\d+)$", search_label)
        if mo_prefix_match or hash_prefix_match:
            # anchor to leading MO<digits> (1-based) or #<digits> (0-based);
            # blanket replace ate "MO" in HOMO/LUMO. The index identifies the
            # orbital whatever its label (the worker names a singly occupied
            # orbital SOMO, not HOMO).
            try:
                mo_idx = (
                    int(mo_prefix_match.group(1))
                    if mo_prefix_match
                    else int(hash_prefix_match.group(1)) + 1
                )
            except ValueError as _e:
                logger.warning("unparseable MO task %r: %s", task_data, _e)
                return False
            for bn in basenames:
                m = cls._ORBITAL_CUBE.match(bn)
                if m and int(m.group(1)) == mo_idx and m.group(2) in spins:
                    return True
            return False
        if not re.fullmatch(r"(HOMO|LUMO|SOMO)([+-]\d+)?", search_label):
            # Other properties: compare the label part of the name (also
            # matching multi-word names like spin_density.cube -> SPINDENSITY).
            for bn in basenames:
                if ".cube" in bn:
                    stem = bn.replace(".cube", "")
                    parts = stem.split("_")
                    if len(parts) >= 2 and "_".join(parts[1:]).upper() == search_label:
                        return True
                    stem_norm = re.sub(r"^\d+[ab]?_", "", stem).replace("_", "").upper()
                    if stem_norm == search_label:
                        return True
            return False
        norm_label = cls._normalize_rel_label(search_label)
        mo_idx = cls._resolve_task_mo_index(norm_label, spin, mo_data)
        for bn in basenames:
            m = cls._ORBITAL_CUBE.match(bn)
            if not m or m.group(2) not in spins:
                continue
            if mo_idx is not None and int(m.group(1)) == mo_idx:
                return True
            if cls._normalize_rel_label(m.group(3)) == norm_label:
                return True
        return False

    def run_selected_analysis(self):
        if not self.chkfile_path:
            QMessageBox.warning(self, "Error", "No checkpoint file found.")
            return
        tasks = []
        for i in range(self.orb_list.count()):
            item = self.orb_list.item(i)
            if item.checkState() == Qt.CheckState.Checked:
                tasks.append(item.data(Qt.ItemDataRole.UserRole))
        if not tasks:
            QMessageBox.information(self, "Info", "No analysis selected.")
            return
        self.run_specific_analysis(tasks)

    def run_specific_analysis(self, tasks, out_d=None):
        if (
            getattr(getattr(self.parent_dialog, "calc_tab", None), "worker", None)
            is not None
            or self.load_worker is not None
        ):
            QMessageBox.warning(
                self,
                "Busy",
                "Please wait for the calculation or result load to finish.",
            )
            return False
        if not self.chkfile_path:
            return False
        if not os.path.exists(self.chkfile_path):
            QMessageBox.warning(
                self, "Error", f"Checkpoint file missing at: {self.chkfile_path}"
            )
            return False
        if self.prop_worker is not None:
            # Without this guard, a second call (e.g. from double-clicking an
            # orbital in the Energy Diagram while the button-triggered
            # analysis is still running) would overwrite self.prop_worker
            # with a new PropertyWorker while the old one is still active in
            # its QThread, racing on self.prop_worker / on_prop_finished.
            QMessageBox.warning(
                self, "Busy", "An orbital/property analysis is already running."
            )
            return False

        self.log(f"Starting Analysis for: {', '.join(tasks)}...")
        if not out_d:
            out_d = self.last_out_dir
            if not out_d and self.chkfile_path:
                out_d = os.path.dirname(self.chkfile_path)
            if not out_d:
                out_d = self.parent_dialog.out_dir_edit.text()

        worker = PropertyWorker(self.chkfile_path, tasks, out_d)
        self.prop_worker = worker
        connect_queued(
            worker.log_signal,
            self.log,
            self,
            (str,),
            cleanup=(worker.finished,),
        )  # Direct log
        connect_queued(
            worker.finished_signal,
            self.on_prop_finished,
            self,
            cleanup=(worker.finished,),
        )
        connect_queued(
            worker.error_signal,
            lambda err_msg, w=worker: self._on_worker_error(err_msg, w),
            self,
            (str,),
            cleanup=(worker.finished,),
        )
        connect_queued(
            worker.result_signal,
            self.on_prop_results,
            self,
            (dict,),
            cleanup=(worker.finished,),
        )
        worker.finished.connect(self._on_prop_thread_finished)

        self.btn_run_analysis.setEnabled(False)
        self.parent_dialog.progress_bar.show()
        guard_quit(worker)
        worker.start()
        return True

    def generate_specific_orbital(self, index, label=None, spin_suffix=""):
        # index is 0-based index of the orbital
        # task string format: #<index><suffix>
        task = f"#{index}{spin_suffix}"
        return self.run_specific_analysis([task])

    @Slot()
    def on_prop_finished(self):
        if (
            getattr(self.parent_dialog, "closing", False) is True
            or getattr(self.prop_worker, "_stop_requested", False) is True
        ):
            return
        self.log("\nAnalysis Finished.")

    @Slot()
    def _on_prop_thread_finished(self):
        if self.sender() is not self.prop_worker:
            return
        self.prop_worker = None
        self.btn_run_analysis.setEnabled(bool(self.chkfile_path))
        self.parent_dialog.progress_bar.hide()

    def _disable_generated_tasks(self, files):
        if not files:
            return
        self.disable_existing_analysis_items(files)

    @Slot(dict)
    def on_prop_results(self, result_data):
        if (
            getattr(self.parent_dialog, "closing", False) is True
            or getattr(self.prop_worker, "_stop_requested", False) is True
        ):
            return
        new_files = result_data.get("files", [])
        self._disable_generated_tasks(new_files)
        if new_files:
            self.log(f"Generated {len(new_files)} new files.")

        self.file_list.clear()
        d = self.last_out_dir
        if not d and self.chkfile_path:
            d = os.path.dirname(self.chkfile_path)

        if d and os.path.exists(d):
            cubes = glob.glob(os.path.join(glob.escape(d), "*.cube"))
            cubes.sort()

            last_item = None
            target_item = None
            target_path = None
            if new_files:
                for nf in new_files:
                    if "esp" in os.path.basename(nf).lower():
                        target_path = nf
                        break
                if not target_path:
                    target_path = new_files[-1]

            for c in cubes:
                name = os.path.basename(c)
                item = QListWidgetItem(name)
                item.setToolTip(c)
                self.file_list.addItem(item)

                if target_path and os.path.normpath(c) == os.path.normpath(target_path):
                    target_item = item
                last_item = item

            if target_item:
                self._select_file_item(target_item)
            elif last_item and new_files:
                self._select_file_item(last_item)

    def _select_file_item(self, item):
        """Make item current and show it, loading the cube once: a change of
        the current item loads it through currentItemChanged."""
        self.file_list.scrollToItem(item)
        if self.file_list.currentItem() is item:
            self.on_file_selected(item)
        else:
            self.file_list.setCurrentItem(item)

    def _visualization_shown(self):
        """Asks the plotter, not the visualizers: the frequency viewer and
        every host redraw remove the surfaces without telling them."""
        if self.mode == "mapped":
            vis, names = self.mapped_visualizer, ("pyscf_mapped",)
        else:
            vis, names = self.visualizer, ("pyscf_iso_p", "pyscf_iso_n")
        plotter = getattr(vis, "plotter", None)
        return plotter is not None and any(n in plotter.actors for n in names)

    @Slot(object)
    def _on_file_clicked(self, item):
        """A click on the file that is already selected redraws it with the
        current settings (it may have been cleared) instead of re-reading
        the cube and resetting the isovalue. Any other click loads it."""
        try:
            if not item:
                return
            if (
                item.toolTip()
                and item.toolTip() == getattr(self, "_selected_path", None)
                and getattr(self, "loaded_file", None) is not None
            ):
                if not self._visualization_shown():
                    self.clear_3d_actors()
                    self._redraw_surface()
                return
            self.on_file_selected(item)
        except Exception as e:  # noqa: BLE001 -- Qt slot: an escaping exception aborts the host app (PySide6)
            self.log(f"Error showing visualization file: {e}")

    def on_file_selected(self, item, previous=None):
        if not item:
            return
        self.clear_3d_actors()
        path = item.toolTip()
        self._selected_path = path
        if not path or not os.path.exists(path):
            self._selected_path = None
            if path:
                self.log(f"Visualization file not found: {path}")
            return

        dirname = os.path.dirname(path)
        basename = os.path.basename(path)

        is_esp_pair = False
        esp_match = re.fullmatch(r"esp(_\d+)?\.cube", basename.lower())
        if esp_match:
            density_path = os.path.join(
                dirname, f"density{esp_match.group(1) or ''}.cube"
            )
            if os.path.exists(density_path):
                is_esp_pair = True
                surf_file = density_path
                prop_file = path

        try:
            if is_esp_pair:
                if self.switch_to_mapped_mode(surf_file, prop_file) is False:
                    # The pair is unusable (logged): show the ESP cube alone
                    self.log(f"Showing {basename} as isosurfaces instead.")
                    self._selected_path = path
                    self.switch_to_standard_mode(path)
            else:
                self.switch_to_standard_mode(path)
        except Exception as e:  # noqa: BLE001 -- Qt slot: an escaping exception aborts the host app (PySide6)
            self.log(f"Error loading visualization file: {e}")
            try:
                self._selected_path = path
                self.switch_to_standard_mode(path)
            except Exception as e2:  # noqa: BLE001 -- Qt slot: see above
                self._selected_path = None
                self.loaded_file = None
                self.log(f"Error loading visualization file: {e2}")

    def _warn_if_moved(self, visualizer):
        """Say that the surface just drawn does not lie on the editor's
        molecule."""
        coords = getattr(visualizer, "atom_coords", None)
        mol = self.context.current_molecule
        atomic_nums = getattr(visualizer, "atom_nums", None)
        try:
            note = cube_geometry_note(coords, mol, atomic_nums=atomic_nums)
        except TypeError:
            note = cube_geometry_note(coords, mol)
        if note:
            self.log(f"WARNING: {note}")
            self.context.show_status_message(note, 8000)

    @Slot()
    def _redraw_surface(self):
        """Redraw; a surface that was gone may no longer fit the molecule."""
        shown = self._visualization_shown()
        self.update_visualization()
        if not shown and self._visualization_shown():
            mapped = self.mode == "mapped"
            self._warn_if_moved(self.mapped_visualizer if mapped else self.visualizer)

    def switch_to_standard_mode(self, path):
        self.mode = "standard"
        self.vis_controls.show()
        self.vis_controls.setEnabled(True)
        self.mapped_group.hide()

        if self.mapped_visualizer:
            _teardown(
                lambda: self.mapped_visualizer.clear_actors(),
                "self.mapped_visualizer.clear_actors",
            )

        self.loaded_file = path
        if not self.visualizer:
            self.visualizer = CubeVisualizer(self.context.get_main_window())

        if not self.visualizer.load_file(path):
            # Nothing can be drawn: say why and leave no live controls.
            err = getattr(self.visualizer, "last_error", None)
            self.log(
                f"Could not display {os.path.basename(path)}"
                + (f": {err}" if isinstance(err, str) and err else ".")
            )
            self.loaded_file = None
            self._selected_path = None
            self.vis_controls.setEnabled(False)
            return False
        note = getattr(self.visualizer, "load_note", None)
        if isinstance(note, str) and note:
            self.log(note)
        self.iso_spin.blockSignals(True)
        try:
            new_max = max(10.0, self.visualizer.data_max)
            if new_max <= 0:
                new_max = 1.0
            self.iso_spin.setRange(0.0001, new_max)
            self.iso_spin.setValue(
                default_isovalue(path) if default_isovalue is not None else 0.04
            )
        finally:
            self.iso_spin.blockSignals(False)
        self.update_visualization()
        self._warn_if_moved(self.visualizer)
        return True

    def switch_to_mapped_mode(self, surf_file, prop_file):
        self.mode = "mapped"
        self.vis_controls.hide()
        self.mapped_group.show()

        if self.visualizer:
            _teardown(
                lambda: self.visualizer.clear_actors(), "self.visualizer.clear_actors"
            )

        if not self.mapped_visualizer:
            self.mapped_visualizer = MappedVisualizer(self.context.get_main_window())

        self._last_mapped_error = None
        if not self.mapped_visualizer.load_files(surf_file, prop_file):
            err = getattr(self.mapped_visualizer, "last_error", None)
            self.log(
                f"Could not map {os.path.basename(prop_file)} onto "
                f"{os.path.basename(surf_file)}"
                + (f": {err}" if isinstance(err, str) and err else ".")
            )
            self.loaded_file = None
            self._selected_path = None
            self.mapped_group.hide()
            return False
        self.loaded_file = prop_file
        note = getattr(self.mapped_visualizer, "load_note", None)
        if isinstance(note, str) and note:
            self.log(note)

        self.m_iso_spin.blockSignals(True)
        self.m_iso_spin.setValue(0.004)
        self.m_iso_spin.blockSignals(False)

        p_min, p_max = self.mapped_visualizer.get_mapped_range(0.004)
        self._set_mapped_range(*self._symmetric_range(p_min, p_max))
        self.update_mapped_vis()
        self._warn_if_moved(self.mapped_visualizer)
        return True

    @staticmethod
    def _symmetric_range(p_min, p_max):
        """A colour range centred on zero, so that zero potential gets the
        colormap's neutral colour: +-max(|min|, |max|)."""
        bound = max(abs(p_min), abs(p_max))
        if bound < 1e-9:
            bound = 0.05
        return -bound, bound

    def _set_mapped_range(self, lo, hi):
        """Put lo/hi into the Min/Max spins, widening both spins' ranges
        first so the values are never clamped, with signals blocked (the
        caller redraws once; a half-set range would draw min > max)."""
        lo, hi = sorted((float(lo), float(hi)))
        spins = (self.m_min_spin, self.m_max_spin)
        for spin in spins:
            spin.blockSignals(True)
        try:
            # always contains [lo, hi], with room to adjust by hand
            ui_min = min(-0.1, lo) * 10
            ui_max = max(0.1, hi) * 10
            for spin in spins:
                spin.setRange(ui_min, ui_max)
            self.m_min_spin.setValue(lo)
            self.m_max_spin.setValue(hi)
        finally:
            for spin in spins:
                spin.blockSignals(False)

    def update_visualization(self):
        if self.mode == "mapped":
            self.update_mapped_vis()
            return
        if not self.visualizer or not self.loaded_file:
            return
        val = self.iso_spin.value()
        opacity = self.op_slider.value() / 100.0
        self.visualizer.update_iso(val, self.color_p, self.color_n, opacity)

    def update_mapped_vis(self):
        if not self.mapped_visualizer:
            return
        iso = self.m_iso_spin.value()
        val_min = self.m_min_spin.value()
        val_max = self.m_max_spin.value()
        cmap = self.cmap_combo.currentText()
        opacity = self.m_op_slider.value() / 100.0
        # (update_mesh titles the colour bar "ESP (a.u.)")
        ok = self.mapped_visualizer.update_mesh(
            iso, opacity, cmap=cmap, clim=sorted((val_min, val_max))
        )
        # A surface that cannot be drawn (e.g. the ESP cube does not cover
        # it) is reported once in the log, not only in the Python log.
        err = getattr(self.mapped_visualizer, "last_error", None)
        err = err if ok is False and isinstance(err, str) else None
        if err and err != getattr(self, "_last_mapped_error", None):
            self.log(f"ESP surface could not be drawn: {err}")
        self._last_mapped_error = err

    def fit_mapped_range(self):
        if not self.mapped_visualizer:
            return
        iso = self.m_iso_spin.value()
        p_min, p_max = self.mapped_visualizer.get_mapped_range(iso)
        self._set_mapped_range(*self._symmetric_range(p_min, p_max))
        self._redraw_surface()

    def choose_color(self, mode):
        c = QColorDialog.getColor()
        if c.isValid():
            name = c.name()
            if mode == "p":
                self.color_p = name
                self.btn_color_p.setStyleSheet(
                    f"background-color: {name}; color: white;"
                )
            else:
                self.color_n = name
                self.btn_color_n.setStyleSheet(
                    f"background-color: {name}; color: white;"
                )
            self._redraw_surface()

    def clear_3d_actors(self):
        try:
            mw = self.context.get_main_window()
        except _GONE:  # the main window is already being torn down
            mw = None
        plotter = getattr(getattr(mw, "view_3d_manager", None), "plotter", None)
        if plotter is not None:
            for name in ("pyscf_iso_p", "pyscf_iso_n", "pyscf_mapped"):
                _teardown(
                    lambda n=name: plotter.remove_actor(n, render=False),
                    f"remove {name}",
                )
            for vis in (self.visualizer, self.mapped_visualizer):
                if vis:
                    _teardown(lambda v=vis: v.clear_actors(), "clear_actors")
            if getattr(self.parent_dialog, "closing", False) is not True:
                _teardown(plotter.render, "render")

        if self.freq_vis:
            _teardown(self.freq_vis.cleanup, "freq_vis.cleanup")
            if getattr(self.parent_dialog, "closing", False) is not True:
                _teardown(self.freq_vis.restore_view, "freq_vis.restore_view")

    def load_optimized_geometry(self):
        if self.optimized_xyz:
            self.update_geometry(self.optimized_xyz)
            self._show_geom_source()
            QMessageBox.information(
                self, "Success", f"Geometry updated: {self._geom_source}."
            )

    def update_geometry(self, xyz):
        self.clear_3d_actors()
        # The frequency window belongs to the old molecule: close it (dock
        # included), not just drop the visualizer reference.
        self.close_freq_window()
        charge = getattr(self, "_loaded_charge", None)
        if charge is not None:
            try:
                update_molecule_from_xyz(self.context, xyz, charge=charge)
            except TypeError:
                update_molecule_from_xyz(self.context, xyz)
        else:
            update_molecule_from_xyz(self.context, xyz)
        eam = getattr(self.context.get_main_window(), "edit_actions_manager", None)
        if hasattr(eam, "push_undo_state"):
            _teardown(eam.push_undo_state, "push_undo_state")
        self.log("Geometry updated.")

    def _restricted_open_shell_mo(self, text):
        """(task, item text) of a typed MO number or label for a ROHF/ROKS
        result, where HOMO / SOMO / LUMO mean what they do in the orbital
        list, the energy diagram and the cube names. None for any other
        result; ("", "") when the result has no such orbital."""
        if not self.mo_data or self.mo_data.get("type") not in ("ROKS", "ROHF"):
            return None
        occ = self.mo_data.get("occupations")
        if occ is None or len(occ) == 0:
            return None
        if isinstance(occ[0], (list, tuple)):
            occ = occ[0]
        homo_idx, lumo_idx = PropertyWorker._find_homo_lumo_1d(occ)
        labels = [
            PropertyWorker.relative_label(i, homo_idx, lumo_idx, occ)
            for i in range(len(occ))
        ]
        # "9a" / "9b": both spins share the spatial orbital
        number = re.match(r"^(\d+)[aAbB]?$", text)
        if number:
            idx = int(number.group(1)) - 1
        else:
            name, offset = re.match(r"^([A-Z]+)([-+]\d+)?$", text.upper()).groups()
            offset = int(offset or 0)
            wanted = f"{name}{offset:+d}" if offset else name
            if wanted in labels:
                idx = labels.index(wanted)
            elif (
                (name == "HOMO" and offset > 0) or (name == "LUMO" and offset < 0)
            ) and name in labels:
                idx = labels.index(name) + offset
            else:
                idx = -1
        if not 0 <= idx < len(labels):
            return "", ""
        return f"MO {idx + 1}_{labels[idx]}", f"{labels[idx]} (Index {idx + 1})"

    def _has_orbital(self, text):
        """False when a typed MO number or HOMO/LUMO label lies outside the
        orbitals of a closed-shell or unrestricted result."""
        occ = self.mo_data.get("occupations") if self.mo_data else None
        if occ is None or len(occ) == 0:
            return True  # nothing to check against; the worker still does
        spin = re.match(r"^\d+([aAbB])$", text)
        if isinstance(occ[0], (list, tuple)):  # one list per spin
            occ = occ[min(1, len(occ) - 1) if spin and spin.group(1) in "bB" else 0]
        idx = PropertyWorker.orbital_index(
            text.upper().rstrip("AB") if spin else text.upper(),
            *PropertyWorker._find_homo_lumo_1d(occ),
        )
        return 0 <= idx < len(occ)

    def add_custom_mo(self):
        text = self.mo_input.text().strip()
        if not text:
            return
        is_rel = re.match(r"^(HOMO|LUMO|SOMO)([-+]\d+)?$", text, re.IGNORECASE)
        is_digit = text.isdecimal()  # int() refuses other "digits" ("²")
        is_spin_digit = re.match(r"^\d+[aAbB]$", text)  # alpha/beta spin, parsed below

        if not (is_digit or is_rel or is_spin_digit):
            QMessageBox.warning(
                self,
                "Invalid Input",
                "Please enter an MO number (15, 15a, 15b) or a relative label "
                "(HOMO-1, LUMO+2, SOMO).",
            )
            return

        display_label = text
        task_data = text

        open_shell = self._restricted_open_shell_mo(text)
        if open_shell == ("", "") or (
            open_shell is None
            and (text.upper().startswith("SOMO") or not self._has_orbital(text))
        ):
            QMessageBox.warning(
                self, "Invalid Input", f"This result has no orbital {text}."
            )
            return

        match = re.match(r"^(\d+)([aAbB])$", text)
        scf_type = self.mo_data.get("type", "RHF") if self.mo_data else None
        if (
            match
            and open_shell is None
            and self.mo_data
            and scf_type not in ("UHF", "UKS")
        ):
            QMessageBox.warning(
                self,
                "Invalid Input",
                f"Spin suffix '{match.group(2)}' is only valid for open-shell "
                f"(UHF/UKS) calculations; enter '{match.group(1)}' instead.",
            )
            return

        if open_shell:
            task_data, display_label = open_shell
        elif match:
            idx = int(match.group(1))
            suffix = match.group(2).lower()
            spin = "_A" if suffix == "a" else "_B"
            task_data = f"MO {idx}{spin}"
            display_label = f"MO {idx} ({'Alpha' if spin == '_A' else 'Beta'})"
        elif is_digit:
            idx = int(text)
            task_data = f"MO {idx}"
            display_label = f"MO {idx}"
            # Try to resolve relative label
            if self.mo_data:
                try:
                    occ = self.mo_data["occupations"]
                    if isinstance(occ, list) and len(occ) > 0:
                        target = occ[0] if isinstance(occ[0], (list, tuple)) else occ
                        homo_i = -1
                        for i, o in enumerate(target):
                            if o > 0.1:
                                homo_i = i

                        comp_idx = idx - 1
                        if comp_idx <= homo_i:
                            diff = homo_i - comp_idx
                            lb = "HOMO" if diff == 0 else f"HOMO-{diff}"
                            display_label = f"{lb} (Index {idx})"
                        else:
                            lumo_i = homo_i + 1
                            diff = comp_idx - lumo_i
                            lb = "LUMO" if diff == 0 else f"LUMO+{diff}"
                            display_label = f"{lb} (Index {idx})"
                except (TypeError, IndexError, KeyError) as _e:
                    logger.warning("could not label MO %s: %s", idx, _e)
        else:
            norm_label = self._normalize_rel_label(text)
            task_data = norm_label
            display_label = norm_label
        if (
            not match
            and self.mo_data
            and scf_type in ("UHF", "UKS")
        ):
            display_label += " (Alpha)"  # what a task without a spin means

        for i in range(self.orb_list.count()):
            if self.orb_list.item(i).data(Qt.ItemDataRole.UserRole) == task_data:
                return

        item = QListWidgetItem(display_label)
        item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
        item.setCheckState(Qt.CheckState.Checked)
        item.setData(Qt.ItemDataRole.UserRole, task_data)
        self.orb_list.addItem(item)
        self.mo_input.clear()

    def show_energy_diagram(self):
        if not self.mo_data:
            return
        if getattr(self, "energy_dlg", None) is not None and self.energy_dlg:
            self.energy_dlg.close()
            self.energy_dlg = None
        self.energy_dlg = EnergyDiagramDialog(
            self.mo_data, parent=self, result_dir=self.last_out_dir
        )
        self.energy_dlg.show()

    def load_file_by_path(self, path):
        if not os.path.exists(path):
            return
        norm_path = os.path.normpath(path)
        found = False
        for i in range(self.file_list.count()):
            item = self.file_list.item(i)
            if os.path.normpath(item.toolTip()) == norm_path:
                self._select_file_item(item)
                found = True
                break
        if not found:
            self.switch_to_standard_mode(path)

    def show_thermo_data(self):
        if not self.thermo_data:
            QMessageBox.information(self, "Info", "No thermodynamic data available.")
            return

        data = self.thermo_data

        def flatten_value(v, missing=None):
            """(value, unit); missing stands for a null inside a list."""
            if v is None:
                return (None, None)
            if isinstance(v, (int, float, bool, str)):
                return (v, None)
            if isinstance(v, (list, tuple)):
                if len(v) == 0:
                    return (None, None)
                if len(v) == 1:
                    return flatten_value(v[0], missing)
                if len(v) == 2 and isinstance(v[1], str):
                    val, _ = flatten_value(v[0], missing)
                    return (val, v[1])
                # recurse
                vals = []
                unit = None
                for i in v:
                    val, u = flatten_value(i, missing)
                    if val is None:
                        val = missing
                    if val is not None:
                        vals.append(val)
                    if u:
                        unit = u
                if len(vals) == 1:
                    return (vals[0], unit)
                if vals:
                    return (", ".join(map(str, vals)), unit)
                return (None, unit)
            return (str(v), None)

        dlg = QDialog(self)
        dlg.setWindowTitle("Thermodynamic Properties")
        dlg.resize(600, 400)
        layout = QVBoxLayout(dlg)
        # The worker honours the user's temperature/pressure, so read the
        # conditions back out instead of always claiming standard ones.
        temp_val, temp_unit = flatten_value(data.get("temperature"))
        pres_val, pres_unit = flatten_value(data.get("pressure"))
        if isinstance(temp_val, (int, float)) and isinstance(pres_val, (int, float)):
            conditions = f"{float(temp_val):.2f} {temp_unit or 'K'}, {float(pres_val):.0f} {pres_unit or 'Pa'}"
        else:
            conditions = "conditions reported below"
        layout.addWidget(QLabel(f"Thermodynamic Properties ({conditions})"))

        table = QTableWidget()
        table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        table.setColumnCount(3)
        table.setHorizontalHeaderLabels(["Property", "Value", "Unit"])

        # PySCF's bare keys are easy to misread (E_tot is the thermal
        # internal energy, not the SCF energy): label them, key kept visible.
        order = ["E_tot", "H_tot", "G_tot", "ZPE", "S_tot", "Cv_tot"]
        labels = {
            "E0": "Electronic energy E0 (E0)",
            "E_0K": "Energy at 0 K, E0 + ZPE (E_0K)",
            "E_tot": "Internal energy E (E_tot)",
            "H_tot": "Enthalpy H (H_tot)",
            "G_tot": "Gibbs free energy G (G_tot)",
            "ZPE": "Zero-point energy (ZPE)",
            "S_tot": "Entropy S (S_tot)",
            "Cv_tot": "Heat capacity Cv (Cv_tot)",
            "Cp_tot": "Heat capacity Cp (Cp_tot)",
        }

        # full-precision values for the CSV export (the cells are rounded)
        table.exact_values = {}

        def add_row(row, key, val, unit):
            shown, shown_unit, exact = self._thermo_cells(val, unit)
            table.insertRow(row)
            table.setItem(row, 0, QTableWidgetItem(labels.get(key, key)))
            table.setItem(row, 1, QTableWidgetItem(shown))
            table.setItem(row, 2, QTableWidgetItem(shown_unit))
            if exact is not None:
                table.exact_values[(row, 1)] = exact

        def default_unit(key, in_order=False):
            if key.startswith(("S_", "Cv_", "Cp_")):
                return "Eh/K"
            return "Eh" if in_order else ""

        row = 0
        for k in order:
            if k in data:
                val, unit = flatten_value(data[k])
                add_row(row, k, val, unit or default_unit(k, in_order=True))
                row += 1

        for k, v in data.items():
            if k not in order:
                # A linear molecule's infinite rotational constant is stored
                # as null (JSON has no inf).
                val, unit = flatten_value(v, "inf" if k == "rot_const" else None)
                add_row(row, k, val, unit or default_unit(k, in_order=False))
                row += 1

        table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        layout.addWidget(table)

        btn_layout = QHBoxLayout()
        btn_export = QPushButton("Export CSV")
        btn_export.clicked.connect(lambda: self.export_thermo_csv(table))
        btn_layout.addWidget(btn_export)
        btn_close = QPushButton("Close")
        btn_close.clicked.connect(dlg.accept)
        btn_layout.addWidget(btn_close)
        layout.addLayout(btn_layout)
        dlg.exec()

    # Hartree per particle -> J/mol (CODATA 2018 Eh times N_A)
    _HARTREE_TO_J_PER_MOL = 4.3597447222071e-18 * 6.02214076e23

    @classmethod
    def _thermo_cells(cls, val, unit):
        """(shown value, shown unit, full-precision value) of one thermo
        row. Entropies / heat capacities (Eh/K, ~1e-5) are shown in
        J/(mol K); energies with enough digits to tell rows apart."""
        unit = unit or ""
        is_number = isinstance(val, (int, float)) and not isinstance(val, bool)
        if not is_number:
            return ("" if val is None else str(val), unit, None)
        val = float(val)
        if unit.replace(" ", "") in ("Eh/K", "Ha/K", "hartree/K"):
            val *= cls._HARTREE_TO_J_PER_MOL
            return (f"{val:.4f}", "J/(mol K)", repr(val))
        if unit in ("Eh", "Ha", "hartree"):
            return (f"{val:.8f}", unit, repr(val))
        return (f"{val:.10g}", unit, repr(val))

    def export_thermo_csv(self, table):
        fname, _ = QFileDialog.getSaveFileName(
            self, "Export CSV", "thermo.csv", "CSV (*.csv)"
        )
        if not fname:
            return
        try:
            with open(fname, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                headers = [
                    table.horizontalHeaderItem(i).text()
                    for i in range(table.columnCount())
                ]
                writer.writerow(headers)
                exact_values = getattr(table, "exact_values", None) or {}
                for r in range(table.rowCount()):
                    row = []
                    for c in range(table.columnCount()):
                        item = table.item(r, c)
                        # the unrounded value where the cell shows a rounded one
                        exact = exact_values.get((r, c))
                        row.append(
                            exact
                            if exact is not None
                            else (item.text() if item else "")
                        )
                    writer.writerow(row)
            QMessageBox.information(self, "Success", f"Exported to {fname}")
        except OSError as e:
            QMessageBox.critical(self, "Error", str(e))

    def on_calculation_finished(self, result_data):
        """Called when a calculation finishes to auto-load results."""
        out_dir = result_data.get("out_dir", None)
        if out_dir:
            # The path display is set by the load itself (on success, and not
            # for a scan, whose folder is no analysable result).
            # Only an optimization replaces the editor structure: a single
            # point keeps whatever the user drew while it ran.
            is_opt = bool(result_data.get("optimized_xyz"))
            self.load_result_folder(
                out_dir,
                update_structure=is_opt,
                is_opt_job=is_opt,
                allow_while_calculating=True,
            )

    @staticmethod
    def _is_optimization_folder(folder):
        """True when the job that wrote folder was an optimization, read
        from the "# Job Type:" line of its pyscf_input.py."""
        if not folder:
            return False
        try:
            with open(os.path.join(folder, "pyscf_input.py"), encoding="utf-8") as fh:
                for _ in range(20):
                    line = fh.readline()
                    if not line:
                        break
                    if line.startswith("# Job Type:"):
                        return "Optimization" in line
        except (OSError, UnicodeDecodeError, TypeError, ValueError):
            return False
        return False

    def close_freq_window(self):
        """Close frequency visualization dock/window if open."""
        vis = getattr(self, "freq_vis", None)
        dock = getattr(self, "freq_dock", None)
        self.freq_vis = None
        self.freq_dock = None
        if vis is not None:
            _teardown(vis.cleanup, "freq_vis.cleanup")
            if getattr(self.parent_dialog, "closing", False) is not True:
                _teardown(vis.restore_view, "freq_vis.restore_view")
        if dock is not None:
            try:
                mw = self.context.get_main_window() if self.context else None
            except _GONE:
                mw = None
            if mw is not None and hasattr(mw, "removeDockWidget"):
                _teardown(
                    lambda: mw.removeDockWidget(dock), "mw.removeDockWidget"
                )
            _teardown(dock.close, "freq_dock.close")
            _teardown(dock.deleteLater, "freq_dock.deleteLater")

    def close_result_windows(self):
        for name in ("scan_dlg", "tddft_dlg", "energy_dlg"):
            window = getattr(self, name, None)
            if window is not None:
                _teardown(window.close, f"{name}.close")
                _teardown(window.deleteLater, f"{name}.deleteLater")
                setattr(self, name, None)
