import logging
import time
import traceback

import numpy as np
from PySide6.QtCore import QPointF, Qt, QTimer
from PySide6.QtGui import QColor, QPainter, QPalette, QPen
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QDialog,
    QDialogButtonBox,  # Added QFormLayout, QDialogButtonBox
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)
from rdkit import Chem

logger = logging.getLogger(__name__)

try:
    from PIL import Image

    HAS_PIL = True
except ImportError:
    HAS_PIL = False

# A GIF stores its frame delay in 1/100 s, and viewers play a delay below
# 2/100 s as 10 FPS: 50 FPS is the fastest that plays as asked.
GIF_MAX_FPS = 50


def _kabsch_rotation(coords, ref):
    """Rotation matrix R (3x3) and centroids so that
    (coords - c0) @ R + r0 best overlays ref."""
    c0, r0 = coords.mean(axis=0), ref.mean(axis=0)
    h = (coords - c0).T @ (ref - r0)
    u, _, vt = np.linalg.svd(h)
    d = np.sign(np.linalg.det(vt.T @ u.T)) or 1.0
    return u @ np.diag([1.0, 1.0, d]) @ vt, c0, r0


def normalize_modes(modes):
    """Each mode scaled so its largest atomic displacement is 1 (Angstrom
    at amplitude 1). PySCF's mass-weighted norm_mode makes heavy-atom
    modes nearly invisible and hydrogen modes huge at the same amplitude."""
    modes = np.array(modes, dtype=float)
    if modes.ndim != 3 or modes.size == 0:
        return modes
    peak = np.linalg.norm(modes, axis=2).max(axis=1)
    peak[peak <= 0.0] = 1.0
    return modes / peak[:, None, None]


class FreqVisualizer(QWidget):
    def __init__(
        self,
        main_window,
        mol,
        freqs,
        modes,
        intensities=None,
        context=None,
        job_coords=None,
        job_symbols=None,
    ):
        super().__init__()
        self.mw = main_window
        self.context = context
        self.mol = mol  # RDKit Mol
        self.freqs = []
        for f in freqs:
            # Handle list/tuple wrappers
            if isinstance(f, (list, tuple, np.ndarray)):
                if len(f) > 0:
                    f = f[0]
                else:
                    f = 0.0

            # Handle complex (imaginary frequencies)
            if isinstance(f, complex):
                # PySCF usually returns real, but just in case.
                # Convention: imaginary freq displayed as negative number usually,
                # or just take real/imag magnitude
                if f.imag != 0:
                    f = -abs(f.imag)  # Show as negative real
                else:
                    f = f.real

            self.freqs.append(float(f))

        self.modes = np.array(modes)  # NumPy array of mode vectors (Mode x N_atoms x 3)
        self.intensities = self._clean_intensities(intensities, len(self.freqs))

        self.base_coords = self.mol.GetConformer().GetPositions()
        self._editor_coords = self.base_coords  # as last seen in the editor
        if not np.isfinite(self.freqs).all():
            raise ValueError("Vibrational frequencies must be finite numbers.")
        if self.freqs:
            shape = self.modes.shape
            if (
                self.modes.ndim != 3
                or shape[0] != len(self.freqs)
                or shape[2] != 3
                or not np.isfinite(self.modes).all()
            ):
                raise ValueError(
                    "Vibrational modes must match the frequencies and molecule, with finite 3D vectors."
                )
        # The modes belong to the job's atoms: if the editor holds other
        # atoms (count or order), animating them would move the wrong atoms.
        self.mismatch_note = self._atom_mismatch_note(job_symbols)
        self.can_animate = self.mismatch_note is None
        # The geometry the modes were computed at: the animation runs there
        # (overlaid on the editor's frame), not on whatever the editor holds.
        if self.can_animate:
            self.rest_coords, self.geometry_note = self._job_geometry(
                job_coords, job_symbols
            )
        else:
            self.rest_coords = np.asarray(self.base_coords, dtype=float).copy()
            self.geometry_note = None
        self.modes = normalize_modes(self.modes)

        self.timer = QTimer(self)
        self.timer.timeout.connect(self.animate_frame)
        self.animation_step = 0
        self.is_playing = False
        self.vector_actor = None
        self._frame_shown = False  # the view shows a mode, not the document

        self.init_ui()
        self.populate_list()

    @staticmethod
    def _clean_intensities(intensities, n_freqs):
        """Intensities as floats (None kept for missing values), or None
        when absent or of the wrong length."""
        if intensities is None:
            return None
        try:
            vals = [None if v is None else float(v) for v in intensities]
        except (TypeError, ValueError):
            return None
        if len(vals) != n_freqs or all(v is None for v in vals):
            return None
        return [v if v is None or np.isfinite(v) else None for v in vals]

    def _job_symbols_match(self, job_symbols):
        if job_symbols is None:
            return True
        try:
            mine = [a.GetSymbol() for a in self.mol.GetAtoms()]
        except (AttributeError, RuntimeError):
            return True
        return [str(s).capitalize() for s in job_symbols] == mine

    def _atom_mismatch_note(self, job_symbols):
        """Note explaining why the modes cannot be animated on the editor
        molecule (different atom count or element order), or None."""
        n_editor = len(self.base_coords)
        n_job = None
        if self.freqs and self.modes.ndim == 3:
            n_job = self.modes.shape[1]
        elif job_symbols is not None:
            n_job = len(job_symbols)
        if n_job is not None and n_job != n_editor:
            return (
                f"The molecule in the editor has {n_editor} atoms but the "
                f"calculation had {n_job}; the vibrational modes cannot be "
                "animated on it. Load the calculated structure to view them."
            )
        if not self._job_symbols_match(job_symbols):
            return (
                "The atoms in the editor are not the calculated ones (different "
                "elements or atom order); the vibrational modes cannot be "
                "animated on it. Load the calculated structure to view them."
            )
        return None

    def _job_geometry(self, job_coords, job_symbols):
        """(rest coordinates for the animation, note or None). The job's
        geometry is overlaid on the editor's frame and the modes rotated
        with it; without one the editor coordinates are used."""
        base = np.asarray(self.base_coords, dtype=float)
        if job_coords is None:
            return base.copy(), None
        try:
            job = np.asarray(job_coords, dtype=float)
        except (TypeError, ValueError):
            return base.copy(), None
        if job.shape != base.shape or not np.isfinite(job).all():
            return base.copy(), None
        if not self._job_symbols_match(job_symbols):
            return base.copy(), None
        rot, c0, r0 = _kabsch_rotation(job, base)
        aligned = (job - c0) @ rot + r0
        if self.modes.ndim == 3 and self.modes.size:
            self.modes = self.modes @ rot
        rmsd = float(np.sqrt(((aligned - base) ** 2).sum(axis=1).mean()))
        note = None
        if rmsd > 0.05:
            note = (
                f"The structure in the editor differs from the calculated one "
                f"(RMSD {rmsd:.2f} \u00c5); modes are shown on the calculated "
                "geometry."
            )
        return aligned, note

    def init_ui(self):
        layout = QVBoxLayout(self)

        for text in (self.mismatch_note, self.geometry_note):
            if text:
                note = QLabel(text)
                note.setWordWrap(True)
                layout.addWidget(note)

        self.lbl_detached = QLabel(
            "The molecule in the editor was replaced: the animation was stopped. "
            "Load the result again to view its vibrations."
        )
        self.lbl_detached.setWordWrap(True)
        self.lbl_detached.setVisible(False)
        layout.addWidget(self.lbl_detached)

        # List
        layout.addWidget(QLabel("Vibrational Modes:"))
        self.list_freq = QTreeWidget()
        if self.intensities is not None:
            self.list_freq.setColumnCount(3)
            self.list_freq.setHeaderLabels(
                ["Mode", "Freq (cm⁻¹)", "IR Int. (km/mol)"]
            )
        else:
            self.list_freq.setColumnCount(2)
            self.list_freq.setHeaderLabels(["Mode", "Freq (cm⁻¹)"])
        self.list_freq.header().setSectionResizeMode(
            0, QHeaderView.ResizeMode.ResizeToContents
        )
        self.list_freq.currentItemChanged.connect(self.on_freq_selected)
        layout.addWidget(self.list_freq)

        btn_row = QHBoxLayout()
        self.btn_select_none = QPushButton("Select None")
        self.btn_select_none.clicked.connect(self.select_none)
        btn_row.addWidget(self.btn_select_none)
        self.btn_spectrum = QPushButton("IR Spectrum...")
        self.btn_spectrum.clicked.connect(self.show_spectrum)
        self.btn_spectrum.setEnabled(self.intensities is not None)
        if self.intensities is None:
            self.btn_spectrum.setToolTip("No IR intensities for this calculation.")
        btn_row.addWidget(self.btn_spectrum)
        layout.addLayout(btn_row)

        # Frequency Scaling (applies to table and IR spectrum even when 3D animation is disabled)
        freq_scale_layout = QHBoxLayout()
        freq_scale_layout.addWidget(QLabel("Freq Scale:"))
        self.spin_freq_scale = QDoubleSpinBox()
        self.spin_freq_scale.setToolTip(
            "Display only: scales the listed frequencies and the IR spectrum. "
            "The thermodynamic properties always use the unscaled frequencies."
        )
        self.spin_freq_scale.setRange(0.5, 2.0)
        self.spin_freq_scale.setValue(1.0)
        self.spin_freq_scale.setSingleStep(0.001)
        self.spin_freq_scale.setDecimals(4)
        self.spin_freq_scale.valueChanged.connect(self.update_list_and_spectrum)
        freq_scale_layout.addWidget(self.spin_freq_scale)
        freq_scale_layout.addStretch()
        layout.addLayout(freq_scale_layout)

        # Controls
        ctrl_group = QGroupBox("Animation Controls")
        c_layout = QVBoxLayout(ctrl_group)

        # Vectors
        vec_layout = QHBoxLayout()
        self.chk_vectors = QCheckBox("Show Vectors")
        self.chk_vectors.setChecked(True)
        self.chk_vectors.stateChanged.connect(self.update_vectors)
        vec_layout.addWidget(self.chk_vectors)

        vec_layout.addWidget(QLabel("Scale:"))
        self.spin_scale = QDoubleSpinBox()
        self.spin_scale.setRange(0.1, 50.0)
        self.spin_scale.setValue(1.0)  # modes are normalised to 1 Angstrom
        self.spin_scale.valueChanged.connect(self.on_scale_changed)
        vec_layout.addWidget(self.spin_scale)
        c_layout.addLayout(vec_layout)

        # Animation
        anim_layout = QHBoxLayout()
        self.btn_play = QPushButton("Play")
        self.btn_play.clicked.connect(self.toggle_play)
        anim_layout.addWidget(self.btn_play)

        anim_layout.addWidget(QLabel("FPS:"))
        self.spin_fps = QSpinBox()
        self.spin_fps.setRange(1, 60)
        self.spin_fps.setValue(20)
        self.spin_fps.setFixedWidth(55)
        self.spin_fps.valueChanged.connect(self._update_timer_interval)
        anim_layout.addWidget(self.spin_fps)

        anim_layout.addWidget(QLabel("Amplitude (Å):"))
        self.spin_amp = QDoubleSpinBox()
        self.spin_amp.setRange(0.01, 10.0)
        self.spin_amp.setSingleStep(0.01)
        self.spin_amp.setDecimals(2)
        self.spin_amp.setValue(0.5)  # largest atomic displacement
        anim_layout.addWidget(self.spin_amp)

        c_layout.addLayout(anim_layout)

        # Export GIF
        self.btn_gif = QPushButton("Export GIF")
        self.btn_gif.clicked.connect(self.save_as_gif)
        self.btn_gif.setEnabled(HAS_PIL)
        c_layout.addWidget(self.btn_gif)

        self.ctrl_group = ctrl_group
        if not self.can_animate:
            ctrl_group.setEnabled(False)
            ctrl_group.setToolTip(self.mismatch_note)

        layout.addWidget(ctrl_group)
        self.setLayout(layout)

    def populate_list(self):
        self.update_list_and_spectrum()

    def update_list_and_spectrum(self):
        # Rebuilding the rows must not drop the selected mode (nor stop the
        # animation or orphan its arrows), so it is put back silently.
        current = self.list_freq.currentItem()
        row = self.list_freq.indexOfTopLevelItem(current) if current else -1
        blocked = self.list_freq.blockSignals(True)
        try:
            self._fill_list()
            if isinstance(row, int) and 0 <= row < len(self.freqs):
                self.list_freq.setCurrentItem(self.list_freq.topLevelItem(row))
        finally:
            self.list_freq.blockSignals(blocked)

    def _fill_list(self):
        self.list_freq.clear()
        sf = self.spin_freq_scale.value()

        for i, freq in enumerate(self.freqs):
            item = QTreeWidgetItem()
            item.setText(0, str(i + 1))

            scaled_freq = freq * sf
            item.setText(1, f"{scaled_freq:.2f}")

            item.setTextAlignment(0, Qt.AlignmentFlag.AlignCenter)
            item.setTextAlignment(1, Qt.AlignmentFlag.AlignCenter)
            if self.intensities is not None:
                val = self.intensities[i]
                item.setText(2, "n/a" if val is None else f"{val:.1f}")
                item.setTextAlignment(2, Qt.AlignmentFlag.AlignCenter)
            self.list_freq.addTopLevelItem(item)

    def on_scale_changed(self):
        self.update_vectors()

    def on_freq_selected(self, current, previous):
        if not current or not self.can_animate:
            return  # select_none handles reset

        self._cached_anim_idx = self.list_freq.indexOfTopLevelItem(current)

        if not self.is_playing:
            self.reset_geometry()

    def select_none(self):
        self.list_freq.clearSelection()
        self.list_freq.setCurrentItem(None)

        if self.is_playing:
            self.is_playing = False
            self.timer.stop()
            self.btn_play.setText("Play")

        self.update_vectors()
        self.restore_view()
        QApplication.processEvents()

    def _update_timer_interval(self):
        interval = max(1, int(1000 / self.spin_fps.value()))
        if self.timer.isActive():
            self.timer.stop()
            self.timer.start(interval)

    def toggle_play(self):
        if self.is_playing:
            self.is_playing = False
            self.timer.stop()
            self.btn_play.setText("Play")
            self.reset_geometry()  # Reset to rest
            QApplication.processEvents()
        else:
            if not self.can_animate or not self.list_freq.currentItem():
                return
            self._atoms_moved()  # only a move during playback stops it
            interval = max(1, int(1000 / self.spin_fps.value()))
            self.timer.start(interval)
            self.is_playing = True
            self.btn_play.setText("Stop")

    def show_spectrum(self):
        if not self.freqs:
            return

        if self.intensities is None or len(self.intensities) == 0:
            return

        intensities = self.intensities

        # Handle None explicitly in list too
        safe_ints = []
        for i in intensities:
            if i is None:
                safe_ints.append(0.0)
            else:
                safe_ints.append(float(i))

        # Apply scaling to freqs for display
        sf = self.spin_freq_scale.value()
        scaled_freqs = [f * sf for f in self.freqs]

        dlg = SpectrumDialog(scaled_freqs, safe_ints, parent=self)
        dlg.exec()

    def _document_changed(self):
        """True once the document holds another molecule than this viewer's:
        from then on it must not draw or move anything in the editor. Moving
        atoms or restyling keeps the molecule object; undo and redo put a
        copy there, which is taken over while its atoms are the same."""
        if getattr(self, "_detached", False):
            return True
        if self.context is None or self.context.current_molecule is self.mol:
            return False
        if self._adopt_copy(self.context.current_molecule):
            return False
        self._detached = True
        self.cleanup()  # stops the timer and a GIF export
        self.can_animate = False
        self.ctrl_group.setEnabled(False)
        self.lbl_detached.setVisible(True)
        return True

    def _adopt_copy(self, mol):
        """Go on with mol when it equals the viewer's own molecule."""
        try:
            same = [a.GetAtomicNum() for a in mol.GetAtoms()] == [
                a.GetAtomicNum() for a in self.mol.GetAtoms()
            ] and any(
                np.allclose(mol.GetConformer().GetPositions(), known, atol=1e-3)
                for known in (self.base_coords, self._editor_coords)
            )
        except (AttributeError, RuntimeError, TypeError, ValueError):
            return False  # no molecule, or one without coordinates
        if same:
            self.mol = mol
            self._editor_coords = mol.GetConformer().GetPositions()
        return bool(same)

    def _atoms_moved(self):
        """True once after the user moved atoms of the document's molecule."""
        try:
            coords = np.asarray(self.mol.GetConformer().GetPositions(), dtype=float)
        except (AttributeError, RuntimeError, ValueError, TypeError):
            return True
        if coords.shape != np.asarray(self._editor_coords).shape:
            self._editor_coords = coords
            return True
        if np.allclose(coords, self._editor_coords, atol=1e-6):
            return False
        self._editor_coords = coords
        return True

    def _draw(self, mol):
        if self.context:
            self.context.draw_molecule_3d(mol)
        elif hasattr(self.mw, "view_3d_manager") and hasattr(
            self.mw.view_3d_manager, "draw_molecule_3d"
        ):
            self.mw.view_3d_manager.draw_molecule_3d(mol)

    def _draw_frame(self, coords):
        """Draw a copy of the molecule at coords; the document stays as it is."""
        frame = Chem.Mol(self.mol)
        frame.GetConformer().SetPositions(coords)
        self._frame_shown = True
        self._draw(frame)
        # Dragging an atom writes the host's position cache into the document.
        set_cache = getattr(self.mw, "set_3d_atom_positions", None)
        if set_cache is not None:
            set_cache(self.mol.GetConformer().GetPositions())

    def restore_view(self):
        """Show the document's molecule again after a mode or a frame."""
        if not self._frame_shown:
            return
        self._frame_shown = False
        try:
            if self._can_redraw():
                self._draw(self.mol)
        except Exception as _e:  # noqa: BLE001 -- Qt slot: an escaping exception aborts the host app (PySide6)
            logger.warning("molecule not redrawn: %s", _e)

    def reset_geometry(self):
        if self._document_changed():
            return
        self._draw_frame(self.rest_coords)

        if not self.is_playing:
            self.update_vectors()

    def update_vectors(self):
        if self._document_changed():
            return
        # CLEANUP: Remove vectors and OTHER actors (Orbital/Mapped)
        if (
            hasattr(self.mw, "view_3d_manager")
            and hasattr(self.mw.view_3d_manager, "plotter")
            and self.mw.view_3d_manager.plotter
        ):
            try:
                if self.vector_actor:
                    self.mw.view_3d_manager.plotter.remove_actor(self.vector_actor)
                    self.vector_actor = None

                # Remove potential orbital actors to avoid interference
                self.mw.view_3d_manager.plotter.remove_actor("pyscf_iso_p")
                self.mw.view_3d_manager.plotter.remove_actor("pyscf_iso_n")
                self.mw.view_3d_manager.plotter.remove_actor("pyscf_mapped")
            except (AttributeError, RuntimeError) as _e:
                logger.warning("cleanup skipped: %s", _e)

        if not self.can_animate or not self.chk_vectors.isChecked():
            try:
                if (
                    hasattr(self.mw, "view_3d_manager")
                    and hasattr(self.mw.view_3d_manager, "plotter")
                    and self.mw.view_3d_manager.plotter
                ):
                    self.mw.view_3d_manager.plotter.render()
            except (AttributeError, RuntimeError) as _e:
                logger.warning("cleanup skipped: %s", _e)
            return

        item = self.list_freq.currentItem()
        if not item:  # Select None case
            try:
                if (
                    hasattr(self.mw, "view_3d_manager")
                    and hasattr(self.mw.view_3d_manager, "plotter")
                    and self.mw.view_3d_manager.plotter
                ):
                    self.mw.view_3d_manager.plotter.render()
            except (AttributeError, RuntimeError) as _e:
                logger.warning("cleanup skipped: %s", _e)
            return

        idx = self.list_freq.indexOfTopLevelItem(item)
        if idx >= len(self.modes):
            return

        mode = self.modes[idx]  # (N, 3) array
        scale = self.spin_scale.value()  # This is vector scale

        # Prepare data for pyvista
        coords = np.array(self.rest_coords)
        vectors = np.array(mode)

        # Add Arrows
        try:
            if (
                hasattr(self.mw, "view_3d_manager")
                and hasattr(self.mw.view_3d_manager, "plotter")
                and self.mw.view_3d_manager.plotter
            ):
                self.vector_actor = self.mw.view_3d_manager.plotter.add_arrows(
                    coords,
                    vectors,
                    mag=scale,
                    color="lightgreen",
                    show_scalar_bar=False,
                )
                self.mw.view_3d_manager.plotter.render()
        except (AttributeError, RuntimeError, ValueError) as _e:
            logger.warning("cleanup skipped: %s", _e)

    def animate_frame(self):
        if not self.is_playing or not self.can_animate or self._document_changed():
            return
        if getattr(self, "_animating", False):
            return  # skip if previous draw still processing events
        if self._atoms_moved():
            self.cleanup()  # show the edit instead of drawing over it
            self._frame_shown = True
            self.restore_view()
            return

        item = self.list_freq.currentItem()
        if not item:
            self.toggle_play()
            return

        # Use cached index — avoids tree search every frame
        if not hasattr(self, "_cached_anim_idx"):
            self._cached_anim_idx = self.list_freq.indexOfTopLevelItem(item)
        idx = self._cached_anim_idx
        mode = self.modes[idx]

        self.animation_step += 1
        cycle_pos = (self.animation_step % 20) / 20.0
        phase = cycle_pos * 2 * np.pi
        factor = np.sin(phase) * self.spin_amp.value()

        self._animating = True
        try:
            # Vectorized position update: Coords + Mode * sin(phase) * Amplitude
            self._draw_frame(self.rest_coords + mode * factor)

            # NOTE: redundant vector removal removed. draw_molecule_3d already calls plotter.clear().
            # If we wanted to show vectors, we would call add_arrows here without extra renders.
        finally:
            self._animating = False

    def save_as_gif(self):
        if not self.mol or not self.can_animate or self._document_changed():
            return
        if getattr(self, "_gif_saving", False) is True:
            return

        was_playing = self.is_playing
        if self.is_playing:
            self.toggle_play()

        curr = self.list_freq.currentItem()
        if not curr:
            QMessageBox.warning(
                self, "Select Frequency", "Please select a frequency to export."
            )
            return
        idx = self.list_freq.indexOfTopLevelItem(curr)
        if idx < 0:
            return

        was_visible = bool(self.isVisible()) if hasattr(self, "isVisible") else False
        self._gif_saving = True
        self._gif_stopped = False
        restore_after_render = False
        try:
            dialog = QDialog(self)
            dialog.setWindowTitle("Export GIF Settings")
            form = QFormLayout(dialog)

            spin_fps = QSpinBox()
            spin_fps.setRange(1, GIF_MAX_FPS)
            spin_fps.setValue(self.spin_fps.value())

            # Check standard transparency preference
            chk_transparent = QCheckBox()
            chk_transparent.setChecked(True)

            chk_hq = QCheckBox()
            chk_hq.setChecked(True)

            form.addRow("FPS:", spin_fps)
            form.addRow("Transparent Background:", chk_transparent)
            form.addRow("High Quality (Adaptive):", chk_hq)

            btns = QDialogButtonBox(
                QDialogButtonBox.StandardButton.Ok
                | QDialogButtonBox.StandardButton.Cancel
            )
            btns.accepted.connect(dialog.accept)
            btns.rejected.connect(dialog.reject)
            form.addRow(btns)

            if dialog.exec() != QDialog.DialogCode.Accepted:
                if (
                    was_playing
                    and not self._gif_stopped
                    and (not was_visible or self.isVisible())
                    and not self._document_changed()
                ):
                    self.toggle_play()
                return

            if (
                self._gif_stopped
                or (was_visible and not self.isVisible())
                or self._document_changed()
            ):
                return

            target_fps = spin_fps.value()
            use_transparent = chk_transparent.isChecked()
            use_hq = chk_hq.isChecked()

            file_path, _ = QFileDialog.getSaveFileName(
                self, "Save GIF", "", "GIF Files (*.gif)"
            )
            if not file_path:
                if (
                    was_playing
                    and not self._gif_stopped
                    and (not was_visible or self.isVisible())
                    and not self._document_changed()
                ):
                    self.toggle_play()
                return

            if (
                self._gif_stopped
                or (was_visible and not self.isVisible())
                or self._document_changed()
            ):
                return

            if not file_path.lower().endswith(".gif"):
                file_path += ".gif"

            # Generate Frames
            images = []
            mode = self.modes[idx]
            restore_after_render = True

            self.reset_geometry()
            if (
                self._gif_stopped
                or (was_visible and not self.isVisible())
                or self._document_changed()
            ):
                return
            # 20 frames cycle
            for i in range(20):
                cycle_pos = i / 20.0
                phase = cycle_pos * 2 * np.pi
                scale = self.spin_amp.value()
                factor = np.sin(phase) * scale

                # Vectorized displacement
                self._draw_frame(self.rest_coords + mode * factor)
                QApplication.processEvents()
                if (
                    self._gif_stopped
                    or (was_visible and not self.isVisible())
                    or self._document_changed()
                ):
                    return  # closed meanwhile
                time.sleep(0.05)  # Allow render to catch up

                if hasattr(self.mw, "view_3d_manager") and hasattr(
                    self.mw.view_3d_manager, "plotter"
                ):
                    self.mw.view_3d_manager.plotter.render()
                    img_array = self.mw.view_3d_manager.plotter.screenshot(
                        transparent_background=use_transparent, return_img=True
                    )
                    if img_array is not None:
                        img = Image.fromarray(img_array)
                        images.append(img)

            if images:
                duration_ms = int(1000 / target_fps)
                processed_images = []
                for img in images:
                    if use_hq:
                        if use_transparent:
                            img = img.convert("RGBA")
                            alpha = img.split()[3]
                            img_rgb = img.convert("RGB")
                            img_p = img_rgb.convert(
                                "P", palette=Image.Palette.ADAPTIVE, colors=255
                            )
                            mask = Image.eval(alpha, lambda a: 255 if a <= 128 else 0)
                            img_p.paste(255, mask)
                            img_p.info["transparency"] = 255
                            processed_images.append(img_p)
                        else:
                            processed_images.append(
                                img.convert(
                                    "P", palette=Image.Palette.ADAPTIVE, colors=256
                                )
                            )
                    else:
                        processed_images.append(img)

                processed_images[0].save(
                    file_path,
                    save_all=True,
                    append_images=processed_images[1:],
                    optimize=False,
                    duration=duration_ms,
                    loop=0,
                    disposal=2,
                )
                QMessageBox.information(self, "Success", f"Saved GIF to {file_path}")
            else:
                logger.warning("Frequency GIF: no frame captured for %s", file_path)
                QMessageBox.warning(
                    self, "Error", "Failed to capture frames: the GIF was not saved."
                )

        except Exception as e:  # noqa: BLE001 -- Qt slot: an escaping exception aborts the host app (PySide6)
            QMessageBox.critical(
                self, "Error", f"Failed to save GIF: {e}\n{traceback.format_exc()}"
            )

        finally:
            self._gif_saving = False
            if (
                restore_after_render
                and not self._gif_stopped
                and (not was_visible or self.isVisible())
                and not self._document_changed()
            ):
                self.reset_geometry()
                if was_playing:
                    self.toggle_play()

    def cleanup(self):
        self._gif_stopped = True
        try:
            # Stop Timer explicitly to prevent callbacks after destruction
            if getattr(self, "timer", None) is not None and self.timer.isActive():
                self.timer.stop()
            self.is_playing = False
            btn_play = getattr(self, "btn_play", None)
            if btn_play is not None:
                btn_play.setText("Play")
            if (
                hasattr(self.mw, "view_3d_manager")
                and hasattr(self.mw.view_3d_manager, "plotter")
                and self.mw.view_3d_manager.plotter
                and self.vector_actor
            ):
                self.mw.view_3d_manager.plotter.remove_actor(
                    self.vector_actor, render=False
                )
                self.vector_actor = None
                # Do NOT render during cleanup. It causes Segfaults (0x100).
                # self.mw.view_3d_manager.plotter.render()
        except (AttributeError, RuntimeError) as _e:
            logger.warning("cleanup skipped: %s", _e)

    def _can_redraw(self):
        """True when the editor can safely be redrawn: the app is not
        shutting down, the main window is still shown, its render window is
        alive and the editor still holds this molecule."""
        if QApplication.closingDown():
            return False
        if hasattr(self.mw, "isVisible") and not self.mw.isVisible():
            return False
        v3d = getattr(self.mw, "view_3d_manager", None)
        plotter = getattr(v3d, "plotter", None)
        if plotter is not None:
            if getattr(plotter, "_closed", False):
                return False
            if getattr(plotter, "render_window", True) is None:
                return False
        if self.context is not None:
            current = getattr(self.context, "current_molecule", self.mol)
            if current is not self.mol:
                return False
        return True

    def hideEvent(self, event):
        self.cleanup()
        self.restore_view()  # cleanup() cannot render
        super().hideEvent(event)


# Spectrum grid: spacing at most FWHM / _GRID_PER_FWHM so that every band's
# drawn height is its intensity whatever the grid placement, capped in size.
_GRID_PER_FWHM = 5.0
_MIN_GRID_POINTS = 1000
_MAX_GRID_POINTS = 100001


def _default_max_wavenumber(freqs):
    """Default upper end of the spectrum: about 1.1x the highest frequency,
    rounded up to 100 cm-1, and never below 4000 cm-1."""
    vals = np.asarray(freqs, dtype=float).ravel()
    vals = vals[np.isfinite(vals)]
    if vals.size == 0 or vals.max() <= 0:
        return 4000.0
    return float(max(4000.0, np.ceil(1.1 * vals.max() / 100.0) * 100.0))


class SpectrumDialog(QDialog):
    def __init__(self, freqs, intensities, title="IR Spectrum", parent=None):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.resize(800, 600)

        self.freqs = np.array(freqs)
        self.intensities = np.array(intensities)

        layout = QVBoxLayout(self)

        # Plot
        self.plot_widget = SpectrumWidget(self.freqs, self.intensities)
        layout.addWidget(self.plot_widget)

        # Controls
        ctrl_layout = QHBoxLayout()

        # Broadening
        ctrl_layout.addWidget(QLabel("Broadening (cm⁻¹):"))
        self.spin_width = QDoubleSpinBox()
        self.spin_width.setRange(1.0, 500.0)
        self.spin_width.setValue(20.0)
        self.spin_width.valueChanged.connect(self.update_plot)
        ctrl_layout.addWidget(self.spin_width)

        # Range
        ctrl_layout.addWidget(QLabel("Max Wavenumber:"))
        self.spin_max_wn = QDoubleSpinBox()
        default_max_wn = _default_max_wavenumber(self.freqs)
        self.spin_max_wn.setRange(100.0, max(10000.0, default_max_wn))
        self.spin_max_wn.setValue(default_max_wn)
        self.spin_max_wn.setSingleStep(100.0)
        self.spin_max_wn.valueChanged.connect(self.update_plot)
        ctrl_layout.addWidget(self.spin_max_wn)

        # Invert Intensity
        self.chk_invert_y = QCheckBox("Invert Intensity")
        self.chk_invert_y.stateChanged.connect(self.update_plot)
        ctrl_layout.addWidget(self.chk_invert_y)

        ctrl_layout.addStretch()

        btn_close = QPushButton("Close")
        btn_close.clicked.connect(self.accept)
        ctrl_layout.addWidget(btn_close)

        layout.addLayout(ctrl_layout)

        self.update_plot()

    def update_plot(self):
        self.plot_widget.set_params(
            width=self.spin_width.value(),
            max_wn=self.spin_max_wn.value(),
            invert_y=self.chk_invert_y.isChecked(),
            use_gaussian=True,  # Hardcoded to True
        )


class SpectrumWidget(QWidget):
    def __init__(self, freqs, intensities):
        super().__init__()
        self.freqs = freqs
        self.intensities = intensities
        self.setBackgroundRole(QPalette.ColorRole.Base)
        self.setAutoFillBackground(True)

        # Defaults
        self.width_val = 20.0
        self.max_wn = 4000.0
        self.invert_y = False
        self.use_gaussian = True

        self.curve_x = []
        self.curve_y = []
        self.recalc_curve()

    def set_params(self, width, max_wn, invert_y, use_gaussian):
        self.width_val = width
        self.max_wn = max_wn
        self.invert_y = invert_y
        self.use_gaussian = use_gaussian
        self.recalc_curve()
        self.update()

    def recalc_curve(self):
        if len(self.freqs) == 0:
            return

        # Create X grid, fine enough for the broadening (see _GRID_PER_FWHM)
        n_points = _MIN_GRID_POINTS
        if self.width_val > 0:
            n_points = max(
                n_points,
                int(np.ceil(self.max_wn * _GRID_PER_FWHM / self.width_val)) + 1,
            )
        n_points = min(n_points, _MAX_GRID_POINTS)
        self.curve_x = np.linspace(0, self.max_wn, n_points)
        self.curve_y = np.zeros_like(self.curve_x)

        sigma = self.width_val  # FWHM-like parameter

        if self.use_gaussian:
            # Gaussian: exp( - (x-mu)^2 / (2*sigma^2) ) ... actually FWHM to sigma conversion?
            # FWHM = 2.355 * stdev.  sigma input is treated as FWHM here usually.
            s = sigma / 2.355
            for f, i in zip(self.freqs, self.intensities):
                if not (np.isfinite(f) and np.isfinite(i)) or f <= 0:
                    continue
                # Normalized Gaussian? Or just height? Usually user wants peak height ~ intensity
                # Exp factor
                self.curve_y += i * np.exp(-((self.curve_x - f) ** 2) / (2 * s**2))
        else:
            # Lorentzian: gamma / ((x-x0)^2 + gamma^2)
            # FWHM = 2*gamma. gamma = sigma/2
            gamma = sigma / 2.0
            for f, i in zip(self.freqs, self.intensities):
                if not (np.isfinite(f) and np.isfinite(i)) or f <= 0:
                    continue
                self.curve_y += i * (gamma**2 / ((self.curve_x - f) ** 2 + gamma**2))

    def y_scale(self):
        """Intensity drawn at the top of the plot: the larger of the curve
        maximum and the tallest stick in range, so neither leaves the plot."""
        max_y = float(np.max(self.curve_y)) if len(self.curve_y) > 0 else 0.0
        for f, i in zip(self.freqs, self.intensities):
            if np.isfinite(f) and np.isfinite(i) and 0 < f <= self.max_wn:
                max_y = max(max_y, float(i))
        if not np.isfinite(max_y) or max_y <= 0:
            max_y = 1.0
        return max_y

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        w = self.width()
        h = self.height()

        # Margins
        ml, mr, mt, mb = 60, 20, 20, 40
        plot_w = w - ml - mr
        plot_h = h - mt - mb

        # Ranges
        min_f = 0.0
        max_f = self.max_wn
        f_range = max_f - min_f

        # Max Y
        max_y = self.y_scale()

        # Draw Background
        painter.fillRect(0, 0, w, h, QColor("white"))

        # Axes
        painter.setPen(QPen(QColor("black"), 1))
        painter.drawLine(ml, h - mb, w - mr, h - mb)  # X
        painter.drawLine(ml, mt, ml, h - mb)  # Y

        # X Ticks (Inverted: High on Left)
        n_ticks = 10
        painter.setPen(QColor("#ddd"))
        for i in range(n_ticks + 1):
            val = min_f + (f_range * i / n_ticks)
            # Map: Inverted
            # Val 0 (min) -> Right (w-mr)
            # Val Max -> Left (ml)
            x_px = ml + (max_f - val) / f_range * plot_w

            painter.drawLine(int(x_px), mt, int(x_px), h - mb)

            painter.setPen(QColor("black"))
            painter.drawText(
                int(x_px) - 20,
                h - mb + 5,
                40,
                15,
                Qt.AlignmentFlag.AlignCenter,
                f"{int(val)}",
            )
            painter.setPen(QColor("#ddd"))

        # Plot Curve
        if len(self.curve_x) > 0:
            painter.setPen(QPen(QColor("blue"), 2))
            # Y Map: with "Invert Intensity" peaks point down from the top
            # line (transmittance style); otherwise up from the baseline.
            cx = np.asarray(self.curve_x, dtype=float)
            cy = np.asarray(self.curve_y, dtype=float)
            keep = (cx >= 0) & (cx <= max_f)
            x_px = ml + (max_f - cx[keep]) / f_range * plot_w
            y_norm = cy[keep] / max_y
            if self.invert_y:
                y_px = mt + y_norm * plot_h
            else:
                y_px = (h - mb) - y_norm * plot_h
            if plot_w > 0 and x_px.size > 4 * plot_w:
                # A fine grid (narrow broadening) has many points per pixel
                # column: draw each column's min..max, which keeps every peak.
                col = np.floor(x_px).astype(int)
                starts = np.flatnonzero(np.r_[True, col[1:] != col[:-1]])
                lo = np.minimum.reduceat(y_px, starts)
                hi = np.maximum.reduceat(y_px, starts)
                x_px = np.repeat(x_px[starts], 2)
                y_px = np.column_stack([lo, hi]).ravel()
            path_pts = [QPointF(x, y) for x, y in zip(x_px.tolist(), y_px.tolist())]

            if path_pts:
                painter.drawPolyline(path_pts)

        # Draw Sticks (Peaks)
        painter.setPen(QPen(QColor("red"), 1))
        for f, i in zip(self.freqs, self.intensities):
            if not (np.isfinite(f) and np.isfinite(i)) or f <= 0 or f > max_f:
                continue

            x_px = ml + (max_f - f) / f_range * plot_w

            y_norm = i / max_y if max_y > 0 else 0

            if self.invert_y:
                y_base = mt
                y_tip = mt + y_norm * plot_h
            else:
                y_base = h - mb
                y_tip = (h - mb) - y_norm * plot_h

            painter.drawLine(QPointF(x_px, y_base), QPointF(x_px, y_tip))

        # Labels
        painter.setPen(QColor("black"))
        painter.drawText(w // 2, h - 5, "Wavenumber (cm⁻¹)")

        painter.save()
        painter.translate(15, h // 2)
        painter.rotate(-90)
        label = "Intensity (Inverted)" if self.invert_y else "Intensity"
        painter.drawText(0, 0, label)
        painter.restore()
