import glob
import math
import os

from PySide6.QtCore import Qt
from PySide6.QtGui import QAction, QColor, QFont, QPainter, QPen
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMenu,
    QMessageBox,
    QPushButton,
    QToolTip,
    QVBoxLayout,
)

try:
    from pyscf.data import nist
except ImportError:
    nist = None


class EnergyDiagramDialog(QDialog):
    # Levels closer than this (Hartree) are drawn side by side as one
    # degenerate set (e.g. the pi / pi* pairs of N2 and O2).
    _DEGENERATE_TOL = 1e-4

    @staticmethod
    def _tick_decimals(step):
        """Decimals for axis labels: enough that ticks one step apart never
        print alike (0.005 -> 3), at least the 2 the eV axis always used."""
        try:
            needed = -math.floor(math.log10(abs(step)) + 1e-9)
        except (ValueError, OverflowError):
            return 2
        return max(2, min(8, needed))

    def __init__(self, mo_data, parent=None, result_dir=None):
        super().__init__(parent)
        self.result_dir = result_dir
        self.setWindowTitle("Orbital Energy Diagram")
        self.resize(450, 600)

        # Enable mouse tracking to receive hover events
        self.setMouseTracking(True)
        self.hit_zones = []

        # Add Save Button overlay
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 10, 20, 20)  # margins
        layout.addStretch()
        btn_layout = QHBoxLayout()
        # Unit Selection
        self.unit_combo = QComboBox()
        self.unit_combo.addItems(["eV", "Hartree"])
        self.unit_combo.currentTextChanged.connect(self.update_unit)
        self.lbl_unit = QLabel("Unit:")
        btn_layout.addWidget(self.lbl_unit)
        btn_layout.addWidget(self.unit_combo)

        btn_layout.addStretch()  # Right align

        self.btn_save = QPushButton("Save PNG")
        self.btn_save.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_save.clicked.connect(self.save_image)
        self.btn_save.setStyleSheet("""
            QPushButton {
                background-color: #f0f0f0;
                border: 1px solid #999;
                border-radius: 4px;
                padding: 6px 12px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #e0e0e0;
            }
        """)

        btn_layout.addWidget(self.btn_save)
        layout.addLayout(btn_layout)

        # Status Label (bottom message)
        self.status_label = QLabel("Ready")
        self.status_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.status_label.setStyleSheet("color: gray; font-size: 10px;")
        layout.addWidget(self.status_label)

        self.data = mo_data
        self.is_uhf = self.data.get("type") in ("UHF", "UKS")
        # ROHF/ROKS: one set of spatial orbitals, but the single-column
        # energies are Roothaan's canonicalisation, not ionisation-like
        # orbital energies (the SOMO sits between alpha and beta values).
        # With the alpha/beta energies available, draw two columns.
        self.roks_split = False

        # Extract energy levels
        self.energies = self.data["energies"]
        self.occupations = self.data["occupations"]

        # Safety: Flatten occupancy lists if they act weirdly (sometimes list of lists?)
        def safe_occ(occ_list):
            if not occ_list:
                return []
            # Check if first element is list
            if isinstance(occ_list[0], (list, tuple)):
                return [x[0] if len(x) > 0 else 0 for x in occ_list]
            return occ_list

        if self.is_uhf:
            # UHF
            if len(self.energies) == 2 and isinstance(self.energies[0], list):
                self.energies_a = self.energies[0]
                self.energies_b = self.energies[1]
                self.occ_a = safe_occ(self.occupations[0])
                self.occ_b = safe_occ(self.occupations[1])
            else:
                # Fallback
                self.energies_a = self.energies
                self.energies_b = []
                self.occ_a = safe_occ(self.occupations)
                self.occ_b = []
        elif self._roks_alpha_beta():
            ea, eb = self.data["energies_ab"]
            occ = safe_occ(self.occupations)
            self.energies_a = [float(x) for x in ea]
            self.energies_b = [float(x) for x in eb]
            self.occ_a = [1.0 if o > 0.5 else 0.0 for o in occ]
            self.occ_b = [1.0 if o > 1.5 else 0.0 for o in occ]
            self.is_uhf = True  # two-column drawing
            self.roks_split = True
        else:
            # RHF
            self.energies_a = self.energies
            self.occ_a = safe_occ(self.occupations)
            self.energies_b = []
            self.occ_b = []

        if self.is_uhf:
            self.resize(560, 600)  # two columns need the room

        def _is_finite_num(v):
            return (
                isinstance(v, (int, float))
                and not isinstance(v, bool)
                and math.isfinite(v)
            )

        all_e = [e for e in (self.energies_a + self.energies_b) if _is_finite_num(e)]

        if not all_e:
            self.full_min = -1.0
            self.full_max = 1.0
            h_e, l_e = -0.5, 0.5
        else:
            self.full_min = min(all_e)
            self.full_max = max(all_e)

            # Find HOMO/LUMO for default center
            occupied = [
                e
                for i, e in enumerate(self.energies_a)
                if _is_finite_num(e) and i < len(self.occ_a) and self.occ_a[i] > 0.1
            ]
            virtual = [
                e
                for i, e in enumerate(self.energies_a)
                if _is_finite_num(e) and i < len(self.occ_a) and self.occ_a[i] <= 0.1
            ]

            if self.is_uhf:
                occupied += [
                    e
                    for i, e in enumerate(self.energies_b)
                    if _is_finite_num(e)
                    and i < len(self.occ_b)
                    and self.occ_b[i] > 0.1
                ]
                virtual += [
                    e
                    for i, e in enumerate(self.energies_b)
                    if _is_finite_num(e)
                    and i < len(self.occ_b)
                    and self.occ_b[i] <= 0.1
                ]

            h_e = max(occupied) if occupied else self.full_min
            l_e = min(virtual) if virtual else self.full_max

        # Store for double-click reset
        self.homo_energy = h_e
        self.lumo_energy = l_e
        gap_center = (h_e + l_e) / 2

        # Default view is 3x the HOMO-LUMO gap, centered on gap
        gap = abs(l_e - h_e)
        if gap < 0.01:
            gap = 0.05  # Fallback for near-degeneracy

        target_span = gap * 3.0

        # Ensure reasonable minimum view if gap is tiny
        target_span = max(target_span, 0.2)

        self.current_min = gap_center - target_span / 2.0
        self.current_max = gap_center + target_span / 2.0

    def _roks_alpha_beta(self):
        """True for ROHF/ROKS data with usable alpha/beta orbital energies."""
        if self.data.get("type") not in ("ROKS", "ROHF"):
            return False
        ab = self.data.get("energies_ab")
        occ = self.data.get("occupations")
        try:
            n = len(occ)
            return (
                ab is not None
                and len(ab) == 2
                and len(ab[0]) == n
                and len(ab[1]) == n
                and not isinstance(occ[0], (list, tuple))
            )
        except (TypeError, IndexError):
            return False

    def wheelEvent(self, event):
        # Optimized Pan Logic for Trackpads

        # 1. Try high-res pixel delta (Trackpads usually send this)
        pixel_delta = event.pixelDelta().y()
        angle_delta = event.angleDelta().y()

        # Pixels to Energy Scale estimate
        h = self.height()
        margin_top = 40
        margin_bottom = 80
        draw_h = h - margin_top - margin_bottom

        range_e = self.current_max - self.current_min
        if abs(range_e) < 1e-9:
            range_e = 1.0

        # How much energy per pixel?
        scale_per_pixel = range_e / draw_h if draw_h > 0 else 0.01

        change = 0.0

        if not event.pixelDelta().isNull() and pixel_delta != 0:
            # Trackpad Case: Direct 1:1 mapping feels natural
            # Scroll UP content (positive pixel_delta) -> View moves UP -> Energy increases
            # Sensitivity Factor can be tuned. 1.0 means 1 pixel scroll = 1 pixel shift
            sensitivity = 1.0
            change = pixel_delta * scale_per_pixel * sensitivity
        elif angle_delta != 0:
            # Mouse Wheel Case: Fixed steps
            # 120 units = 1 notch usually.
            # Let's say 120 units = 10% shift

            fraction = angle_delta / 120.0
            change = (range_e * 0.1) * fraction

        # Apply Change
        # Scroll UP (Positive) usually means "Move content Down", so View moves UP.
        # Energy Y axis grows UP.
        # So Positive Delta = Increase Min/Max

        self.current_min += change
        self.current_max += change
        self.update()

    def mouseDoubleClickEvent(self, event):
        # Reset to 3x HOMO-LUMO gap centered on the gap
        if getattr(self, "homo_energy", None) is not None and hasattr(
            self, "lumo_energy"
        ):
            gap = abs(self.lumo_energy - self.homo_energy)
            if gap < 0.01:
                gap = 0.05
            center = (self.homo_energy + self.lumo_energy) / 2
            range_size = max(gap * 3, 0.2)
            self.current_min = center - range_size / 2
            self.current_max = center + range_size / 2
        else:
            # Fallback to full view if HOMO/LUMO not available
            self.current_min = self.full_min - 0.05 * (self.full_max - self.full_min)
            self.current_max = self.full_max + 0.05 * (self.full_max - self.full_min)
        self.update()

    def _hit_test(self, point):
        """Return (index, label, spin_suffix) of the hit zone containing *point*
        whose vertical center is closest to *point*, or None."""
        hit_zones = getattr(self, "hit_zones", None)
        if not hit_zones:
            return None
        y_pos = point.y()
        best_hit = None
        min_dist = float("inf")
        for rect, index, label, spin_suffix in hit_zones:
            if rect.contains(point):
                dist = abs(y_pos - rect.center().y())
                if dist < min_dist:
                    min_dist = dist
                    best_hit = (index, label, spin_suffix)
        return best_hit

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            # Hit Testing with "Closest to Mouse" logic
            point = event.position().toPoint()
            best_hit = self._hit_test(point)

            if best_hit:
                # best_hit is (index, label, spin_suffix)
                self.try_load_cube(best_hit[0], best_hit[1], best_hit[2])
                return

            self.dragging = True
            self.last_mouse_y = event.position().y()

    def try_load_cube(self, index, label, spin_suffix=""):
        if not self.result_dir:
            # QMessageBox.information(self, "Info", "No result directory linked.")
            return

        # Pattern matching
        # Files like: "15_HOMO.cube" or "16_LUMO.cube" or "15_MO_15.cube"

        # We need to construct likely filenames based on index (which is reliable)
        # Search pattern: "15_*.cube"

        # Try padded first (normalized sorting)
        # Check for 10a/10b convention if spin_suffix is present
        # spin_suffix is "_A" or "_B" from Diagram click

        patterns = []

        # New Convention: "15a_..." or "15b_..."
        # index is 0-based logic. Filename uses 1-based index.
        # Ensure we use 1-based index for finding file.
        idx_1b = int(index) + 1
        target_idx = idx_1b

        if spin_suffix == "_A":
            patterns.append(f"{target_idx:03d}a_*.cube")  # Padded 010a
        elif spin_suffix == "_B":
            patterns.append(f"{target_idx:03d}b_*.cube")  # Padded 010b
        else:
            # Standard Convention: "015_..." (Used for RHF or old UHF)
            # New RHF uses 1-based index (target_idx), e.g. "016_HOMO.cube"
            patterns.append(f"{target_idx:03d}_*.cube")

            # Legacy Fallback (optional, if user wants to load old files)
            # patterns.append(f"{index:03d}_*.cube") # Legacy 0-based
            # patterns.append(f"{index}_*.cube")

        for p in patterns:
            full_p = os.path.join(glob.escape(self.result_dir), p)
            files = glob.glob(full_p)
            if files:
                break

        # Fallback to unpadded (legacy support) - handled in loop above

        if files:
            target = files[0]  # Take first match
            # Call Parent method
            if hasattr(self.parent(), "load_file_by_path"):
                self.parent().load_file_by_path(target)
                self.status_label.setText(f"Loaded: {os.path.basename(target)}")
                # Clear title notify
                self.setWindowTitle("Orbital Energy Diagram")
        else:
            # File not found
            self.status_label.setText(f"File not found: {label}")

            reply = QMessageBox.question(
                self,
                "Confirm Analysis",
                f"Generate cube file for Orbital {label} (Index {index + 1})?\nThis may take some time.",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            )

            if reply == QMessageBox.StandardButton.Yes and hasattr(
                self.parent(), "generate_specific_orbital"
            ):
                self.status_label.setText(f"Generating {label}...")
                # by index: the one unambiguous way to name the orbital
                started = self.parent().generate_specific_orbital(
                    index, label, spin_suffix
                )
                if started is False:
                    self.status_label.setText("Ready")

    def mouseMoveEvent(self, event):
        # Check if hovering over a clickable orbital level (when not dragging)
        if not (getattr(self, "dragging", None) is not None and self.dragging):
            point = event.position().toPoint()
            hit = self._hit_test(point)

            if hit is not None:
                index, label, spin_suffix = hit
                # Show Tooltip with Index (1-based)
                idx_1b = index + 1
                tip_text = f"Index: {idx_1b}"
                if label:
                    tip_text += f"\n{label}"
                if spin_suffix:
                    tip_text += f" ({spin_suffix.replace('_', '')})"

                QToolTip.showText(event.globalPosition().toPoint(), tip_text, self)
                self.setCursor(Qt.CursorShape.PointingHandCursor)
            else:
                if getattr(self, "hit_zones", None) is not None:
                    QToolTip.hideText()
                self.setCursor(Qt.CursorShape.ArrowCursor)

        # Handle drag-to-zoom functionality
        if getattr(self, "dragging", None) is not None and self.dragging:
            current_y = event.position().y()
            delta_y = current_y - self.last_mouse_y

            # Zoom Logic: Drag to Zoom
            # Drag DOWN (Positive Delta) -> Zoom OUT (Factor > 1)
            # Drag UP (Negative Delta) -> Zoom IN (Factor < 1)

            # Sensitivity
            factor = 1.0 + (delta_y * 0.01)

            # Bounds check
            factor = max(factor, 0.1)
            factor = min(factor, 10.0)

            span = self.current_max - self.current_min
            center = (self.current_min + self.current_max) / 2
            new_span = max(1e-6, min(1e6, span * factor))

            self.current_min = center - new_span / 2
            self.current_max = center + new_span / 2

            self.last_mouse_y = current_y
            self.update()

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.dragging = False

    def contextMenuEvent(self, event):
        menu = QMenu(self)
        save_act = QAction("Save as PNG...", self)
        save_act.triggered.connect(self.save_image)
        menu.addAction(save_act)
        menu.exec(event.globalPos())

    def save_image(self):
        fname, _ = QFileDialog.getSaveFileName(
            self, "Save Diagram", "orbital_diagram.png", "Images (*.png)"
        )
        if not fname:
            return
        # Without a suffix Qt cannot tell the format and writes nothing.
        if not os.path.splitext(fname)[1]:
            fname += ".png"

        # Hide UI controls before grabbing screenshot
        widgets_to_restore = []
        ok = False
        for name in ("unit_combo", "lbl_unit", "btn_save", "status_label"):
            widget = getattr(self, name, None)
            if widget is not None:
                widget.setVisible(False)
                widgets_to_restore.append(widget)
        try:
            QApplication.processEvents()  # Ensure hidden
            pix = self.grab()
            ok = pix.save(fname)
        finally:
            # Restore
            for widget in widgets_to_restore:
                widget.setVisible(True)
        if not ok:
            QMessageBox.critical(
                self, "Save Failed", f"Could not save the diagram to:\n{fname}"
            )
        else:
            self.status_label.setText(f"Saved: {os.path.basename(fname)}")

    def update_unit(self, text):
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        # Reset Hit Zones
        self.hit_zones = []  # List of (QRect, index, label)
        from PySide6.QtCore import (
            QRect,  # pylint: disable=import-outside-toplevel
        )

        w = self.width()
        h = self.height()

        # Unit Conversion
        unit = self.unit_combo.currentText()
        factor = 1.0
        unit_label_str = "Ha"
        if unit == "eV":
            factor = nist.HARTREE2EV if nist else 27.211386245988
            unit_label_str = "eV"

        # Draw Background
        painter.fillRect(0, 0, w, h, QColor("white"))

        min_e = self.current_min
        max_e = self.current_max
        if not (math.isfinite(min_e) and math.isfinite(max_e)):
            min_e, max_e = -1.0, 1.0
        range_e = max_e - min_e
        if abs(range_e) < 1e-9:
            range_e = 1.0

        margin_top = 40
        margin_bottom = 80  # Increased for Save Button
        draw_h = h - margin_top - margin_bottom

        def val_to_y(val):
            rel = (val - min_e) / range_e
            return (h - margin_bottom) - (rel * draw_h)

        font_axis = QFont("Arial", 10)
        painter.setFont(font_axis)

        # Dynamic Ticks (Round Numbers in Display Units)
        # 1. Determine Range in Display Units
        min_disp = min_e * factor
        max_disp = max_e * factor
        range_disp = max_disp - min_disp
        if abs(range_disp) < 1e-9:
            range_disp = 1.0

        # 2. Calculate Nice Step in Display Units
        target_ticks = 10
        raw_step = range_disp / target_ticks

        try:
            magnitude = 10 ** math.floor(math.log10(raw_step))
            residual = raw_step / magnitude
            if residual > 5:
                step = 10 * magnitude
            elif residual > 2:
                step = 5 * magnitude
            elif residual > 1:
                step = 2 * magnitude
            else:
                step = magnitude
        except (ValueError, OverflowError):  # log10 of a zero/negative span
            step = 1.0

        if step <= 0:
            step = 1.0

        # 3. Tick values as integer multiples of the step (no float drift),
        # with enough decimals that neighbouring ticks never print alike.
        decimals = self._tick_decimals(step)
        ticks = []
        if (
            math.isfinite(min_disp)
            and math.isfinite(max_disp)
            and math.isfinite(step)
            and step > 0
        ):
            k_first = math.ceil(min_disp / step - 1e-9)
            k_last = math.floor(max_disp / step + 1e-3)
            for k in range(k_first, min(k_last, k_first + 200) + 1):
                tick_disp = k * step
                y = val_to_y(tick_disp / factor)
                if margin_top <= y <= (h - margin_bottom):
                    label = f"{tick_disp:.{decimals}f}"
                    if label.startswith("-") and float(label) == 0.0:
                        label = label[1:]  # "-0.00"
                    ticks.append((y, label))

        fm_axis = painter.fontMetrics()
        tick_w = max((fm_axis.horizontalAdvance(t) for _, t in ticks), default=0)
        axis_x = max(60, tick_w + 20)

        # --- Draw Axis ---
        pen_axis = QPen(QColor("black"), 2)
        painter.setPen(pen_axis)
        painter.drawLine(axis_x, margin_top, axis_x, h - margin_bottom)

        # Draw Unit Label
        painter.drawText(5, margin_top - 10, unit_label_str)

        for y, label in ticks:
            painter.drawLine(axis_x - 5, int(y), axis_x, int(y))  # Tick mark
            # Right align text 10 px left of the axis, vertically centred
            painter.drawText(
                5,
                int(y) - 10,
                axis_x - 15,
                20,
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                label,
            )

        # Draw Levels
        two_cols = bool(self.is_uhf)
        # smaller text in two-column mode so both columns fit side by side
        font = QFont("Arial", 10 if two_cols else 12)
        font_group = QFont("Arial", 10)
        f_icon = QFont("Arial", 16, QFont.Weight.Bold)
        painter.setFont(font_group)
        fm_group = painter.fontMetrics()
        painter.setFont(font)
        fm = painter.fontMetrics()

        e_decimals = 2 if unit == "eV" else 4

        def energy_text(e):
            return f"{e * factor:.{e_decimals}f} {unit_label_str}"

        def find_somo_indices(energies_a, occ_a, energies_b, occ_b):
            """Find orbitals where Alpha is occupied but Beta is not (SOMO)."""
            somo_indices = set()
            occ_threshold = 0.1
            for i, oa in enumerate(occ_a):
                ob = occ_b[i] if i < len(occ_b) else 0.0
                if oa > occ_threshold and ob <= occ_threshold:
                    somo_indices.add(i)
            return somo_indices

        if self.is_uhf:
            somo_set = find_somo_indices(
                self.energies_a, self.occ_a, self.energies_b, self.occ_b
            )
        else:
            somo_set = set()

        # Orbitals named "SOMO" / "SOMO-n" (restricted open shell only: a
        # UHF alpha/beta pair are different orbitals and keep HOMO/LUMO).
        if self.roks_split:
            named_somos = sorted(somo_set)
        elif not self.is_uhf:
            named_somos = [
                i for i, o in enumerate(self.occ_a) if abs(o - 1.0) < 0.1
            ]
        else:
            named_somos = []

        def level_label(i_orig, homo_idx):
            if i_orig in named_somos:
                n_above = sum(1 for j in named_somos if j > i_orig)
                return "SOMO" if n_above == 0 else f"SOMO-{n_above}"
            if i_orig <= homo_idx:
                # below the SOMOs, doubly occupied levels count from the
                # highest of them (SOMO, SOMO-1, HOMO, HOMO-1, ...)
                diff = sum(
                    1 for j in range(i_orig + 1, homo_idx + 1) if j not in named_somos
                )
                return "HOMO" if diff == 0 else f"HOMO-{diff}"
            diff = i_orig - (homo_idx + 1)
            return "LUMO" if diff == 0 else f"LUMO+{diff}"

        def column_groups(energies):
            """Visible levels, bottom-up, with (near-)degenerate ones
            (within _DEGENERATE_TOL Ha) collected into one group, each
            group ordered by orbital index (drawn left to right)."""
            visible = sorted(
                (e, i)
                for i, e in enumerate(energies)
                if isinstance(e, (int, float))
                and not isinstance(e, bool)
                and math.isfinite(e)
                and min_e <= e <= max_e
            )
            groups = []
            for e, i in visible:
                if groups and abs(e - groups[-1][0][0]) < self._DEGENERATE_TOL:
                    groups[-1].append((e, i))
                else:
                    groups.append([(e, i)])
            return [sorted(g, key=lambda t: t[1]) for g in groups]

        columns = (
            [
                (self.energies_a, self.occ_a, "Alpha"),
                (self.energies_b, self.occ_b, "Beta"),
            ]
            if two_cols
            else [(self.energies_a, self.occ_a, "Orbitals")]
        )

        x_left = axis_x + 8  # no energy text on or left of the axis
        right_margin = 10
        col_gap = 12  # between one column's labels and the next's energies
        gap = 6  # between side-by-side degenerate levels
        col_w = (w - x_left - right_margin) / len(columns)

        for col_idx, (energies, occs, title) in enumerate(columns):
            col_x0 = x_left + col_idx * col_w

            # ROKS columns share the spatial orbitals: name them alike, by
            # the alpha (total) occupation.
            label_occ = self.occ_a if self.roks_split else occs
            homo_idx = -1
            for i, o in enumerate(label_occ):
                if o > 0.1:
                    homo_idx = i

            groups = column_groups(energies)
            labels = {
                i: level_label(i, homo_idx) for g in groups for _e, i in g
            }

            def group_label_w(g, labels=labels):
                if len(g) == 1:
                    return fm.horizontalAdvance(labels[g[0][1]])
                return max(fm_group.horizontalAdvance(labels[i]) for _e, i in g)

            e_w = max(
                (fm.horizontalAdvance(energy_text(g[0][0])) for g in groups),
                default=0,
            )
            l_w = max((group_label_w(g) for g in groups), default=0)
            k_max = max((len(g) for g in groups), default=1)

            # Level width: 50 px, narrower when the column is crowded
            fixed = e_w + 4 + 4 + l_w + col_gap + (k_max - 1) * gap
            level_w = max(16.0, min(50.0, (col_w - fixed) / k_max))
            block_w = k_max * level_w + (k_max - 1) * gap

            if two_cols:
                lines_x0 = col_x0 + e_w + 4
            else:
                # centred in the window, but never over the axis / ticks
                lines_x0 = max(w / 2 - block_w / 2, col_x0 + e_w + 4)
            center_x = lines_x0 + block_w / 2

            painter.setPen(QColor("black"))
            painter.setFont(font)

            # Title with Electron Count
            n_elec = sum(occs)
            title_text = f"{title}\n({n_elec:.0f}e)"
            y_title_base = 20
            for line in title_text.split("\n"):
                t_w = fm.horizontalAdvance(line)
                painter.drawText(int(center_x - t_w / 2), y_title_base, line)
                y_title_base += 15

            col_homo = -1
            for i, o in enumerate(occs):
                if o > 0.1:
                    col_homo = i

            # Colors and Labels
            is_alpha_col = title == "Alpha"
            is_beta_col = title == "Beta"
            if is_alpha_col:
                color = QColor(180, 50, 50)
            elif is_beta_col:
                color = QColor(50, 50, 180)
            else:
                color = QColor("black")

            for g in groups:
                e = g[0][0]
                y = val_to_y(e)
                k = len(g)
                g_w = k * level_w + (k - 1) * gap
                gx0 = center_x - g_w / 2

                # Energy value once per group, right-aligned left of it
                painter.setPen(QColor("black"))
                painter.setFont(font)
                e_str = energy_text(e)
                rect_e = QRect(int(gx0 - 4 - e_w), int(y) - 8, int(e_w), 16)
                painter.drawText(
                    rect_e,
                    Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                    e_str,
                )

                label_x = int(gx0 + g_w) + 4
                row_h = 14  # stacked group labels (10 pt)
                for pos, (_e, i_orig) in enumerate(g):
                    occ_val = occs[i_orig] if i_orig < len(occs) else 0.0
                    is_occ = occ_val > 0.1
                    x1 = gx0 + pos * (level_w + gap)
                    x2 = x1 + level_w

                    pen = QPen(color, 2)
                    is_somo = is_alpha_col and i_orig in somo_set
                    if is_somo or i_orig in (col_homo, col_homo + 1):
                        pen.setWidth(3)  # Highlight important levels
                    painter.setPen(pen)
                    painter.drawLine(int(x1), int(y), int(x2), int(y))

                    # Electron Icons (Arrows)
                    if is_occ:
                        if not self.is_uhf:
                            # singly occupied (ROKS) / doubly occupied
                            arrow_txt = "↑" if abs(occ_val - 1.0) < 0.1 else "↑↓"
                        else:
                            arrow_txt = "↑" if is_alpha_col else "↓"
                        painter.setPen(QColor("black"))
                        painter.setFont(f_icon)
                        rect_icon = QRect(int(x1), int(y) - 14, int(level_w), 28)
                        painter.drawText(
                            rect_icon, Qt.AlignmentFlag.AlignCenter, arrow_txt
                        )

                    label_txt = labels[i_orig]
                    painter.setPen(QColor("black"))
                    if k == 1:
                        painter.setFont(font)
                        painter.drawText(label_x, int(y) + 4, label_txt)
                        # line plus its label, as before
                        hit_w = level_w + 4 + fm.horizontalAdvance(label_txt)
                    else:
                        # one label per level, stacked in left-to-right order
                        painter.setFont(font_group)
                        row_y = y + (pos - (k - 1) / 2) * row_h
                        painter.drawText(label_x, int(row_y) + 4, label_txt)
                        hit_w = level_w  # each level of the group on its own

                    # Store Hit Zone
                    r = QRect(int(x1), int(y) - 7, int(hit_w), 14)
                    spin_suffix = ""
                    # ROKS columns share the spatial orbitals: one cube.
                    if self.is_uhf and not self.roks_split:
                        spin_suffix = "_A" if is_alpha_col else "_B"

                    self.hit_zones.append((r, i_orig, label_txt, spin_suffix))
