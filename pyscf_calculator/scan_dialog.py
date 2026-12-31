import logging

from PySide6.QtCore import QTimer, Signal
from PySide6.QtWidgets import (
    QDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
)
from rdkit import Chem
from rdkit.Chem import rdMolTransforms

from .utils import atom_order_signature, order_scan_atoms, validate_scan_params

logger = logging.getLogger(__name__)


class ScanDialog(QDialog):
    scan_configured = Signal(dict)

    def __init__(self, parent=None, context=None, initial_params=None):
        super().__init__(parent)
        self.context = context
        self.mw = context.get_main_window() if context else None
        self.was_measurement_active = False

        # Scan Parameters
        self.selected_atoms = []
        self.order_unknown = False
        self.scan_type = None
        self.scan_params = {}  # {type, atoms, start, end, steps}
        self._cleaned_up = False
        self._accepted = False
        self._touched_3d_selection = False

        self.setWindowTitle("Surface Scan Setup")
        self.resize(650, 350)
        self.init_ui()

        # Restore saved params if available
        if initial_params:
            if "atoms" in initial_params:
                self.selected_atoms = initial_params["atoms"]
                # Try to restore visual selection in viewer
                try:
                    if self.mw:
                        e3d = getattr(self.mw, "edit_3d_manager", None)
                        # Restore Unordered Set (for visual highlighting)
                        if e3d and hasattr(e3d, "selected_atoms_3d"):
                            e3d.selected_atoms_3d = set(self.selected_atoms)
                            self._touched_3d_selection = True

                        # Restore ORDERED List (crucial for Angle/Dihedral definition)
                        if e3d and hasattr(e3d, "selected_atoms_for_measurement"):
                            e3d.selected_atoms_for_measurement = list(
                                self.selected_atoms
                            )
                        if e3d and hasattr(e3d, "update_3d_selection_display"):
                            e3d.update_3d_selection_display()
                except (AttributeError, RuntimeError) as _e:
                    logger.warning("cleanup skipped: %s", _e)

            # Update UI state first (calculates current value)
            self.update_ui_state()

            # Then overwrite with saved values if present
            if "start" in initial_params:
                self.edit_start.setText(str(initial_params["start"]))
            if "end" in initial_params:
                self.edit_end.setText(str(initial_params["end"]))
            if "steps" in initial_params:
                self.edit_steps.setText(str(initial_params["steps"]))

        # Auto-update timer for selection
        self.sel_timer = QTimer(self)
        self.sel_timer.timeout.connect(self._auto_update_selection)
        self.sel_timer.start(200)

        # Auto-activate Selection Mode (Measurement Mode)
        try:
            if self.mw and hasattr(self.mw, "edit_3d_manager"):
                e3d = self.mw.edit_3d_manager
                # Check current state
                self.was_measurement_active = bool(
                    getattr(e3d, "measurement_mode", False)
                )
                if not self.was_measurement_active:
                    e3d.toggle_measurement_mode(True)
                    if hasattr(self.mw, "init_manager") and hasattr(
                        self.mw.init_manager, "measurement_action"
                    ):
                        self.mw.init_manager.measurement_action.setChecked(True)
        except (AttributeError, RuntimeError) as e:
            logger.warning("Failed to activate selection mode: %s", e)

    def init_ui(self):
        layout = QVBoxLayout(self)

        # 1. Instruction
        lbl_info = QLabel(
            "Select 2, 3, or 4 atoms in the viewer to define the scan coordinate."
        )
        lbl_info.setWordWrap(True)
        layout.addWidget(lbl_info)

        # 2. Selection Display
        self.lbl_selection = QLabel("Selected: None")
        self.lbl_selection.setStyleSheet("font-weight: bold; color: #333;")
        layout.addWidget(self.lbl_selection)

        # 3. Parameter Group
        self.grp_params = QGroupBox("Scan Parameters")
        form = QFormLayout()

        self.lbl_type = QLabel("Type: -")
        form.addRow("Scan Type:", self.lbl_type)

        self.lbl_current = QLabel("Current Value: -")
        form.addRow("Current Value:", self.lbl_current)

        self.edit_start = QLineEdit()
        self.edit_start.setPlaceholderText("Start value")
        form.addRow("Start:", self.edit_start)

        self.edit_end = QLineEdit()
        self.edit_end.setPlaceholderText("End value")
        form.addRow("End:", self.edit_end)

        self.edit_steps = QLineEdit("10")
        self.edit_steps.setToolTip(
            "Number of geometries computed, start and end included. "
            "The step size is (End - Start) / (Points - 1)."
        )
        self.edit_steps.textChanged.connect(self._update_step_hint)
        self.edit_start.textChanged.connect(self._update_step_hint)
        self.edit_end.textChanged.connect(self._update_step_hint)
        form.addRow("Points (incl. start and end):", self.edit_steps)
        self.lbl_step_size = QLabel("")
        form.addRow("Step size:", self.lbl_step_size)

        self.grp_params.setLayout(form)
        layout.addWidget(self.grp_params)

        # Disable initially
        self.grp_params.setEnabled(False)

        # 4. Buttons
        btn_layout = QHBoxLayout()
        btn_layout.addStretch()

        self.btn_ok = QPushButton("OK")
        self.btn_ok.clicked.connect(self.accept_scan)
        self.btn_ok.setEnabled(False)
        btn_layout.addWidget(self.btn_ok)

        self.btn_cancel = QPushButton("Cancel")
        self.btn_cancel.clicked.connect(self.reject)
        btn_layout.addWidget(self.btn_cancel)

        layout.addLayout(btn_layout)

    def _update_step_hint(self, *_args):
        try:
            start = float(self.edit_start.text())
            end = float(self.edit_end.text())
            points = int(self.edit_steps.text())
        except (TypeError, ValueError):
            self.lbl_step_size.setText("")
            return
        if points < 2:
            self.lbl_step_size.setText("")
            return
        self.lbl_step_size.setText(f"{(end - start) / (points - 1):.4g}")

    def _auto_update_selection(self):
        """Check main window selection and update state."""
        if not self.mw:
            return
        e3d = getattr(self.mw, "edit_3d_manager", None)
        if not e3d:
            return

        # Get Selection (Logic adapted from atom_colorizer)
        new_selection = []

        # 1. Check measurement selection (First Priority - Preserves Order)
        if (
            hasattr(e3d, "selected_atoms_for_measurement")
            and e3d.selected_atoms_for_measurement
        ):
            # Typically list of ints in click order
            new_selection = [
                x for x in e3d.selected_atoms_for_measurement if isinstance(x, int)
            ]

        # 2. Check direct 3D selection (Fallback - Unordered Set)
        elif hasattr(e3d, "selected_atoms_3d") and e3d.selected_atoms_3d:
            # A set has no order, and the scan coordinate depends on it
            # (which atom is the angle's vertex, the dihedral's chain), so
            # the order is taken from the bonds -- or refused.
            raw = sorted(x for x in e3d.selected_atoms_3d if isinstance(x, int))
            ordered = raw
            if 3 <= len(raw) <= 4:
                mol = self.context.current_molecule if self.context else None
                ordered = order_scan_atoms(mol, raw)
            if ordered is None:
                if raw != self.selected_atoms or not getattr(self, "order_unknown", False):
                    self.selected_atoms = raw
                    self.order_unknown = True
                    self.update_ui_state()
                return
            new_selection = ordered

        # Limit to 4 atoms
        if len(new_selection) > 4:
            new_selection = new_selection[:4]

        # Update if changed
        if new_selection != self.selected_atoms or getattr(self, "order_unknown", False):
            self.selected_atoms = new_selection
            self.order_unknown = False
            self.update_ui_state()

    def update_ui_state(self):
        n = len(self.selected_atoms)
        self.lbl_selection.setText(f"Selected: {self.selected_atoms}")

        if getattr(self, "order_unknown", False):
            self.lbl_selection.setText(
                f"Selected: {self.selected_atoms} -- the atom order cannot be "
                "told from the bonds. Pick the atoms in order with the "
                "measurement tool."
            )
            self.scan_type = None
            self.grp_params.setEnabled(False)
            self.btn_ok.setEnabled(False)
            self.lbl_type.setText("Type: -")
            self.lbl_current.setText("Current Value: -")
            return

        if n in [2, 3, 4]:
            self.grp_params.setEnabled(True)
            self.btn_ok.setEnabled(True)
            self.calculate_current_value()
        else:
            self.scan_type = None
            self.grp_params.setEnabled(False)
            self.btn_ok.setEnabled(False)
            self.lbl_type.setText("Type: -")
            self.lbl_current.setText("Current Value: -")

    def calculate_current_value(self):
        if not self.context or not self.context.current_molecule:
            return

        mol = self.context.current_molecule

        picked = self.selected_atoms
        val = 0.0
        self.scan_type = {2: "Dist", 3: "Angle", 4: "Dihedral"}.get(len(picked))

        try:
            conf = mol.GetConformer()
            if len(picked) == 2:
                p1 = conf.GetAtomPosition(picked[0])
                p2 = conf.GetAtomPosition(picked[1])
                val = (
                    p1 - p2
                ).Length()  # RDKit Point3D supports subtraction -> Point3D, check Length()
                # Correct RDKit Point3D usage if needed:
                # val = p1.Distance(p2) # Usually available

            elif len(picked) == 3:
                val = rdMolTransforms.GetAngleDeg(conf, picked[0], picked[1], picked[2])

            elif len(picked) == 4:
                val = rdMolTransforms.GetDihedralDeg(
                    conf, picked[0], picked[1], picked[2], picked[3]
                )

            # Format
            self.lbl_type.setText(f"Type: {self.scan_type}")
            self.lbl_current.setText(f"Current Value: {val:.3f}")

            # Always update Start value when selection changes (current geometry)
            self.edit_start.setText(f"{val:.3f}")
            # Auto-fill End if empty? Maybe not, leave it to user

        # runs from the selection QTimer: an escaping exception aborts the
        # host app (PySide6); RDKit / host-state errors of any kind are shown
        except Exception as e:  # noqa: BLE001
            self.lbl_current.setText("Error calc value")
            if getattr(self, "btn_ok", None) is not None:
                self.btn_ok.setEnabled(False)
            logger.warning("ScanDialog Calc Error: %s", e)

    def accept_scan(self):
        if (
            not self.context
            or not self.context.current_molecule
            or not getattr(self, "scan_type", None)
        ):
            QMessageBox.warning(
                self,
                "Invalid Input",
                "Select 2, 3, or 4 atoms on a loaded 3D molecule before confirming.",
            )
            return
        try:
            start = float(self.edit_start.text())
            end = float(self.edit_end.text())
            steps = int(self.edit_steps.text())

            if steps < 2:
                QMessageBox.warning(
                    self, "Invalid Input", "Points must be 2 or more (start and end)."
                )
                return

            self.scan_params = {
                "type": self.scan_type,
                "atoms": self.selected_atoms,
                "start": start,
                "end": end,
                "steps": steps,
            }
            validate_scan_params(self.scan_params, self.context.current_molecule.GetNumAtoms())
            self.scan_params["molecule_signature"] = Chem.MolToSmiles(self.context.current_molecule)
            # SMILES ignores atom order; this catches a renumbered molecule.
            self.scan_params["atom_signature"] = atom_order_signature(self.context.current_molecule)
            self.scan_configured.emit(self.scan_params)

            # Deactivate Selection Mode
            try:
                if self.mw and hasattr(self.mw, "edit_3d_manager"):
                    # User requested exit from select mode
                    self.mw.edit_3d_manager.toggle_measurement_mode(False)
                    if hasattr(self.mw, "init_manager") and hasattr(
                        self.mw.init_manager, "measurement_action"
                    ):
                        self.mw.init_manager.measurement_action.setChecked(False)
            except (AttributeError, RuntimeError) as _e:
                logger.warning("cleanup skipped: %s", _e)

            self._accepted = True
            self.accept()

        except (ValueError, TypeError, AttributeError) as exc:
            QMessageBox.warning(
                self, "Invalid Input", str(exc)
            )

    def _cleanup_selection(self):
        if getattr(self, "_cleaned_up", False):
            return
        self._cleaned_up = True
        try:
            if (
                getattr(self, "sel_timer", None) is not None
                and self.sel_timer.isActive()
            ):
                self.sel_timer.stop()
            if self.mw and hasattr(self.mw, "edit_3d_manager"):
                e3d = self.mw.edit_3d_manager
                if getattr(self, "_touched_3d_selection", False):
                    if hasattr(e3d, "selected_atoms_3d"):
                        e3d.selected_atoms_3d = set()
                    if hasattr(e3d, "update_3d_selection_display"):
                        e3d.update_3d_selection_display()
                if not getattr(self, "_accepted", False):
                    e3d.toggle_measurement_mode(self.was_measurement_active)
                    if hasattr(self.mw, "init_manager") and hasattr(
                        self.mw.init_manager, "measurement_action"
                    ):
                        self.mw.init_manager.measurement_action.setChecked(
                            self.was_measurement_active
                        )
        except (AttributeError, RuntimeError) as _e:
            logger.warning("cleanup skipped: %s", _e)

    def done(self, result):
        self._cleanup_selection()
        super().done(result)

    def closeEvent(self, event):
        self._cleanup_selection()
        super().closeEvent(event)
