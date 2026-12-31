
import contextlib
import logging
import math
import os

from PySide6.QtCore import Qt, QTimer, Slot
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)
from rdkit import Chem

from ._qt_callbacks import connect_queued, guard_quit

_TM_ATOMIC_NUMS = (
    frozenset(range(21, 31)) | frozenset(range(39, 49)) | frozenset(range(72, 81))
)

logger = logging.getLogger(__name__)


def _valid_charge_mult(cm):
    return (
        isinstance(cm, tuple)
        and len(cm) == 2
        and isinstance(cm[0], int)
        and not isinstance(cm[0], bool)
        and isinstance(cm[1], int)
        and not isinstance(cm[1], bool)
        and cm[1] >= 1
    )


def _context_charge_mult(context):
    if context is None:
        return None
    get_cm = getattr(context, "get_charge_and_multiplicity", None)
    if not callable(get_cm):
        return None
    try:
        cm = get_cm()
    except (AttributeError, RuntimeError, TypeError, ValueError):
        return None
    return cm if _valid_charge_mult(cm) else None


def _mol_has_prop(mol, name):
    has_prop = getattr(mol, "HasProp", None)
    if not callable(has_prop):
        return False
    try:
        return has_prop(name) is True
    except (AttributeError, RuntimeError, TypeError, ValueError):
        return False


def _mol_xyz_charge(mol):
    if not _mol_has_prop(mol, "_xyz_charge"):
        return None
    for getter in ("GetIntProp", "GetProp"):
        fn = getattr(mol, getter, None)
        if not callable(fn):
            continue
        try:
            val = fn("_xyz_charge")
            if isinstance(val, int) and not isinstance(val, bool):
                return val
            if isinstance(val, str):
                return int(val.strip())
        except (AttributeError, KeyError, RuntimeError, TypeError, ValueError):
            continue
    return None

# Local Imports
try:
    from .scan_dialog import ScanDialog
    from .utils import (
        hidden_hydrogen_count,
        isotope_masses,
        rdkit_to_xyz,
        scan_signature_matches,
    )
    from .worker import PySCFWorker
except ImportError:
    PySCFWorker = None
    ScanDialog = None
    rdkit_to_xyz = None

    def scan_signature_matches(params, mol):
        signature = params.get("molecule_signature")
        return signature is None or signature == Chem.MolToSmiles(mol)

    def hidden_hydrogen_count(mol):
        return 0

    def isotope_masses(mol):
        return {}


class CalcTab(QWidget):
    def __init__(self, parent_dialog, context, settings):
        super().__init__(parent_dialog)
        self.parent_dialog = parent_dialog
        self.context = context
        self.settings = settings
        self.worker = None
        self.scan_params = None

        self.setup_ui()

    def setup_ui(self):
        layout = QVBoxLayout(self)

        # --- Configuration Section ---
        config_group = QGroupBox("Calculation Settings")
        form_layout = QFormLayout()

        self.job_type_combo = QComboBox()
        self.job_type_combo.addItems(
            [
                "Energy",
                "Geometry Optimization",
                "Frequency",
                "Optimization + Frequency",
                "Transition State Optimization",
                "TS Optimization + Frequency",
                "TDDFT",
                "Rigid Surface Scan",
                "Relaxed Surface Scan",
            ]
        )
        self.job_type_combo.currentTextChanged.connect(self.update_options)

        # Scan Config Button
        self.btn_scan_config = QPushButton("Configure Scan")
        self.btn_scan_config.clicked.connect(self.configure_scan)
        self.btn_scan_config.hide()

        h_job = QHBoxLayout()
        h_job.addWidget(self.job_type_combo)
        h_job.addWidget(self.btn_scan_config)

        form_layout.addRow("Job Type:", h_job)

        # N States (TDDFT)
        self.lbl_nstates = QLabel("N States:")
        self.nstates_input = QSpinBox()
        self.nstates_input.setRange(1, 100)
        self.nstates_input.setValue(10)
        # Initially hidden
        self.lbl_nstates.setVisible(False)
        self.nstates_input.setVisible(False)
        form_layout.addRow(self.lbl_nstates, self.nstates_input)

        # Hessian (Frequency jobs)
        self.lbl_hessian = QLabel("Hessian:")
        self.hessian_combo = QComboBox()
        self.hessian_combo.addItems(["Analytic", "Numerical (finite difference)"])
        self.hessian_combo.setToolTip(
            "Analytic: fast, but not available for every method/solvent.\n"
            "Numerical: central differences of analytic gradients "
            "(6 x N atoms gradient runs); works wherever gradients do."
        )
        self.lbl_hessian.setVisible(False)
        self.hessian_combo.setVisible(False)
        form_layout.addRow(self.lbl_hessian, self.hessian_combo)

        # Thermochemistry conditions (Frequency jobs)
        self.lbl_temperature = QLabel("Temperature (K):")
        self.spin_temperature = QDoubleSpinBox()
        self.spin_temperature.setRange(0.1, 5000.0)
        self.spin_temperature.setDecimals(2)
        self.spin_temperature.setValue(298.15)
        self.lbl_pressure = QLabel("Pressure (atm):")
        self.spin_pressure = QDoubleSpinBox()
        self.spin_pressure.setRange(0.001, 1000.0)
        self.spin_pressure.setDecimals(3)
        self.spin_pressure.setValue(1.0)
        for w in (
            self.lbl_temperature,
            self.spin_temperature,
            self.lbl_pressure,
            self.spin_pressure,
        ):
            w.setVisible(False)
        form_layout.addRow(self.lbl_temperature, self.spin_temperature)
        form_layout.addRow(self.lbl_pressure, self.spin_pressure)

        self.method_combo = QComboBox()
        self.method_combo.addItems(["RKS", "RHF", "UKS", "UHF", "ROKS", "ROHF"])
        self.method_combo.currentTextChanged.connect(self.update_options)
        form_layout.addRow("Method:", self.method_combo)

        # Functional (only for DFT)
        self.functional_combo = QComboBox()
        self.functional_combo.addItems(
            [
                # --- GGA ---
                "b3lyp",
                "pbe",
                "bp86",
                "blyp",
                "pw91",
                # --- Hybrid GGA ---
                "pbe0",
                "b3pw91",
                "hse06",
                # --- Meta-GGA ---
                "tpss",
                "scan",
                "r2scan",
                "m06-l",
                # --- Hybrid Meta-GGA ---
                "m06",
                "m06-2x",
                "tpssh",
                "m11",
                # --- Range-Separated ---
                # wB97X-D is not implemented in PySCF (2.14 raises); the
                # VV10 variants carry their dispersion in the functional.
                "wb97x-v",
                "wb97m-v",
                "cam-b3lyp",
                "lrc-wpbe",
                "lrc-wpbeh",
                # --- LDA ---
                "lda",
                "svwn",
            ]
        )
        self.functional_combo.setEnabled(True)
        form_layout.addRow("Functional:", self.functional_combo)

        self.basis_combo = QComboBox()
        self.basis_combo.addItems(
            [
                # --- Pople (Standard) ---
                "sto-3g",
                "3-21g",
                "6-31g",
                "6-31+g",
                "6-31g*",
                "6-31+g*",
                "6-31++g**",
                # --- Pople (Triple-Zeta) ---
                "6-311g",
                "6-311g*",
                "6-311+g*",
                "6-311++g**",
                "6-311++g(2d,2p)",
                "6-311++g(3df,3pd)",
                # --- Dunning (Correlation Consistent) ---
                "cc-pvdz",
                "cc-pvtz",
                "cc-pvqz",
                "cc-pv5z",
                "aug-cc-pvdz",
                "aug-cc-pvtz",
                "aug-cc-pvqz",
                # --- Karlsruhe (Def2) ---
                "def2-svp",
                "def2-tzvp",
                "def2-qzvp",
                "def2-tzvpp",
                "def2-qzvpp",
                # --- "ma" (Minimally Augmented) ---
                "ma-def2-svp",
                "ma-def2-tzvp",
                "ma-def2-qzvp",
                # --- Other ---
                "lanl2dz",
            ]
        )
        form_layout.addRow("Basis Set:", self.basis_combo)

        # Solvent
        self.solvent_combo = QComboBox()
        self.solvent_combo.addItems(
            [
                "None (Vacuum)",
                "Water",
                "Ethanol",
                "Methanol",
                "Acetone",
                "THF",
                "Chloroform",
                "Dichloromethane",
                "Toluene",
                "Benzene",
            ]
        )
        form_layout.addRow("Solvent:", self.solvent_combo)

        # Empirical dispersion (pyscf-dispersion package)
        self.dispersion_combo = QComboBox()
        self.dispersion_combo.addItems(["None", "D3(BJ)", "D3(zero)", "D4"])
        self.dispersion_combo.setToolTip(
            "Grimme dispersion correction (needs: pip install pyscf-dispersion).\n"
            "Not with wb97x-v / wb97m-v, which already include VV10."
        )
        form_layout.addRow("Dispersion:", self.dispersion_combo)

        self.charge_input = QComboBox()
        self.charge_input.addItems([str(i) for i in range(-5, 6)])
        self.charge_input.setCurrentText("0")
        self.charge_input.currentTextChanged.connect(self.validate_spin_settings)
        form_layout.addRow("Charge:", self.charge_input)

        self.spin_input = QComboBox()
        spin_items = [
            "1 (Singlet)",
            "2 (Doublet)",
            "3 (Triplet)",
            "4 (Quartet)",
            "5 (Quintet)",
            "6 (Sextet)",
        ]
        self.spin_input.addItems(spin_items)
        self.spin_input.setCurrentIndex(0)  # Default Singlet
        self.spin_input.currentTextChanged.connect(self.validate_spin_settings)

        h_spin = QHBoxLayout()
        h_spin.addWidget(self.spin_input)

        form_layout.addRow("Spin Multiplicity (2S+1):", h_spin)

        # Auto Detect Button
        self.btn_auto_detect = QPushButton("Auto Detect")
        self.btn_auto_detect.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_auto_detect.clicked.connect(self.auto_detect_charge_spin)
        self.btn_auto_detect.setStyleSheet("padding: 2px 8px; margin-left: 5px;")

        form_layout.addRow("", self.btn_auto_detect)

        # Only for a fresh dialog: restored project settings hold the user's
        # charge / multiplicity (radical cation, high spin, broken-symmetry
        # UHF), which a delayed auto-detect used to overwrite on every open.
        restored = isinstance(self.settings, dict) and (
            "charge" in self.settings or "spin" in self.settings
        )
        if self.context and self.context.current_molecule and not restored:
            QTimer.singleShot(100, self._auto_detect_on_open)

        # Threads
        self.spin_threads = QSpinBox()
        self.spin_threads.setRange(0, 64)
        self.spin_threads.setValue(0)
        self.spin_threads.setToolTip("0 = Auto (All available cores)")
        form_layout.addRow("Max Threads (0=Auto):", self.spin_threads)

        # Memory
        self.spin_memory = QSpinBox()
        self.spin_memory.setRange(500, 256000)
        self.spin_memory.setValue(4000)
        self.spin_memory.setSingleStep(1000)
        self.spin_memory.setSuffix(" MB")
        form_layout.addRow("Max Memory:", self.spin_memory)

        # Advanced Settings
        self.check_symmetry = QCheckBox("Enable Symmetry")
        self.check_symmetry.setChecked(False)
        self.check_symmetry.setToolTip(
            "Detect and use point group symmetry to speed up calculation"
        )
        form_layout.addRow(self.check_symmetry)

        self.check_break_sym = QCheckBox("Break Initial Guess Symmetry")
        self.check_break_sym.setChecked(False)
        self.check_break_sym.setToolTip(
            "For UKS/UHF: Mix Alpha/Beta densities in initial guess to encourage spin polarization."
        )
        form_layout.addRow(self.check_break_sym)

        self.spin_cycles = QSpinBox()
        self.spin_cycles.setRange(1, 2000)
        self.spin_cycles.setValue(100)
        self.spin_cycles.setToolTip("Maximum number of SCF iterations")
        form_layout.addRow("Max SCF Cycles:", self.spin_cycles)

        self.edit_conv = QLineEdit()
        self.edit_conv.setText("1e-9")
        self.edit_conv.setToolTip("SCF Convergence Tolerance (e.g. 1e-9)")
        form_layout.addRow("Conv. Tolerance:", self.edit_conv)

        # DFT Grid Level
        self.spin_grid_level = QSpinBox()
        self.spin_grid_level.setRange(0, 9)
        self.spin_grid_level.setValue(3)
        self.spin_grid_level.setToolTip(
            "DFT Integration Grid Level (Default: 3). Set to 4 or 5 for higher accuracy in optimizations."
        )
        form_layout.addRow("DFT Grid Level:", self.spin_grid_level)

        # Output Directory
        self.out_dir_edit = QLineEdit()
        home_dir = os.path.expanduser("~")
        self.out_dir_edit.setText(os.path.join(home_dir, "PySCF_Results"))
        self.out_dir_edit.setToolTip(
            "Path to save results. Relative paths (e.g. 'results') will be resolved relative to the current file location or default to the home directory."
        )

        btn_browse = QPushButton("Browse")
        btn_browse.clicked.connect(self.browse_out_dir)

        h_box = QHBoxLayout()
        h_box.addWidget(self.out_dir_edit)
        h_box.addWidget(btn_browse)
        form_layout.addRow("Output Dir:", h_box)

        # Save as Default
        h_default = QHBoxLayout()
        h_default.addStretch()
        self.btn_save_default = QPushButton("Save as Default")
        self.btn_save_default.setStyleSheet("padding: 5px;")
        self.btn_save_default.clicked.connect(self.parent_dialog.save_custom_defaults)
        self.btn_save_default.setToolTip(
            "Save current settings (Job, Method, Path, etc.) as default for new projects."
        )
        h_default.addWidget(self.btn_save_default)

        form_layout.addRow(h_default)

        config_group.setLayout(form_layout)
        layout.addWidget(config_group)

        # --- Actions ---

        btn_layout = QHBoxLayout()
        self.run_btn = QPushButton("Run Calculation")
        self.run_btn.clicked.connect(self.run_calculation)
        self.run_btn.setStyleSheet("font-weight: bold; padding: 5px;")

        btn_layout.addWidget(self.run_btn)

        self.stop_btn = QPushButton("Stop")
        self.stop_btn.clicked.connect(self.stop_calculation)
        self.stop_btn.setEnabled(False)
        btn_layout.addWidget(self.stop_btn)

        layout.addLayout(btn_layout)

        # --- Progress & Log ---
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 0)  # Indeterminate
        self.progress_bar.hide()
        layout.addWidget(self.progress_bar)

        self.log_text = QTextEdit()
        self.log_text.setReadOnly(True)
        layout.addWidget(self.log_text)

        self.job_type_combo.setCurrentText("Optimization + Frequency")

        # The method Auto Detect replaced by UKS/UHF, else None.
        self.auto_method_from = None
        self.method_combo.currentTextChanged.connect(self._on_method_changed)
        self.method_combo.activated.connect(self._on_method_changed)

    def update_options(self, text=None):
        method = self.method_combo.currentText()
        is_dft = "KS" in method
        self.functional_combo.setEnabled(is_dft)

        job = self.job_type_combo.currentText()
        if "Scan" in job:
            if getattr(self, "btn_scan_config", None) is not None:
                self.btn_scan_config.show()
        else:
            if getattr(self, "btn_scan_config", None) is not None:
                self.btn_scan_config.hide()

        is_unrestricted = method in ["UKS", "UHF"]
        if getattr(self, "check_break_sym", None) is not None:
            self.check_break_sym.setEnabled(is_unrestricted)

        job = self.job_type_combo.currentText()
        if getattr(self, "lbl_nstates", None) is not None and hasattr(
            self, "nstates_input"
        ):
            is_tddft = job == "TDDFT"
            self.lbl_nstates.setVisible(is_tddft)
            self.nstates_input.setVisible(is_tddft)

        if getattr(self, "hessian_combo", None) is not None:
            has_freq = "Frequency" in job
            self.lbl_hessian.setVisible(has_freq)
            self.hessian_combo.setVisible(has_freq)
            for w in (
                "lbl_temperature",
                "spin_temperature",
                "lbl_pressure",
                "spin_pressure",
            ):
                if getattr(self, w, None) is not None:
                    getattr(self, w).setVisible(has_freq)

    def _on_method_changed(self, *_args):
        self.auto_method_from = None  # the user's choice from now on

    def _auto_detect_on_open(self):
        """The Auto Detect that runs by itself. A UKS/UHF the user chose (or
        saved as default) is meant, e.g. for broken symmetry; only one that
        Auto Detect itself set for an odd electron count is taken back."""
        if self._is_closing():
            return
        if self.context and self.context.current_molecule:  # it may be gone since the opening
            self.auto_detect_charge_spin(keep_method=self.auto_method_from is None)

    def auto_detect_charge_spin(self, *_args, keep_method=False):
        if not self.context or not self.context.current_molecule:
            QMessageBox.warning(self, "Warning", "No molecule loaded.")
            return

        try:
            mol = self.context.current_molecule
            total_electrons = 0
            total_radicals = 0
            has_transition_metal = False

            for atom in mol.GetAtoms():
                an = atom.GetAtomicNum()
                total_electrons += an
                if an in _TM_ATOMIC_NUMS:
                    has_transition_metal = True
                get_rad = getattr(atom, "GetNumRadicalElectrons", None)
                if callable(get_rad):
                    rad = get_rad()
                    if isinstance(rad, int) and not isinstance(rad, bool) and rad > 0:
                        total_radicals += rad

            cm = _context_charge_mult(self.context)
            if cm is not None:
                charge, suggested_spin = cm
                net_electrons = total_electrons - charge
            else:
                xyz_charge = _mol_xyz_charge(mol)
                formal_charge = Chem.GetFormalCharge(mol)
                if xyz_charge is not None and (
                    not isinstance(formal_charge, int)
                    or isinstance(formal_charge, bool)
                    or formal_charge == 0
                ):
                    charge = xyz_charge
                else:
                    charge = formal_charge
                net_electrons = total_electrons - charge
                if (
                    total_radicals > 0
                    and total_radicals <= net_electrons
                    and (total_radicals % 2) == (net_electrons % 2)
                ):
                    suggested_spin = total_radicals + 1
                elif net_electrons % 2 == 0:
                    suggested_spin = 1
                else:
                    suggested_spin = 2

            idx_c = self.charge_input.findText(str(charge))
            if idx_c >= 0:
                self.charge_input.setCurrentIndex(idx_c)
            else:
                self.charge_input.addItem(str(charge))
                self.charge_input.setCurrentText(str(charge))

            target_str = str(suggested_spin)
            matched_spin = False
            for i in range(self.spin_input.count()):
                text = self.spin_input.itemText(i)
                if text == target_str or text.startswith(target_str + " "):
                    self.spin_input.setCurrentIndex(i)
                    matched_spin = True
                    break
            if not matched_spin:
                self.spin_input.addItem(target_str)
                self.spin_input.setCurrentText(target_str)

            current_method = self.method_combo.currentText()
            new_method = current_method

            if suggested_spin == 1:
                if keep_method:
                    pass
                elif current_method == "UHF":
                    new_method = "RHF"
                elif current_method == "UKS":
                    new_method = "RKS"
            else:
                if current_method == "RHF":
                    new_method = "UHF"
                elif current_method == "RKS":
                    new_method = "UKS"

            if new_method != current_method:
                self.method_combo.setCurrentText(new_method)
                self.auto_method_from = current_method if suggested_spin > 1 else None
                self.log(f"Auto-Detect: Switched method to {new_method} based on spin.")

            if has_transition_metal:
                self.log(
                    "Auto-Detect: Transition metal detected. High spin states may be possible."
                )
                QMessageBox.information(
                    self,
                    "Info",
                    "Transition metal detected.\nCharge and Spin have been set to standard values (Low Spin),\nbut you may need to adjust Multiplicity manually for High Spin states.",
                )
            else:
                self.log(
                    f"Auto-Detect: Set Charge={charge}, Mult={suggested_spin} (Electrons={net_electrons})"
                )

        except Exception as e:  # noqa: BLE001 -- Qt slot: an escaping exception aborts the host app (PySide6)
            if not self._is_closing():
                QMessageBox.warning(self, "Error", f"Auto-detection failed: {e}")

    def validate_spin_settings(self):
        try:
            if not self.context or not self.context.current_molecule:
                self.spin_input.setStyleSheet("")
                self.spin_input.setToolTip("")
                self.charge_input.setStyleSheet("")
                self.charge_input.setToolTip("")
                return

            mol = self.context.current_molecule
            total_protons = sum(atom.GetAtomicNum() for atom in mol.GetAtoms())

            try:
                charge = int(self.charge_input.currentText())
                mult = self.get_spin_value()
            except (TypeError, ValueError):
                return

            electrons = total_protons - charge
            unpaired = mult - 1
            remaining = electrons - unpaired

            is_valid = (remaining >= 0) and (remaining % 2 == 0)

            if is_valid:
                self.spin_input.setStyleSheet("")
                self.spin_input.setToolTip("")
                self.charge_input.setStyleSheet("")
                self.charge_input.setToolTip("")
            else:
                style = "background-color: #ffcccc; color: black;"
                self.spin_input.setStyleSheet(style)
                self.charge_input.setStyleSheet(style)

                if remaining < 0:
                    msg = f"Invalid: More unpaired electrons ({unpaired}) than total electrons ({electrons})!"
                else:
                    msg = f"Invalid: {electrons} electrons cannot have multiplicity {mult} (requires odd/even mismatch)."

                self.spin_input.setToolTip(msg)
                self.charge_input.setToolTip(msg)

        except Exception as _e:  # noqa: BLE001 -- Qt slot: an escaping exception aborts the host app (PySide6)
            logger.warning("validate_spin_settings silenced: %s", _e)

    def browse_out_dir(self):
        d = QFileDialog.getExistingDirectory(self, "Select Output Directory")
        if d:
            self.out_dir_edit.setText(d)

    def configure_scan(self):
        if not self.context or not self.context.current_molecule:
            QMessageBox.warning(self, "No Molecule", "Please load a molecule first.")
            return

        if ScanDialog is None:
            QMessageBox.critical(self, "Error", "ScanDialog not imported.")
            return

        if getattr(self, "scan_params", None) is None:
            self.scan_params = None
        self._drop_stale_scan(self.context.current_molecule)

        if getattr(self, "_scan_config_dlg", None) is not None:
            try:
                self._scan_config_dlg.close()
            except (AttributeError, RuntimeError) as _e:
                logger.warning("configure_scan close silenced: %s", _e)

        self._scan_config_dlg = ScanDialog(
            self, self.context, initial_params=self.scan_params
        )
        self._scan_config_dlg.scan_configured.connect(self.on_scan_configured)
        self._scan_config_dlg.show()

    def _drop_stale_scan(self, mol):
        """Forget a scan that was configured on another molecule."""
        params = self.scan_params
        if not params:
            return
        atoms = params.get("atoms", [])
        # Settings of old versions have no signature to compare.
        if (
            not scan_signature_matches(params, mol)
            or not isinstance(atoms, (list, tuple))
            or any(
                not isinstance(atom, int)
                or isinstance(atom, bool)
                or atom < 0
                or atom >= mol.GetNumAtoms()
                for atom in atoms
            )
        ):
            self.scan_params = None
            self.log("The molecule has changed; reconfigure the scan atom selection.")

    def on_scan_configured(self, params):
        self.scan_params = params
        QMessageBox.information(
            self,
            "Scan Configured",
            f"Scan set: {self.scan_params['type']} ({self.scan_params['steps']} steps)",
        )

    def get_spin_value(self):
        try:
            txt = self.spin_input.currentText()
            if " " in txt:
                return int(txt.split(" ")[0])
            return int(txt)
        except (TypeError, ValueError, RuntimeError):  # RuntimeError: widget deleted
            return 1

    def _pause_scan_animation(self, vis):
        scan_dlg = getattr(vis, "scan_dlg", None) if vis is not None else None
        if scan_dlg is None:
            return
        try:
            if getattr(scan_dlg, "is_playing", False) is True:
                toggle = getattr(scan_dlg, "toggle_play", None)
                if callable(toggle):
                    toggle()
                else:
                    timer = getattr(scan_dlg, "timer", None)
                    if timer is not None:
                        timer.stop()
        except (AttributeError, RuntimeError) as _e:
            logger.warning("pause scan animation silenced: %s", _e)

    def run_calculation(self):
        if getattr(self, "worker", None) is not None:
            self.log("Please wait for the previous worker to exit.")
            return
        vis = getattr(self.parent_dialog, "vis_tab", None)
        if vis is not None and (vis.load_worker is not None or vis.prop_worker is not None):
            self.log("Please wait for result loading or property generation to finish.")
            return
        if not self.context or not self.context.current_molecule:
            msg = (
                "Error: No molecule loaded. Please load a molecule in the main window."
            )
            self.log(msg)
            QMessageBox.warning(self, "No Molecule", "Please load a molecule first.")
            return

        if not self._conv_tol_is_valid():
            return

        self._pause_scan_animation(vis)

        raw_out_dir = self.out_dir_edit.text().strip()
        final_out_dir = raw_out_dir

        if not os.path.isabs(raw_out_dir):
            mw = self.context.get_main_window()
            current_path = getattr(
                getattr(mw, "init_manager", None), "current_file_path", None
            )

            if not current_path:
                fallback_base = os.path.expanduser("~")
                fallback_path = os.path.abspath(
                    os.path.join(fallback_base, raw_out_dir)
                )

                msg = (
                    f"You are using a relative path ('{raw_out_dir}') with an unsaved project.\n"
                    "Do you want to save the project first to establish a base directory?\n\n"
                    f"Clicking 'No' will save results to: {fallback_path}"
                )

                reply = QMessageBox.question(
                    self,
                    "Unsaved Project",
                    msg,
                    QMessageBox.StandardButton.Yes
                    | QMessageBox.StandardButton.No
                    | QMessageBox.StandardButton.Cancel,
                )

                if reply == QMessageBox.StandardButton.Cancel:
                    return

                if reply == QMessageBox.StandardButton.Yes:
                    if hasattr(mw, "io_manager") and hasattr(
                        mw.io_manager, "save_project"
                    ):
                        mw.io_manager.save_project()
                    current_path = getattr(
                        getattr(mw, "init_manager", None), "current_file_path", None
                    )
                    if not current_path:
                        return

            if current_path:
                base_dir = os.path.dirname(os.path.abspath(current_path))
                final_out_dir = os.path.join(base_dir, raw_out_dir)
            else:
                final_out_dir = os.path.join(os.path.expanduser("~"), raw_out_dir)

        job_type = self.job_type_combo.currentText()
        if "Scan" in job_type and getattr(self, "scan_params", None):
            self._drop_stale_scan(self.context.current_molecule)
        if "Scan" in job_type and not getattr(self, "scan_params", None):
            reply = QMessageBox.question(
                self,
                "Scan Not Configured",
                "Scan parameters are missing. Configure now?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            )
            if reply != QMessageBox.StandardButton.Yes:
                return
            # The scan dialog is modeless: the job runs on the next click.
            self.configure_scan()
            if not self.scan_params:
                return

        if not self._confirm_charge(self.context.current_molecule):
            return
        if not self._confirm_hidden_hydrogens(self.context.current_molecule):
            return

        config = {
            "job_type": job_type,
            "scan_params": getattr(self, "scan_params", None),
            "method": self.method_combo.currentText(),
            "functional": self.functional_combo.currentText(),
            "basis": self.basis_combo.currentText(),
            "charge": int(self.charge_input.currentText()),
            "spin": self.get_spin_value(),
            "nstates": self.nstates_input.value(),
            "hessian": self.hessian_combo.currentText(),
            "dispersion": self.dispersion_combo.currentText(),
            "temperature": self.spin_temperature.value(),
            "pressure": self.spin_pressure.value() * 101325.0,  # atm -> Pa
            "threads": self.spin_threads.value(),
            "memory": self.spin_memory.value(),
            "symmetry": self.check_symmetry.isChecked(),
            "break_symmetry": self.check_break_sym.isChecked(),
            "max_cycle": self.spin_cycles.value(),
            "conv_tol": self.edit_conv.text(),
            "grid_level": self.spin_grid_level.value(),
            "solvent": self.solvent_combo.currentText(),
            "out_dir": os.path.abspath(final_out_dir),
            "plugin_version": getattr(self.parent_dialog, "version", "0.0.0"),
            # Isotope labels (D, 13C, ...) change frequencies and thermo.
            "isotope_masses": self._isotope_masses(self.context.current_molecule),
        }

        try:
            os.makedirs(config["out_dir"], exist_ok=True)
        except OSError as e:
            self.log(f"Error creating output directory: {e}")
            return

        # The frequency viewer may show another geometry (selected mode, animation
        # frame); closing it shows the one that is submitted.
        self._pause_scan_animation(vis)
        closed_freq_viewer = vis is not None and getattr(vis, "freq_vis", None) is not None
        if closed_freq_viewer:
            vis.close_freq_window()

        if not self.context or not self.context.current_molecule:
            msg = (
                "Error: No molecule loaded. Please load a molecule in the main window."
            )
            self.log(msg)
            QMessageBox.warning(self, "No Molecule", "Please load a molecule first.")
            return

        # Before any button is disabled: a molecule without 3D coordinates
        # used to raise later and leave Run disabled for good.
        try:
            xyz_str = (
                rdkit_to_xyz(self.context.current_molecule)
                if rdkit_to_xyz is not None
                else ""
            )
        except (ValueError, RuntimeError) as exc:
            self.log(f"Error: the molecule has no 3D coordinates ({exc}).")
            QMessageBox.warning(
                self, "No 3D Structure", "Generate 3D coordinates for the molecule first."
            )
            return

        if PySCFWorker is None:
            self.log("Error: Could not import PySCFWorker. Check installation.")
            return

        self.run_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)
        self.progress_bar.show()
        self.log_text.clear()
        self.log("Starting PySCF Calculation...\n---------------------------------")
        if config["isotope_masses"]:
            self.log(
                "Isotope masses: "
                + ", ".join(
                    f"atom {int(i) + 1}: {m:.4f} amu"
                    for i, m in sorted(
                        config["isotope_masses"].items(), key=lambda kv: int(kv[0])
                    )
                )
            )
        if closed_freq_viewer:
            self.log("Closed the frequency viewer so the job uses the editor's structure.")

        self.worker = PySCFWorker(xyz_str, config)
        connect_queued(self.worker.log_signal, self.log_append, self, (str,), cleanup=(self.worker.finished,))
        connect_queued(self.worker.finished_signal, self.on_finished, self, cleanup=(self.worker.finished,))
        connect_queued(self.worker.error_signal, self.on_error, self, (str,), cleanup=(self.worker.finished,))
        connect_queued(self.worker.result_signal, self.parent_dialog.on_results, self, (dict,), cleanup=(self.worker.finished,))
        connect_queued(
            self.worker.finished,
            lambda w=self.worker: self._on_worker_stopped(w),
            self,
            cleanup=(self.worker.finished,),
        )

        guard_quit(self.worker)
        self.worker.start()

    def _conv_tol_is_valid(self):
        """False, with a message, for a tolerance the SCF would not use."""
        text = self.edit_conv.text()
        try:
            value = float(text)
        except ValueError:
            value = math.nan
        if math.isfinite(value) and value > 0:
            return True
        msg = f"Conv. Tolerance must be a positive number such as 1e-9, not {text!r}."
        self.log(f"Not started: {msg}")
        QMessageBox.warning(self, "Invalid Conv. Tolerance", msg)
        return False

    def _confirm_charge(self, mol):
        """False when the user declines to run with a charge that differs from
        the structure's recorded or formal charges (e.g. the molecule was edited
        after the dialog set its charge)."""
        try:
            charge = int(self.charge_input.currentText())
        except (AttributeError, RuntimeError, TypeError, ValueError):
            return True

        expected = None
        from_formal = False
        cm = _context_charge_mult(self.context)
        if cm is not None:
            expected = cm[0]
        else:
            xyz_charge = _mol_xyz_charge(mol)
            if xyz_charge is not None:
                expected = xyz_charge
            elif _mol_has_prop(mol, "_xyz_skip_checks") or (
                getattr(self.context, "is_xyz_derived", False) is True
            ):
                return True
            else:
                try:
                    formal = Chem.GetFormalCharge(mol)
                except (AttributeError, RuntimeError, TypeError, ValueError):
                    return True
                if isinstance(formal, int) and not isinstance(formal, bool):
                    expected = formal
                    from_formal = True

        if expected is None or expected == charge:
            return True

        if from_formal:
            detail = f"the formal charges in the structure add up to {expected:+d}"
            log_label = "formal charge"
        else:
            detail = f"the molecule's recorded charge is {expected:+d}"
            log_label = "recorded charge"

        reply = QMessageBox.question(
            self,
            "Check Charge",
            f"Charge is set to {charge:+d}, but {detail}.\n\n"
            f"Run with Charge = {charge:+d}?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        )
        if reply == QMessageBox.StandardButton.Yes:
            return True
        self.log(
            f"Not started: charge {charge:+d} differs from the structure's "
            f"{log_label} {expected:+d}. Use Auto Detect or set the charge."
        )
        return False

    def _confirm_hidden_hydrogens(self, mol):
        """False when the user declines to run a structure whose hydrogens
        exist only as H counts: the calculation sees atoms only, so it
        would run on a molecule with those hydrogens missing."""
        try:
            n_h = int(hidden_hydrogen_count(mol))
        except (AttributeError, RuntimeError, TypeError, ValueError):
            return True
        if n_h <= 0:
            return True
        reply = QMessageBox.question(
            self,
            "Hydrogens Missing",
            f"The structure has {n_h} hydrogen atom{'s' if n_h != 1 else ''} "
            "that are not placed in 3D (implicit hydrogens). The calculation "
            "only sees placed atoms, so it would run without them.\n\n"
            "Add hydrogens and generate 3D coordinates first, or run anyway?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        )
        if reply == QMessageBox.StandardButton.Yes:
            return True
        self.log(
            f"Not started: {n_h} hydrogen atom(s) are implicit. Add explicit "
            "hydrogens (and 3D coordinates) first."
        )
        return False

    def _isotope_masses(self, mol):
        try:
            masses = isotope_masses(mol)
        except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
            logger.warning("isotope labels ignored: %s", exc)
            return {}
        return {str(i): float(m) for i, m in masses.items()}

    def stop_calculation(self):
        if getattr(self, "worker", None) is None:
            return

        already_stopped = getattr(self.worker, "_stop_requested", False) is True
        # 1. Always set cooperative flag (even if the thread just exited) so
        #    any already-queued signals are ignored.
        self.worker._stop_requested = True

        if not self.worker.isRunning() or already_stopped:
            return

        self.log("\nStopping calculation...")

        # 2. Invalidate the StreamToSignal so any in-flight log emissions
        #    do not crash after we disconnect signals below.
        stream = getattr(self.worker, "_stream", None)
        if stream is not None:
            stream.close()  # only sets a flag; safe from the GUI thread

        # 3. Disconnect signals AFTER invalidating the stream -- each on its
        #    own: PySide6 raises TypeError for a signal with no connections,
        #    which must not leave the others connected.
        for sig in (
            self.worker.log_signal,
            self.worker.finished_signal,
            self.worker.error_signal,
            self.worker.result_signal,
        ):
            with contextlib.suppress(TypeError, RuntimeError):
                sig.disconnect()

        self.stop_btn.setEnabled(False)
        self.log("Cancellation requested; waiting for the current calculation step to exit safely.")

    @Slot()
    def _on_worker_stopped(self, worker=None):
        """Clean up once the worker thread has fully exited.

        Reached from the worker's QThread.finished, which passes that worker:
        a queued signal from an older worker must not reset the UI of the
        current one. Safe to call twice.
        """
        if self.worker is None:
            return  # Already cleaned up (duplicate signal delivery)
        if worker is not None and worker is not self.worker:
            return  # A queued signal from an older worker.
        if self.worker._stop_requested:
            self.log("Calculation stopped.")
        self.worker = None
        self.cleanup_ui_state()
        # A project opened during the run waited for the worker to exit.
        apply_pending = getattr(
            getattr(self, "parent_dialog", None), "apply_pending_settings", None
        )
        if apply_pending is not None:
            apply_pending()

    def log(self, message):
        self.log_text.append(message)
        cursor = self.log_text.textCursor()
        cursor.movePosition(cursor.MoveOperation.End)
        self.log_text.setTextCursor(cursor)

    def _is_closing(self):
        return getattr(getattr(self, "parent_dialog", None), "closing", False) is True

    @Slot(str)
    def log_append(self, text):
        if self._stop_was_requested() or self._is_closing():
            return
        cursor = self.log_text.textCursor()
        cursor.movePosition(cursor.MoveOperation.End)
        cursor.insertText(text)
        self.log_text.setTextCursor(cursor)

    def _stop_was_requested(self):
        """A signal emitted just before Stop is still delivered after it."""
        return getattr(self.worker, "_stop_requested", False) is True

    @Slot()
    def on_finished(self):
        if (
            self._stop_was_requested()
            or self._is_closing()
            or getattr(getattr(self, "parent_dialog", None), "settings_pending", False)
            is True
        ):
            return
        self.parent_dialog.update_internal_state()

        if self.context:
            self.context.mark_project_modified()
            mw = self.context.get_main_window()
            if mw:
                # Collapse 2D editor so plugins (3D view etc.) have full space
                splitter = getattr(getattr(mw, "init_manager", None), "splitter", None)
                if splitter:
                    splitter.setCollapsible(0, True)
                    QTimer.singleShot(
                        0, lambda: splitter.setSizes([0, splitter.width()])
                    )

        self.log("\n---------------------------------\nCalculation Finished.")

    @Slot(str)
    def on_error(self, err_msg):
        if self._stop_was_requested() or self._is_closing():
            return
        self.log(f"\nERROR: {err_msg}")
        QMessageBox.critical(self, "Calculation Error", err_msg)
        self.cleanup_ui_state()

    def cleanup_ui_state(self):
        if self.worker is not None:
            return  # Only QThread.finished releases the worker.
        self.run_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        vis = getattr(getattr(self, "parent_dialog", None), "vis_tab", None)
        if (
            getattr(vis, "load_worker", None) is None
            and getattr(vis, "prop_worker", None) is None
        ):
            self.progress_bar.hide()
