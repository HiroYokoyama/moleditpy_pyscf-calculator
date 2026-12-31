import csv
import math

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView,
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)


def _wavelength_text(value):
    """Table text for a wavelength: "n/a" when missing, infinite, zero or
    negative (a non-positive excitation energy has no wavelength)."""
    try:
        nm = float(value)
    except (TypeError, ValueError):
        return "n/a"
    if not math.isfinite(nm) or nm <= 0.0:
        return "n/a"
    return f"{nm:.2f}"


def _number_text(value, digits):
    """Table text for a number: "n/a" when missing or not finite (an
    imaginary excitation energy is saved as null)."""
    try:
        x = float(value)
    except (TypeError, ValueError):
        return "n/a"
    if not math.isfinite(x):
        return "n/a"
    return f"{x:.{digits}f}"


_UNCONVERGED_TIP = (
    "This excited state did not converge in the Davidson solver: "
    "its energy and oscillator strength are not reliable."
)


class TddftTable(QDialog):
    def __init__(self, parent=None, results=None, note=""):
        super().__init__(parent)
        self.setWindowTitle("TDDFT Results")
        self.resize(600, 400)
        self.results = results  # List of dicts
        self.note = note  # what is known about the spin of the states

        # Modeless dialog needs to delete on close?
        # Or kept alive by parent? parent keeps reference.
        # Ensure it doesn't block.
        self.setModal(False)

        self.init_ui()
        self.populate()

    def init_ui(self):
        layout = QVBoxLayout(self)

        if self.note:
            self.lbl_note = QLabel(self.note)
            self.lbl_note.setWordWrap(True)
            layout.addWidget(self.lbl_note)

        # Table
        self.table = QTableWidget()
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setColumnCount(6)
        self.table.setHorizontalHeaderLabels(
            [
                "State",
                "Energy (eV)",
                "Wavelength (nm)",
                "Osc. Strength",
                "Total E (Ha)",
                "Converged",
            ]
        )
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        layout.addWidget(self.table)

        # Buttons
        btn_layout = QHBoxLayout()
        self.btn_save = QPushButton("Save CSV")
        self.btn_save.clicked.connect(self.save_csv)
        btn_layout.addWidget(self.btn_save)

        self.btn_close = QPushButton("Close")
        self.btn_close.clicked.connect(self.close)
        btn_layout.addWidget(self.btn_close)

        layout.addLayout(btn_layout)

    def populate(self):
        if not self.results:
            return

        self.table.setRowCount(len(self.results))
        for i, row in enumerate(self.results):
            # Items
            # state, excitation_energy_ev, wavelength_nm, oscillator_strength, energy_total
            # Files written before 5.1.0 carry no "converged" key: unknown.
            conv = row.get("converged")
            unconverged = conv is not None and not conv
            state_txt = str(row.get("state", i + 1))
            if unconverged:
                state_txt += " *"  # unconverged: marked on the whole row
            state_item = QTableWidgetItem(state_txt)
            state_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)

            ev_val = row.get("excitation_energy_ev")
            ev_item = QTableWidgetItem(_number_text(ev_val, 4))
            ev_item.setTextAlignment(
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
            )

            nm_txt = _wavelength_text(row.get("wavelength_nm"))
            nm_item = QTableWidgetItem(nm_txt)
            nm_item.setTextAlignment(
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
            )

            osc_val = row.get("oscillator_strength")
            osc_item = QTableWidgetItem(_number_text(osc_val, 4))
            osc_item.setTextAlignment(
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
            )

            tot_val = row.get("energy_total")
            tot_item = QTableWidgetItem(_number_text(tot_val, 6))
            tot_item.setTextAlignment(
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
            )

            conv_txt = "-" if conv is None else ("Yes" if conv else "NO")
            conv_item = QTableWidgetItem(conv_txt)
            conv_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            if conv is None:
                conv_item.setToolTip("Not recorded in this result file.")

            items = (state_item, ev_item, nm_item, osc_item, tot_item, conv_item)
            if unconverged:
                for item in items:
                    item.setToolTip(_UNCONVERGED_TIP)
            for col, item in enumerate(items):
                self.table.setItem(i, col, item)

    def save_csv(self):
        if not self.results:
            return
        try:
            path, _ = QFileDialog.getSaveFileName(
                self,
                "Save TDDFT CSV",
                "tddft_results.csv",
                "CSV Files (*.csv);;All Files (*)",
            )
            if path:
                with open(path, "w", newline="", encoding="utf-8") as f:
                    writer = csv.DictWriter(
                        f,
                        fieldnames=[
                            "state",
                            "excitation_energy_ev",
                            "wavelength_nm",
                            "oscillator_strength",
                            "energy_total",
                            "converged",
                        ],
                        extrasaction="ignore",
                    )
                    writer.writeheader()
                    writer.writerows(self.results)
                QMessageBox.information(self, "Saved", f"Saved to {path}")
        except (OSError, ValueError, csv.Error) as e:
            QMessageBox.critical(self, "Error", f"Failed to save: {e}")
