"""Visualization tab: typed orbitals of a restricted open shell, redrawing a
removed surface, loading a scan over an open frequency window, the thermo
table of a linear molecule."""

import importlib.util
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock

import pytest

_PKG = "_display_state_plugin"
_SRC = Path(__file__).resolve().parents[1] / "pyscf_calculator"

# triplet: MO 1-3 doubly occupied, 4-5 singly, 6-7 empty
ROKS = {
    "type": "ROKS",
    "energies": [-1, -0.8, -0.6, -0.4, -0.2, 0.1, 0.3],
    "occupations": [2, 2, 2, 1, 1, 0, 0],
}
RHF = {
    "type": "RHF",
    "energies": [-1, -0.8, -0.6, 0.1, 0.3],
    "occupations": [2, 2, 2, 0, 0],
}
UHF = {
    "type": "UHF",
    "energies": [[-1, -0.8, 0.1], [-1, 0.1, 0.3]],
    "occupations": [[1, 1, 0], [1, 0, 0]],
}


class _Widget:
    def __init__(self, *args, **kwargs):
        pass

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        mock = MagicMock()
        setattr(self, name, mock)
        return mock


class _Item:
    def __init__(self, text=""):
        self._text, self._flags, self._data = str(text), 3, None

    def text(self):
        return self._text

    def flags(self):
        return self._flags

    def setFlags(self, flags):
        self._flags = flags

    def setCheckState(self, state):
        pass

    def data(self, role):
        return self._data

    def setData(self, role, value):
        self._data = value


class _List(_Widget):
    def __init__(self):
        self._items = []

    def clear(self):
        self._items = []

    def addItem(self, item):
        self._items.append(item)

    def count(self):
        return len(self._items)

    def item(self, i):
        return self._items[i]


class _Table(_Widget):
    last = None

    def __init__(self):
        self.cells = {}
        _Table.last = self

    def setItem(self, row, col, item):
        self.cells[row, col] = item.text()


class _Qt:
    class ItemFlag:
        ItemIsEnabled, ItemIsUserCheckable = 1, 4

    class CheckState:
        Unchecked, Checked = 0, 2

    class ItemDataRole:
        UserRole = 256

    Orientation = DockWidgetArea = MagicMock()


@pytest.fixture
def vis_tab(monkeypatch):
    core = types.ModuleType("PySide6.QtCore")
    core.Qt, core.QTimer = _Qt, MagicMock()
    core.QThread, core.QObject = _Widget, _Widget
    core.Signal = lambda *a, **k: MagicMock()
    core.Slot = lambda *a, **k: lambda f: f
    widgets = types.ModuleType("PySide6.QtWidgets")
    widgets.__getattr__ = lambda name: type(name, (_Widget,), {})
    widgets.QListWidget, widgets.QListWidgetItem = _List, _Item
    widgets.QTableWidget, widgets.QTableWidgetItem = _Table, _Item
    widgets.QMessageBox = MagicMock()
    widgets.QHeaderView = MagicMock()
    widgets.QAbstractItemView = MagicMock()
    package = types.ModuleType(_PKG)
    package.__path__ = [str(_SRC)]
    stubs = {
        "PySide6": types.ModuleType("PySide6"),
        "PySide6.QtCore": core,
        "PySide6.QtWidgets": widgets,
        "PySide6.QtGui": MagicMock(),
        _PKG: package,
        f"{_PKG}._qt_callbacks": MagicMock(),
        f"{_PKG}.energy_diag": MagicMock(),
        f"{_PKG}.scan_results": MagicMock(),
        f"{_PKG}.freq_vis": MagicMock(),
    }
    for name in ("pyscf", "pyscf.dft", "pyscf.gto", "pyscf.scf", "pyscf.solvent"):
        stubs[name] = MagicMock()
    for name in ("rdkit", "rdkit.Chem", "pyvista"):
        stubs[name] = MagicMock()
    for name, module in stubs.items():
        monkeypatch.setitem(sys.modules, name, module)
    for name in ("utils", "vis", "worker", "vis_tab"):
        full = f"{_PKG}.{name}"
        spec = importlib.util.spec_from_file_location(full, _SRC / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, full, module)
        spec.loader.exec_module(module)
    assert module.PropertyWorker is not None
    return module


@pytest.fixture
def tab(vis_tab):
    tab = vis_tab.VisTab.__new__(vis_tab.VisTab)
    tab.parent_dialog, tab.context = MagicMock(), MagicMock()
    tab.mo_data = tab.freq_vis = tab.freq_dock = None
    tab.orb_list, tab.mo_input = _List(), MagicMock()
    tab.mode = "standard"
    return tab


def _type(tab, text):
    """The (item text, task) that typing text into the MO box adds."""
    before = tab.orb_list.count()
    tab.mo_input.text.return_value = text
    tab.add_custom_mo()
    if tab.orb_list.count() == before:
        return None
    item = tab.orb_list.item(before)
    return item.text(), item.data(None)


# --- typed orbitals of a restricted open shell ---------------------------------


@pytest.mark.parametrize(
    "text,index,label",
    [
        ("HOMO", 3, "HOMO"),
        ("homo-1", 2, "HOMO-1"),
        ("SOMO", 5, "SOMO"),
        ("SOMO-1", 4, "SOMO-1"),
        ("LUMO", 6, "LUMO"),
        ("LUMO+1", 7, "LUMO+1"),
        ("5", 5, "SOMO"),
        ("4", 4, "SOMO-1"),
        ("3", 3, "HOMO"),
        ("3b", 3, "HOMO"),
        ("6", 6, "LUMO"),
    ],
)
def test_typed_roks_orbital_is_the_one_the_list_calls_so(
    tab, vis_tab, text, index, label
):
    tab.mo_data = ROKS
    tab.populate_analysis_options()
    worker = vis_tab.PropertyWorker
    listed = {
        item.text(): worker.orbital_index(item.data(None), 4, 5)
        for item in tab.orb_list._items
        if item.data(None) not in ("ESP", "SpinDensity")
    }
    shown, task = _type(tab, text)
    assert shown == f"{label} (Index {index})"
    assert worker.orbital_index(task, 4, 5) == index - 1 == listed[label]


def test_typed_roks_orbital_is_greyed_by_index(tab):
    tab.mo_data = ROKS
    _type(tab, "HOMO")
    _type(tab, "SOMO")
    homo, somo = tab.orb_list._items
    tab.disable_existing_analysis_items(["/d/003_HOMO.cube"])
    assert not homo.flags() & _Qt.ItemFlag.ItemIsEnabled
    assert somo.flags() & _Qt.ItemFlag.ItemIsEnabled
    tab.disable_existing_analysis_items(["/d/005_SOMO.cube"])
    assert not somo.flags() & _Qt.ItemFlag.ItemIsEnabled


@pytest.mark.parametrize("text", ["SOMO-2", "HOMO-3", "LUMO+2", "0", "8"])
def test_orbital_the_roks_result_lacks_is_refused(tab, vis_tab, text):
    tab.mo_data = ROKS
    assert _type(tab, text) is None
    vis_tab.QMessageBox.warning.assert_called_once()
    assert text in vis_tab.QMessageBox.warning.call_args[0][2]


@pytest.mark.parametrize("mo_data", [None, RHF, UHF])
def test_somo_is_refused_without_a_restricted_open_shell(tab, vis_tab, mo_data):
    tab.mo_data = mo_data
    assert _type(tab, "SOMO") is None
    vis_tab.QMessageBox.warning.assert_called_once()


def test_typed_rhf_and_uhf_orbitals_keep_their_meaning(tab):
    tab.mo_data = RHF
    assert _type(tab, "HOMO") == ("HOMO", "HOMO")
    assert _type(tab, "2") == ("HOMO-1 (Index 2)", "MO 2")
    tab.mo_data = UHF
    assert _type(tab, "LUMO") == ("LUMO (Alpha)", "LUMO")
    assert _type(tab, "1") == ("HOMO-1 (Index 1) (Alpha)", "MO 1")
    assert _type(tab, "3b") == ("MO 3 (Beta)", "MO 3_B")


def test_superscript_digit_is_refused_not_raised(tab, vis_tab):
    assert _type(tab, "\u00b2") is None
    vis_tab.QMessageBox.warning.assert_called_once()


# --- clicking the selected file again ------------------------------------------


@pytest.mark.parametrize(
    "mode,name", [("standard", "pyscf_iso_n"), ("mapped", "pyscf_mapped")]
)
def test_click_redraws_a_surface_removed_behind_the_visualizer(tab, mode, name):
    plotter = types.SimpleNamespace(actors={name: object()})
    # both visualizers still remember the actor they drew
    tab.visualizer = types.SimpleNamespace(plotter=plotter, actors={"n": 1})
    tab.mapped_visualizer = types.SimpleNamespace(plotter=plotter, actor=object())
    tab.mode, tab._selected_path, tab.loaded_file = mode, "/d/x.cube", "/d/x.cube"
    tab.update_visualization = MagicMock()
    item = MagicMock()
    item.toolTip.return_value = "/d/x.cube"
    tab._on_file_clicked(item)
    tab.update_visualization.assert_not_called()
    del plotter.actors[name]  # the frequency viewer, or a host redraw
    tab._on_file_clicked(item)
    tab.update_visualization.assert_called_once()


# --- a scan folder over an open frequency window -------------------------------


def _scan_folder(tmp_path, frames=2):
    (tmp_path / "scan_results.csv").write_text(
        "Step,Value,Energy,Converged\n1,.7,-1,yes\n2,.9,-.9,yes", encoding="utf-8"
    )
    (tmp_path / "scan_trajectory.xyz").write_text(
        "\n".join(["2\nx\nH 0 0 0\nH 0 0 .7"] * frames), encoding="utf-8"
    )
    return str(tmp_path)


def test_scan_folder_closes_the_frequency_window_first(tab, vis_tab, tmp_path):
    calls = []
    freq, dock = MagicMock(), MagicMock()
    freq.cleanup.side_effect = lambda: calls.append("restore geometry")
    dock.close.side_effect = lambda: calls.append("close dock")
    vis_tab.ScanResultDialog = MagicMock(
        side_effect=lambda **k: calls.append("replace molecule") or MagicMock()
    )
    tab.freq_vis, tab.freq_dock = freq, dock
    tab.load_scan_results(_scan_folder(tmp_path))
    assert calls == ["restore geometry", "close dock", "replace molecule"]
    assert tab.freq_vis is None and tab.freq_dock is None


def test_unreadable_scan_folder_keeps_the_frequency_window(tab, vis_tab, tmp_path):
    tab.freq_vis = freq = MagicMock()
    with pytest.raises(ValueError):
        tab.load_scan_results(_scan_folder(tmp_path, frames=1))
    assert tab.freq_vis is freq
    freq.cleanup.assert_not_called()


# --- thermochemistry table -----------------------------------------------------


@pytest.mark.parametrize("a_const", [None, float("inf")])
def test_linear_molecule_shows_three_rotational_constants(tab, a_const):
    tab.thermo_data = {
        "ZPE": [0.01, "Eh"],
        "rot_const": [[a_const, 623.5, 623.5], "GHz"],
        "sym_number": [None, ""],
    }
    tab.show_thermo_data()
    cells = _Table.last.cells
    rows = {cells[r, 0]: (cells[r, 1], cells[r, 2]) for r in range(3)}
    assert rows["rot_const"] == ("inf, 623.5, 623.5", "GHz")
    assert rows["sym_number"] == ("", "")
