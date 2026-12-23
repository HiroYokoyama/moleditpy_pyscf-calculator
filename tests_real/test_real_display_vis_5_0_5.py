"""Analysis items of the Visualization tab against real PySCF results:
every offered orbital is greyed out once the PropertyWorker has written
its cube, for the right spin, and no item names an orbital that does not
exist (5.0.5)."""

import importlib
from pathlib import Path

import pytest

pytest.importorskip("pyscf")
pytest.importorskip("rdkit")
pytest.importorskip("PySide6.QtWidgets", exc_type=ImportError)  # or no libEGL
pytest.importorskip("pyvista")
pytest.importorskip("matplotlib")

from conftest import XYZ_H2O, XYZ_OH, atom_xyz, load_plugin_modules
from PySide6.QtCore import QCoreApplication, QEvent, Qt

XYZ_CH2 = """3
methylene
C 0.000000 0.000000 0.105000
H 0.000000 0.990000 -0.315000
H 0.000000 -0.990000 -0.315000"""


class _Context:
    def __init__(self):
        self.current_molecule = None

    def get_main_window(self):
        return None

    def mark_project_modified(self):
        pass


@pytest.fixture
def tab(qcore, tmp_path, monkeypatch):
    load_plugin_modules()
    gui = importlib.import_module("pyscf_calculator.gui")
    monkeypatch.setattr(gui, "_defaults_path", lambda: str(tmp_path / "none.json"))
    dlg = gui.PySCFDialog(parent=None, context=_Context(), settings={}, version="test")
    yield dlg.vis_tab
    dlg.close()
    dlg.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    qcore.processEvents()


def _items(tab):
    out = []
    for i in range(tab.orb_list.count()):
        it = tab.orb_list.item(i)
        out.append(
            (
                it.text(),
                it.data(Qt.ItemDataRole.UserRole),
                bool(it.flags() & Qt.ItemFlag.ItemIsEnabled),
            )
        )
    return out


@pytest.mark.parametrize(
    "xyz,method,spin,n_mo",
    [
        (XYZ_H2O, "RHF", 1, 7),
        (XYZ_OH, "UHF", 2, 6),
        (XYZ_CH2, "ROHF", 3, 7),
        (atom_xyz("H"), "UHF", 2, 1),
    ],
    ids=["rhf_h2o", "uhf_oh", "rohf_ch2", "uhf_h"],
)
def test_generated_orbitals_grey_out_their_items(
    tab, run_job, load_result, run_properties, xyz, method, spin, n_mo
):
    res = run_job(xyz, method=method, spin=spin)
    assert not res.errors, res.errors
    loaded = load_result(res.results["chkfile"])
    assert not loaded.errors, loaded.errors
    tab.loading_update_struct = False
    tab.on_load_finished(loaded.results)

    items = _items(tab)
    texts = [t for t, _, _ in items]
    orbital_tasks = [d for _, d, _ in items if d not in ("ESP", "SpinDensity")]
    # no duplicate labels (two "SOMO" for a triplet) ...
    assert len(texts) == len(set(texts)), texts
    # ... and no LUMO+n beyond the last MO (each task must yield a cube)
    if method == "UHF" and n_mo == 1:
        assert not any(d.startswith("LUMO") and d.endswith("_A") for d in orbital_tasks)

    props = run_properties(tab.chkfile_path, orbital_tasks, res.results["out_dir"])
    assert not props.errors, props.errors
    assert len(props.results["files"]) == len(orbital_tasks), props.log
    tab.disable_existing_analysis_items(props.results["files"])
    still_enabled = [
        (t, d) for t, d, enabled in _items(tab) if enabled and d in orbital_tasks
    ]
    assert still_enabled == []


def test_typed_rohf_orbitals_give_the_cubes_the_list_names(
    tab, run_job, load_result, run_properties
):
    """Typing "HOMO" for a ROHF result used to give the SOMO cube."""
    res = run_job(XYZ_CH2, method="ROHF", spin=3)  # MO 1-3 doubly, 4-5 singly
    assert not res.errors, res.errors
    loaded = load_result(res.results["chkfile"])
    assert not loaded.errors, loaded.errors
    tab.loading_update_struct = False
    tab.on_load_finished(loaded.results)

    tasks = []
    for text in ("HOMO", "HOMO-1", "SOMO", "4", "LUMO"):
        tab.mo_input.setText(text)
        tab.add_custom_mo()
        item = tab.orb_list.item(tab.orb_list.count() - 1)
        tasks.append(item.data(Qt.ItemDataRole.UserRole))
    props = run_properties(tab.chkfile_path, tasks, res.results["out_dir"])
    assert not props.errors, props.errors
    assert [Path(f).name for f in props.results["files"]] == [
        "003_HOMO.cube",
        "002_HOMO-1.cube",
        "005_SOMO.cube",
        "004_SOMO-1.cube",
        "006_LUMO.cube",
    ]
    tab.disable_existing_analysis_items(props.results["files"])
    assert not [d for _, d, enabled in _items(tab) if enabled and d in tasks]
