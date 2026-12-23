"""Scan result dialog display fixes (5.0.5), with real Qt and matplotlib."""

import csv

import numpy as np
import pytest

XYZ_H2O2 = """4
hydrogen peroxide
O 0.000000 0.737500 -0.052800
O 0.000000 -0.737500 -0.052800
H 0.819000 0.817000 0.422000
H -0.819000 -0.817000 0.422000"""


class Ctx:
    """Plain context: current_molecule is an ordinary attribute, so the
    document's molecule can be compared by identity and by geometry."""

    def __init__(self, mol=None):
        self.current_molecule = mol
        self.drawn = []

    def get_main_window(self):
        return None

    def mark_project_modified(self):
        pass

    def draw_molecule_3d(self, m):
        self.drawn.append(m.GetConformer().GetPositions().copy())

    def reset_3d_camera(self):
        pass


def _frames(n=3):
    out = []
    for k in range(n):
        lines = XYZ_H2O2.splitlines()
        h = lines[-1].split()
        h[3] = f"{float(h[3]) + 0.1 * k:.6f}"
        out.append("\n".join([*lines[:-1], " ".join(h)]))
    return out


def _coords(frame):
    return np.array([[float(v) for v in ln.split()[1:4]] for ln in frame.splitlines()[2:]])


def _rows(n=3, steps=None):
    steps = steps or [i + 1 for i in range(n)]
    return [
        {"step": s, "value": 90.0 + 10 * i, "energy": -148.76 - 0.001 * i, "converged": True}
        for i, s in enumerate(steps)
    ]


@pytest.fixture
def sr(plugin, app):
    return plugin("scan_results")


@pytest.fixture
def make_dialog(sr, app):
    made = []

    def _make(**kw):
        kw.setdefault("results", _rows())
        kw.setdefault("trajectory", _frames())
        kw.setdefault("scan_type", "Dihedral")
        dlg = sr.ScanResultDialog(**kw)
        made.append(dlg)
        return dlg

    yield _make
    for dlg in made:
        dlg.close()
        dlg.deleteLater()
    app.processEvents()


def _has_highlight(dlg):
    marker = getattr(dlg, "_highlight_marker", None)
    return marker is not None and marker in dlg.canvas.axes.lines


# 1. hover tooltip -------------------------------------------------------


def test_hover_tooltip_survives_replots_and_shows(make_dialog, app):
    from matplotlib.backend_bases import MouseEvent

    dlg = make_dialog(context=None)
    dlg.chk_relative.setChecked(False)  # another replot
    dlg.unit_combo.setCurrentText("Hartree")  # and another
    assert dlg.annot in dlg.canvas.axes.texts
    dlg.canvas.draw()
    x, y = dlg.canvas.axes.transData.transform(dlg.scatter.get_offsets()[1])
    dlg.on_hover(MouseEvent("motion_notify_event", dlg.canvas, x, y))
    assert dlg.annot.get_visible()
    assert dlg.annot in dlg.canvas.axes.texts
    assert "Hartree" in dlg.annot.get_text()


# 2. Dynamic Bonds off keeps document and view on one frame ---------------


def test_dynamic_bonds_off_puts_base_mol_back_in_document(make_dialog):
    fr = _frames()
    fake = Ctx()
    dlg = make_dialog(context=fake)
    dlg.chk_dynamic_bonds.setChecked(True)
    dlg.set_frame(1)
    dlg.chk_dynamic_bonds.setChecked(False)
    dlg.set_frame(0)
    assert np.allclose(fake.drawn[-1], _coords(fr[0]))
    assert fake.current_molecule is dlg.base_mol
    assert np.allclose(fake.current_molecule.GetConformer().GetPositions(), _coords(fr[0]))
    dlg.set_frame(2)
    assert np.allclose(fake.current_molecule.GetConformer().GetPositions(), _coords(fr[2]))


# another molecule in the document -----------------------------------------


def _other(smiles_xyz="2\nother\nH 0 0 0\nH 0 0 0.74"):
    from rdkit import Chem

    return Chem.MolFromXYZBlock(smiles_xyz + "\n")


@pytest.mark.parametrize("dynamic", [False, True])
@pytest.mark.parametrize("other", [_other, lambda: None])
def test_replaced_molecule_ends_the_scan_view(make_dialog, dynamic, other):
    fake = Ctx()
    dlg = make_dialog(context=fake)
    dlg.chk_dynamic_bonds.setChecked(dynamic)
    dlg.toggle_play()
    dlg.next_frame_auto()
    assert dlg.is_playing and dlg.lbl_detached.isHidden()
    new = other()
    fake.current_molecule = new
    fake.drawn.clear()
    dlg.next_frame_auto()
    dlg.set_frame(0)
    assert fake.current_molecule is new and not fake.drawn
    assert not dlg.is_playing and not dlg.timer.isActive()
    assert not dlg.lbl_detached.isHidden() and not dlg.btn_gif.isEnabled()
    assert dlg.lbl_frame.text() == "Step: 1"  # the plot still works


@pytest.mark.parametrize("dynamic", [False, True])
def test_view_and_document_agree_after_undo(make_dialog, dynamic):
    from rdkit import Chem

    fr = _frames()
    fake = Ctx()
    dlg = make_dialog(context=fake)
    dlg.chk_dynamic_bonds.setChecked(dynamic)
    dlg.set_frame(1)
    fake.current_molecule = Chem.Mol(fake.current_molecule)  # what undo puts there
    dlg.set_frame(2)
    assert dlg.lbl_detached.isHidden()
    np.testing.assert_allclose(
        fake.current_molecule.GetConformer().GetPositions(), _coords(fr[2])
    )
    if not dynamic:
        np.testing.assert_allclose(fake.drawn[-1], _coords(fr[2]))


@pytest.mark.parametrize("auto_loaded", [False, True])
@pytest.mark.parametrize("starts_at_editor_geometry", [False, True])
def test_undo_brings_the_molecule_before_the_scan_back(
    make_dialog, auto_loaded, starts_at_editor_geometry
):
    import types

    from rdkit import Chem

    fr = _frames()
    old = Chem.MolFromXYZBlock((fr[0] if starts_at_editor_geometry else fr[2]) + "\n")
    fake = Ctx(old)
    stack = []

    def push():
        state = fake.current_molecule.GetConformer().GetPositions().round(6).tolist()
        if not stack or stack[-1] != state:  # as the host does
            stack.append(state)

    push()
    eam = types.SimpleNamespace(push_undo_state=push, undo_stack=stack)
    fake.get_main_window = lambda: types.SimpleNamespace(edit_actions_manager=eam)
    dlg = make_dialog(context=fake, update_structure=not auto_loaded)
    if auto_loaded:
        assert len(stack) == 1
    for i in (0, 1, 2, 0):
        dlg.set_frame(i)
    assert len(stack) == 2
    np.testing.assert_allclose(stack[0], old.GetConformer().GetPositions())


# 3. base molecule keeps the document's charge / radicals -----------------


def test_methyl_radical_document_stays_a_radical(make_dialog):
    from rdkit import Chem
    from rdkit.Chem import AllChem

    m = Chem.AddHs(Chem.MolFromSmiles("[CH3]"))
    AllChem.EmbedMolecule(m, randomSeed=1)
    xyz = Chem.MolToXYZBlock(m)
    ctx = Ctx(m)
    make_dialog(results=_rows(1), trajectory=[xyz], context=ctx, scan_type="Dist")
    doc = ctx.current_molecule
    assert doc is not m  # a copy: the old document molecule is untouched
    assert Chem.GetFormalCharge(doc) == 0, Chem.MolToSmiles(doc)
    assert doc.GetAtomWithIdx(0).GetNumRadicalElectrons() == 1
    assert np.allclose(doc.GetConformer().GetPositions(), _coords(xyz))


def test_failed_bond_orders_leave_no_half_modified_molecule(make_dialog):
    from rdkit import Chem

    no2 = "3\nno2\nN 0 0 0\nO 1.19 0 0\nO -0.55 1.05 0"
    ctx = Ctx(None)  # nothing to take the topology from
    dlg = make_dialog(results=_rows(1), trajectory=[no2], context=ctx, scan_type="Dist")
    assert dlg.base_mol is not None
    assert dlg.base_mol.GetNumBonds() == 2
    # DetermineBondOrders(charge=0) fails here and used to leave [O-][N-][O-]
    assert all(a.GetFormalCharge() == 0 for a in dlg.base_mol.GetAtoms()), Chem.MolToSmiles(
        dlg.base_mol
    )


# 6. 1-based step numbers ---------------------------------------------------


def test_step_label_is_one_based_and_follows_the_csv(make_dialog):
    dlg = make_dialog(context=None)
    assert dlg.lbl_frame.text() == "Step: 1"
    dlg.set_frame(2)
    assert dlg.lbl_frame.text() == "Step: 3"
    # a relaxed scan that dropped step 2: the label shows the CSV's step
    dlg2 = make_dialog(context=None, results=_rows(3, steps=[1, 3, 4]))
    dlg2.set_frame(1)
    assert dlg2.lbl_frame.text() == "Step: 3"


# 7. a cleared highlight stays cleared -------------------------------------


def test_cleared_highlight_stays_cleared_through_replots(make_dialog):
    dlg = make_dialog(context=None)
    assert _has_highlight(dlg)
    dlg.clear_selection()
    dlg.chk_relative.setChecked(False)
    assert not _has_highlight(dlg)
    dlg.unit_combo.setCurrentText("kcal/mol")
    assert not _has_highlight(dlg)
    dlg.set_frame(1)  # picking a frame selects again
    assert _has_highlight(dlg)
    dlg.chk_relative.setChecked(True)
    assert _has_highlight(dlg)


# 8. CSV names the energy unit ---------------------------------------------


def test_save_csv_names_units_and_adds_the_plotted_energy(make_dialog, sr, tmp_path, monkeypatch):
    path = tmp_path / "scan.csv"
    monkeypatch.setattr(sr.QFileDialog, "getSaveFileName", lambda *a, **k: (str(path), ""))
    monkeypatch.setattr(sr.QMessageBox, "information", lambda *a, **k: None)
    dlg = make_dialog(context=None)
    dlg.unit_combo.setCurrentText("kcal/mol")
    dlg.chk_relative.setChecked(True)
    dlg.save_csv()
    with open(path, encoding="utf-8") as fh:
        rows = list(csv.reader(fh))
    assert rows[0] == ["step", "value", "energy (Hartree)", "converged", "relative energy (kcal/mol)"]
    assert float(rows[1][2]) == pytest.approx(-148.76)
    rel = [float(r[4]) for r in rows[1:]]
    assert rel == pytest.approx([0.002 * 627.509, 0.001 * 627.509, 0.0])

    dlg.unit_combo.setCurrentText("Hartree")
    dlg.chk_relative.setChecked(False)
    dlg.save_csv()
    with open(path, encoding="utf-8") as fh:
        header = next(csv.reader(fh))
    assert header == ["step", "value", "energy (Hartree)", "converged"]


# 9. Esc ---------------------------------------------------------------------


def test_esc_stops_the_animation(make_dialog, context, app):
    from PySide6.QtCore import QEvent, Qt
    from PySide6.QtGui import QKeyEvent
    from PySide6.QtWidgets import QApplication

    dlg = make_dialog(context=context)
    dlg.show()
    dlg.toggle_play()
    esc = QKeyEvent(
        QEvent.Type.KeyPress, Qt.Key.Key_Escape, Qt.KeyboardModifier.NoModifier
    )
    QApplication.sendEvent(dlg, esc)
    assert not dlg.isVisible()
    assert not dlg.is_playing and not dlg.timer.isActive()
    assert dlg._is_closing  # what ends a GIF export
