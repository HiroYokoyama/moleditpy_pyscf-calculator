"""Real-Qt regressions for the second batch of 5.0.4 fixes."""
import types
from unittest.mock import MagicMock

import numpy as np
import pytest


def _h2o_mol():
    from rdkit import Chem

    return Chem.MolFromXYZBlock(
        "3\nwater\nO 0 0 0.1178\nH 0 0.7555 -0.4712\nH 0 -0.7555 -0.4712\n"
    )


def _modes(n_modes, n_atoms):
    rng = np.random.default_rng(0)
    return rng.normal(size=(n_modes, n_atoms, 3)) * 0.05


# --- Frequencies: intensities, normalisation, geometry ---------------------


def test_intensity_column_and_spectrum_button(plugin, context, app):
    mol = _h2o_mol()
    fv = plugin("freq_vis").FreqVisualizer(
        context.get_main_window(),
        mol,
        [1600.0, 3700.0, 3800.0],
        _modes(3, 3),
        intensities=[60.5, None, 45.25],
        context=context,
    )
    assert fv.list_freq.columnCount() == 3
    assert fv.list_freq.headerItem().text(2) == "IR Int. (km/mol)"
    texts = [fv.list_freq.topLevelItem(i).text(2) for i in range(3)]
    assert texts == ["60.5", "n/a", "45.2"] or texts == ["60.5", "n/a", "45.3"]
    assert fv.btn_spectrum.isEnabled()


@pytest.mark.parametrize("intensities", [None, [1.0], [None, None, None]])
def test_spectrum_button_disabled_without_usable_intensities(
    plugin, context, app, intensities
):
    fv = plugin("freq_vis").FreqVisualizer(
        context.get_main_window(),
        _h2o_mol(),
        [1600.0, 3700.0, 3800.0],
        _modes(3, 3),
        intensities=intensities,
        context=context,
    )
    assert fv.intensities is None
    assert fv.list_freq.columnCount() == 2
    assert not fv.btn_spectrum.isEnabled()


def test_modes_are_normalised_to_unit_peak_displacement(plugin):
    fv_mod = plugin("freq_vis")
    modes = np.zeros((2, 3, 3))
    modes[0, 0] = [0.0, 0.0, 0.05]  # heavy-atom mode: tiny norm_mode
    modes[1, 2] = [0.6, 0.0, 0.0]  # hydrogen mode: large norm_mode
    out = fv_mod.normalize_modes(modes)
    np.testing.assert_allclose(np.linalg.norm(out, axis=2).max(axis=1), [1.0, 1.0])
    assert fv_mod.normalize_modes(np.zeros((1, 2, 3))).max() == 0.0


def test_modes_animate_on_the_calculated_geometry(plugin, context, app):
    """The modes belong to the job geometry, which is drawn instead of the
    editor's (possibly edited) structure without replacing it."""
    mol = context.current_molecule = _h2o_mol()
    context.get_main_window().show()
    editor = mol.GetConformer().GetPositions().copy()
    job = editor.copy()
    job[1, 1] += 0.2  # a different structure (e.g. before optimisation)
    job = job @ np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]]) + 3.0  # moved
    fv = plugin("freq_vis").FreqVisualizer(
        context.get_main_window(),
        mol,
        [1600.0, 3700.0, 3800.0],
        _modes(3, 3),
        context=context,
        job_coords=job.tolist(),
        job_symbols=["O", "H", "H"],
    )
    assert fv.geometry_note and "differs" in fv.geometry_note
    # overlaid on the editor frame, internal geometry of the job kept
    d_job = np.linalg.norm(job[1] - job[0])
    d_rest = np.linalg.norm(fv.rest_coords[1] - fv.rest_coords[0])
    assert abs(d_job - d_rest) < 1e-9
    assert np.abs(fv.rest_coords.mean(axis=0) - editor.mean(axis=0)).max() < 1e-9
    # the modes turned with it: same components along the job's own atoms
    raw = plugin("freq_vis").normalize_modes(_modes(3, 3))
    job_c, rest_c = job - job.mean(axis=0), fv.rest_coords - fv.rest_coords.mean(axis=0)
    np.testing.assert_allclose(
        fv.modes @ rest_c.T, raw @ job_c.T, atol=1e-9
    )
    fv.list_freq.setCurrentItem(fv.list_freq.topLevelItem(0))

    def drawn():
        return context.draw_molecule_3d.call_args[0][0].GetConformer().GetPositions()

    np.testing.assert_allclose(drawn(), fv.rest_coords)
    fv.select_none()
    np.testing.assert_allclose(drawn(), editor)
    fv.list_freq.setCurrentItem(fv.list_freq.topLevelItem(0))
    fv.cleanup()
    np.testing.assert_allclose(mol.GetConformer().GetPositions(), editor)


def test_mismatched_job_geometry_falls_back_to_editor(plugin, context, app):
    mol = _h2o_mol()
    editor = mol.GetConformer().GetPositions().copy()
    fv = plugin("freq_vis").FreqVisualizer(
        context.get_main_window(),
        mol,
        [1600.0, 3700.0, 3800.0],
        _modes(3, 3),
        context=context,
        job_coords=(editor + 1.0).tolist(),
        job_symbols=["N", "H", "H"],
    )
    np.testing.assert_allclose(fv.rest_coords, editor)
    assert fv.geometry_note is None


# --- TDDFT table -------------------------------------------------------------


@pytest.mark.parametrize(
    "value,text",
    [(None, "n/a"), (float("inf"), "n/a"), (-250.0, "n/a"), (0.0, "n/a"), (271.3, "271.30")],
)
def test_wavelength_text(plugin, value, text):
    assert plugin("tddft_table")._wavelength_text(value) == text


# --- Energy diagram: ROHF/ROKS alpha/beta columns ----------------------------


def test_roks_diagram_uses_alpha_beta_energies(plugin, app):
    data = {
        "type": "ROKS",
        "energies": [-20.6, -1.3, -0.64, -0.53, -0.24, 0.22],
        "occupations": [2, 2, 2, 2, 1, 0],
        "energies_ab": [
            [-20.64, -1.38, -0.66, -0.55, -0.64, 0.21],
            [-20.60, -1.24, -0.62, -0.51, 0.17, 0.22],
        ],
    }
    dlg = plugin("energy_diag").EnergyDiagramDialog(data)
    assert dlg.roks_split and dlg.is_uhf
    assert dlg.occ_a == [1.0, 1.0, 1.0, 1.0, 1.0, 0.0]
    assert dlg.occ_b == [1.0, 1.0, 1.0, 1.0, 0.0, 0.0]
    assert dlg.energies_a[4] == -0.64 and dlg.energies_b[4] == 0.17
    dlg.resize(600, 600)
    dlg.show()
    app.processEvents()
    dlg.grab()
    zones = getattr(dlg, "hit_zones", [])
    if not zones:  # the levels may be drawn by a child canvas
        zones = [z for w in dlg.findChildren(object) for z in getattr(w, "hit_zones", [])]
    assert zones
    # one spatial orbital set: no _A/_B cube for ROKS
    assert all(z[3] == "" for z in zones)
    dlg.close()


def test_roks_diagram_without_alpha_beta_keeps_one_column(plugin, app):
    data = {"type": "ROKS", "energies": [-1.0, -0.2, 0.3], "occupations": [2, 1, 0]}
    dlg = plugin("energy_diag").EnergyDiagramDialog(data)
    assert not dlg.roks_split and not dlg.is_uhf
    dlg.close()


# --- Settings restore / project load ----------------------------------------


def test_settings_that_cannot_be_restored_are_reported(plugin, dialog):
    gui = plugin("gui")
    bad = gui._write_fields(
        dialog.calc_tab,
        {"job_type": "Removed Job Type", "threads": 10**6, "method": "UKS"},
    )
    keys = {k for k, _, _ in bad}
    assert keys == {"job_type", "threads"}
    dialog.settings.update({"job_type": "Removed Job Type"})
    dialog.calc_tab.log_text.clear()
    dialog.load_settings()
    assert "could not be restored as saved" in dialog.calc_tab.log_text.toPlainText()
    assert "job_type" in dialog.calc_tab.log_text.toPlainText()


def test_project_load_refreshes_an_open_dialog(plugin, dialog, app):
    init = plugin("__init__")
    ctx = MagicMock()
    ctx.get_window.return_value = dialog
    init.initialize(ctx)
    dialog.settings = init.PLUGIN_SETTINGS  # as show_dialog builds it
    load = ctx.register_load_handler.call_args[0][0]
    dialog.show()
    dialog.calc_tab.basis_combo.setCurrentText("sto-3g")
    load({"basis": "6-31g"})
    app.processEvents()  # applied once the host has finished opening it
    assert dialog.calc_tab.basis_combo.currentText() == "6-31g"
    dialog.calc_tab.worker = object()  # a running calculation is left alone
    try:
        load({"basis": "sto-3g"})
        app.processEvents()
        assert dialog.calc_tab.basis_combo.currentText() == "6-31g"
    finally:
        dialog.calc_tab.worker = None
        init.PLUGIN_SETTINGS.clear()


# --- Implicit hydrogens and isotopes ----------------------------------------


def test_hidden_hydrogens_ask_before_running(plugin, dialog, monkeypatch):
    from PySide6.QtWidgets import QMessageBox
    from rdkit import Chem
    from rdkit.Chem import AllChem

    calc_mod = plugin("calc_tab")
    mol = Chem.MolFromSmiles("CO")  # 4 implicit H
    AllChem.Compute2DCoords(mol)
    asked = []

    def no(*args, **kwargs):
        asked.append(args[2])
        return QMessageBox.StandardButton.No

    monkeypatch.setattr(calc_mod.QMessageBox, "question", no)
    assert dialog.calc_tab._confirm_hidden_hydrogens(mol) is False
    assert "4 hydrogen atoms" in asked[0]
    monkeypatch.setattr(
        calc_mod.QMessageBox,
        "question",
        lambda *a, **k: QMessageBox.StandardButton.Yes,
    )
    assert dialog.calc_tab._confirm_hidden_hydrogens(mol) is True
    explicit = Chem.AddHs(mol)
    monkeypatch.setattr(calc_mod.QMessageBox, "question", MagicMock(side_effect=AssertionError))
    assert dialog.calc_tab._confirm_hidden_hydrogens(explicit) is True


def test_isotope_labels_reach_the_config(dialog):
    from rdkit import Chem

    mol = Chem.AddHs(Chem.MolFromSmiles("[2H]O"))
    masses = dialog.calc_tab._isotope_masses(mol)
    assert masses == {"0": pytest.approx(2.014101778)}


# --- Scan dialog: atom order and points label -------------------------------


def _scan_context(context, mol, selected):
    e3d = types.SimpleNamespace(
        selected_atoms_for_measurement=[],
        selected_atoms_3d=set(selected),
        toggle_measurement_mode=lambda *_: None,
        update_3d_selection_display=lambda: None,
    )
    context.get_main_window().edit_3d_manager = e3d
    context.current_molecule = mol
    return e3d


def test_unordered_angle_selection_is_ordered_by_bonds(plugin, context, app):
    from rdkit import Chem
    from rdkit.Chem import AllChem

    mol = Chem.AddHs(Chem.MolFromSmiles("O"))
    AllChem.EmbedMolecule(mol, randomSeed=1)
    _scan_context(context, mol, {1, 0, 2})  # O is atom 0, the vertex
    dlg = plugin("scan_dialog").ScanDialog(context=context)
    dlg._auto_update_selection()
    assert dlg.selected_atoms[1] == 0
    assert dlg.btn_ok.isEnabled()
    dlg.close()


def test_ambiguous_selection_is_refused(plugin, context, app):
    from rdkit import Chem
    from rdkit.Chem import AllChem

    mol = Chem.AddHs(Chem.MolFromSmiles("C1CC1"))
    AllChem.EmbedMolecule(mol, randomSeed=1)
    _scan_context(context, mol, {0, 1, 2})  # a ring: every atom is a vertex
    dlg = plugin("scan_dialog").ScanDialog(context=context)
    dlg._auto_update_selection()
    assert dlg.order_unknown
    assert not dlg.btn_ok.isEnabled()
    assert "measurement tool" in dlg.lbl_selection.text()
    dlg.close()


def test_points_label_and_step_size(plugin, context, app):
    dlg = plugin("scan_dialog").ScanDialog(context=context)
    dlg.edit_start.setText("1.0")
    dlg.edit_end.setText("2.0")
    dlg.edit_steps.setText("11")
    assert dlg.lbl_step_size.text() == "0.1"
    dlg.edit_steps.setText("1")
    assert dlg.lbl_step_size.text() == ""
    dlg.close()


def test_spin_density_cube_gets_a_small_isovalue(plugin):
    utils = plugin("utils")
    assert utils.default_isovalue("/x/spin_density_1.cube") == 0.005
    assert utils.default_isovalue("/x/005_HOMO.cube") == 0.04
