import pytest


def test_state_count_round_trips_through_project_settings(plugin, dialog, context):
    dialog.calc_tab.nstates_input.setValue(30)
    dialog.save_settings()
    restored = plugin("gui").PySCFDialog(context.get_main_window(), context, settings=dict(dialog.settings))
    try:
        assert restored.calc_tab.nstates_input.value() == 30
    finally:
        restored.close()


NOT_KNOWN = "multiplicity of these states is NOT determined"


@pytest.mark.parametrize(
    "extra, reference, expected",
    [
        ({"multiplicity": None}, "UHF", NOT_KNOWN),
        ({"multiplicity": 1}, "RHF", "All states are singlets"),
        ({}, "UHF", NOT_KNOWN),  # folders of older versions
        ({}, "ROKS", NOT_KNOWN),
        ({}, "RHF", "not recorded"),
    ],
)
def test_table_says_what_is_known_about_the_spin(dialog, extra, reference, expected):
    row = {
        "state": 1, "energy_total": -1.0, "excitation_energy_ev": 5.0,
        "wavelength_nm": 248.0, "oscillator_strength": 0.1, "converged": True,
    }
    tab = dialog.vis_tab
    tab.finalize_load({"tddft_data": [{**row, **extra}], "scf_type": reference})
    try:
        assert expected in tab.tddft_dlg.lbl_note.text()
        assert not tab.tddft_dlg.lbl_note.isHidden()
    finally:
        tab.tddft_dlg.close()
