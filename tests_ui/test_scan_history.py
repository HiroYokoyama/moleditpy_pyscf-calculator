import json

import pytest


def test_history_scan_does_not_replace_editor_molecule(plugin, context, dialog, tmp_path):
    folder = tmp_path / "scan"
    folder.mkdir()
    (folder / "scan_results.csv").write_text("Step,Value,Energy,Converged\n1,.7,-1,yes\n2,.9,-.9,yes", encoding="utf-8")
    (folder / "scan_trajectory.xyz").write_text("2\nfirst\nH 0 0 0\nH 0 0 .7\n2\nsecond\nH 0 0 0\nH 0 0 .9", encoding="utf-8")
    before = context.current_molecule
    dialog.vis_tab.load_result_folder(str(folder), update_structure=False)
    scan = dialog.vis_tab.scan_dlg
    assert context.current_molecule is before
    # Explicit selection may install the viewed geometry.
    scan.set_frame(1)
    assert context.current_molecule is scan.base_mol
    scan.close()


@pytest.mark.parametrize("status", ["completed", "incomplete", "stopped", None])
def test_reloaded_partial_scan_says_it_is_incomplete(dialog, tmp_path, status):
    (tmp_path / "scan_results.csv").write_text("Step,Value,Energy,Converged\n1,.7,-1,yes\n2,.9,-.9,yes", encoding="utf-8")
    (tmp_path / "scan_trajectory.xyz").write_text("2\nfirst\nH 0 0 0\nH 0 0 .7\n2\nsecond\nH 0 0 0\nH 0 0 .9", encoding="utf-8")
    if status:
        (tmp_path / "job_status.json").write_text(json.dumps({"status": status}), encoding="utf-8")
    logs = []
    dialog.vis_tab.log = logs.append
    dialog.vis_tab.load_result_folder(str(tmp_path), update_structure=False)
    scan = dialog.vis_tab.scan_dlg
    partial = status in ("incomplete", "stopped")
    assert ("INCOMPLETE" in scan.windowTitle()) is partial
    assert any("INCOMPLETE" in line for line in logs) is partial
    scan.close()
