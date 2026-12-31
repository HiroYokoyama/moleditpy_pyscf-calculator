import ast
from types import SimpleNamespace

from audit_helpers import load_module


def test_reproduction_script_carries_guess_threads_and_escaped_literals(monkeypatch, tmp_path):
    mod = load_module(monkeypatch, "worker")
    config = {"method": "UKS", "functional": "functional'with\\escape\nraise RuntimeError('injected')", "basis": "basis'quoted", "spin": 1, "break_symmetry": True, "threads": 4}
    worker = mod.PySCFWorker("", config)
    worker.out_dir = str(tmp_path)
    worker._write_input_script("H 0 0 0\nH 0 0 1", "UKS", config["functional"], SimpleNamespace(), 4, 0)
    script = (tmp_path / "pyscf_input.py").read_text(encoding="utf-8")
    ast.parse(script)
    assert not any(isinstance(node, ast.Raise) for node in ast.parse(script).body)
    assert "lib.num_threads(4)" in script
    assert "mf.kernel(dm0=dm0)" in script
    assert "dm0[1, a0:a1, a0:a1] = 0.0" in script
    assert repr(config["basis"]) in script
    assert repr(config["functional"]) in script
    assert "def broken_symmetry_guess(mf):" in script
    assert "mf.get_fock(dm=dm0)" in script


def test_reproduction_script_solvent_import_and_scan_parity(monkeypatch, tmp_path):
    mod = load_module(monkeypatch, "worker")
    # Solvent="None" uses _use_solvent -> no solvent header or solvent import
    w_vac = mod.PySCFWorker(
        "", {"method": "RHF", "basis": "sto-3g", "solvent": "None", "job_type": "Energy"}
    )
    w_vac.out_dir = str(tmp_path / "vac")
    (tmp_path / "vac").mkdir()
    w_vac._write_input_script("H 0 0 0\nH 0 0 1", "RHF", "", SimpleNamespace(natm=2), 0, 0.0)
    vac_script = (tmp_path / "vac" / "pyscf_input.py").read_text(encoding="utf-8")
    ast.parse(vac_script)
    assert "# Solvent:" not in vac_script
    assert "from pyscf import dft, gto, lib, scf\n" in vac_script

    # Real solvent imports pyscf.solvent and writes header
    w_sol = mod.PySCFWorker(
        "", {"method": "RHF", "basis": "sto-3g", "solvent": "Water", "job_type": "Geometry Optimization"}
    )
    w_sol.out_dir = str(tmp_path / "sol")
    (tmp_path / "sol").mkdir()
    w_sol._write_input_script("H 0 0 0\nH 0 0 1", "RHF", "", SimpleNamespace(natm=2), 0, 78.2)
    sol_script = (tmp_path / "sol" / "pyscf_input.py").read_text(encoding="utf-8")
    ast.parse(sol_script)
    assert "from pyscf import dft, gto, lib, scf, solvent" in sol_script
    assert "# Solvent: Water" in sol_script
    assert "last_step.get('g_scanner') is not None" in sol_script

    # Relaxed scan script guards initial convergence, g_scanner, measures actual_val,
    # and scan_point_scf accepts converged BS when symmetric SCF failed to converge.
    scan = {"type": "Angle", "atoms": [0, 1, 2], "start": 90.0, "end": 120.0, "steps": 3}
    w_rel = mod.PySCFWorker(
        "",
        {
            "method": "UHF",
            "basis": "sto-3g",
            "spin": 1,
            "break_symmetry": True,
            "job_type": "Relaxed Surface Scan",
            "scan_params": scan,
        },
    )
    w_rel.out_dir = str(tmp_path / "rel")
    (tmp_path / "rel").mkdir()
    w_rel._write_input_script(
        "O 0 0 0\nH 0 0 1\nH 0 1 0", "UHF", "", SimpleNamespace(natm=3), 0, 0.0
    )
    rel_script = (tmp_path / "rel" / "pyscf_input.py").read_text(encoding="utf-8")
    ast.parse(rel_script)
    assert "dm = mf.make_rdm1() if mf.converged else None" in rel_script
    assert "if mf.converged and (not conv_sym or mf.e_tot < e_sym - 1e-6):" in rel_script
    assert "actual_val" in rel_script

    # Rigid scan script snapshots and restores start_positions before each step
    w_rig = mod.PySCFWorker(
        "",
        {"method": "RHF", "basis": "sto-3g", "job_type": "Rigid Surface Scan", "scan_params": scan},
    )
    w_rig.out_dir = str(tmp_path / "rig")
    (tmp_path / "rig").mkdir()
    w_rig._write_input_script(
        "O 0 0 0\nH 0 0 1\nH 0 1 0", "RHF", "", SimpleNamespace(natm=3), 0, 0.0
    )
    rig_script = (tmp_path / "rig" / "pyscf_input.py").read_text(encoding="utf-8")
    ast.parse(rig_script)
    assert "start_positions = [conf.GetAtomPosition(k)" in rig_script
    assert "conf.SetAtomPosition(k, pos)" in rig_script
