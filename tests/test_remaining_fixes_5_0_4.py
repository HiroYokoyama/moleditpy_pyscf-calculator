"""Headless regressions for the second batch of 5.0.4 fixes (pure logic)."""
import ast
import contextlib
import sys
import types
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from audit_helpers import load_module


@pytest.fixture
def worker(monkeypatch):
    return load_module(monkeypatch, "worker")


@pytest.fixture
def utils(monkeypatch):
    return load_module(monkeypatch, "utils")


@contextlib.contextmanager
def _fake_elements():
    """Stand-in for pyscf.data.elements (the suite has no PySCF)."""
    elements = types.ModuleType("pyscf.data.elements")
    elements.charge = {"H": 1, "O": 8}.__getitem__
    elements.MASSES = [0.0, 1.008, 0, 0, 0, 0, 0, 0, 15.999]
    data = types.ModuleType("pyscf.data")
    data.elements = elements
    with patch.dict(sys.modules, {"pyscf.data": data, "pyscf.data.elements": elements}):
        yield


def _rot(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


# --- IR intensities ---------------------------------------------------------


def test_kabsch_align_undoes_a_rigid_motion(worker):
    ref = np.array([[0.0, 0.0, 0.2], [0.0, 1.4, -0.9], [0.1, -1.4, -0.8]])
    moved = ref @ _rot(0.7).T + np.array([1.0, -2.0, 0.5])
    np.testing.assert_allclose(worker.kabsch_align(moved, ref), ref, atol=1e-12)


def test_kabsch_align_never_mirrors_a_molecule(worker):
    """The best overlay of an enantiomer is a reflection: it must be refused."""
    ref = np.array(
        [[0.0, 0.0, 0.0], [1.1, 0.0, 0.1], [0.0, 1.7, 0.2], [0.1, -0.3, 2.3]]
    )
    mirror = ref * [1.0, 1.0, -1.0]
    moved = worker.kabsch_align(mirror, ref)
    handedness = [np.linalg.det(xyz[1:] - xyz[0]) for xyz in (mirror, moved)]
    assert handedness[1] == pytest.approx(handedness[0])


def test_ir_intensity_is_the_squared_dipole_derivative(worker):
    dip = np.zeros((2, 3, 3))
    dip[0] = np.eye(3) * 0.5
    dip[1] = np.eye(3) * -0.5
    mode = np.zeros((1, 2, 3))
    mode[0, 0, 2] = 0.3
    mode[0, 1, 2] = -0.3
    # d mu_z / d Q = 0.5 * 0.3 + (-0.5) * (-0.3) = 0.3
    np.testing.assert_allclose(
        worker.ir_intensities(dip, mode), [974.8801 * 0.09], rtol=1e-12
    )


def test_dipole_derivatives_from_recorded_finite_differences(worker):
    natm, h = 2, 1e-3
    true = np.arange(natm * 9, dtype=float).reshape(natm, 3, 3) / 10
    dipoles = []
    for a in range(natm):
        for x in range(3):
            dipoles += [true[a, x] * h, -true[a, x] * h]
    got = worker.PySCFWorker._dipole_derivatives_from_fd(dipoles, natm, h)
    np.testing.assert_allclose(got, true)
    assert worker.PySCFWorker._dipole_derivatives_from_fd(dipoles[:-1], natm, h) is None
    dipoles[3] = None
    assert worker.PySCFWorker._dipole_derivatives_from_fd(dipoles, natm, h) is None


def test_frequency_stores_intensities_and_geometry(worker, tmp_path, monkeypatch):
    w = worker.PySCFWorker("", {"out_dir": str(tmp_path), "job_type": "Frequency"})
    w.out_dir = str(tmp_path)
    w._log = MagicMock()
    w._check_stationary = MagicMock(return_value=True)
    dip = np.zeros((1, 3, 3))
    dip[0] = np.eye(3)

    def fake_hessian(mf, mol):
        w._dip_deriv = dip
        return np.zeros((1, 1, 3, 3))

    w._hessian = fake_hessian
    mol = MagicMock()
    mol.natm = 1
    mol.atom_coords.return_value = np.array([[0.0, 0.0, 0.0]])
    mol.atom_pure_symbol.return_value = "O"
    thermo = MagicMock()
    thermo.harmonic_analysis.return_value = {
        "freq_wavenumber": np.array([1000.0]),
        "freq_au": np.array([0.01]),
        "norm_mode": np.array([[[0.0, 0.0, 0.5]]]),
    }
    thermo.thermo.return_value = {}
    import sys

    monkeypatch.setitem(sys.modules, "pyscf.hessian", SimpleNamespace(thermo=thermo))
    monkeypatch.setitem(sys.modules, "pyscf.hessian.thermo", thermo)
    mf = SimpleNamespace(e_tot=-1.0, converged=True)
    results = {"opt_converged": True}
    w._report_imaginary_modes = MagicMock(return_value=0)
    w._fix_symmetry_number = lambda t, mol, temp: t
    w._run_frequency(mf, mol, "Frequency", "RHF", results)
    fd = results["freq_data"]
    assert fd["intensities"] == pytest.approx([974.8801 * 0.25])
    assert fd["coords_angstrom"] == [[0.0, 0.0, 0.0]]
    assert fd["symbols"] == ["O"]


def test_ro_references_get_no_analytic_intensities(worker):
    w = worker.PySCFWorker("", {})
    w._log = MagicMock()

    class ROKS:
        pass

    assert w._analytic_dipole_derivatives(ROKS()) is None
    assert "restricted open-shell" in str(w._log.call_args)


def test_failed_dipole_derivatives_do_not_stop_the_frequencies(worker, monkeypatch):
    w = worker.PySCFWorker("", {})
    w._log = MagicMock()
    monkeypatch.setattr(worker, "dipole_derivatives", MagicMock(side_effect=RuntimeError("x")))

    class RHF:
        pass

    assert w._analytic_dipole_derivatives(RHF()) is None
    assert "could not be computed" in str(w._log.call_args)


# --- Cubes, isotopes, ROHF energies ------------------------------------------


def test_cube_grid_has_a_wide_margin_and_bounded_points(worker):
    small = SimpleNamespace(atom_coords=lambda: np.zeros((1, 3)))
    g = worker.cube_grid(small)
    assert g["margin"] == 5.0
    assert g["nx"] == g["ny"] == g["nz"] == 81  # 10 Bohr / 0.125 + 1
    big = SimpleNamespace(atom_coords=lambda: np.array([[0.0, 0, 0], [80.0, 3, 0]]))
    g = worker.cube_grid(big)
    assert g["nx"] == 100 and g["ny"] == 100 and g["nz"] == 81
    broken = SimpleNamespace(atom_coords=MagicMock(side_effect=TypeError))
    assert worker.cube_grid(broken)["margin"] == 5.0


def test_isotope_nucprop_from_config(worker):
    w = worker.PySCFWorker(
        "", {"isotope_masses": {"1": 2.014, "7": 13.0, "x": 1, "0": -1}}
    )
    assert w._isotope_nucprop(3) == {2: {"mass": 2.014}}
    mol = SimpleNamespace(natm=3, nucprop={}, atom_symbol=lambda i: "H")
    w._log = MagicMock()
    with _fake_elements():
        w._apply_isotopes(mol, announce=True)
    # unlabeled atoms get explicit masses too (ECP charges would misname them)
    assert mol.nucprop == {1: {"mass": 1.008}, 2: {"mass": 2.014}, 3: {"mass": 1.008}}
    assert "H2 2.0140" in str(w._log.call_args)
    assert "H1 " not in str(w._log.call_args)


def test_rohf_alpha_beta_energies(worker):
    class Tagged(np.ndarray):
        pass

    e = np.array([-1.0, 0.5]).view(Tagged)
    e.mo_ea = np.array([-1.1, 0.4])
    e.mo_eb = np.array([-0.9, 0.6])
    assert worker.rohf_alpha_beta_energies(e) == [[-1.1, 0.4], [-0.9, 0.6]]
    assert worker.rohf_alpha_beta_energies(np.array([-1.0, 0.5])) is None


# --- TDDFT ---------------------------------------------------------------------


def test_negative_excitation_energy_has_no_wavelength(worker):
    w = worker.PySCFWorker("", {})
    w._log = MagicMock()
    td = SimpleNamespace(
        e_tot=np.array([-1.2, -0.8]),
        e=np.array([-0.2, 0.2]),
        oscillator_strength=lambda: np.array([0.0, 0.1]),
        converged=np.array([True, True]),
    )
    rows = w._tddft_rows(td, -1.0)
    assert rows[0]["wavelength_nm"] is None
    # 0.2 Eh = 5.44228 eV; hc = 1239.84198 eV nm
    assert rows[1]["wavelength_nm"] == pytest.approx(227.8168, abs=1e-3)
    assert "ground state is unstable" in " ".join(str(c) for c in w._log.call_args_list)


# --- Optimisation drift -----------------------------------------------------


def test_optimized_structure_is_moved_back_onto_the_start(worker):
    w = worker.PySCFWorker("", {})
    start = np.array([[0.0, 0.0, 0.2], [0.0, 1.4, -0.9], [0.0, -1.4, -0.9]])
    final = start @ _rot(0.3).T + 0.5
    mol_start = SimpleNamespace(atom_coords=lambda: start)
    mol_eq = MagicMock()
    mol_eq.atom_coords.return_value = final
    out = w._align_to_start(mol_eq, mol_start)
    aligned = mol_eq.set_geom_.call_args[0][0]
    np.testing.assert_allclose(aligned, start, atol=1e-12)
    assert mol_eq.set_geom_.call_args[1] == {"unit": "Bohr", "inplace": False}
    assert out is mol_eq.set_geom_.return_value
    # already in place, or no start: unchanged
    mol_eq2 = MagicMock()
    mol_eq2.atom_coords.return_value = start
    assert w._align_to_start(mol_eq2, mol_start) is mol_eq2
    assert w._align_to_start(mol_eq2, None) is mol_eq2


# --- Numerical Hessian -----------------------------------------------------


def test_numerical_hessian_tightens_scf_and_warns_on_coarse_grid(worker, monkeypatch):
    import sys

    fd = MagicMock()
    monkeypatch.setitem(sys.modules, "pyscf.tools", SimpleNamespace(finite_diff=fd))
    monkeypatch.setitem(sys.modules, "pyscf.tools.finite_diff", fd)
    w = worker.PySCFWorker("", {})
    w._log = MagicMock()

    class Scanner:
        def __init__(self):
            self.base = SimpleNamespace(conv_tol=1e-9, conv_tol_grad=None)

        def __call__(self, mol):
            return -1.0, np.zeros((1, 3))

    scan = Scanner()
    mf = MagicMock()
    mf.grids.level = 2
    mf.nuc_grad_method.return_value.as_scanner.return_value = scan
    dipoles = []
    w._numerical_hessian_obj(mf, SimpleNamespace(natm=1), dipoles=dipoles)
    assert scan.base.conv_tol == 1e-10 and scan.base.conv_tol_grad == 1e-6
    assert "coarse" in " ".join(str(c) for c in w._log.call_args_list)
    scan.base.dip_moment = lambda **kw: np.array([0.1, 0.2, 0.3])
    scan(None)
    np.testing.assert_allclose(dipoles[0], [0.1, 0.2, 0.3])
    fd.Hessian.assert_called_once_with(scan)


# --- Input script -----------------------------------------------------------


def _script(worker, tmp_path, **cfg):
    config = {
        "method": "RHF",
        "basis": "sto-3g",
        "charge": 0,
        "spin": 1,
        "out_dir": str(tmp_path),
        "temperature": 310.0,
        "pressure": 2e5,
    }
    config.update(cfg)
    w = worker.PySCFWorker("", config)
    w.out_dir = str(tmp_path)
    mol = SimpleNamespace(
        natm=3, symmetry=False, atom_symbol=lambda i: ("O", "H", "H")[i]
    )
    with _fake_elements():
        w._write_input_script(
            "O 0 0 0\nH 0 0 1\nH 0 1 0", config["method"], "b3lyp", mol, 0, 78.4
        )
    text = (tmp_path / "pyscf_input.py").read_text(encoding="utf-8")
    ast.parse(text)
    return text


def test_input_script_covers_optimization_and_frequencies(worker, tmp_path):
    text = _script(
        worker,
        tmp_path,
        job_type="TS Optimization + Frequency",
        hessian="Numerical",
        isotope_masses={"1": 2.014},
        solvent="Water",
    )
    assert "optimize(mf, callback=last_step.update, transition=True)" in text
    assert "finite_diff.Hessian(mf.nuc_grad_method())" in text
    assert "temperature=310.0" in text and "pressure=200000.0" in text
    assert "thermo.dump_thermo(mol, td)" in text
    assert (
        "mol.nucprop = {1: {'mass': 15.999}, 2: {'mass': 2.014}, 3: {'mass': 1.008}}"
        in text
    )
    assert "mf = mf.ddCOSMO()" in text and "mf.with_solvent.eps = 78.4" in text


def test_input_script_covers_rigid_and_relaxed_scans(worker, tmp_path):
    scan = {"type": "Dihedral", "atoms": [0, 1, 2, 3], "start": 0, "end": 90, "steps": 4}
    rigid = _script(worker, tmp_path, job_type="Rigid Surface Scan", scan_params=scan)
    assert "rdMolTransforms.SetDihedralDeg(conf, *SCAN_ATOMS, float(val))" in rigid
    assert "np.linspace(0.0, 90.0, 4)" in rigid
    relaxed = _script(worker, tmp_path, job_type="Relaxed Surface Scan", scan_params=scan)
    assert "constraints=f'constraints_step_{i}.txt'" in relaxed
    assert "dihedral" in relaxed
    angle = dict(scan, type="Angle", atoms=[1, 0, 2])
    assert "SetAngleDeg" in _script(
        worker, tmp_path, job_type="Rigid Surface Scan", scan_params=angle
    )


# --- Utilities --------------------------------------------------------------


class _FakeMol:
    def __init__(self, bonds, atoms=()):
        self._bonds = {frozenset(b) for b in bonds}
        self._atoms = atoms

    def GetBondBetweenAtoms(self, i, j):
        return object() if frozenset((i, j)) in self._bonds else None

    def GetAtoms(self):
        return self._atoms


def test_order_scan_atoms(utils):
    chain = _FakeMol([(0, 1), (1, 2), (2, 3), (1, 4)])
    assert utils.order_scan_atoms(chain, [2, 0, 1]) == [2, 1, 0]
    assert utils.order_scan_atoms(chain, [3, 0, 2, 1]) == [0, 1, 2, 3]
    assert utils.order_scan_atoms(chain, [4, 1]) == [4, 1]
    assert utils.order_scan_atoms(chain, [0, 2, 3]) is None  # not bonded
    assert utils.order_scan_atoms(chain, [0, 4, 2, 1]) is None  # branch
    ring = _FakeMol([(0, 1), (1, 2), (2, 0)])
    assert utils.order_scan_atoms(ring, [0, 1, 2]) is None
    assert utils.order_scan_atoms(None, [0, 1, 2]) is None
    assert utils.order_scan_atoms(chain, [0, 0, 1]) is None


def test_hidden_hydrogen_count(utils):
    atoms = [SimpleNamespace(GetTotalNumHs=lambda includeNeighbors=False, n=n: n) for n in (3, 0, 1)]
    assert utils.hidden_hydrogen_count(_FakeMol([], atoms)) == 4
    assert utils.hidden_hydrogen_count(None) == 0


def test_isotope_masses(utils, monkeypatch):
    table = MagicMock()
    table.GetMassForIsotope.side_effect = lambda z, iso: {(1, 2): 2.014}[(z, iso)]
    monkeypatch.setattr(utils.Chem, "GetPeriodicTable", lambda: table)
    atoms = [
        SimpleNamespace(GetIsotope=lambda: 2, GetAtomicNum=lambda: 1, GetIdx=lambda: 0),
        SimpleNamespace(GetIsotope=lambda: 0, GetAtomicNum=lambda: 8, GetIdx=lambda: 1),
    ]
    assert utils.isotope_masses(_FakeMol([], atoms)) == {0: 2.014}
    assert utils.isotope_masses(None) == {}


def test_default_isovalue(utils):
    assert utils.default_isovalue("spin_density_2.cube") == 0.005
    assert utils.default_isovalue("density.cube") == 0.04
