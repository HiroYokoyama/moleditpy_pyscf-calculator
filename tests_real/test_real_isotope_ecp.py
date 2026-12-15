"""Isotope labels combined with an ECP basis, checked against PySCF with
every atom's mass given explicitly."""

import numpy as np
import pytest

pytest.importorskip("pyscf")
pytest.importorskip("rdkit")
pytest.importorskip("PySide6.QtCore")

from conftest import xyz_atoms
from pyscf import gto, scf
from pyscf.data import elements
from pyscf.hessian import thermo

XYZ_HI = """2
hydrogen iodide
I 0.000000 0.000000 0.000000
H 0.000000 0.000000 1.609000"""

M_D = 2.014101778


def test_unlabeled_ecp_atom_keeps_its_own_mass(run_job):
    """With a D label, the unlabeled I (lanl2dz, 46 core electrons) was given
    the mass of nitrogen (Z_eff = 7), so DI frequencies were wrong."""
    res = run_job(
        XYZ_HI, job_type="Frequency", basis="lanl2dz", isotope_masses={"1": M_D}
    )
    assert not res.errors, res.errors
    mol = gto.M(atom=xyz_atoms(XYZ_HI), basis="lanl2dz", ecp="lanl2dz", verbose=0)
    mol.nucprop = {1: {"mass": elements.MASSES[53]}, 2: {"mass": M_D}}
    np.testing.assert_allclose(
        mol.atom_mass_list(isotope_avg=True), [elements.MASSES[53], M_D]
    )
    mf = scf.RHF(mol)
    mf.conv_tol = 1e-10
    mf.kernel()
    ref = thermo.harmonic_analysis(mol, mf.Hessian().kernel())["freq_wavenumber"]
    f_d = np.array(res.results["freq_data"]["freqs"])
    np.testing.assert_allclose(f_d, np.real(ref), atol=0.5)
