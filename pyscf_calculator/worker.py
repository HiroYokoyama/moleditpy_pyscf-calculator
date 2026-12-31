import contextlib
import copy
import csv
import ctypes
import inspect
import io
import json
import logging
import math
import os
import re
import shutil
import sys
import threading
import traceback

import numpy as np
from PySide6.QtCore import QThread, Signal

try:
    from rdkit import Chem
    from rdkit.Chem import rdMolTransforms
except ImportError:
    pass

# We import pyscf inside the thread or check availability
try:
    import pyscf
    from pyscf import (
        dft,
        gto,
        scf,
        solvent,  # noqa: F401 # Ensure ddCOSMO mixin is available
    )
except ImportError:
    pyscf = None

logger = logging.getLogger(__name__)

# File descriptors and sys.stdout belong to the process, not a QThread.
# Serialize every worker's capture, including across multiple dialogs.
_OUTPUT_LOCK = threading.Lock()

# PySCF's OpenMP thread count is process-wide: remember the original so
# "0 = Auto" can undo an earlier job's explicit setting.
try:
    _DEFAULT_THREADS = int(pyscf.lib.num_threads()) if pyscf is not None else 0
except Exception:  # noqa: BLE001 -- informational default only
    _DEFAULT_THREADS = 0

_HC_EV_NM = 1239.84193  # hc in eV·nm, for excitation wavelength conversion
# PySCF's own factor, so tables agree with its logs; CODATA 2018 fallback.
try:
    from pyscf.data.nist import HARTREE2EV as _HARTREE_TO_EV

    _HARTREE_TO_EV = float(_HARTREE_TO_EV)
except (ImportError, TypeError, ValueError):
    _HARTREE_TO_EV = 27.211386245988


# UI functional names PySCF/libxc does not know by that name.
_XC_ALIASES = {
    "m11": "hyb_mgga_x_m11,mgga_c_m11",
    # PySCF reads a bare "lda" as Slater exchange alone, with no
    # correlation; the LDA functional people mean is Slater + VWN (= svwn).
    "lda": "lda,vwn",
}

# Basis families whose heavy-element functions are defined together with an
# effective core potential. PySCF only adds the ECP when ecp= is passed;
# without it every core electron is put into a valence-only basis.
_ECP_BASIS_PREFIXES = ("def2-", "ma-def2-", "lanl2")

# A rotation counts for the symmetry number when it brings every atom this
# close (Bohr) to an equivalent one. Optimized structures miss by up to about
# 0.01, real distortions (0.02 Angstrom in one bond length) by more than 0.02.
_SYMMETRY_TOL = 0.02

# A molecule whose atoms all lie this close (Bohr) to one axis is a linear
# rotor. PySCF wants ~1e-5: a linear molecule from an editor or an optimizer
# (whose gradient threshold leaves soft bends up to a few 1e-2 Bohr open) then
# loses a bending mode and gets the entropy of an asymmetric top. No bent
# minimum comes near it (3.9 degrees for CO2).
_LINEAR_TOL = 0.05

# Refractive indices (Minnesota Solvent Descriptor Database, as in PySCF).
# n^2 is the optical dielectric constant: the solvent's fast response in a
# vertical excitation. PySCF uses water's for every solvent unless told.
_REFRACTIVE_INDEX = {
    "water": 1.3328,
    "ethanol": 1.3611,
    "methanol": 1.3288,
    "acetone": 1.3588,
    "thf": 1.4050,
    "chloroform": 1.4459,
    "dichloromethane": 1.4242,
    "toluene": 1.4961,
    "benzene": 1.5011,
}

# Largest Cartesian gradient component (Eh/Bohr) still taken as a
# stationary point; geomeTRIC's default gmax convergence threshold.
_STATIONARY_GMAX = 4.5e-4


# The SCF at the optimized geometry must give the optimizer's last energy (Eh).
# With a functional the DFT grid moves it when the structure is turned back
# into the editor's frame: 1e-3 Eh for M06-2X on a coarse grid.
_SAME_STATE_HF = 1e-4
_SAME_STATE_KS = 2e-3

# Imaginary modes smaller than this (cm^-1) are treated as numerical noise.
_IMAG_NOISE_CM = 20.0

# Dispersion choices in the UI -> PySCF's mf.disp keyword (pyscf-dispersion).
_DISPERSION = {
    "None": None,
    "D3(BJ)": "d3bj",
    "D3(zero)": "d3zero",
    "D4": "d4",
}


def _unwrap_angle(measured: float, target: float) -> float:
    """measured +/- k*360 closest to target (degrees)."""
    return target + ((measured - target + 180.0) % 360.0 - 180.0)


def _xyz_of(point):
    """(x, y, z) of an RDKit Point3D."""
    return point.x, point.y, point.z


def _collinear_atoms(positions, atoms):
    """What stops RDKit from setting the angle or dihedral over atoms: which
    three of them lie on one line, or None."""
    for a, b, c in zip(atoms, atoms[1:], atoms[2:]):
        pa, pb, pc = (np.array(_xyz_of(positions[k]), dtype=float) for k in (a, b, c))
        u, v = pa - pb, pc - pb
        size = np.linalg.norm(u) * np.linalg.norm(v)
        if size > 0 and np.linalg.norm(np.cross(u, v)) < 1e-3 * size:
            return f"atoms {a + 1}, {b + 1} and {c + 1} lie on one line"
    return None


def _as_list(value):
    """Nested plain lists from numpy arrays / tuples (JSON- and Qt-safe)."""
    if value is None:
        return []
    if hasattr(value, "tolist"):
        return value.tolist()
    if isinstance(value, (list, tuple)):
        return [
            _as_list(v) if hasattr(v, "tolist") or isinstance(v, (list, tuple)) else v
            for v in value
        ]
    return value


def tddft_spin_note(rows, reference=None):
    """What is known about the spin of the excited states. reference: the
    SCF type (RHF, UKS, ...) for a result that does not record the spin."""
    recorded = any("multiplicity" in r for r in rows)
    if recorded and all(r.get("multiplicity") == 1 for r in rows):
        return "All states are singlets (closed-shell reference)."
    if not recorded and reference not in ("UHF", "UKS", "ROHF", "ROKS"):
        return "Spin of the states: not recorded in this result."
    return (
        "NOTE: the spin multiplicity of these states is NOT determined. With an "
        "open-shell reference (UHF/UKS, ROHF/ROKS) triplet and other spin states "
        "appear among the rest, also for a closed-shell molecule."
    )


def classify_mo_data(mo_energy, mo_occ):
    """(scf_type, mo_energy, mo_occ) with plain lists.

    scf_type is what the viewers distinguish: "UHF" (two spin channels),
    "ROKS" (restricted open shell -- PySCF writes one 1-D mo_occ of 0/1/2,
    a SOMO carrying 1) or "RHF".
    """
    energy, occ = _as_list(mo_energy), _as_list(mo_occ)
    is_uhf = (
        isinstance(energy, list)
        and len(energy) == 2
        and all(isinstance(x, list) for x in energy)
    )
    if is_uhf:
        return "UHF", energy, occ
    flat = []
    for o in occ if isinstance(occ, list) else []:
        flat.extend(o if isinstance(o, list) else [o])
    has_somo = any(isinstance(o, (int, float)) and 0.5 < o < 1.5 for o in flat)
    return ("ROKS" if has_somo else "RHF"), energy, occ


_CHK_MO_ENERGY_AB = "pyscf_calculator/mo_energy_ab"


def rohf_alpha_beta_energies(mo_energy):
    """[alpha, beta] orbital energies of a ROHF/ROKS result (PySCF tags them
    on mo_energy as mo_ea / mo_eb), or None for any other reference."""
    ea = getattr(mo_energy, "mo_ea", None)
    eb = getattr(mo_energy, "mo_eb", None)
    if ea is None or eb is None:
        return None
    ea, eb = np.asarray(ea, dtype=float), np.asarray(eb, dtype=float)
    if ea.ndim != 1 or ea.shape != eb.shape:
        return None
    return [ea.tolist(), eb.tolist()]


def _json_safe(obj):
    """obj with numpy values turned into plain Python and NaN/inf -> None."""
    if hasattr(obj, "tolist"):
        obj = obj.tolist()
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, complex):
        if (
            abs(obj.imag) > 1e-12
            or not math.isfinite(obj.real)
            or not math.isfinite(obj.imag)
        ):
            return None
        return float(obj.real)
    if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
        return None
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    return str(obj)


def resolve_xc(functional: str) -> str:
    """The xc string PySCF needs for a functional name shown in the UI."""
    return _XC_ALIASES.get(str(functional).strip().lower(), functional)


def ecp_for_basis(basis):
    """The ECP that belongs to a basis set (def2, ma-def2, LANL2), or None.

    PySCF applies it only to elements that have one, so light atoms stay
    all-electron.
    """
    name = str(basis or "").strip().lower()
    return name if name.startswith(_ECP_BASIS_PREFIXES) else None


def with_all_masses(mol, nucprop):
    """nucprop with a mass for every atom, the unlisted ones at the average mass.

    With a non-empty mol.nucprop, PySCF's atom_mass_list looks up each unlisted
    atom by atom_charge, which an ECP lowers to another element's Z (Cl with
    lanl2dz gets nitrogen's mass), so every atom's mass is given explicitly.
    """
    from pyscf.data import elements

    full = {}
    for i in range(int(mol.natm)):
        if i + 1 in nucprop:
            full[i + 1] = nucprop[i + 1]
        else:
            z = elements.charge(mol.atom_symbol(i))
            full[i + 1] = {"mass": float(elements.MASSES[z])}
    return full


def count_proper_rotations(labels, coords, tol):
    """Number of proper rotations (identity included) that map a rigid
    molecule onto itself, atoms with equal labels being equivalent."""
    x = np.asarray(coords, dtype=float)
    n = len(x)
    if n < 2:
        return 1
    x = x - x.mean(axis=0)
    axis = np.linalg.svd(x, full_matrices=False)[2][0]
    t = x @ axis
    if np.linalg.norm(x - np.outer(t, axis), axis=1).max() < tol:  # linear
        order = np.argsort(t)
        ends_match = all(
            labels[i] == labels[j] and abs(t[i] + t[j]) < tol
            for i, j in zip(order, order[::-1])
        )
        return 2 if ends_match else 1

    kinds = sorted(set(labels))
    kind = np.array([kinds.index(label) for label in labels])
    r = np.linalg.norm(x, axis=1)
    gap = np.linalg.norm(x[:, None] - x[None], axis=2)
    alike = kind[:, None] == kind[None]
    shell = alike & (abs(r[:, None] - r[None]) < 2 * tol)
    # Two atoms that span a plane fix a rotation: take those with the fewest
    # possible images.
    area = np.linalg.norm(np.cross(x[:, None], x[None]), axis=2)
    images = np.outer(shell.sum(axis=1), shell.sum(axis=1)).astype(float)
    images[area < 0.3 * area.max()] = np.inf
    a, b = np.unravel_index(images.argmin(), images.shape)

    def frame(i, j):
        e1 = x[i] / r[i]
        e2 = x[j] - (x[j] @ e1) * e1
        norm2 = np.linalg.norm(e2)
        if norm2 < 1e-9:
            return None
        e2 = e2 / norm2
        return np.array([e1, e2, np.cross(e1, e2)])

    start = frame(a, b)
    if start is None:
        return 1
    start = start.T
    errors = {}  # permutation of the atoms -> largest mismatch
    for i in np.flatnonzero(shell[a]):
        for j in np.flatnonzero(shell[b] & (abs(gap[i] - gap[a, b]) < 2 * tol)):
            target_frame = frame(i, j)
            if target_frame is None:
                continue
            moved = x @ start @ target_frame
            dist = np.linalg.norm(moved[:, None] - x[None], axis=2)
            perm = np.where(alike, dist, np.inf).argmin(axis=1)
            if len(set(perm.tolist())) < n:
                continue
            u, _, vt = np.linalg.svd(x.T @ x[perm])
            best = u @ np.diag([1.0, 1.0, np.linalg.det(u @ vt)]) @ vt
            error = np.linalg.norm(x @ best - x[perm], axis=1).max()
            if error < tol:
                errors[tuple(perm.tolist())] = error
    # Near the tolerance only some of the rotations may pass. The accepted
    # ones must form a group; leave out the worst until they do.
    while True:
        perms = np.array(list(errors))
        if all(tuple(q) in errors for p in perms for q in perms[:, p].tolist()):
            return len(errors)
        worst = max(errors.values())
        errors = {p: e for p, e in errors.items() if e < worst}


def rotational_symmetry_number(mol):
    """Rotational symmetry number; isotopes of one element are different atoms."""
    masses = mol.atom_mass_list(isotope_avg=True)
    labels = [
        (mol.atom_pure_symbol(i), round(float(m), 4)) for i, m in enumerate(masses)
    ]
    return count_proper_rotations(labels, mol.atom_coords(), _SYMMETRY_TOL)


# For pyscf_input.py. Read now: after an update of the plugin on disk,
# inspect would return other lines.
_SYMMETRY_NUMBER_SOURCE = "\n\n".join(
    inspect.getsource(f) for f in (count_proper_rotations, rotational_symmetry_number)
)


def _is_symmetry_error(exc):
    """True for PySCF's PointGroupSymmetryError."""
    return type(exc).__name__ == "PointGroupSymmetryError"


def _has_symmetry(mol):
    """True for a mol with point-group symmetry (True, or a group's name)."""
    symmetry = getattr(mol, "symmetry", False)
    return isinstance(symmetry, (bool, str)) and bool(symmetry)


def linear_rotor(mol, tol=_LINEAR_TOL):
    """(mol with its atoms moved exactly onto the molecular axis, largest
    move in Bohr) for a linear molecule that is not exactly straight;
    (mol, 0.0) for any other. For the rotational analysis only: the Hessian
    and the energy stay those of the real geometry."""
    try:
        coords = np.asarray(mol.atom_coords(), dtype=float)
    except (TypeError, ValueError):
        return mol, 0.0
    if coords.ndim != 2 or len(coords) < 3:
        return mol, 0.0
    center = coords.mean(axis=0)
    axis = np.linalg.svd(coords - center)[2][0]
    straight = center + np.outer((coords - center) @ axis, axis)
    off = float(np.linalg.norm(coords - straight, axis=1).max())
    if off > tol or off < 1e-9:
        return mol, 0.0
    return (
        mol.set_geom_(straight, unit="Bohr", symmetry=False, inplace=False),
        off,
    )


# (dmu/dQ in e / sqrt(amu))^2 -> km/mol: N_A e^2 / (12 eps0 c^2 amu).
_IR_AU_TO_KM_MOL = 974.8801


def _kabsch_transform(coords, ref):
    """(aligned_coords, rot) rigidly moving coords onto ref via
    (coords - c0) @ rot + r0."""
    coords = np.asarray(coords, dtype=float)
    ref = np.asarray(ref, dtype=float)
    c0, r0 = coords.mean(axis=0), ref.mean(axis=0)
    h = (coords - c0).T @ (ref - r0)
    u, _, vt = np.linalg.svd(h)
    d = np.sign(np.linalg.det(vt.T @ u.T)) or 1.0
    rot = u @ np.diag([1.0, 1.0, d]) @ vt
    return (coords - c0) @ rot + r0, rot


def kabsch_align(coords, ref):
    """coords moved rigidly (rotation + translation) onto ref, minimising
    the RMSD. Both are (N, 3); energies and all internal coordinates are
    unchanged."""
    return _kabsch_transform(coords, ref)[0]


# A cube and the editor show the same geometry when no atom is further off
# than this (Angstrom).
_SAME_GEOMETRY = 0.05


def cube_geometry_note(cube_coords, mol, tol=_SAME_GEOMETRY, atomic_nums=None):
    """Why a surface does not lie on mol, or None when it does. cube_coords:
    the atom positions in the cube file (Angstrom)."""
    if cube_coords is None or not len(cube_coords) or mol is None:
        return None
    try:
        shown = np.asarray(mol.GetConformer().GetPositions(), dtype=float)
        atoms = np.asarray(cube_coords, dtype=float)
    except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
        logger.warning("cube geometry not compared: %s", exc)
        return None
    if shown.shape != atoms.shape:
        return (
            "this surface belongs to another molecule than the one in the "
            f"editor ({len(atoms)} atoms, not {len(shown)})."
        )
    if atomic_nums is not None:
        try:
            shown_z = [int(a.GetAtomicNum()) for a in mol.GetAtoms()]
            cube_z = [int(z) for z in atomic_nums]
        except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
            logger.warning("cube elements not compared: %s", exc)
        else:
            if shown_z != cube_z:
                return (
                    "this surface belongs to another molecule than the one in "
                    "the editor (elements or atom order differ)."
                )

    def largest_move(coords):
        return float(np.linalg.norm(coords - shown, axis=1).max())

    moved = largest_move(atoms)
    if moved <= tol:
        return None
    if largest_move(kabsch_align(atoms, shown)) <= tol:
        return (
            "this surface is out of place: the molecule in the editor was moved "
            "or turned as a whole since the calculation."
        )
    return (
        "this surface belongs to another geometry than the one in the editor "
        f"(atoms up to {moved:.2f} \u00c5 apart)."
    )


def dipole_derivatives(mf):
    """Analytic dipole derivatives d mu_y / d R_Ax, shape (natm, 3, 3), in
    e (atomic units), for RHF/RKS/UHF/UKS references in vacuum.

    Uses the CPHF orbital response of mf.Hessian() (one extra CPHF solve);
    the origin does not matter for the vibrational modes.
    """
    mol = mf.mol
    hobj = mf.Hessian()
    mo_energy, mo_coeff, mo_occ = mf.mo_energy, mf.mo_coeff, mf.mo_occ
    h1ao = hobj.make_h1(mo_coeff, mo_occ)
    mo1, _ = hobj.solve_mo1(mo_energy, mo_coeff, mo_occ, h1ao)
    with mol.with_common_orig((0.0, 0.0, 0.0)):
        r_int = mol.intor("int1e_r", comp=3)
        irp = mol.intor("int1e_irp", comp=9, hermi=0).reshape(3, 3, mol.nao, mol.nao)
    if np.ndim(mo_occ) == 2:  # unrestricted: (alpha, beta)
        coccs = [mo_coeff[s][:, mo_occ[s] > 0] for s in (0, 1)]
        responses = [mo1[0], mo1[1]]
        occ_factor = 1.0
    else:
        coccs = [mo_coeff[:, mo_occ > 0]]
        responses = [mo1]
        occ_factor = 2.0
    dm = sum(occ_factor * c @ c.T for c in coccs)
    charges = mol.atom_charges()
    out = np.zeros((mol.natm, 3, 3))
    for atom, (_, _, p0, p1) in enumerate(mol.aoslice_by_atom()):
        term = np.eye(3) * charges[atom]
        for cocc, resp in zip(coccs, responses):
            term -= 2.0 * occ_factor * np.einsum(
                "xpi,qi,ypq->xy", resp[atom], cocc, r_int
            )
        # basis functions on the moving atom: -<d_x p| r_y |q> twice, with
        # irp[y, x, q, p] = <q| r_y d_x |p>
        term += 2.0 * np.einsum("yxqp,pq->xy", irp[:, :, :, p0:p1], dm[p0:p1])
        out[atom] = term
    return out


def ir_intensities(dip_deriv, norm_mode):
    """IR intensities (km/mol) of the normal modes from Cartesian dipole
    derivatives (natm, 3, 3) and PySCF's norm_mode (nmode, natm, 3), which
    is dR/dQ in Bohr / sqrt(amu)."""
    dmu_dq = np.einsum("axy,iax->iy", np.asarray(dip_deriv), np.asarray(norm_mode))
    return _IR_AU_TO_KM_MOL * np.einsum("iy,iy->i", dmu_dq, dmu_dq)


_CUBE_MARGIN_BOHR = 5.0
_CUBE_SPACING_BOHR = 0.125
_CUBE_MIN_POINTS = 80
_CUBE_MAX_POINTS = 100


def cube_grid(mol):
    """cubegen keyword arguments: a 5 Bohr margin (3 Bohr cut diffuse
    orbitals and the density tail at the box faces) and about 0.125 Bohr
    spacing (coarser grids lose the core density), clamped to 80-100 points
    per axis so small molecules are not coarse and large ones stay
    affordable. The same grid for every cube of
    one molecule, so ESP can be mapped onto the density."""
    try:
        coords = np.asarray(mol.atom_coords(), dtype=float)
    except (TypeError, ValueError, AttributeError):
        coords = np.zeros((0, 3))
    if coords.ndim != 2 or coords.shape[1:] != (3,) or len(coords) == 0:
        coords = np.zeros((1, 3))
    extent = coords.max(axis=0) - coords.min(axis=0) + 2.0 * _CUBE_MARGIN_BOHR
    pts = np.clip(
        np.ceil(extent / _CUBE_SPACING_BOHR).astype(int) + 1,
        _CUBE_MIN_POINTS,
        _CUBE_MAX_POINTS,
    )
    return {
        "nx": int(pts[0]),
        "ny": int(pts[1]),
        "nz": int(pts[2]),
        "margin": _CUBE_MARGIN_BOHR,
    }


def _flush_c_stdio():
    """fflush(NULL): C libraries buffer stdout when it is a file. Without
    this, output still in those buffers when the descriptors are swapped
    back reaches the terminal instead of pyscf.out."""
    if sys.platform == "win32":
        for crt_name in ("ucrtbase", "msvcrt"):
            try:
                getattr(ctypes.cdll, crt_name).fflush(None)
            except (OSError, AttributeError) as exc:
                logger.debug("fflush (%s) unavailable: %s", crt_name, exc)
    else:
        try:
            ctypes.CDLL(None).fflush(None)
        except (OSError, AttributeError) as exc:
            logger.debug("fflush unavailable: %s", exc)


class CaptureStdOut:
    def __init__(self, filename):
        self.filename = filename
        self.original_stdout_fd = None
        self.original_stderr_fd = None
        self.saved_stdout_fd = None
        self.saved_stderr_fd = None
        self.log_file = None

    def __enter__(self):
        for stream in (sys.stdout, sys.stderr):
            if stream is not None:  # e.g. pythonw
                with contextlib.suppress(OSError, ValueError):
                    stream.flush()
        _flush_c_stdio()  # earlier C output belongs to the old target
        # Open log file
        self.log_file = open(self.filename, "a", buffering=1, encoding="utf-8")

        # Get FDs
        # The real OS descriptors, even if sys.stdout is wrapped. __stdout__
        # is None under pythonw and fileno() may be unsupported: use 1 / 2.
        try:
            self.original_stdout_fd = sys.__stdout__.fileno()
        except (AttributeError, OSError, ValueError):
            self.original_stdout_fd = 1
        try:
            self.original_stderr_fd = sys.__stderr__.fileno()
        except (AttributeError, OSError, ValueError):
            self.original_stderr_fd = 2

        log_fd = self.log_file.fileno()
        try:
            # Guard each FD independently so headless GUI launchers such as
            # pythonw.exe (where FD 1 / 2 are closed and raise EBADF) do not
            # abort calculation startup.
            for label, orig_fd, attr in (
                ("stdout", self.original_stdout_fd, "saved_stdout_fd"),
                ("stderr", self.original_stderr_fd, "saved_stderr_fd"),
            ):
                try:
                    saved = os.dup(orig_fd)
                except OSError as exc:
                    logger.debug(
                        "CaptureStdOut: %s FD %s unavailable: %s", label, orig_fd, exc
                    )
                    continue
                try:
                    os.dup2(log_fd, orig_fd)
                except OSError as exc:
                    logger.debug("CaptureStdOut: %s redirect skipped: %s", label, exc)
                    with contextlib.suppress(OSError):
                        os.close(saved)
                else:
                    setattr(self, attr, saved)
        except BaseException:
            self.__exit__(*sys.exc_info())
            raise

        return self.log_file

    def __exit__(self, exc_type, exc_val, exc_tb):
        # The streams may already be closed after a thread kill.
        for stream in (sys.stdout, sys.stderr, getattr(self, "log_file", None)):
            if stream is not None:
                with contextlib.suppress(OSError, ValueError):
                    stream.flush()
        _flush_c_stdio()  # C output of this job still goes to the file

        # Restore stdout FD — each step is independently guarded so that
        # a partial failure (e.g. after QThread.terminate()) does not leave
        # the other FD permanently redirected.
        if self.saved_stdout_fd is not None and self.original_stdout_fd is not None:
            try:
                os.dup2(self.saved_stdout_fd, self.original_stdout_fd)
            except OSError as _e:
                logger.warning("CaptureStdOut: failed to restore stdout FD: %s", _e)
            finally:
                try:
                    os.close(self.saved_stdout_fd)
                except OSError as _e:
                    logger.warning(
                        "CaptureStdOut: failed to close saved stdout FD: %s",
                        _e,
                    )
                self.saved_stdout_fd = None

        if self.saved_stderr_fd is not None and self.original_stderr_fd is not None:
            try:
                os.dup2(self.saved_stderr_fd, self.original_stderr_fd)
            except OSError as _e:
                logger.warning("CaptureStdOut: failed to restore stderr FD: %s", _e)
            finally:
                try:
                    os.close(self.saved_stderr_fd)
                except OSError as _e:
                    logger.warning(
                        "CaptureStdOut: failed to close saved stderr FD: %s",
                        _e,
                    )
                self.saved_stderr_fd = None

        if getattr(self, "log_file", None) is not None:
            # may already be closed by the OS after terminate()
            with contextlib.suppress(OSError, ValueError):
                self.log_file.close()
            self.log_file = None


class StreamToSignal(io.TextIOBase):
    def __init__(self, signal, target_stream=None):
        self.signal = signal
        self.target_stream = target_stream
        self._destroyed = False  # Track if we should stop emitting

    def write(self, text):
        # Safety: Only emit if signal is still valid
        if not self._destroyed and self.signal:
            try:
                self.signal.emit(text)
            except (RuntimeError, AttributeError):
                # Signal connection destroyed or Worker deleted
                # Mark as destroyed to prevent future attempts
                self._destroyed = True

        # Always try to write to target stream as fallback
        if self.target_stream:
            # the log file may be closed already during teardown
            with contextlib.suppress(OSError, ValueError):
                self.target_stream.write(text)
                self.target_stream.flush()
        return len(text)

    def flush(self):
        if self.target_stream:
            with contextlib.suppress(OSError, ValueError):
                self.target_stream.flush()

    def close(self):
        # Mark as destroyed to stop signal emissions
        self._destroyed = True
        # Do not close system stdout here

    @property
    def encoding(self):
        if self.target_stream and hasattr(self.target_stream, "encoding"):
            return self.target_stream.encoding
        return "utf-8"

    def isatty(self):
        if self.target_stream and hasattr(self.target_stream, "isatty"):
            return self.target_stream.isatty()
        return False


@contextlib.contextmanager
def redirected_output(worker, log_file):
    """Route C-level and Python stdout/stderr into log_file and the worker's
    log signal for the duration of a job; always restore them."""
    while not _OUTPUT_LOCK.acquire(timeout=0.1):
        if getattr(worker, "_stop_requested", False):
            raise InterruptedError(
                "Calculation cancelled while waiting for output capture"
            )
    try:
        if getattr(worker, "_stop_requested", False):
            raise InterruptedError("Calculation cancelled")
        with _redirected_output(worker, log_file) as stream:
            yield stream
    finally:
        _OUTPUT_LOCK.release()


@contextlib.contextmanager
def _root_logging_kept(stream):
    """Undo what geomeTRIC's run_optimizer does to the host's logging.

    It calls logging.config.fileConfig, which drops every handler of the root
    logger, sets its level and installs one that writes to the job's stream:
    after the job all logging in the process went to that closed stream."""
    root = logging.getLogger()
    handlers, level = root.handlers[:], root.level

    def from_job(handler):
        return (
            getattr(handler, "stream", None) is stream
            or type(handler).__module__.split(".")[0] == "geometric"
        )

    try:
        yield
    finally:
        added = [h for h in root.handlers if h not in handlers]
        if any(from_job(h) for h in added):
            for h in root.handlers[:]:
                root.removeHandler(h)
            for h in handlers + [h for h in added if not from_job(h)]:
                root.addHandler(h)
            root.setLevel(level)


@contextlib.contextmanager
def _redirected_output(worker, log_file):
    capturer = CaptureStdOut(log_file)
    f_log = capturer.__enter__()
    saved = (sys.stdout, sys.stderr)
    stream = StreamToSignal(worker.log_signal, target_stream=f_log)
    worker._stream = stream  # the GUI may close() it when requesting cancellation
    sys.stdout = sys.stderr = stream
    try:
        with _root_logging_kept(stream):
            yield stream
    finally:
        # Close before restoring: a late print() must not emit on a worker
        # that is being torn down.
        stream.close()
        worker._stream = None
        sys.stdout, sys.stderr = saved
        capturer.__exit__(None, None, None)


def _log_to_file(worker, text):
    """Worker messages go to the GUI log *and* pyscf.out.

    Emitting on log_signal alone reached only the GUI, so the job's own
    summaries (method switch, SCF properties, TDDFT table, imaginary-mode
    check, scan progress, ...) were missing from the log file."""
    stream = getattr(worker, "_stream", None)
    if stream is not None:
        # Emits the signal and writes the file; after Stop the file only.
        stream.write(text)
    else:
        worker.log_signal.emit(text)


# {"status": "running" | "completed" | "stopped" | "failed", or "incomplete"
# for a scan with missing points, "opt_converged": bool for an optimization};
# folders of older versions do not have it.
_JOB_STATUS_FILE = "job_status.json"


class _FrequencySkipped(Exception):
    """Frequency analysis deliberately not run (reported, not an error)."""


def _atom_symbol(mol, idx):
    """Pure element symbol (e.g. 'Fe' rather than 'Fe1'), falling back to
    atom_symbol() for test doubles that do not define atom_pure_symbol."""
    pure = getattr(mol, "atom_pure_symbol", None)
    if callable(pure):
        val = pure(idx)
        if isinstance(val, str):
            return val
    return mol.atom_symbol(idx)


def _closer_energy(e_cand, e_cur, e_ref):
    """True when e_cand is finite and closer to e_ref than e_cur."""
    if not math.isfinite(e_cand):
        return False
    if not math.isfinite(e_cur):
        return True
    return abs(e_cand - e_ref) < abs(e_cur - e_ref)


class PySCFWorker(QThread):
    log_signal = Signal(str)
    finished_signal = Signal()
    error_signal = Signal(str)
    result_signal = Signal(dict)  # Pass back data like XYZ, Cube paths

    _log = _log_to_file

    def __init__(self, xyz_str, config):
        super().__init__()
        self.xyz_str = xyz_str
        self.config = config
        # Cooperative stop flag — set to True from the GUI thread to request
        # clean termination between SCF steps / scan iterations.
        self._stop_requested = False
        self._stream = None  # Will hold StreamToSignal so GUI can invalidate it
        self._job_status = None

    def _parse_spin_2s(self) -> int:
        """Return 2S from the spin multiplicity stored in config."""
        try:
            spin_str = str(self.config.get("spin", "1")).strip()
            spin_mult = int(spin_str.split()[0]) if spin_str else 1
            return max(0, spin_mult - 1)
        except (TypeError, ValueError):
            return 0

    def _use_solvent(self, solvent_name=None) -> bool:
        """True when solvent_name (or config['solvent']) selects a real solvent."""
        if solvent_name is None:
            solvent_name = self.config.get("solvent", "None (Vacuum)")
        return bool(solvent_name) and "None" not in str(solvent_name)

    def _resolve_solvent_eps(self, solvent_name: str) -> float:
        """Return the dielectric constant for solvent_name (water fallback on failure)."""
        _HARDCODED = {
            "water": 78.2,
            "ethanol": 24.5,
            "methanol": 32.7,
            "acetone": 20.7,
            "thf": 7.58,
            "chloroform": 4.81,
            "dichloromethane": 8.93,
            "toluene": 2.38,
            "benzene": 2.27,
        }
        key = str(solvent_name or "").strip()
        if key.lower() in _HARDCODED:
            return _HARDCODED[key.lower()]
        try:
            from pyscf.solvent import ddcosmo

            if hasattr(ddcosmo, "param") and hasattr(ddcosmo.param, "EPSILON"):
                pyscf_eps = ddcosmo.param.EPSILON
            elif hasattr(ddcosmo, "EPSILON"):
                pyscf_eps = ddcosmo.EPSILON
            else:
                import pyscf.solvent.ddcosmo.param as dd_param

                pyscf_eps = dd_param.EPSILON
            lookup = key if key in pyscf_eps else key.lower()
            if lookup in pyscf_eps:
                return pyscf_eps[lookup]
        except (ImportError, AttributeError, TypeError):
            pass
        self._log(
            f"WARNING: Unknown solvent '{solvent_name}'; "
            "falling back to Water (eps=78.2).\n"
        )
        return 78.2

    def _apply_solvent(self, mf, solvent_name: str):
        """Wrap mf with ddCOSMO using the resolved eps for solvent_name."""
        mf = mf.ddCOSMO()
        mf.with_solvent.eps = self._resolve_solvent_eps(solvent_name)
        eps_optical = self._solvent_eps_optical(solvent_name)
        # PySCF versions without the attribute always use water's value
        if eps_optical is not None and hasattr(mf.with_solvent, "eps_optical"):
            mf.with_solvent.eps_optical = eps_optical
        return mf

    @staticmethod
    def _solvent_eps_optical(solvent_name):
        """n^2 of the solvent, or None when it is not known."""
        key = str(solvent_name or "").strip()
        n = _REFRACTIVE_INDEX.get(key.lower())
        if n is None:
            try:
                from pyscf.solvent import _solvent_data

                n = _solvent_data.solvent_db[
                    _solvent_data.resolve_solvent_name(key)
                ][0]
            except (ImportError, AttributeError, KeyError, ValueError, TypeError) as exc:
                logger.info("no refractive index for solvent %r: %s", key, exc)
                return None
        return float(n) ** 2

    def _apply_mf_settings(self, mf):
        """Apply max_cycle and conv_tol from config to mf."""
        mf.max_cycle = self.config.get("max_cycle", 100)
        mf.callback = self._check_stop
        try:
            mf.conv_tol = float(self.config.get("conv_tol", "1e-9"))
        except (TypeError, ValueError):
            logger.warning(
                "conv_tol %r is not a number; keeping PySCF's default",
                self.config.get("conv_tol"),
            )

    def _check_stop(self, envs=None):
        if self._stop_requested:
            raise InterruptedError("Calculation cancelled")

    def _new_step_mf(self, mol, method_name, functional):
        """A fresh, fully configured mf (solvent + SCF settings) for a scan point.

        Scan points used to share a shallow copy of the job's mf, whose grids
        and solvent objects reset() mutates in place.
        """
        mf = self._build_mf(mol, method_name, functional)
        solvent_name = self.config.get("solvent", "None (Vacuum)")
        if self._use_solvent(solvent_name):
            mf = self._apply_solvent(mf, solvent_name)
        self._apply_mf_settings(mf)
        return mf

    def _wants_numerical_hessian(self) -> bool:
        return str(self.config.get("hessian", "Analytic")).startswith("Numerical")

    def _numerical_hessian_obj(self, mf, mol, dipoles=None):
        """PySCF's finite-difference Hessian (central differences of analytic
        gradients, 6 N gradient evaluations). Returns the same (natm, natm,
        3, 3) layout as the analytic one, and works wherever gradients do --
        solvent models and functionals without an analytic Hessian included.

        When ``dipoles`` is a list, the dipole moment (a.u.) of every
        displaced geometry is appended to it, in finite_diff's order (atom,
        x, then + before -), so IR intensities come for free.
        """
        try:
            from pyscf.tools import finite_diff
        except ImportError as exc:
            raise RuntimeError(
                "Numerical Hessian needs pyscf.tools.finite_diff; please update PySCF."
            ) from exc
        self._log(
            f"Numerical Hessian: {6 * mol.natm} gradient evaluations "
            "(central finite differences)...\n"
        )
        grid_level = getattr(getattr(mf, "grids", None), "level", None)
        if isinstance(grid_level, int) and grid_level < 3:
            self._log(
                f"WARNING: DFT grid level {grid_level} is coarse for finite "
                "differences; low frequencies may be noisy (level 3 or more "
                "is recommended).\n"
            )
        scan = mf.nuc_grad_method().as_scanner()
        base = getattr(scan, "base", None)
        if base is not None:
            # Never overwrite pyscf.chk with a displaced finite-difference
            # geometry if the calculation is stopped mid-Hessian.
            try:
                base.chkfile = None
            except AttributeError:
                pass
            # Differences of gradients over 1e-3 Bohr amplify SCF noise.
            try:
                if float(getattr(base, "conv_tol", 1e-9)) > 1e-10:
                    base.conv_tol = 1e-10
                tol_g = getattr(base, "conv_tol_grad", None)
                if tol_g is None or float(tol_g) > 1e-6:
                    base.conv_tol_grad = 1e-6
            except (TypeError, ValueError, AttributeError) as exc:
                logger.info("finite-difference SCF tolerance not tightened: %s", exc)
        if dipoles is not None:
            scan_cls = scan.__class__
            log = self._log

            class _DipoleRecorder(scan_cls):
                def __call__(self, mol_or_geom, **kwargs):
                    res = scan_cls.__call__(self, mol_or_geom, **kwargs)
                    try:
                        dipoles.append(
                            np.asarray(
                                self.base.dip_moment(
                                    unit="au", verbose=0, origin=(0.0, 0.0, 0.0)
                                ),
                                dtype=float,
                            )
                        )
                    except Exception as exc:  # noqa: BLE001 -- intensities are optional
                        if not any(d is None for d in dipoles):
                            log(
                                "NOTE: IR intensities could not be computed (dipole "
                                f"of a displaced geometry failed: {exc}).\n"
                            )
                        dipoles.append(None)
                    return res

            scan.__class__ = _DipoleRecorder
        return finite_diff.Hessian(scan)

    @staticmethod
    def _dipole_derivatives_from_fd(dipoles, natm, displacement):
        """(natm, 3, 3) dipole derivatives from the dipoles recorded by
        _numerical_hessian_obj, or None when any is missing."""
        if len(dipoles) != 6 * natm or any(d is None for d in dipoles):
            return None
        d = np.asarray(dipoles, dtype=float).reshape(natm, 3, 2, 3)
        return (d[:, :, 0, :] - d[:, :, 1, :]) / (2.0 * displacement)

    def _gradient(self, mf):
        """Nuclear gradient; without symmetry where PySCF needs that."""
        try:
            return mf.nuc_grad_method().kernel()
        except RuntimeError as exc:
            if not _is_symmetry_error(exc):
                raise
        return self._without_symmetry(mf, mf.mol, "Gradient")[0].nuc_grad_method().kernel()

    def _check_stationary(self, mf):
        """Whether the gradient shows a stationary point: True, False (with a
        warning), or None when there is no gradient to tell."""
        try:
            grad = np.asarray(self._gradient(mf), dtype=float)
            gmax = float(np.abs(grad).max())
        except InterruptedError:
            raise
        except Exception as exc:  # noqa: BLE001 -- an extra check, never fatal
            self._log(
                f"NOTE: the gradient could not be computed ({exc}); it is not known "
                "whether this geometry is a stationary point.\n"
            )
            return None
        self._check_stop()
        if gmax > _STATIONARY_GMAX:
            self._log(
                f"WARNING: largest gradient component is {gmax:.2e} Eh/Bohr "
                f"(threshold {_STATIONARY_GMAX:.1e}): this geometry is not a "
                "stationary point. Frequencies, ZPE and thermochemistry are not "
                "meaningful here; optimise the structure first.\n"
            )
            return False
        self._log(f"Gradient check: max |g| = {gmax:.2e} Eh/Bohr (stationary).\n")
        return True

    def _thermochemistry(self, mf, freq_au):
        """PySCF's thermo() with the symmetry number counted here: PySCF finds
        the point group only of nearly exact structures and fails for Th."""
        from pyscf.hessian import thermo

        pyscf_count = thermo.rotational_symmetry_number
        try:
            sigma = rotational_symmetry_number(mf.mol)
        except (AttributeError, TypeError, ValueError, np.linalg.LinAlgError) as exc:
            logger.warning("symmetry number left to PySCF: %s", exc)
        else:
            self._log(
                f"Rotational symmetry number: {sigma} (equivalent atoms match "
                f"within {_SYMMETRY_TOL} Bohr)\n"
            )
            thermo.rotational_symmetry_number = lambda _mol: sigma
        try:
            return thermo.thermo(
                mf,
                freq_au,
                temperature=float(self.config.get("temperature", 298.15)),
                pressure=float(self.config.get("pressure", 101325)),
            )
        finally:
            thermo.rotational_symmetry_number = pyscf_count

    def _report_imaginary_modes(self, freqs, job_type, stationary=True):
        """Count imaginary modes and say whether that fits the stationary
        point the job was after: a minimum has none, a TS exactly one."""
        imag = [f for f in freqs if f < -_IMAG_NOISE_CM]
        small = [f for f in freqs if -_IMAG_NOISE_CM <= f < 0]
        want_ts = "Transition State" in job_type or "TS Optimization" in job_type
        expected = 1 if want_ts else 0
        kind = "transition state" if want_ts else "minimum"
        listing = ", ".join(f"{f:.1f}i" for f in (-x for x in imag))
        if not stationary:
            reason = (
                "it is not known whether the geometry is stationary"
                if stationary is None
                else "the geometry is not stationary"
            )
            self._log(
                f"Imaginary modes: {len(imag)}"
                + (f" ({listing} cm^-1)" if listing else "")
                + f" -- not a test of a {kind}: {reason}.\n"
            )
        elif len(imag) == expected:
            msg = f"Imaginary modes: {len(imag)} -- consistent with a {kind}"
            if listing:
                msg += f" ({listing} cm^-1)"
            self._log(msg + ".\n")
        else:
            self._log(
                f"WARNING: {len(imag)} imaginary mode(s) "
                f"({listing or 'none'} cm^-1); a {kind} should have "
                f"{expected}. This structure is not the intended stationary "
                "point.\n"
            )
        if small:
            self._log(
                f"Note: {len(small)} small imaginary mode(s) below "
                f"{_IMAG_NOISE_CM:.0f} cm^-1, usually numerical noise "
                "(grid / convergence).\n"
            )
        if imag or small:
            self._log(
                f"Note: ZPE, enthalpy, entropy and G leave out the {len(imag + small)} "
                "imaginary mode(s).\n"
            )
            if small:
                self._log(
                    "A real mode of such a low frequency would lower G by 1 kcal/mol "
                    "or more at room temperature.\n"
                )
        return len(imag)

    @staticmethod
    def _scf_properties(mf):
        """Dipole moment (Debye) and Mulliken charges of a finished SCF, or {}."""
        try:
            if mf.mo_coeff is None:
                return {}
            mol = mf.mol
            # An ion's dipole depends on the origin; PySCF's default (0,0,0)
            # made it depend on where the molecule sat in the editor. Use
            # the centre of mass (no effect for a neutral molecule).
            masses = np.asarray(mol.atom_mass_list(isotope_avg=True), dtype=float)
            origin = masses @ mol.atom_coords() / masses.sum()
            dip = np.asarray(
                mf.dip_moment(unit="Debye", origin=origin, verbose=0), dtype=float
            )
            _, charges = mf.mulliken_pop(verbose=0)
            return {
                "dipole_debye": dip.tolist(),
                "dipole_origin": "center of mass",
                "dipole_total_debye": float(np.linalg.norm(dip)),
                "mulliken_charges": np.asarray(charges, dtype=float).tolist(),
                "atom_symbols": [mol.atom_symbol(i) for i in range(mol.natm)],
            }
        # optional extras: whatever PySCF raises must not lose the job's result
        except Exception as exc:  # noqa: BLE001
            logger.warning("SCF properties unavailable: %s", exc)
            return {}

    def _report_scf_properties(self, props):
        dx, dy, dz = props["dipole_debye"]
        lines = [
            "\n===== SCF Properties =====\n",
            (
                f"Dipole moment (Debye): X={dx:.4f} Y={dy:.4f} Z={dz:.4f}  "
                f"Total={props['dipole_total_debye']:.4f}\n"
            ),
            "Mulliken charges:\n",
        ]
        for i, (sym, q) in enumerate(
            zip(props["atom_symbols"], props["mulliken_charges"])
        ):
            lines.append(f"  {i + 1:>3} {sym:<3} {q:+.4f}\n")
        self._log("".join(lines))
        try:
            with open(
                os.path.join(self.out_dir, "properties.json"), "w", encoding="utf-8"
            ) as fh:
                json.dump(props, fh, indent=2)
        except (OSError, TypeError, ValueError) as exc:
            self._log(f"Warning: Failed to save properties.json: {exc}\n")

    @staticmethod
    def _is_solvent_hessian(h_obj):
        """True when the Hessian object carries the solvent response
        (e.g. pyscf.solvent.hessian.pcm.ddCOSMOHessian)."""
        return any(
            getattr(cls, "__module__", "").startswith("pyscf.solvent")
            for cls in type(h_obj).__mro__
        )

    @staticmethod
    def _homo_lumo_broken_symmetry_dm(mf, dm):
        """45-degree HOMO-LUMO mixing for alpha (+) and beta (-), or None
        when mf does not expose numeric AO/MO matrices or has no virtuals."""
        try:
            get_ovlp = getattr(mf, "get_ovlp", None)
            get_fock = getattr(mf, "get_fock", None)
            eig = getattr(mf, "eig", None)
            make_rdm1 = getattr(mf, "make_rdm1", None)
            if not all(callable(fn) for fn in (get_ovlp, get_fock, eig, make_rdm1)):
                return None
            s1e = get_ovlp()
            if not (
                isinstance(s1e, np.ndarray)
                and s1e.ndim == 2
                and s1e.shape == dm.shape[1:]
                and np.issubdtype(s1e.dtype, np.number)
            ):
                return None
            fock = get_fock(dm=dm)
            fock_arr = np.asarray(fock)
            if (
                fock_arr.ndim != 3
                or fock_arr.shape != dm.shape
                or not np.issubdtype(fock_arr.dtype, np.number)
            ):
                return None
            mo_energy, mo_coeff = eig(fock, s1e)
            c_a = np.asarray(mo_coeff[0], dtype=float)
            c_b = np.asarray(mo_coeff[1], dtype=float)
            if c_a.ndim != 2 or c_b.ndim != 2 or c_a.shape != c_b.shape:
                return None
            nao, nmo = c_a.shape
            if nao != dm.shape[1]:
                return None

            get_occ = getattr(mf, "get_occ", None)
            mo_occ = get_occ(mo_energy, mo_coeff) if callable(get_occ) else None
            occ_a = occ_b = None
            n_occ = 0
            if isinstance(mo_occ, (tuple, list, np.ndarray)):
                occ_arr = np.asarray(mo_occ)
                if (
                    occ_arr.ndim == 2
                    and occ_arr.shape == (2, nmo)
                    and np.issubdtype(occ_arr.dtype, np.number)
                ):
                    occ_a = np.asarray(occ_arr[0], dtype=float)
                    occ_b = np.asarray(occ_arr[1], dtype=float)
                    n_occ = int(np.count_nonzero(occ_a > 0.5))
            if occ_a is None:
                nelec = getattr(getattr(mf, "mol", None), "nelec", None)
                if not (isinstance(nelec, (tuple, list)) and len(nelec) == 2):
                    return None
                n_occ = int(nelec[0])
                occ_a = np.zeros(nmo, dtype=float)
                occ_b = np.zeros(nmo, dtype=float)
                occ_a[:n_occ] = 1.0
                occ_b[: int(nelec[1])] = 1.0

            if not (0 < n_occ < nmo):
                return None

            homo, lumo = n_occ - 1, n_occ
            c_a = c_a.copy()
            c_b = c_b.copy()
            h_a, l_a = c_a[:, homo].copy(), c_a[:, lumo].copy()
            h_b, l_b = c_b[:, homo].copy(), c_b[:, lumo].copy()
            if float(h_a @ s1e @ h_b) < 0.0:
                h_b = -h_b
            if float(l_a @ s1e @ l_b) < 0.0:
                l_b = -l_b
            inv_sqrt2 = 1.0 / math.sqrt(2.0)
            c_a[:, homo] = (h_a + l_a) * inv_sqrt2
            c_a[:, lumo] = (h_a - l_a) * inv_sqrt2
            c_b[:, homo] = (h_b - l_b) * inv_sqrt2
            c_b[:, lumo] = (h_b + l_b) * inv_sqrt2

            dm_mix = np.asarray(make_rdm1((c_a, c_b), (occ_a, occ_b)), dtype=float)
            if dm_mix.shape != dm.shape or not np.all(np.isfinite(dm_mix)):
                return None
            if np.abs(dm_mix[0] - dm_mix[1]).max() <= 1e-8:
                return None
            return dm_mix
        except Exception as exc:  # noqa: BLE001 -- fall back to atom-block drain
            logger.debug("HOMO-LUMO broken-symmetry guess unavailable: %s", exc)
            return None

    def _broken_symmetry_guess(self, mf, mol):
        """A spin-asymmetric initial density matrix for unrestricted SCF.

        A spin-restricted guess makes UHF/UKS relax straight back onto the
        RHF/RKS solution, which is the wrong answer for a singlet diradical or
        an antiferromagnetically coupled pair. Prefer 45-degree HOMO-LUMO
        orbital mixing (works even when atom 0 sits on a symmetry plane, e.g.
        O3, and preserves Sz = 0); fall back to draining beta density on a
        non-center atom (or atom 0) when MO mixing is unavailable.
        """
        dm = np.array(mf.get_init_guess(key="minao"), copy=True)
        if dm.ndim != 3 or dm.shape[0] != 2:
            raise ValueError("initial guess is not spin-resolved")

        dm_mix = self._homo_lumo_broken_symmetry_dm(mf, dm)
        if dm_mix is not None:
            return dm_mix

        slices = mol.aoslice_by_atom()
        target_idx = 0
        try:
            coords = np.asarray(mol.atom_coords(), dtype=float)
            if coords.ndim == 2 and coords.shape == (len(slices), 3) and len(slices) > 1:
                radii = np.linalg.norm(coords - coords.mean(axis=0), axis=1)
                if float(radii.max()) > 1e-6:
                    for idx in np.argsort(-radii):
                        if slices[int(idx)][3] > slices[int(idx)][2]:
                            target_idx = int(idx)
                            break
        except (AttributeError, TypeError, ValueError):
            target_idx = 0

        ao_start, ao_end = slices[target_idx][2:4]
        if ao_end <= ao_start:
            raise ValueError("first atom contributes no basis functions")

        dm[1][ao_start:ao_end, ao_start:ao_end] = 0.0
        return dm

    def _dispersion(self):
        """PySCF `disp` keyword for the chosen correction, or None."""
        return _DISPERSION.get(str(self.config.get("dispersion", "None")))

    def _build_mf(self, mol, method_name, functional):
        """Create a mean-field object for the given mol, method, and functional."""
        grid_level = self.config.get("grid_level", 3)
        if method_name == "RHF":
            mf = scf.RHF(mol)
        elif method_name == "UHF":
            mf = scf.UHF(mol)
        elif method_name == "ROHF":
            mf = scf.ROHF(mol)
        elif method_name == "RKS":
            mf = dft.RKS(mol)
        elif method_name == "UKS":
            mf = dft.UKS(mol)
        elif method_name == "ROKS":
            mf = dft.ROKS(mol)
        else:
            raise ValueError(f"Unknown method: {method_name}")
        if "KS" in method_name:
            mf.xc = resolve_xc(functional)
            try:
                mf.grids.level = grid_level
                if grid_level >= 4:
                    mf.grids.prune = False
            except AttributeError as _e:
                logger.warning("grid settings not applied: %s", _e)
        # Set at construction: PySCF caches the dispersion object on the mf.
        disp = self._dispersion()
        if disp:
            mf.disp = disp
        return mf

    def _check_dispersion_setup(self, method_name, functional, mol=None):
        """An error message when the dispersion choice cannot run, else None.

        With mol, the correction is evaluated once on a throw-away mf: many
        functional / damping pairs (M06 with D3(BJ), M11, LDA, r2SCAN with
        D3(zero), ...) have no parameters and otherwise fail mid-job.
        """
        if not self._dispersion():
            return None
        if "KS" in method_name and str(functional).lower().endswith("-v"):
            return (
                f"{functional} already contains VV10 dispersion; "
                "set Dispersion to None."
            )
        try:
            import pyscf.dispersion  # noqa: F401
        except ImportError:
            return (
                "Dispersion corrections need the pyscf-dispersion package "
                "(pip install pyscf-dispersion)."
            )
        if mol is not None:
            try:
                get_disp = getattr(
                    self._build_mf(mol, method_name, functional), "get_dispersion", None
                )
                if get_disp is not None:  # older PySCF: no pre-check
                    get_disp()
            except (RuntimeError, NotImplementedError, KeyError, ValueError) as exc:
                name = functional if "KS" in method_name else "HF"
                return (
                    f"No {self.config.get('dispersion')} parameters for {name} "
                    f"({exc}). Choose another dispersion correction or None."
                )
        return None

    # ------------------------------------------------------------------
    # Job driver
    # ------------------------------------------------------------------

    def run(self):
        if pyscf is None:
            self.error_signal.emit("PySCF is not installed in the python environment.")
            return

        try:
            self.out_dir = self._make_job_dir()
            log_file = os.path.join(self.out_dir, "pyscf.out")
            # Stays "running" in the folder if the process dies.
            self._write_job_status("running")
            try:
                with redirected_output(self, log_file) as stream:
                    self._run_job(stream)
            finally:
                if self._job_status == "running":
                    self._write_job_status(
                        "stopped" if self._stop_requested else "failed"
                    )
        except Exception as e:  # noqa: BLE001 -- thread boundary: report, never raise
            if not self._stop_requested:
                self.error_signal.emit(str(e) + "\n" + traceback.format_exc())

    def _write_job_status(self, status, **extra):
        """Record in the job folder how the job ended: the checkpoint of an
        unfinished optimization holds one of its intermediate geometries."""
        self._job_status = status
        path = os.path.join(self.out_dir, _JOB_STATUS_FILE)
        try:
            with open(path + ".tmp", "w", encoding="utf-8") as fh:
                json.dump({"status": status, **extra}, fh)
            os.replace(path + ".tmp", path)
        except OSError as exc:
            logger.warning("job status %r not written to %s: %s", status, path, exc)

    def _make_job_dir(self):
        """A fresh job_<n> directory under the configured output root."""
        root_dir = self.config.get("out_dir") or os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "output"
        )
        os.makedirs(root_dir, exist_ok=True)
        n = 1
        while True:
            out_dir = os.path.join(root_dir, f"job_{n}")
            try:
                os.mkdir(out_dir)
                return out_dir
            except FileExistsError:
                n += 1

    def _run_job(self, stream):
        n_threads = self.config.get("threads", 0)
        if n_threads > 0:
            pyscf.lib.num_threads(n_threads)
        elif _DEFAULT_THREADS > 0:
            pyscf.lib.num_threads(_DEFAULT_THREADS)

        built = self._build_molecule(stream)
        if built is None:
            return
        mol, clean_atom_str = built

        try:
            self._log(f"PySCF running with {pyscf.lib.num_threads()} OpenMP threads.\n")
        except Exception as _e:  # noqa: BLE001 -- informational only
            logger.warning("thread count unavailable: %s", _e)

        method_name = self._resolve_method()
        functional = self.config.get("functional", "b3lyp")
        # The scans rebuild mf per point and must use the same (possibly
        # open-shell-switched) method as the rest of the job.
        self._method_name = method_name

        disp_error = self._check_dispersion_setup(method_name, functional, mol)
        if disp_error:
            self.error_signal.emit(disp_error)
            return
        if self._dispersion():
            self._log(f"Dispersion correction: {self.config.get('dispersion')}\n")

        solvent = self.config.get("solvent", "None (Vacuum)")
        use_solvent = self._use_solvent(solvent)
        eps_value = self._resolve_solvent_eps(solvent) if use_solvent else 0.0
        if use_solvent:
            self._log(f"Solvent Model: ddCOSMO ({solvent}) eps={eps_value}\n")

        self._write_input_script(
            clean_atom_str, method_name, functional, mol, n_threads, eps_value
        )

        chk_path = os.path.join(self.out_dir, "pyscf.chk")
        mf = self._new_job_mf(mol, method_name, functional, chk_path)

        from pyscf import lib

        # Process-wide: put back afterwards so the host's own PySCF use (or
        # another plugin) does not lose its timing output.
        saved_timer_level = lib.logger.TIMER_LEVEL
        lib.logger.TIMER_LEVEL = 0

        job_type = self.config.get("job_type", "Energy")
        try:
            if "Scan" in job_type:
                self._run_scan_job(mol, mf, job_type)
                return

            results = {}
            if "Optimization" in job_type:
                self._run_scf(mf, mol, method_name)
                mol = self._optimize(mf, job_type, method_name, results)
                if mol is None:
                    return
                # The optimizers drive a scanner copy and leave `mf` at the
                # starting geometry: the properties SCF needs a fresh mf.
                mf = self._new_job_mf(mol, method_name, functional, chk_path)

                self._run_final_scf(mf, mol, method_name)
            elif any(k in job_type for k in ("Energy", "Frequency", "TDDFT")):
                self._run_scf(mf, mol, method_name)
            if "Frequency" in job_type:
                self._run_frequency(mf, mol, job_type, method_name, results)
            if "TDDFT" in job_type:
                self._run_tddft(mf, method_name, stream, results)

            self._finish(mf, chk_path, results)

        except Exception as e:  # noqa: BLE001 -- thread boundary: report, never raise
            traceback.print_exc()
            # A user stop has already disconnected the signals; an
            # InterruptedError dialog would be wrong.
            if not self._stop_requested:
                self.error_signal.emit(str(e))
            else:
                logger.info("Calculation stopped by user: %s", e)
        finally:
            lib.logger.TIMER_LEVEL = saved_timer_level

    def _build_molecule(self, stream):
        """(mol, header-stripped atom block), or None after reporting."""
        # PySCF's atom= takes raw atom lines, not an XYZ file's header.
        lines = self.xyz_str.strip().split("\n")
        if len(lines) > 2 and lines[0].strip().isdigit():
            clean_atom_str = "\n".join(lines[2:])
        else:
            clean_atom_str = self.xyz_str.strip()
        basis = self.config.get("basis", "sto-3g")
        ecp = ecp_for_basis(basis)
        symmetry = self._use_point_group_symmetry()
        try:
            mol = gto.M(
                atom=clean_atom_str,
                basis=basis,
                charge=self.config.get("charge", 0),
                spin=self._parse_spin_2s(),
                verbose=4,
                output=None,
                max_memory=self.config.get("memory", 4000),
                # Point-group symmetry. PySCF keeps the input frame, so
                # cubes and modes still line up with the editor geometry.
                symmetry=symmetry,
                **({"ecp": ecp} if ecp else {}),
            )
            mol.stdout = stream
            mol.verbose = 4
            # gto.M() already calls build() on a real PySCF Mole (_built is True);
            # avoid building twice and duplicating the input dump in pyscf.out.
            if getattr(mol, "_built", False) is not True:
                mol.build()
        except (RuntimeError, ValueError) as e_mol:
            # e.g. a charge / multiplicity that the electron count forbids
            self.error_signal.emit(
                f"Molecule Build Failed: {e_mol}\nCheck Charge and Multiplicity settings."
            )
            return None
        if ecp:
            with_ecp = sorted(mol._ecp) if getattr(mol, "_ecp", None) else []
            self._log(
                f"Effective core potential: {ecp} "
                f"({', '.join(with_ecp) if with_ecp else 'no element here needs one'})\n"
            )
        if mol.symmetry:
            self._log(f"Point-group symmetry: {mol.topgroup} (using {mol.groupname})\n")
        self._apply_isotopes(mol, announce=True)
        return mol, clean_atom_str

    def _isotope_nucprop(self, natm):
        """PySCF nucprop ({1-based atom: {"mass": amu}}) from the config's
        "isotope_masses" ({0-based atom index: amu})."""
        raw = self.config.get("isotope_masses") or {}
        nucprop = {}
        for key, mass in dict(raw).items():
            try:
                idx, mass = int(key), float(mass)
            except (TypeError, ValueError):
                continue
            if 0 <= idx < natm and mass > 0:
                nucprop[idx + 1] = {"mass": mass}
        return nucprop

    def _apply_isotopes(self, mol, announce=False):
        """Isotope masses on mol (frequencies, thermochemistry)."""
        try:
            nucprop = self._isotope_nucprop(int(mol.natm))
        except (TypeError, ValueError, AttributeError):
            return mol
        if not nucprop:
            return mol
        mol.nucprop = {
            **dict(getattr(mol, "nucprop", None) or {}),
            **with_all_masses(mol, nucprop),
        }
        if announce:
            self._log(
                "Isotope masses: "
                + ", ".join(
                    f"{mol.atom_symbol(i - 1)}{i} {p['mass']:.4f}"
                    for i, p in sorted(nucprop.items())
                )
                + "\n"
            )
        return mol

    def _wants_broken_symmetry(self, method_name):
        """Break-symmetry guess applies: closed-shell-count UHF/UKS, asked for."""
        return (
            bool(self.config.get("break_symmetry", True))
            and method_name in ("UHF", "UKS")
            and self._parse_spin_2s() == 0
        )

    def _use_point_group_symmetry(self):
        """Point-group symmetry, unless it would undo a broken-symmetry guess.

        A symmetry-adapted UHF/UKS cannot hold the spatially asymmetric guess
        and falls straight back onto the restricted solution.
        """
        if not self.config.get("symmetry", False):
            return False
        if self._wants_broken_symmetry(self.config.get("method", "RHF")):
            self._log(
                "Point-group symmetry turned off: it would undo the "
                "broken-symmetry initial guess.\n"
            )
            return False
        return True

    def _resolve_method(self):
        """The configured method, switched to UHF/UKS for an open shell."""
        method_name = self.config.get("method", "RHF")
        if self._parse_spin_2s() != 0:
            if method_name == "RHF":
                self._log("Switching to UHF due to spin != 0.\n")
                return "UHF"
            if method_name == "RKS":
                self._log("Switching to UKS due to spin != 0.\n")
                return "UKS"
        return method_name

    def _new_job_mf(self, mol, method_name, functional, chk_path):
        """The job's mean-field object: solvent, SCF settings, checkpoint.
        Every job type starts from it (the optimizer included)."""
        mf = self._new_step_mf(mol, method_name, functional)
        mf.chkfile = chk_path
        return mf

    def _write_input_script(
        self, clean_atom_str, method_name, functional, mol, n_threads, eps_value
    ):
        """pyscf_input.py: a standalone script that reproduces the SCF."""
        cfg = self.config
        job_type = cfg.get("job_type", "")
        spin_2s = self._parse_spin_2s()
        solvent = cfg.get("solvent", "None (Vacuum)")
        header = [
            "# PySCF Input for MoleditPy PySCF Calculator plugin",
            f"# Plugin Version: {cfg.get('plugin_version', '0.0.0')}",
            f"# Job Type: {cfg.get('job_type')}",
            f"# Method: {method_name}",
        ]
        if "KS" in method_name:
            header.append(f"# Functional: {functional}")
        header += [
            f"# Basis: {cfg.get('basis')}",
            f"# Charge: {cfg.get('charge', 0)}",
            f"# Multiplicity: {spin_2s + 1}",
            f"# Threads: {n_threads}",
            f"# Memory: {cfg.get('memory')} MB",
        ]
        if "TDDFT" in job_type:
            header.append(f"# TDN States: {cfg.get('nstates')}")
        header += [
            f"# Max Cycle: {cfg.get('max_cycle')}",
            f"# Conv Tol: {cfg.get('conv_tol')}",
        ]
        if cfg.get("scan_params"):
            header.append("# Scan Parameters:")
            header += [f"#   {k}: {v}" for k, v in cfg["scan_params"].items()]
        if self._use_solvent(solvent):
            header.append(f"# Solvent: {solvent} (eps={eps_value})")

        body = self._input_script_body(
            clean_atom_str, method_name, functional, mol, n_threads, eps_value
        )
        with open(
            os.path.join(self.out_dir, "pyscf_input.py"), "w", encoding="utf-8"
        ) as f:
            header = [line.replace("\r", "\\r").replace("\n", "\\n") for line in header]
            f.write("\n".join(header + body) + "\n")

    def _input_script_body(
        self, clean_atom_str, method_name, functional, mol, n_threads, eps_value
    ):
        """Lines of a standalone script that reproduces the whole job:
        the SCF setup, then the optimization, frequencies/thermochemistry,
        TDDFT or scan that the plugin ran, with the same settings."""
        cfg = self.config
        job_type = str(cfg.get("job_type", ""))
        basis = cfg.get("basis", "sto-3g")
        ecp = ecp_for_basis(basis)
        solvent = cfg.get("solvent", "None (Vacuum)")
        use_solvent = self._use_solvent(solvent)
        try:
            conv_tol = float(cfg.get("conv_tol", "1e-9"))
        except (TypeError, ValueError):
            logger.warning("conv_tol %r is not a number", cfg.get("conv_tol"))
            conv_tol = None
        is_ks = "KS" in method_name
        nucprop = self._isotope_nucprop(int(getattr(mol, "natm", 0) or 0))
        if nucprop:
            nucprop = with_all_masses(mol, nucprop)

        b = [
            "",
            "import numpy as np",
            (
                "from pyscf import dft, gto, lib, scf, solvent"
                if use_solvent
                else "from pyscf import dft, gto, lib, scf"
            ),
            *([f"lib.num_threads({int(n_threads)})"] if n_threads > 0 else []),
            "",
            f"ATOMS = {clean_atom_str!r}",
            "",
            "",
            "def make_mol(atoms, symmetry=" + repr(bool(getattr(mol, "symmetry", False))) + "):",
            "    mol = gto.M(",
            "        atom=atoms,",
            f"        basis={basis!r},",
            *([f"        ecp={ecp!r},"] if ecp else []),
            f"        charge={cfg.get('charge', 0)},",
            f"        spin={self._parse_spin_2s()},",
            f"        max_memory={cfg.get('memory', 4000)},",
            "        symmetry=symmetry,",
            "        verbose=4,",
            "    )",
            *([f"    mol.nucprop = {nucprop!r}  # isotope masses"] if nucprop else []),
            "    return mol",
            "",
            "",
            "def make_mf(mol):",
        ]
        if is_ks:
            grid_level = cfg.get("grid_level", 3)
            b += [
                f"    mf = dft.{method_name}(mol)",
                f"    mf.xc = {resolve_xc(functional)!r}",
                f"    mf.grids.level = {grid_level}",
            ]
            if grid_level >= 4:
                b.append("    mf.grids.prune = False")
        else:
            b.append(f"    mf = scf.{method_name}(mol)")
        if self._dispersion():
            b.append(f"    mf.disp = {self._dispersion()!r}")
        if use_solvent:
            b += [
                "    mf = mf.ddCOSMO()",
                f"    mf.with_solvent.eps = {eps_value}  # {solvent}",
            ]
            eps_optical = self._solvent_eps_optical(solvent)
            if eps_optical is not None:
                b.append(
                    f"    mf.with_solvent.eps_optical = {eps_optical:.6f}  # n^2, for TDDFT"
                )
        b.append(f"    mf.max_cycle = {cfg.get('max_cycle', 100)}")
        if conv_tol is not None:
            b.append(f"    mf.conv_tol = {conv_tol}")
        b += ["    return mf", "", ""]
        if self._wants_broken_symmetry(method_name):
            b += [
                "def broken_symmetry_guess(mf):",
                "    # broken-symmetry guess: 45-deg HOMO-LUMO mixing (fallback: atom drain)",
                "    dm0 = np.array(mf.get_init_guess(key='minao'), copy=True)",
                "    s1e = mf.get_ovlp()",
                "    fock = mf.get_fock(dm=dm0)",
                "    mo_energy, mo_coeff = mf.eig(fock, s1e)",
                "    mo_occ = mf.get_occ(mo_energy, mo_coeff)",
                "    n_occ = int(np.count_nonzero(np.asarray(mo_occ[0]) > 0.5))",
                "    nmo = mo_coeff[0].shape[1]",
                "    if 0 < n_occ < nmo:",
                "        c_a, c_b = mo_coeff[0].copy(), mo_coeff[1].copy()",
                "        h_a, l_a = c_a[:, n_occ - 1].copy(), c_a[:, n_occ].copy()",
                "        h_b, l_b = c_b[:, n_occ - 1].copy(), c_b[:, n_occ].copy()",
                "        if float(h_a @ s1e @ h_b) < 0:",
                "            h_b = -h_b",
                "        if float(l_a @ s1e @ l_b) < 0:",
                "            l_b = -l_b",
                "        c_a[:, n_occ - 1] = (h_a + l_a) / np.sqrt(2.0)",
                "        c_a[:, n_occ] = (h_a - l_a) / np.sqrt(2.0)",
                "        c_b[:, n_occ - 1] = (h_b - l_b) / np.sqrt(2.0)",
                "        c_b[:, n_occ] = (h_b + l_b) / np.sqrt(2.0)",
                "        return mf.make_rdm1((c_a, c_b), mo_occ)",
                "    a0, a1 = mf.mol.aoslice_by_atom()[0][2:4]",
                "    dm0[1, a0:a1, a0:a1] = 0.0",
                "    return dm0",
                "",
                "",
            ]
        b.append("def run_scf(mf, dm0=None):")
        if self._wants_broken_symmetry(method_name):
            b += [
                "    if dm0 is None:",
                "        dm0 = broken_symmetry_guess(mf)",
            ]
        b += [
            "    mf.kernel(dm0=dm0)",
            "    if not mf.converged:",
            "        print('WARNING: SCF did not converge')",
            "    return mf",
            "",
            "",
            *(
                self._input_script_scan_scf(method_name)
                if "Scan" in job_type and cfg.get("scan_params")
                else []
            ),
            "mol = make_mol(ATOMS)",
            "mf = make_mf(mol)",
        ]

        scan = cfg.get("scan_params") or {}
        if "Scan" in job_type and scan:
            b += self._input_script_scan(job_type, scan)
            return b

        b.append("run_scf(mf)")
        if "Optimization" in job_type:
            is_ts = "Transition State" in job_type or "TS Optimization" in job_type
            run_opt = (
                "converged, mol = optimize("
                f"mf, callback=last_step.update{', transition=True' if is_ts else ''})"
            )
            b += [
                "",
                "# Geometry optimization (geomeTRIC)",
                "from pyscf.geomopt.geometric_solver import kernel as optimize",
                "last_step = {}",
                *(
                    [
                        "from pyscf.lib.exceptions import PointGroupSymmetryError",
                        "try:",
                        f"    {run_opt}",
                        "except PointGroupSymmetryError:",
                        "    # PySCF's gradients do not take every point group",
                        "    mol = mol.copy()",
                        "    mol.symmetry = False",
                        "    mol.build(False, False)",
                        "    mf = run_scf(make_mf(mol), dm0=np.asarray(mf.make_rdm1()))",
                        f"    {run_opt}",
                    ]
                    if _has_symmetry(mol)
                    else [run_opt]
                ),
                "print('Optimization converged:', converged)",
                "print(mol.tostring(format='xyz'))",
                "mf = make_mf(mol)",
                "# stay on the SCF solution that was optimized",
                "dm_opt = last_step['g_scanner'].base.make_rdm1() if last_step.get('g_scanner') is not None else None",
                "e_opt = last_step.get('energy')",
                "run_scf(mf, dm0=dm_opt)",
                (
                    f"if e_opt is not None and (not mf.converged or "
                    f"abs(mf.e_tot - e_opt) > {_SAME_STATE_KS if is_ks else _SAME_STATE_HF}):"
                ),
                "    mf.mo_coeff = mf.mo_occ = None",
                "    run_scf(mf)",
            ]
        if "Frequency" in job_type:
            b += self._input_script_frequency(
                mol,
                solvated=use_solvent,
                numerical=self._wants_numerical_hessian(),
                temperature=float(cfg.get("temperature", 298.15)),
                pressure=float(cfg.get("pressure", 101325)),
            )
        if "TDDFT" in job_type:
            b += [
                "",
                "# TDDFT / TDHF",
                "from pyscf import tdscf",
                f"td = tdscf.{'TDDFT' if is_ks else 'TDHF'}(mf)",
                f"td.nstates = {cfg.get('nstates', 10)}",
                "td.verbose = 4",
                "td.kernel()",
            ]
        return b

    def _input_script_scan_scf(self, method_name):
        """The script's scan_point_scf(), which does what _scan_point_scf does."""
        b = [
            "def scan_point_scf(mf, dm):",
            "    run_scf(mf, dm0=dm)",
        ]
        if self._wants_broken_symmetry(method_name):
            b += [
                "    if dm is None:",
                "        return mf",
                "    dm_sym = np.asarray(mf.make_rdm1())",
                "    if abs(dm_sym[0] - dm_sym[1]).max() > 1e-4:",
                "        return mf  # already broken: follow it",
                "    # The seed keeps the restricted solution: try the broken-symmetry",
                "    # guess as well and keep the lower one.",
                "    e_sym, conv_sym = mf.e_tot, mf.converged",
                "    run_scf(mf)",
                "    if mf.converged and (not conv_sym or mf.e_tot < e_sym - 1e-6):",
                "        return mf",
                "    run_scf(mf, dm0=dm_sym)",
                "    mf.converged = mf.converged and conv_sym",
            ]
        return b + ["    return mf", "", ""]

    @staticmethod
    def _input_script_frequency(mol, solvated, numerical, temperature, pressure):
        """Script lines for frequencies and thermochemistry, with the plugin's
        treatment of linear molecules, isotopes and the symmetry number."""
        b = ["", "# Frequencies and thermochemistry", "from pyscf.hessian import thermo"]
        if numerical:
            b.append("from pyscf.tools import finite_diff")
            if _has_symmetry(mol):
                b += [
                    "# without symmetry, which would undo a linear molecule's displacements",
                    "mol = mol.copy()",
                    "mol.symmetry = False",
                    "mol.build(False, False)",
                    "mf = run_scf(make_mf(mol), dm0=np.asarray(mf.make_rdm1()))",
                ]
            b += [
                "mf.conv_tol = min(mf.conv_tol, 1e-10)",
                "mf.conv_tol_grad = min(getattr(mf, 'conv_tol_grad', None) or 1e-5, 1e-6)",
                "hessian = finite_diff.Hessian(mf.nuc_grad_method()).kernel()",
            ]
        elif solvated:
            b += [
                "h_obj = mf.Hessian()",
                "if not any(c.__module__.startswith('pyscf.solvent') for c in type(h_obj).__mro__):",
                "    raise SystemExit('Frequencies skipped: no analytic Hessian with this solvent')",
                "try:",
                "    hessian = h_obj.kernel()",
                "except Exception as exc:  # as in the plugin: never vacuum frequencies instead",
                "    raise SystemExit(",
                "        'Frequencies skipped: the analytic Hessian does not work with this '",
                "        f'solvent model ({exc}); use a numerical one'",
                "    )",
            ]
        else:
            b.append("hessian = mf.Hessian().kernel()")
        b += [
            "",
            "",
            "def linear_rotor(mol):",
            "    # A linear molecule is rarely straight to PySCF's tolerance, and then",
            "    # loses a bending mode: put its atoms on the axis for this analysis.",
            "    coords = mol.atom_coords()",
            "    center = coords.mean(axis=0)",
            "    axis = np.linalg.svd(coords - center)[2][0]",
            "    straight = center + np.outer((coords - center) @ axis, axis)",
            "    off = np.linalg.norm(coords - straight, axis=1).max()",
            f"    if len(coords) < 3 or off > {_LINEAR_TOL} or off < 1e-9:",
            "        return mol",
            "    return mol.set_geom_(straight, unit='Bohr', symmetry=False, inplace=False)",
            "",
            "",
            "rotor = linear_rotor(mol)",
            "freq = thermo.harmonic_analysis(rotor, hessian)",
            "print('Frequencies (cm-1):', freq['freq_wavenumber'])",
        ]
        return b + [
            "",
            "",
            f"_SYMMETRY_TOL = {_SYMMETRY_TOL}  # Bohr",
            "",
            "",
            *_SYMMETRY_NUMBER_SOURCE.rstrip().split("\n"),
            "",
            "",
            "# PySCF finds the point group only of nearly exact structures",
            "thermo.rotational_symmetry_number = rotational_symmetry_number",
            "mf_rotor = mf.copy()",
            "mf_rotor.mol = rotor",
            "td = thermo.thermo(",
            "    mf_rotor,",
            "    freq['freq_au'],",
            f"    temperature={temperature},",
            f"    pressure={pressure},",
            ")",
            "thermo.dump_thermo(mol, td)",
        ]

    def _input_script_scan(self, job_type, scan):
        """Script lines for a rigid (RDKit-driven) or relaxed (geomeTRIC
        constraint) scan, the way the plugin runs them."""
        stype = scan.get("type", "Dist")
        atoms = [int(a) for a in scan.get("atoms", [])]
        start, end = float(scan.get("start", 0.0)), float(scan.get("end", 0.0))
        steps = int(scan.get("steps", 2))
        b = [
            "",
            (
                f"# {stype} scan over atoms {[a + 1 for a in atoms]} (1-based), "
                f"{steps} points from {start} to {end}"
            ),
            f"SCAN_ATOMS = {atoms!r}  # 0-based",
            f"SCAN_VALUES = np.linspace({start!r}, {end!r}, {steps})",
            "energies = []",
        ]
        if "Relaxed" in job_type:
            g_type = {"Angle": "angle", "Dihedral": "dihedral"}.get(stype, "distance")
            if stype == "Angle":
                measure_lines = [
                    "    coords_ang = mol_opt.atom_coords(unit='Ang')",
                    "    v1 = coords_ang[SCAN_ATOMS[0]] - coords_ang[SCAN_ATOMS[1]]",
                    "    v2 = coords_ang[SCAN_ATOMS[2]] - coords_ang[SCAN_ATOMS[1]]",
                    "    denom = float(np.linalg.norm(v1) * np.linalg.norm(v2))",
                    "    actual_val = float(np.degrees(np.arccos(np.clip(np.dot(v1, v2) / denom, -1.0, 1.0)))) if denom > 1e-12 else float(val)",
                ]
            elif stype == "Dihedral":
                measure_lines = [
                    "    coords_ang = mol_opt.atom_coords(unit='Ang')",
                    "    p0, p1, p2, p3 = (coords_ang[a] for a in SCAN_ATOMS)",
                    "    b0, b1, b2 = p0 - p1, p2 - p1, p3 - p2",
                    "    b1_norm = float(np.linalg.norm(b1))",
                    "    if b1_norm > 1e-12:",
                    "        b1_u = b1 / b1_norm",
                    "        v = b0 - np.dot(b0, b1_u) * b1_u",
                    "        w = b2 - np.dot(b2, b1_u) * b1_u",
                    "        measured = float(np.degrees(np.arctan2(np.dot(np.cross(b1_u, v), w), np.dot(v, w))))",
                    "        actual_val = float(val) + ((measured - float(val) + 180.0) % 360.0 - 180.0)",
                    "    else:",
                    "        actual_val = float(val)",
                ]
            else:
                measure_lines = [
                    "    coords_ang = mol_opt.atom_coords(unit='Ang')",
                    "    actual_val = float(np.linalg.norm(coords_ang[SCAN_ATOMS[0]] - coords_ang[SCAN_ATOMS[1]]))",
                ]
            b += [
                "from pyscf.geomopt.geometric_solver import kernel as optimize",
                "run_scf(mf)",
                "dm = mf.make_rdm1() if mf.converged else None",
                "mol = make_mol(ATOMS, symmetry=False)",
                "for i, val in enumerate(SCAN_VALUES):",
                "    with open(f'constraints_step_{i}.txt', 'w') as fh:",
                (
                    f"        fh.write('$set\\n{g_type} ' + ' '.join(str(a + 1) for a in SCAN_ATOMS)"
                    " + f' {val:.6f}\\n')"
                ),
                "    mf = make_mf(mol)",
                "    scan_point_scf(mf, dm)",
                "    last_step = {}",
                "    converged, mol_opt = optimize(",
                "        mf, constraints=f'constraints_step_{i}.txt', callback=last_step.update",
                "    )",
                "    mf = make_mf(mol_opt)",
                "    # stay on the SCF solution that was optimized",
                "    dm_opt = last_step['g_scanner'].base.make_rdm1() if last_step.get('g_scanner') is not None else dm",
                "    scan_point_scf(mf, dm_opt)",
                "    dm = mf.make_rdm1() if converged and mf.converged else dm",
                "    mol = mol_opt",
                *measure_lines,
                "    energies.append((actual_val, mf.e_tot, converged and mf.converged))",
            ]
        else:
            setter = {
                "Angle": "rdMolTransforms.SetAngleDeg(conf, *SCAN_ATOMS, float(val))",
                "Dihedral": "rdMolTransforms.SetDihedralDeg(conf, *SCAN_ATOMS, float(val))",
            }.get(stype, "rdMolTransforms.SetBondLength(conf, *SCAN_ATOMS, float(val))")
            b += [
                "from rdkit import Chem",
                "from rdkit.Chem import rdDetermineBonds, rdMolTransforms",
                "",
                "rd = Chem.RWMol(Chem.MolFromXYZBlock(",
                "    f'{mol.natm}\\n\\n' + mol.tostring(format='xyz').split('\\n', 2)[2]",
                "))",
                "rdDetermineBonds.DetermineConnectivity(rd)",
                "for a, b in zip(SCAN_ATOMS, SCAN_ATOMS[1:]):  # bonds the scan moves along",
                "    if rd.GetBondBetweenAtoms(a, b) is None:",
                "        rd.AddBond(a, b, Chem.BondType.SINGLE)",
                "rd.UpdatePropertyCache(strict=False)",
                "Chem.GetSymmSSSR(rd)",
                "conf = rd.GetConformer()",
                "start_positions = [conf.GetAtomPosition(k) for k in range(rd.GetNumAtoms())]",
                "dm = None",
                "for val in SCAN_VALUES:",
                "    for k, pos in enumerate(start_positions):",
                "        conf.SetAtomPosition(k, pos)",
                f"    {setter}",
                "    atoms = [(a.GetSymbol(), tuple(conf.GetAtomPosition(a.GetIdx())))",
                "             for a in rd.GetAtoms()]",
                "    mf = make_mf(make_mol(atoms, symmetry=False))",
                "    scan_point_scf(mf, dm)",
                "    dm = mf.make_rdm1() if mf.converged else dm",
                "    energies.append((val, mf.e_tot, mf.converged))",
            ]
        b += [
            "",
            "print('Scan results (value, energy in Hartree):')",
            "for val, e, ok in energies:",
            "    print(f'{val:12.4f} {e:18.10f} {\"\" if ok else \"NOT CONVERGED\"}')",
        ]
        return b

    def _run_scan_job(self, mol, mf, job_type):
        scan_params = self.config.get("scan_params")
        if not scan_params:
            self.error_signal.emit("Scan parameters missing.")
            return
        self._validate_scan_params(scan_params, mol.natm)
        results = {}
        if "Rigid" in job_type:
            self.run_rigid_scan(mol, mf, scan_params, results)
        elif "Relaxed" in job_type:
            self.run_relaxed_scan(mol, mf, scan_params, results)

        results["out_dir"] = self.out_dir
        # What was scanned, so the profile plot can label its axis (also
        # after a reload).
        results["scan_type"] = scan_params.get("type", "Coordinate")
        try:
            with open(
                os.path.join(self.out_dir, "scan_info.json"), "w", encoding="utf-8"
            ) as fh:
                json.dump(scan_params, fh, indent=2)
        except OSError as e_info:
            logger.warning("scan_info.json not written: %s", e_info)

        if not self._stop_requested:
            # Points that failed or were dropped are otherwise only in the log.
            # Before the signals: the viewer reads it when it opens the scan.
            scan_results = results.get("scan_results") or []
            done = len(scan_results) >= int(scan_params["steps"])
            all_converged = bool(scan_results) and all(
                r.get("converged", False) for r in scan_results
            )
            self._write_job_status(
                "completed" if done else "incomplete",
                all_converged=all_converged,
            )
            self.result_signal.emit(results)
            self.finished_signal.emit()

    @staticmethod
    def _validate_scan_params(params, natm):
        from .utils import validate_scan_params

        validate_scan_params(params, natm)

    def _optimize(self, mf, job_type, method_name, results):
        """Optimise (TS or minimum): the optimised mol, or None after reporting."""
        try:
            return self._run_optimizer(mf, job_type, method_name, results)
        except RuntimeError as exc:
            if not _is_symmetry_error(exc):
                raise
            logger.info("optimization with point-group symmetry failed: %s", exc)
        # PySCF's gradients take only D2h and its subgroups or a linear group.
        mf_c1, _ = self._without_symmetry(mf, mf.mol, "Optimization")
        mf_c1.chkfile = mf.chkfile
        return self._run_optimizer(mf_c1, job_type, method_name, results)

    def _run_optimizer(self, mf, job_type, method_name, results):
        """One optimizer run for _optimize."""
        is_ts = "Transition State" in job_type or "TS Optimization" in job_type
        kind = "Transition State Optimization" if is_ts else "Geometry Optimization"
        self._log(f"Starting {kind} using {method_name}...\n")
        last_step, on_step = self._step_recorder()
        try:
            # kernel(), not optimize(): optimize() drops the convergence flag
            # and returns the last geometry when maxsteps runs out.
            from pyscf.geomopt.geometric_solver import kernel as optimize

            self._check_stop()
            opt_conv, mol_eq = optimize(
                mf, callback=on_step, **({"transition": True} if is_ts else {})
            )
            header = (
                "Generated by PySCF TS Optimization"
                if is_ts
                else "Generated by PySCF Optimization"
            )
        except ImportError:
            if is_ts:
                self.error_signal.emit(
                    "Transition State optimization REQUIRES 'geometric' library. Please install it (pip install geometric)."
                )
                return None
            self._log(
                "\nWARNING: geometric-lib not found. Trying internal optimizer (Berny)...\n"
            )
            try:
                from pyscf.geomopt.berny_solver import kernel as optimize_berny

                opt_conv, mol_eq = optimize_berny(mf, callback=on_step)
                header = "Generated by PySCF Optimization (Berny)"
            except ImportError:
                self.error_signal.emit(
                    "Neither 'geometric' nor 'berny' optimizer found. Please install 'geometric' (pip install geometric)."
                )
                return None

        self._check_stop()
        self._opt_state = self._last_scf_state(last_step)
        opt_conv = bool(opt_conv)
        results["opt_converged"] = opt_conv
        if not opt_conv:
            header += " (NOT CONVERGED)"
            self._log(
                f"\nWARNING: {kind} did NOT converge (step limit reached). "
                "The final geometry is not a stationary point; energies, "
                "frequencies and thermochemistry at it are not reliable.\n"
            )
        mol_eq = self._align_to_start(mol_eq, getattr(mf, "mol", None))
        if self._opt_state is not None and self._alignment_rotated():
            # Kabsch alignment rotated mol_eq out of the optimizer's AO frame,
            # so dm_opt is misaligned; keep e_opt for state verification only.
            self._opt_state = (None, self._opt_state[1])
        self._apply_isotopes(mol_eq)
        coords = mol_eq.atom_coords(unit="Ang")
        xyz_lines = [f"{mol_eq.natm}", header]
        for i, c in enumerate(coords):
            xyz_lines.append(
                f"{_atom_symbol(mol_eq, i)} {c[0]:.6f} {c[1]:.6f} {c[2]:.6f}"
            )
        results["optimized_xyz"] = "\n".join(xyz_lines)
        return mol_eq

    def _step_recorder(self):
        """(dict, optimizer callback that keeps the last scanner and energy in it)."""
        last_step = {}

        def on_step(envs=None):
            if isinstance(envs, dict):
                last_step.update(
                    {k: envs[k] for k in ("g_scanner", "energy") if k in envs}
                )
            self._check_stop()

        return last_step, on_step

    @staticmethod
    def _last_scf_state(last_step):
        """(density matrix, energy) of the optimizer's last step, or None."""
        base = getattr(last_step.get("g_scanner"), "base", None)
        try:
            energy = float(last_step["energy"])
            return np.asarray(base.make_rdm1(), dtype=float), energy
        except (AttributeError, KeyError, TypeError, ValueError) as exc:
            logger.warning("no SCF state from the optimizer's last step: %s", exc)
            return None

    def _run_final_scf(self, mf, mol, method_name):
        """The SCF at the optimized geometry, on the solution the optimizer
        followed: a fresh guess can converge to another one, for which the
        geometry is not a stationary point."""
        self._final_scf_matched_opt = True
        state = getattr(self, "_opt_state", None)
        if state is None:
            self._run_scf(mf, mol, method_name)
            return
        dm_opt, e_opt = state
        tol = _SAME_STATE_KS if "KS" in method_name else _SAME_STATE_HF
        if dm_opt is not None:
            self._run_scf(mf, mol, method_name, dm0=dm_opt)
            conv_seeded = bool(getattr(mf, "converged", True))
            e_seeded = mf.e_tot
            if conv_seeded and abs(e_seeded - e_opt) <= tol:
                return
            # A frame turned far from the optimizer's makes dm_opt a poor guess.
            mf.mo_coeff = mf.mo_occ = None  # else PySCF restarts from them
            self._run_scf(mf, mol, method_name, force=True)
            conv_fresh = bool(getattr(mf, "converged", True))
            if conv_fresh and abs(mf.e_tot - e_opt) <= tol:
                return
            # Never revert from a converged fresh SCF to an unconverged seeded SCF.
            should_revert = (conv_seeded and not conv_fresh) or (
                conv_seeded == conv_fresh
                and _closer_energy(e_seeded, mf.e_tot, e_opt)
            )
            if should_revert:
                self._run_scf(mf, mol, method_name, dm0=dm_opt, force=True)
        else:
            # Alignment rotated mol_eq out of the optimizer's frame: run fresh
            # (or broken-symmetry) SCF instead of seeding misaligned dm_opt.
            self._run_scf(mf, mol, method_name)
            if bool(getattr(mf, "converged", True)) and abs(mf.e_tot - e_opt) <= tol:
                return
        self._final_scf_matched_opt = False
        self._log(
            f"WARNING: the SCF at the optimized geometry ({mf.e_tot:.6f} Eh) did not "
            f"return to the solution that was optimized ({e_opt:.6f} Eh). The energy, "
            "orbitals and frequencies belong to another electronic state than the "
            "geometry.\n"
        )

    def _alignment_rotated(self, tol=1e-2):
        """True when the most recent _align_to_start applied a non-trivial rotation."""
        rot = getattr(self, "_last_align_rot", None)
        if rot is None:
            return False
        return float(np.linalg.norm(np.asarray(rot, dtype=float) - np.eye(3))) > tol

    def _align_to_start(self, mol_eq, mol_start):
        """mol_eq rigidly moved onto the starting geometry. Optimizers may
        translate/rotate the structure (with point-group symmetry geomeTRIC
        does), which would shift the molecule in the editor and misplace
        cubes against it; internal coordinates and energies are unchanged."""
        self._last_align_rot = np.eye(3)
        if mol_start is None:
            return mol_eq
        try:
            start = np.asarray(mol_start.atom_coords(), dtype=float)
            final = np.asarray(mol_eq.atom_coords(), dtype=float)
            if (
                start.ndim != 2
                or start.shape[1:] != (3,)
                or start.shape != final.shape
                or len(final) < 2
            ):
                return mol_eq
            aligned, rot = _kabsch_transform(final, start)
            if np.abs(aligned - final).max() < 1e-8:
                return mol_eq
            self._last_align_rot = rot
            return mol_eq.set_geom_(aligned, unit="Bohr", inplace=False)
        except (ValueError, TypeError, AttributeError, np.linalg.LinAlgError) as exc:
            logger.info("optimized structure not aligned: %s", exc)
            return mol_eq

    def _run_scf(self, mf, mol, method_name, dm0=None, force=False):
        """The job's SCF (skipped if already run), broken-symmetry guess
        for a closed-shell UHF/UKS when asked, convergence warning."""
        self._check_stop()
        if mf.e_tot and not force:
            return
        self._log(f"Running partial energy calculation using {method_name}...\n")
        # Only a spin-restricted guess needs breaking. With 2S > 0 the alpha
        # and beta occupations already differ.
        if dm0 is None and self._wants_broken_symmetry(method_name):
            try:
                dm0 = self._broken_symmetry_guess(mf, mol)
            except Exception as e:  # noqa: BLE001 -- fall back to the standard guess
                self._log(
                    f"WARNING: Symmetry breaking failed ({e}). Proceeding with standard initial guess.\n"
                )
                mf.kernel()
            else:
                self._log("Applying symmetry-broken initial guess...\n")
                mf.kernel(dm0=dm0)
        elif dm0 is not None:
            mf.kernel(dm0=dm0)
        else:
            mf.kernel()
        self._check_stop()

        # Energy / Optimization jobs used to report an unconverged SCF
        # energy without a word.
        if not getattr(mf, "converged", True):
            self._log(
                f"WARNING: SCF did not converge within {mf.max_cycle} cycles; "
                "the energy and orbitals are not reliable.\n"
            )

    def _scan_point_scf(self, mf, mol, method_name, dm_prev):
        """SCF of one scan point, seeded from the previous point.

        A seed density with alpha == beta keeps a UHF/UKS singlet on the
        restricted solution for the whole profile (a dissociation scan never
        breaks symmetry past the Coulson-Fischer point). While the profile is
        still spin-symmetric and break-symmetry is on, the broken-symmetry
        guess is tried too and the lower solution kept.
        """
        self._run_scf(mf, mol, method_name, dm0=dm_prev, force=True)
        if dm_prev is None or not self._wants_broken_symmetry(method_name):
            return
        try:
            dm_sym = np.asarray(mf.make_rdm1())
            if dm_sym.ndim != 3 or np.abs(dm_sym[0] - dm_sym[1]).max() > 1e-4:
                return  # already broken: follow it
            e_sym, conv_sym = mf.e_tot, bool(getattr(mf, "converged", True))
            dm_bs = self._broken_symmetry_guess(mf, mol)
        except InterruptedError:
            raise
        except Exception as exc:  # noqa: BLE001 -- keep the seeded solution
            logger.info("broken-symmetry retry skipped: %s", exc)
            return
        mf.kernel(dm0=dm_bs)
        self._check_stop()
        if getattr(mf, "converged", True) and (not conv_sym or mf.e_tot < e_sym - 1e-6):
            self._log(
                "broken-symmetry solution converged; following it. "
                if not conv_sym
                else "broken-symmetry solution is lower; following it. "
            )
            return
        mf.kernel(dm0=dm_sym)  # back to the symmetric solution
        self._check_stop()
        if not conv_sym:
            mf.converged = False

    def _relaxed_point_scf(
        self, mf, mol, method_name, dm_prev, opt_state, warn_mismatch=True
    ):
        """SCF at a relaxed scan point, on the solution its optimizer followed
        (see _run_final_scf); a lower broken-symmetry one is still taken.

        Returns True when the final SCF converged on the optimizer's state
        (or when no optimizer state was recorded)."""
        if opt_state is None:
            self._scan_point_scf(mf, mol, method_name, dm_prev)
            return bool(getattr(mf, "converged", True))
        dm_opt, e_opt = opt_state
        tol = _SAME_STATE_KS if "KS" in method_name else _SAME_STATE_HF

        first_seed = dm_opt if dm_opt is not None else dm_prev
        self._scan_point_scf(mf, mol, method_name, first_seed)
        e_best = mf.e_tot
        conv_best = bool(getattr(mf, "converged", True))
        best_seed = first_seed
        last_is_best = True

        if not conv_best or e_best > e_opt + tol:
            if dm_opt is not None and dm_prev is not None:
                self._scan_point_scf(mf, mol, method_name, dm_prev)
                e_alt = mf.e_tot
                conv_alt = bool(getattr(mf, "converged", True))
                better = (conv_alt and not conv_best) or (
                    conv_alt == conv_best and _closer_energy(e_alt, e_best, e_opt)
                )
                if better:
                    e_best, conv_best, best_seed = e_alt, conv_alt, dm_prev
                    last_is_best = True
                else:
                    last_is_best = False

            # Fresh-guess fallback if still unconverged (or rotated & dm_prev missed).
            if first_seed is not None and (
                not conv_best or (dm_opt is None and e_best > e_opt + tol)
            ):
                mf.mo_coeff = mf.mo_occ = None
                self._scan_point_scf(mf, mol, method_name, None)
                e_fresh = mf.e_tot
                conv_fresh = bool(getattr(mf, "converged", True))
                better = (conv_fresh and not conv_best) or (
                    conv_fresh == conv_best and _closer_energy(e_fresh, e_best, e_opt)
                )
                if better:
                    e_best, conv_best, best_seed = e_fresh, conv_fresh, None
                    last_is_best = True
                else:
                    last_is_best = False

            if not last_is_best:
                self._scan_point_scf(mf, mol, method_name, best_seed)

        matched = bool(getattr(mf, "converged", True)) and abs(mf.e_tot - e_opt) <= tol
        if not matched and warn_mismatch:
            self._log(
                f"  WARNING: the final SCF ({mf.e_tot:.6f} Eh) is on another solution "
                f"than the optimization of this point ({e_opt:.6f} Eh); the geometry "
                "was not relaxed for it.\n"
            )
        return matched

    def _hessian(self, mf, mol):
        """Analytic or (by choice) finite-difference Hessian. Raises
        _FrequencySkipped when a solvated job has no usable solvent Hessian.

        Also sets self._dip_deriv: Cartesian dipole derivatives for the IR
        intensities, or None when they are not available."""
        self._check_stop()
        self._dip_deriv = None
        if self._wants_numerical_hessian():
            dipoles = []
            mf_fd, mol_fd = self._without_symmetry(mf, mol)
            orig_chk = getattr(mf_fd, "chkfile", None)
            try:
                h_fd = self._numerical_hessian_obj(mf_fd, mol_fd, dipoles=dipoles)
                hess = h_fd.kernel()
            finally:
                if orig_chk is not None and getattr(mf_fd, "chkfile", None) is None:
                    with contextlib.suppress(AttributeError):
                        mf_fd.chkfile = orig_chk
            self._dip_deriv = self._dipole_derivatives_from_fd(
                dipoles, mol.natm, float(getattr(h_fd, "displacement", 1e-3))
            )
            return hess
        h_obj = mf.Hessian()
        if not (self._use_solvent() or hasattr(mf, "with_solvent")):
            hess = h_obj.kernel()
            self._check_stop()
            self._dip_deriv = self._analytic_dipole_derivatives(mf)
            return hess
        # Only a Hessian carrying the solvent response is acceptable --
        # never vacuum frequencies for a solvated structure. PySCF 2.14 has
        # one for PCM, but its ddCOSMO class fails inside kernel(), so it is
        # tried and a failure becomes a clean skip.
        if self._is_solvent_hessian(h_obj):
            try:
                hess = h_obj.kernel()
            except Exception as e_sh:  # noqa: BLE001 -- any failure means "unavailable"
                logger.info("analytic solvent Hessian failed: %s", e_sh)
            else:
                # The vacuum orbital response is wrong in a solvent; only
                # the finite-difference route gives solvated intensities.
                self._log(
                    "NOTE: IR intensities in a solvent need 'Hessian: "
                    "Numerical'; only frequencies are reported.\n"
                )
                return hess
        self._log(
            "NOTE: Frequency analysis is skipped: no working analytic Hessian "
            "for this solvent model in this PySCF. Choose 'Hessian: Numerical' "
            "to compute it by finite differences.\n"
        )
        raise _FrequencySkipped("Frequency Analysis Skipped (Solvent Not Supported)")

    def _without_symmetry(self, mf, mol, what="Finite differences"):
        """(mf, mol), or for a point-group symmetry job both without symmetry.

        PySCF still finds a linear molecule linear when a finite difference
        moves an atom 1e-3 Bohr off the axis, and then projects away the very
        gradient that the step was for: the bending modes came out as ~0."""
        if not _has_symmetry(mol):
            return mf, mol
        self._log(f"{what}: running without point-group symmetry.\n")
        mol_c1 = mol.copy()
        mol_c1.symmetry = False
        mol_c1.build(False, False)
        method_name = self._method_name
        mf_c1 = self._new_step_mf(
            mol_c1, method_name, self.config.get("functional", "b3lyp")
        )
        self._run_scf(mf_c1, mol_c1, method_name, dm0=np.asarray(mf.make_rdm1()))
        return mf_c1, mol_c1

    def _analytic_dipole_derivatives(self, mf):
        """dipole_derivatives(mf), or None (logged) when it cannot be done,
        e.g. for ROHF/ROKS, which have no CPHF response here."""
        name = type(mf).__name__
        if "ROHF" in name or "ROKS" in name:
            self._log(
                "NOTE: IR intensities are not available for restricted "
                "open-shell (ROHF/ROKS) references.\n"
            )
            return None
        try:
            return dipole_derivatives(mf)
        except InterruptedError:
            raise
        except Exception as exc:  # noqa: BLE001 -- intensities are optional
            logger.info("dipole derivatives failed: %s", exc)
            self._log(f"NOTE: IR intensities could not be computed ({exc}).\n")
            return None

    def _run_frequency(self, mf, mol, job_type, method_name, results):
        self._log(f"Starting Frequency Analysis using {method_name}...\n")
        if not mf.e_tot:
            self._log("Running SCF for Frequency Analysis...\n")
            mf.kernel()
        if not mf.converged:
            self._log(
                "WARNING: SCF did not converge before Frequency Analysis. Results may be inaccurate.\n"
            )

        # Only a converged optimisation whose final SCF stayed on the same
        # electronic state guarantees a stationary point.
        stationary = True
        if not (
            results.get("opt_converged") is True
            and bool(getattr(mf, "converged", True))
            and getattr(self, "_final_scf_matched_opt", True) is True
        ):
            stationary = self._check_stationary(mf)

        self._log("Calculating Hessian...\n")
        try:
            hessian = self._hessian(mf, mol)
            self._check_stop()

            from pyscf.hessian import thermo

            self._log("Performing Harmonic Analysis...\n")
            rotor, off_axis = linear_rotor(mol)
            rotor_mf = mf
            if rotor is not mol:
                self._log(
                    f"Linear molecule (atoms within {off_axis:.1e} Bohr of its axis): "
                    "analysed as a linear rotor with 3N-5 vibrations.\n"
                )
                rotor_mf = copy.copy(mf)
                rotor_mf.mol = rotor
            freq_res = thermo.harmonic_analysis(rotor, hessian)

            self._log("Calculating Thermodynamic Properties...\n")
            t_data = self._thermochemistry(rotor_mf, freq_res["freq_au"])

            # Imaginary frequencies come back complex: store them as negative
            freqs = []
            raw = freq_res["freq_wavenumber"]
            for f in raw.tolist() if hasattr(raw, "tolist") else raw:
                if isinstance(f, complex):
                    freqs.append(-abs(f.imag) if f.imag != 0 else f.real)
                else:
                    freqs.append(float(f))

            intensities = None
            dip_deriv = getattr(self, "_dip_deriv", None)
            if dip_deriv is not None:
                try:
                    intensities = ir_intensities(dip_deriv, freq_res["norm_mode"])
                except (ValueError, TypeError) as e_ir:
                    self._log(f"NOTE: IR intensities could not be computed ({e_ir}).\n")
            results["freq_data"] = {
                "freqs": freqs,
                "modes": freq_res["norm_mode"].tolist(),
                "intensities": _as_list(intensities)
                if intensities is not None
                else None,
                "n_imaginary": self._report_imaginary_modes(
                    freqs, job_type, stationary
                ),
                "stationary": stationary,
                # The geometry the modes belong to (Angstrom), so the
                # animation does not run them on a different structure.
                "coords_angstrom": np.asarray(
                    mol.atom_coords(unit="Ang"), dtype=float
                ).tolist(),
                "symbols": [mol.atom_pure_symbol(i) for i in range(mol.natm)],
            }
            self._log("Frequency Analysis Completed.\n")
            if t_data:
                results["thermo_data"] = _json_safe(t_data)

            freq_json_path = os.path.join(self.out_dir, "freq_analysis.json")
            save_data = {
                k: results[k] for k in ("freq_data", "thermo_data") if k in results
            }
            try:
                with open(freq_json_path, "w", encoding="utf-8") as f:
                    json.dump(_json_safe(save_data), f, indent=2)
                self._log(f"Frequency data saved to: {freq_json_path}\n")
            except (OSError, TypeError, ValueError) as e_save:
                self._log(f"Warning: Failed to save frequency JSON: {e_save}\n")

        except _FrequencySkipped as e_skip:
            self._log(f"Note: {e_skip}\n")
            self._report_no_frequencies(
                "Frequency analysis skipped: this PySCF has no working analytic "
                "Hessian for the solvent model.\nChoose 'Hessian: Numerical' and rerun."
            )
        except InterruptedError:
            raise
        except Exception as e_freq:  # noqa: BLE001 -- a failed Hessian must not lose the SCF result
            self._log(
                f"Frequency analysis failed: {e_freq}\n{traceback.format_exc()}\n"
            )
            message = f"Frequency analysis failed: {e_freq}"
            if not self._wants_numerical_hessian() and isinstance(
                e_freq, (NotImplementedError, AttributeError)
            ):
                hint = (
                    "No analytic Hessian for this method; "
                    "choose 'Hessian: Numerical' and rerun."
                )
                self._log(f"HINT: {hint}\n")
                message += f"\n{hint}"
            self._report_no_frequencies(message)

    def _report_no_frequencies(self, message):
        """Tell the user, as for TDDFT: the log alone read as a finished job."""
        self.error_signal.emit(
            f"{message}\n\nNo frequencies or thermochemistry were computed. The "
            "other results (energy, orbitals, structure) are kept and shown."
        )

    def _run_tddft(self, mf, method_name, stream, results):
        self._log("Starting TDDFT Calculation...\n")
        if not mf.e_tot:
            self._log("Running SCF for TDDFT...\n")
            self._run_scf(mf, mf.mol, method_name)
        if not mf.converged:
            self._log(
                "WARNING: SCF did not converge before TDDFT. Results may be inaccurate.\n"
            )

        try:
            from pyscf import tdscf

            # TDDFT for KS references (RKS/UKS/ROKS), TDHF for HF ones
            td_obj = tdscf.TDDFT(mf) if "KS" in method_name else tdscf.TDHF(mf)
            nstates = int(self.config.get("nstates", 10))
            td_obj.nstates = nstates
            td_obj.verbose = 4
            td_obj.stdout = stream

            self._log(f"Calculating {nstates} Excited States...\n")
            td_obj.kernel()
            self._check_stop()

            # PySCF's default for a closed-shell reference is singlets only.
            # An unrestricted / restricted open-shell one gives states of any
            # spin, and PySCF reports no <S^2> for them.
            singlets = method_name in ("RHF", "RKS") and (
                getattr(td_obj, "singlet", True) is not False
            )
            tddft_list = self._tddft_rows(td_obj, mf.e_tot, 1 if singlets else None)
            sanitized_tddft = _json_safe(tddft_list)
            self._save_tddft(sanitized_tddft)
            results["tddft_data"] = sanitized_tddft
        except InterruptedError:
            raise
        except Exception as e_td:  # noqa: BLE001 -- a failed TDDFT must not lose the SCF result
            self._log(f"TDDFT calculation failed: {e_td}\n{traceback.format_exc()}\n")
            # Tell the user (the ground-state results are still emitted by
            # _finish); a log line alone read as a successful TDDFT job.
            self.error_signal.emit(
                f"TDDFT calculation failed: {e_td}\n\n"
                "No excited states were computed. The ground-state (SCF) "
                "results are kept and shown."
            )

    _TDDFT_HEADER = (
        f"{'State':<6} {'Energy (eV)':<12} {'Wavelen (nm)':<12} {'Osc. Str.':<10}"
    )
    # Below this an excitation energy is zero within the accuracy of the
    # roots: a degenerate (e.g. OH 2Pi) or unstable ground state, not a
    # physical excitation, and its "wavelength" (0.01 eV -> 1e5 nm) is noise.
    _TDDFT_NEAR_ZERO_EV = 0.05

    @staticmethod
    def _tddft_converged_flags(td_conv, n):
        """Per-state convergence flags (True when PySCF gives none)."""
        if td_conv is None:
            return [True] * n
        try:
            arr = np.atleast_1d(np.asarray(td_conv, dtype=bool)).ravel()
        except (TypeError, ValueError):
            return [True] * n
        if arr.size == n:
            return [bool(x) for x in arr]
        if arr.size == 1:
            return [bool(arr[0])] * n
        return [True] * n

    def _tddft_rows(self, td_obj, e_ground, multiplicity=None):
        """Per-state rows (logged as a table): eV, nm, oscillator strength.
        multiplicity: that of all the states, or None when it is not known."""
        energies_exc = _as_list(td_obj.e_tot)
        if isinstance(energies_exc, (int, float, complex, np.number)):
            energies_exc = [energies_exc]
        try:
            oscs = _as_list(td_obj.oscillator_strength())
            if isinstance(oscs, (int, float, complex, np.number)):
                oscs = [oscs]
        except Exception as exc:  # noqa: BLE001 -- oscillator strengths are optional
            # None, not 0.0: that would read as a dark state
            self._log(f"WARNING: oscillator strengths could not be computed ({exc}).\n")
            oscs = [None] * len(energies_exc)

        # td.e holds the excitation energies directly; fall back to
        # differencing total energies only without it.
        exc_au = getattr(td_obj, "e", None)
        if isinstance(exc_au, (int, float, complex, np.number)) or (
            isinstance(exc_au, np.ndarray) and exc_au.ndim == 0
        ):
            exc_au = [exc_au.item() if hasattr(exc_au, "item") else exc_au]
        elif exc_au is None or np.ndim(exc_au) != 1:
            exc_au = [e - e_ground for e in energies_exc]

        def _exc_to_float(val):
            if val is None:
                return float("nan")
            if isinstance(val, (complex, np.complexfloating)):
                if (
                    abs(val.imag) > 1e-12
                    or not math.isfinite(val.real)
                    or not math.isfinite(val.imag)
                ):
                    return float("nan")
                return float(val.real)
            try:
                return float(val)
            except (TypeError, ValueError):
                return float("nan")

        exc_au = [_exc_to_float(x) for x in exc_au]

        conv = self._tddft_converged_flags(
            getattr(td_obj, "converged", None), len(energies_exc)
        )
        if not all(conv):
            bad = ", ".join(str(i + 1) for i, c in enumerate(conv) if not c)
            self._log(
                "WARNING: not all excited states converged "
                f"(unconverged: {bad}); treat the affected states with caution.\n"
            )

        self._log("\n===== TDDFT Results =====\n")
        self._log(self._TDDFT_HEADER + "\n" + "-" * 45 + "\n")
        rows = []
        n_near_zero = 0
        n_negative = 0
        n_unstable = 0
        for i, e_exc_tot in enumerate(energies_exc):
            exc_ev = exc_au[i] * _HARTREE_TO_EV
            # A zero, near-zero, negative, or non-finite/complex excitation
            # energy has no meaningful wavelength: the ground state is
            # degenerate or unstable (see _TDDFT_NEAR_ZERO_EV).
            if not math.isfinite(exc_ev):
                exc_nm = None
                nm_txt = f"{'n/a':<12}"
                ev_txt = f"{'n/a':<12}"
                n_unstable += 1
            elif exc_ev > self._TDDFT_NEAR_ZERO_EV:
                exc_nm = _HC_EV_NM / exc_ev
                nm_txt = f"{exc_nm:<12.2f}"
                ev_txt = f"{exc_ev:<12.4f}"
            else:
                exc_nm = None
                nm_txt = f"{'n/a':<12}"
                ev_txt = f"{exc_ev:<12.4f}"
                if exc_ev < -self._TDDFT_NEAR_ZERO_EV:
                    n_negative += 1
                else:
                    n_near_zero += 1
            raw_osc = oscs[i] if i < len(oscs) else None
            if raw_osc is None or not math.isfinite(exc_ev) or exc_ev <= 0:
                osc = None
            else:
                osc_f = _exc_to_float(raw_osc)
                osc = osc_f if math.isfinite(osc_f) else None
            osc_txt = (
                f"{osc:<10.4f}"
                if isinstance(osc, (int, float))
                and not isinstance(osc, bool)
                and math.isfinite(osc)
                else f"{'n/a':<10}"
            )
            mark = "" if conv[i] else "  (not converged)"
            self._log(f"{i + 1:<6} {ev_txt} {nm_txt} {osc_txt}{mark}\n")
            e_tot_f = _exc_to_float(e_exc_tot)
            rows.append(
                {
                    "state": i + 1,
                    "energy_total": e_tot_f if math.isfinite(e_tot_f) else None,
                    "excitation_energy_ev": exc_ev,
                    "wavelength_nm": exc_nm,
                    "oscillator_strength": osc,
                    "converged": conv[i],
                    "multiplicity": multiplicity,
                }
            )
        self._log("-" * 45 + "\n")
        self._log(tddft_spin_note(rows) + "\n")
        if n_near_zero:
            self._log(
                f"WARNING: {n_near_zero} state"
                f"{' has' if n_near_zero == 1 else 's have'} a zero or near-zero "
                f"excitation energy (|E| <= {self._TDDFT_NEAR_ZERO_EV} eV): "
                "degenerate or unstable ground state; not a physical "
                "excitation.\n"
            )
        if n_negative or n_unstable:
            n_bad = n_negative + n_unstable
            self._log(
                f"WARNING: {n_bad} excitation energ"
                f"{'y is' if n_bad == 1 else 'ies are'} negative or imaginary: the SCF "
                "ground state is unstable (a lower-energy solution exists, "
                "e.g. broken symmetry or another spin state); not a physical "
                "excitation.\n"
            )
        return rows

    def _save_tddft(self, rows):
        """tddft_results.txt (table) and tddft_results.json (for reloading)."""
        res_file = os.path.join(self.out_dir, "tddft_results.txt")
        try:
            with open(res_file, "w", encoding="utf-8") as f:
                f.write(self._TDDFT_HEADER + "\n" + "-" * 45 + "\n")
                for r in rows:
                    ev = r["excitation_energy_ev"]
                    ev_txt = (
                        f"{ev:<12.4f}"
                        if isinstance(ev, (int, float))
                        and not isinstance(ev, bool)
                        and math.isfinite(ev)
                        else f"{'n/a':<12}"
                    )
                    nm = r["wavelength_nm"]
                    nm_txt = (
                        f"{nm:<12.2f}"
                        if isinstance(nm, (int, float))
                        and not isinstance(nm, bool)
                        and math.isfinite(nm)
                        else f"{'n/a':<12}"
                    )
                    osc = r["oscillator_strength"]
                    osc_txt = (
                        f"{osc:<10.4f}"
                        if isinstance(osc, (int, float))
                        and not isinstance(osc, bool)
                        and math.isfinite(osc)
                        else f"{'n/a':<10}"
                    )
                    mark = "" if r.get("converged", True) else "  (not converged)"
                    f.write(f"{r['state']:<6} {ev_txt} {nm_txt} {osc_txt}{mark}\n")
                f.write("-" * 45 + "\n" + tddft_spin_note(rows) + "\n")
            self._log(f"TDDFT results saved to: {res_file}\n")
        except OSError as e_save:
            self._log(f"Warning: Failed to save TDDFT text result: {e_save}\n")

        json_file = os.path.join(self.out_dir, "tddft_results.json")
        try:
            with open(json_file, "w", encoding="utf-8") as f:
                json.dump(_json_safe({"tddft_data": rows}), f, indent=2)
            self._log(f"TDDFT results saved to: {json_file}\n")
        except (OSError, TypeError, ValueError) as e_json:
            self._log(f"Warning: Failed to save TDDFT JSON: {e_json}\n")

    def _dump_reference_chk(self, mf, chk_path):
        """Write the reported SCF back to the checkpoint. A finite-difference
        Hessian runs a scanner that keeps mf.chkfile and leaves the file at
        its last displaced geometry, which reloading then showed."""
        try:
            from pyscf.scf import chkfile

            chkfile.dump_scf(
                mf.mol, chk_path, mf.e_tot, mf.mo_energy, mf.mo_coeff, mf.mo_occ
            )
            # dump_scf drops the ROHF alpha/beta energies tagged on mo_energy
            ab = rohf_alpha_beta_energies(mf.mo_energy)
            if ab is not None:
                from pyscf import lib as _lib

                _lib.chkfile.dump(chk_path, _CHK_MO_ENERGY_AB, np.asarray(ab))
        except Exception as exc:  # noqa: BLE001 -- the in-memory result stands
            logger.warning("checkpoint not rewritten: %s", exc)

    def _finish(self, mf, chk_path, results):
        """SCF properties, MO data and the checkpoint path; emit the result."""
        self._check_stop()
        scf_props = self._scf_properties(mf)
        if scf_props:
            results.update(scf_props)
            self._report_scf_properties(scf_props)

        if mf.mo_energy is None or mf.mo_occ is None:
            self._log("Warning: No MO energy/occupancy data found.\n")
        else:
            self._dump_reference_chk(mf, chk_path)
        # Same classification LoadWorker applies to the checkpoint.
        scf_type, mo_energy, mo_occ = classify_mo_data(mf.mo_energy, mf.mo_occ)
        if scf_type == "ROKS":
            ab = rohf_alpha_beta_energies(mf.mo_energy)
            if ab is not None:
                results["mo_energy_ab"] = ab
        scf_converged = bool(getattr(mf, "converged", True))
        results.update(
            {
                "mo_energy": mo_energy,
                "mo_occ": mo_occ,
                "scf_type": scf_type,
                "scf_converged": scf_converged,
                "chkfile": chk_path,
                "out_dir": self.out_dir,
                "cube_files": [],
            }
        )
        self._log(f"Checkpoint saved to: {chk_path}\n")
        converged = results.get("opt_converged")
        extra_status = {"scf_converged": scf_converged}
        if converged is not None:
            extra_status["opt_converged"] = converged
        self._write_job_status("completed", **extra_status)
        self.result_signal.emit(results)
        self.finished_signal.emit()

    def run_rigid_scan(self, mol, mf, params, results):
        self._log("\n===== Rigid Surface Scan =====\n")

        # Parse Params
        stype = params["type"]
        atoms = [int(a) for a in params["atoms"]]
        start_val = float(params["start"])
        end_val = float(params["end"])
        steps = int(params["steps"])

        # Setup RDKit Mol for Geometry Manipulation (Thread-safe local copy)
        from .utils import mol_from_xyz_block

        rd_mol = mol_from_xyz_block(self.xyz_str)
        if not rd_mol:
            # raise, not emit-and-return: the job must end as a failure
            # instead of going on to emit an empty result and "finished".
            raise RuntimeError("Failed to create RDKit molecule from XYZ for scanning.")

        # Ensure connectivity exists for the scan atoms (needed for Set*Deg/Length)
        rw_mol = Chem.RWMol(rd_mol)

        # 1. Attempt to reconstruct ALL bonds (crucial for group rotation)
        try:
            from rdkit.Chem import rdDetermineBonds

            rdDetermineBonds.DetermineConnectivity(rw_mol)
        except ImportError:
            self._log(
                "Warning: rdDetermineBonds not found. Group rotation might fail.\n"
            )
        except (ValueError, RuntimeError) as e:
            self._log(f"Warning deriving connectivity: {e}\n")

        # 2. Force-add bonds specifically needed for the scan metric
        # (in case DetermineConnectivity missed them due to bond stretching)
        needed_bonds = []
        if stype == "Dist":
            needed_bonds = [(atoms[0], atoms[1])]
        elif stype == "Angle":
            needed_bonds = [(atoms[0], atoms[1]), (atoms[1], atoms[2])]
        elif stype == "Dihedral":
            needed_bonds = [
                (atoms[0], atoms[1]),
                (atoms[1], atoms[2]),
                (atoms[2], atoms[3]),
            ]

        for a1, a2 in needed_bonds:
            if not rw_mol.GetBondBetweenAtoms(a1, a2):
                rw_mol.AddBond(a1, a2, Chem.BondType.SINGLE)

        # Initialize Ring Info (Critical for rdMolTransforms)
        try:
            Chem.SanitizeMol(rw_mol)
        except (ValueError, RuntimeError) as e:
            # If sanitization fails (e.g. valence), try to just compute rings
            self._log(f"Sanitization warning: {e}. Attempting partial update.\n")
            try:
                rw_mol.UpdatePropertyCache(strict=False)
                Chem.GetSymmSSSR(rw_mol)
            except (ValueError, RuntimeError) as _e:
                logger.warning("ring perception failed: %s", _e)

        # Use the explicit connectivity molecule
        rd_mol = rw_mol
        conf = rd_mol.GetConformer()
        start_positions = [
            conf.GetAtomPosition(k) for k in range(rd_mol.GetNumAtoms())
        ]
        on_a_line = _collinear_atoms(start_positions, atoms)

        scan_results = []
        trajectory = []  # List of XYZ strings

        scan_values = np.linspace(start_val, end_val, steps)

        csv_lines = ["Step,Value,Energy,Converged"]

        method_name = getattr(self, "_method_name", self.config.get("method", "RHF"))
        functional = self.config.get("functional", "b3lyp")
        dm_prev = None  # density of the last converged point
        failure = None
        n_not_set = 0  # points whose geometry RDKit refused

        for i, val in enumerate(scan_values):
            # Cooperative stop check — avoids force-kill between steps
            if self._stop_requested:
                self._log(f"Rigid scan stopped by user after {i} step(s).\n")
                break
            self._log(f"Step {i + 1}/{steps}: {stype} = {val:.4f} ... ")

            # 1. Modify Geometry using RDKit
            # Note: RDKit uses Degrees for angles
            # From the start each time: an angle set to 180 cannot be changed again.
            for k, pos in enumerate(start_positions):
                conf.SetAtomPosition(k, pos)
            try:
                if stype == "Dist":
                    rdMolTransforms.SetBondLength(conf, atoms[0], atoms[1], val)
                elif stype == "Angle":
                    rdMolTransforms.SetAngleDeg(conf, atoms[0], atoms[1], atoms[2], val)
                elif stype == "Dihedral":
                    rdMolTransforms.SetDihedralDeg(
                        conf, atoms[0], atoms[1], atoms[2], atoms[3], val
                    )
                if not all(
                    math.isfinite(c)
                    for k in range(rd_mol.GetNumAtoms())
                    for c in _xyz_of(conf.GetAtomPosition(k))
                ):
                    raise ValueError("coordinates are not finite")
            except (ValueError, RuntimeError) as e:  # e.g. a bond inside a ring
                self._log(f"Geometry set failed: {e}\n")
                not_set = f"step {i + 1}: the geometry could not be set"
                if on_a_line:
                    not_set += f", {on_a_line}"
                failure = failure or not_set
                n_not_set += 1
                continue

            # 2. Rebuild PySCF Mol
            # Get new coords
            new_xyz = []
            symbols = [a.GetSymbol() for a in rd_mol.GetAtoms()]
            for idx, atom in enumerate(rd_mol.GetAtoms()):
                pos = conf.GetAtomPosition(idx)
                new_xyz.append(f"{symbols[idx]} {pos.x:.6f} {pos.y:.6f} {pos.z:.6f}")

            xyz_block = f"{mol.natm}\nStep {i + 1}\n" + "\n".join(new_xyz)

            # A stop or a failing point ends the scan; the points so far are
            # still saved below, as in the relaxed scan.
            try:
                mol_step = gto.M(
                    atom="\n".join(new_xyz),
                    basis=mol.basis,
                    ecp=getattr(mol, "ecp", None) or {},
                    charge=mol.charge,
                    spin=mol.spin,
                    verbose=0,
                    max_memory=self.config.get("memory", 4000),
                )

                # Single-point energy on a fresh mf, seeded from the last
                # converged neighbour so the whole profile stays on one SCF
                # solution instead of each point picking its own from minao.
                mf_step = self._new_step_mf(mol_step, method_name, functional)
                mf_step.chkfile = os.path.join(self.out_dir, f"scan_step_{i + 1}.chk")
                mf_step.verbose = 0

                self._scan_point_scf(mf_step, mol_step, method_name, dm_prev)
                e_tot = mf_step.e_tot
            except InterruptedError:
                self._log("stopped.\n")
                break
            except Exception as e:  # noqa: BLE001 -- PySCF can fail in many ways; report and stop the scan
                self._log(f"failed: {e}\n")
                self._log(traceback.format_exc())
                failure = f"step {i + 1} failed: {e}"
                break

            # An unconverged point can sit many kcal/mol off and would
            # otherwise enter the profile looking like a real barrier.
            converged = bool(getattr(mf_step, "converged", True))
            if converged:
                # only a seed for the next point: any failure means "no seed"
                try:
                    dm_prev = mf_step.make_rdm1()
                except Exception as exc:  # noqa: BLE001
                    logger.warning(
                        "rigid scan step %d: no seed density for the next point: %s",
                        i + 1,
                        exc,
                    )
                    dm_prev = None
                self._log(f"E = {e_tot:.6f} Ha\n")
            else:
                self._log(f"E = {e_tot:.6f} Ha  ** SCF NOT CONVERGED **\n")

            trajectory.append(xyz_block)
            scan_results.append(
                {
                    "step": i + 1,
                    "value": val,
                    "energy": e_tot,
                    "converged": converged,
                }
            )
            csv_lines.append(
                f"{i + 1},{val:.6f},{e_tot:.8f},{'yes' if converged else 'NO'}"
            )

            # Keep UI responsive-ish
            QThread.msleep(10)

        if not scan_results and not self._stop_requested:
            if on_a_line and n_not_set:
                raise RuntimeError(
                    f"No scan point could be generated: {on_a_line}. Bend the "
                    "molecule there slightly in the editor first."
                )
            if failure and not n_not_set:
                raise RuntimeError(
                    f"Rigid scan produced no point ({failure}). See the log for details."
                )
            # e.g. a non-bonded distance/angle: the forced scan bond closes a
            # ring and RDKit refuses to move it at every step.
            raise RuntimeError(
                "No scan point could be generated: RDKit cannot set this "
                "coordinate (atoms in a ring, or not bonded). Use a relaxed "
                "scan or choose bonded atoms."
            )
        if failure and scan_results:
            msg = (
                f"Rigid scan incomplete: only {len(scan_results)} of {steps} "
                f"point(s) were computed (last problem: {failure})."
            )
            logger.warning(msg)
            self._log(f"\n*** WARNING: {msg} ***\n")

        # Compile Results
        results["scan_results"] = scan_results
        results["scan_trajectory"] = trajectory  # Should be parsed by viewer

        # Save CSV
        csv_path = os.path.join(self.out_dir, "scan_results.csv")
        with open(csv_path, "w", encoding="utf-8") as f:
            f.write("\n".join(csv_lines))
        self._log(f"Scan results saved to {csv_path}\n")

        # Save Trajectory XYZ
        traj_path = os.path.join(self.out_dir, "scan_trajectory.xyz")
        with open(traj_path, "w", encoding="utf-8") as f:
            f.write("\n".join(trajectory))

    def run_relaxed_scan(self, mol, mf, params, results):
        self._log("\n===== Relaxed Surface Scan (Constrained Optimization) =====\n")

        stype = params["type"]
        atoms = [int(a) for a in params["atoms"]]
        start_val = float(params["start"])
        end_val = float(params["end"])
        steps = int(params["steps"])

        scan_values = np.linspace(start_val, end_val, steps)

        scan_results = []
        trajectory = []
        csv_lines = ["Step,Value,Energy,Converged"]

        # Store method info for reconstruction
        method_name = getattr(self, "_method_name", self.config.get("method", "RHF"))
        functional = self.config.get("functional", "b3lyp")
        basis = self.config.get("basis", "sto-3g")
        charge = self.config.get("charge", 0)

        # Extract spin (2S)
        spin_2s = self._parse_spin_2s()

        # Current geometry as starting point
        current_coords = mol.atom_coords(unit="Ang")
        current_symbols = [_atom_symbol(mol, k) for k in range(mol.natm)]

        # Ensure geometric is available
        try:
            from pyscf.geomopt.geometric_solver import kernel as optimize
        except ImportError:
            # a failure, not an empty scan result (see run_rigid_scan)
            raise RuntimeError(
                "Relaxed scan requires 'geometric' library. Install with: pip install geometric"
            ) from None

        # Ensure initial molecule is converged so we have a good starting checkpoint for Step 0
        if not mf.e_tot:
            self._log("Ensuring initial SCF convergence before scanning...\n")
            self._run_scf(mf, mol, method_name)
        init_conv = bool(getattr(mf, "converged", False))
        dm_prev = mf.make_rdm1() if init_conv else None
        init_chk = getattr(mf, "chkfile", None)
        last_good_chk = (
            init_chk if init_conv and init_chk and os.path.exists(init_chk) else None
        )
        failure = None  # the last point that failed or was dropped, if any

        for i, val in enumerate(scan_values):
            # Cooperative stop check
            if self._stop_requested:
                self._log(f"Relaxed scan stopped by user after {i} step(s).\n")
                break
            self._log(f"\nStep {i + 1}/{steps}: Constrained {stype} = {val:.4f}\n")

            # 1. Create Constraints File for geometric
            # geometric format:
            # $set
            # bond 0 1 1.5
            const_str = "$set\n"

            # Geometric indices are 1-based
            # syntax: type a1 a2 [a3 a4] value
            atom_str = " ".join([str(a + 1) for a in atoms])

            # Type mapping
            g_type = "distance"
            if stype == "Angle":
                g_type = "angle"
            elif stype == "Dihedral":
                g_type = "dihedral"

            # Note: geometric angles are in degrees
            const_str += f"{g_type} {atom_str} {val:.6f}\n"

            const_file = os.path.join(self.out_dir, f"constraints_step_{i}.txt")
            with open(const_file, "w", encoding="utf-8") as f:
                f.write(const_str)

            self._log(f"  Constraint: {g_type} {atom_str} = {val:.6f}\n")

            # 2. Build molecule from current geometry
            try:
                # Create atom string from current coordinates
                atom_str_pyscf = ""
                for sym, coord in zip(current_symbols, current_coords):
                    atom_str_pyscf += (
                        f"{sym} {coord[0]:.6f} {coord[1]:.6f} {coord[2]:.6f}; "
                    )

                # Create new molecule object
                step_mol = gto.M(
                    atom=atom_str_pyscf,
                    basis=basis,
                    ecp=getattr(mol, "ecp", None) or {},
                    charge=charge,
                    spin=spin_2s,
                    verbose=0,
                    max_memory=self.config.get("memory", 4000),
                )

                # 3. Create new mean field object for this step
                step_mf = self._new_step_mf(step_mol, method_name, functional)

                # Set checkpoint
                step_chk = os.path.join(self.out_dir, f"scan_step_{i}.chk")
                step_mf.chkfile = step_chk

                # --- Initialization Strategy: Seed from last converged step ---
                try:
                    if last_good_chk and os.path.exists(last_good_chk):
                        shutil.copyfile(last_good_chk, step_chk)
                        step_mf.init_guess = "chkfile"
                except (OSError, shutil.Error) as e_seed:
                    self._log(f"  Warning: Failed to seed initial guess: {e_seed}\n")
                # --------------------------------------------------------

                self._scan_point_scf(step_mf, step_mol, method_name, dm_prev)
                # kernel(): optimize() would drop the convergence flag of a
                # constrained optimisation that ran out of steps.
                last_step, on_step = self._step_recorder()
                opt_conv, mol_eq = optimize(
                    step_mf, constraints=const_file, callback=on_step
                )
                opt_state = self._last_scf_state(last_step)
                opt_conv = bool(opt_conv)
                # Keep the trajectory in the editor's frame (no drift).
                mol_eq = self._align_to_start(mol_eq, step_mol)
                if opt_state is not None and self._alignment_rotated():
                    opt_state = (None, opt_state[1])
                if not opt_conv:
                    self._log(
                        "  ** CONSTRAINED OPTIMIZATION NOT CONVERGED **: this "
                        "point is not relaxed.\n"
                    )

                # Force an explicit SCF calculation on the final optimized structure
                # to ensure the energy is 100% accurate and matches the mol_eq coordinates.
                self._log("  Calculating final energy for optimized structure...\n")
                step_converged = True
                try:
                    # reset(), not `.mol =`: the DFT grids and the solvent
                    # cavity are only rebuilt for the new geometry by reset().
                    tol = _SAME_STATE_KS if "KS" in method_name else _SAME_STATE_HF
                    step_mf.reset(mol_eq)
                    matched = self._relaxed_point_scf(
                        step_mf,
                        mol_eq,
                        method_name,
                        dm_prev,
                        opt_state,
                        warn_mismatch=False,
                    )
                    # Coulson-Fischer crossing: if final SCF found a converged
                    # lower-energy solution (e.g. broken symmetry), re-optimize
                    # the geometry once on that electronic state.
                    if (
                        opt_state is not None
                        and bool(getattr(step_mf, "converged", True))
                        and step_mf.e_tot < opt_state[1] - tol
                    ):
                        self._log(
                            f"  Lower-energy SCF solution found ({step_mf.e_tot:.6f} vs "
                            f"{opt_state[1]:.6f} Eh); re-optimizing geometry on it...\n"
                        )
                        dm_bs = None
                        try:
                            dm_bs = step_mf.make_rdm1()
                        except Exception:  # noqa: BLE001 -- seed is optional
                            dm_bs = dm_prev
                        last_step2, on_step2 = self._step_recorder()
                        opt_conv, mol_eq = optimize(
                            step_mf, constraints=const_file, callback=on_step2
                        )
                        opt_state = self._last_scf_state(last_step2)
                        opt_conv = bool(opt_conv)
                        mol_eq = self._align_to_start(mol_eq, step_mol)
                        if opt_state is not None and self._alignment_rotated():
                            opt_state = (None, opt_state[1])
                        step_mf.reset(mol_eq)
                        matched = self._relaxed_point_scf(
                            step_mf,
                            mol_eq,
                            method_name,
                            dm_bs if dm_bs is not None else dm_prev,
                            opt_state,
                            warn_mismatch=True,
                        )
                    elif not matched and opt_state is not None:
                        self._log(
                            f"  WARNING: the final SCF ({step_mf.e_tot:.6f} Eh) is on another solution "
                            f"than the optimization of this point ({opt_state[1]:.6f} Eh); the geometry "
                            "was not relaxed for it.\n"
                        )

                    e_tot = step_mf.e_tot
                    self._check_stop()
                    step_converged = (
                        bool(getattr(step_mf, "converged", True))
                        and opt_conv
                        and matched
                    )
                    if step_converged:
                        dm_prev = step_mf.make_rdm1()
                        if os.path.exists(step_chk):
                            last_good_chk = step_chk
                    self._log(f"  ✓ Final optimized energy: {e_tot:.8f} Ha\n")
                # a failed point is reported and dropped, never fatal to the scan
                except InterruptedError:
                    raise
                except Exception as e:  # noqa: BLE001
                    # reset() keeps e_tot from the SCF before the optimisation,
                    # i.e. another geometry and constraint value: never use it.
                    # (Recording 0.0 Ha put a ~76 Hartree spike in the profile.)
                    self._log(
                        f"  ⚠ Final SCF failed ({e}); no usable energy for this "
                        "point, dropping it from the scan.\n"
                    )
                    failure = f"step {i + 1}: final SCF failed ({e})"
                    continue

                # Capture optimized geometry
                current_coords = mol_eq.atom_coords(unit="Ang")
                current_symbols = [_atom_symbol(mol_eq, k) for k in range(mol_eq.natm)]

                # Measure the actual coordinate value from optimized geometry
                # (may differ slightly from target constraint)
                actual_val = val  # Default to target
                try:
                    if stype == "Dist":
                        # Calculate bond length
                        p1 = current_coords[atoms[0]]
                        p2 = current_coords[atoms[1]]
                        actual_val = np.linalg.norm(p1 - p2)
                    elif stype == "Angle":
                        # Calculate angle
                        p1 = current_coords[atoms[0]]
                        p2 = current_coords[atoms[1]]
                        p3 = current_coords[atoms[2]]
                        v1 = p1 - p2
                        v2 = p3 - p2
                        denom = float(np.linalg.norm(v1) * np.linalg.norm(v2))
                        if denom <= 1e-12:
                            raise ValueError("Coincident atoms in angle measurement")
                        cos_angle = float(np.dot(v1, v2)) / denom
                        actual_val = float(
                            np.degrees(np.arccos(np.clip(cos_angle, -1.0, 1.0)))
                        )
                    elif stype == "Dihedral":
                        # Use RDKit to calculate dihedral angle (ensures correct convention)

                        # Create temporary RDKit molecule from current coords
                        temp_mol = Chem.RWMol()
                        for sym in current_symbols:
                            atom = Chem.Atom(sym)
                            temp_mol.AddAtom(atom)

                        # Add conformer with current coordinates
                        conf = Chem.Conformer(len(current_symbols))
                        for atom_idx, coord in enumerate(current_coords):
                            conf.SetAtomPosition(atom_idx, tuple(coord))
                        temp_mol.AddConformer(conf)

                        # Calculate dihedral using RDKit
                        measured = rdMolTransforms.GetDihedralDeg(
                            temp_mol.GetConformer(),
                            atoms[0],
                            atoms[1],
                            atoms[2],
                            atoms[3],
                        )
                        # RDKit reports (-180, 180]; put it on the branch of
                        # the target, or a 180 deg point comes back as -180
                        # and jumps to the other end of the profile.
                        actual_val = _unwrap_angle(measured, val)
                except (IndexError, ValueError, RuntimeError) as e:
                    self._log(f"  Warning: Could not measure actual value: {e}\n")

                if abs(actual_val - val) > 0.01:  # Log if difference is significant
                    self._log(f"  Target: {val:.4f}, Actual: {actual_val:.4f}\n")

                xyz_lines = [
                    f"{len(current_symbols)}",
                    f"Step {i + 1} {stype}={actual_val:.4f} E={e_tot:.6f} Ha",
                ]
                for s, c in zip(current_symbols, current_coords):
                    xyz_lines.append(f"{s} {c[0]:.6f} {c[1]:.6f} {c[2]:.6f}")

                xyz_frame = "\n".join(xyz_lines)
                trajectory.append(xyz_frame)

                if step_converged:
                    self._log(f"  ✓ Converged: E = {e_tot:.8f} Ha\n")
                elif not opt_conv:
                    self._log(f"  ** OPTIMIZATION NOT CONVERGED **: E = {e_tot:.8f} Ha\n")
                else:
                    self._log(f"  ** SCF NOT CONVERGED **: E = {e_tot:.8f} Ha\n")

                scan_results.append(
                    {
                        "step": i + 1,
                        "value": actual_val,  # Use actual measured value
                        "energy": e_tot,
                        "converged": step_converged,
                    }
                )
                csv_lines.append(
                    f"{i + 1},{actual_val:.6f},{e_tot:.8f},"
                    f"{'yes' if step_converged else 'NO'}"
                )

            # geomeTRIC / PySCF can fail in many ways; report and stop the scan
            except InterruptedError:
                break
            except Exception as e:  # noqa: BLE001
                self._log(f"  ✗ Optimization step {i + 1} failed: {e}\n")
                self._log(traceback.format_exc())
                failure = f"step {i + 1} failed: {e}"
                # Break scan on failure
                break

        if not self._stop_requested:
            if not scan_results:
                # Reporting success here opened an empty profile plot.
                raise RuntimeError(
                    "Relaxed scan produced no point"
                    + (f" (last problem: {failure})" if failure else "")
                    + ". See the log for details."
                )
            if len(scan_results) < steps:
                msg = (
                    f"Relaxed scan incomplete: only {len(scan_results)} of "
                    f"{steps} point(s) were computed"
                    + (f" (last problem: {failure})" if failure else "")
                    + "."
                )
                logger.warning(msg)
                self._log(f"\n*** WARNING: {msg} ***\n")

        # Compile Results
        results["scan_results"] = scan_results
        results["scan_trajectory"] = trajectory

        # Save CSV
        csv_path = os.path.join(self.out_dir, "scan_results.csv")
        with open(csv_path, "w", encoding="utf-8") as f:
            f.write("\n".join(csv_lines))
        self._log(f"\nScan results saved to {csv_path}\n")

        # Save Trajectory XYZ
        traj_path = os.path.join(self.out_dir, "scan_trajectory.xyz")
        with open(traj_path, "w", encoding="utf-8") as f:
            f.write("\n".join(trajectory))
        self._log(f"Scan trajectory saved to {traj_path}\n")


class PropertyWorker(QThread):
    log_signal = Signal(str)
    finished_signal = Signal()
    error_signal = Signal(str)
    result_signal = Signal(dict)  # {"files": [cube paths]}

    _log = _log_to_file

    def __init__(self, chkfile, tasks, out_dir):
        """tasks: "ESP", "SpinDensity" or orbital strings ("HOMO", "LUMO+1",
        "MO 15", "#14", ...; see orbital_index)."""
        super().__init__()
        self.chkfile = chkfile
        self.tasks = tasks
        self.out_dir = out_dir
        self._stop_requested = False
        self._stream = None

    @staticmethod
    def _is_uhf_coeff(mo_coeff) -> bool:
        return isinstance(mo_coeff, (tuple, list)) or (
            isinstance(mo_coeff, np.ndarray) and mo_coeff.ndim == 3
        )

    @staticmethod
    def _unpack_uhf_coeff(mo_coeff, mo_occ):
        return mo_coeff[0], mo_coeff[1], mo_occ[0], mo_occ[1]

    @classmethod
    def _spin_density_matrices(cls, mo_coeff, mo_occ):
        """(dm_alpha, dm_beta) for UHF, ROHF/ROKS and RHF checkpoints.

        PySCF stores a restricted open-shell mo_occ as one 1-D array of
        0/1/2 values: a SOMO is alpha-only, a doubly occupied MO is both.
        """
        from pyscf.scf import hf, uhf

        if cls._is_uhf_coeff(mo_coeff):
            c_a, c_b, o_a, o_b = cls._unpack_uhf_coeff(mo_coeff, mo_occ)
            dm_ab = uhf.make_rdm1((c_a, c_b), (o_a, o_b))
            return dm_ab[0], dm_ab[1]
        occ = np.asarray(mo_occ, dtype=float)
        if occ.ndim == 2:
            return hf.make_rdm1(mo_coeff, occ[0]), hf.make_rdm1(mo_coeff, occ[1])
        occ_a = np.clip(occ, 0.0, 1.0)
        occ_b = np.clip(occ - 1.0, 0.0, 1.0)
        return hf.make_rdm1(mo_coeff, occ_a), hf.make_rdm1(mo_coeff, occ_b)

    @staticmethod
    def _is_open_shell_occ(mo_occ):
        occ = np.asarray(mo_occ, dtype=float)
        return occ.ndim == 2 or bool(np.any((occ > 0.5) & (occ < 1.5)))

    @staticmethod
    def _find_homo_lumo_1d(occs, threshold=0.1):
        homo_idx = -1
        for i, occ_val in enumerate(occs):
            if occ_val > threshold:
                homo_idx = i
        lumo_idx = homo_idx + 1
        for i, occ_val in enumerate(occs):
            if occ_val <= threshold:
                lumo_idx = i
                break
        return homo_idx, lumo_idx

    @staticmethod
    def orbital_index(task, homo_idx, lumo_idx, occ=None):
        """0-based MO index for a task string (spin suffix already removed):
        "HOMO", "SOMO", "LUMO+1", "HOMO-2", "SOMO-1", "MO 15" / "15" (1-based),
        "#14" (0-based) or "MO 15_HOMO-1" (1-based, label informational)."""
        text = task.strip()
        m = re.search(r"MO\s+(\d+)_([A-Za-z0-9+-]+)", text)
        if m:
            return int(m.group(1)) - 1

        occ_1d = None
        if occ is not None and np.ndim(occ) == 1:
            occ_1d = np.asarray(occ, dtype=float)

        m_rel = re.fullmatch(
            r"(SOMO|HOMO|LUMO)(?:\s*([+-])\s*(\d+))?", text, re.IGNORECASE
        )
        if m_rel:
            kind = m_rel.group(1).upper()
            sign = m_rel.group(2)
            offset = int(m_rel.group(3)) if m_rel.group(3) is not None else 0
            delta = -offset if sign == "-" else offset

            if kind == "SOMO":
                if occ_1d is None:
                    raise ValueError(
                        f"SOMO requested without open-shell occupations: {task}"
                    )
                somo_indices = np.flatnonzero(np.abs(occ_1d - 1.0) < 0.1)
                if len(somo_indices) == 0:
                    raise ValueError(
                        f"No singly occupied orbital (SOMO) for task: {task}"
                    )
                if delta <= 0 and len(somo_indices) - 1 + delta >= 0:
                    return int(somo_indices[len(somo_indices) - 1 + delta])
                return int(somo_indices[-1]) + delta

            if kind == "HOMO":
                if occ_1d is not None and np.any(np.abs(occ_1d - 1.0) < 0.1):
                    doubly = np.flatnonzero(occ_1d > 1.5)
                    if len(doubly) == 0:
                        raise ValueError(
                            f"No doubly occupied orbital (HOMO) for task: {task}"
                        )
                    if delta <= 0 and len(doubly) - 1 + delta >= 0:
                        return int(doubly[len(doubly) - 1 + delta])
                    return int(doubly[-1]) + delta
                return homo_idx + delta

            return lumo_idx + delta

        m_hash = re.fullmatch(r"#(\d+)", text)
        if m_hash:
            return int(m_hash.group(1))

        m_mo = re.fullmatch(r"(?:MO\s*)?(\d+)", text, re.IGNORECASE)
        if m_mo:
            return int(m_mo.group(1)) - 1

        raise ValueError(f"Unknown task format: {task}")

    @staticmethod
    def relative_label(idx, homo_idx, lumo_idx, occ=None):
        """HOMO-n / LUMO+n name of MO idx. With a restricted open-shell
        occupation (1-D, 0/1/2) a singly occupied orbital is "SOMO" (the
        highest) or "SOMO-n", as the energy diagram labels it."""
        if occ is not None and np.ndim(occ) == 1 and 0 <= idx < len(occ):
            occ_f = np.asarray(occ, dtype=float)
            singly = np.abs(occ_f - 1.0) < 0.1  # as the diagram tests it
            if singly[idx]:
                n_above = int(np.count_nonzero(singly[idx + 1 :]))
                return "SOMO" if n_above == 0 else f"SOMO-{n_above}"
            if occ_f[idx] > 0.1:
                doubly = occ_f > 1.5
                if doubly[idx]:
                    diff = int(np.count_nonzero(doubly[idx + 1 :]))
                    return "HOMO" if diff == 0 else f"HOMO-{diff}"
                if idx <= homo_idx:
                    diff = homo_idx - idx
                    return "HOMO" if diff == 0 else f"HOMO-{diff}"
            else:
                unocc = occ_f <= 0.1
                diff = int(np.count_nonzero(unocc[:idx]))
                return "LUMO" if diff == 0 else f"LUMO+{diff}"
        if idx <= homo_idx:
            diff = homo_idx - idx
            return "HOMO" if diff == 0 else f"HOMO-{diff}"
        if idx >= lumo_idx:
            diff = idx - lumo_idx
            return "LUMO" if diff == 0 else f"LUMO+{diff}"
        return f"MO_{idx}"

    def run(self):
        if pyscf is None:
            self.error_signal.emit("PySCF not found.")
            return

        try:
            log_file = os.path.join(self.out_dir, "pyscf.out")
            with redirected_output(self, log_file) as stream:
                results = self._generate(stream)
                self.result_signal.emit(results)
                self.finished_signal.emit()
        except Exception as e:  # noqa: BLE001 -- thread boundary: report, never raise
            if not self._stop_requested:
                self.error_signal.emit(str(e) + "\n" + traceback.format_exc())
            else:
                logger.info("PropertyWorker stopped by user: %s", e)

    def _generate(self, stream):
        from pyscf import lib, scf, tools

        mol = lib.chkfile.load_mol(self.chkfile)
        mol.output = None
        mol.stdout = stream
        mol.verbose = 4

        scf_data = scf.chkfile.load(self.chkfile, "scf")
        if (
            not isinstance(scf_data, dict)
            or "mo_coeff" not in scf_data
            or "mo_occ" not in scf_data
        ):
            raise ValueError("Checkpoint contains no SCF orbital data.")
        mo_coeff = scf_data["mo_coeff"]
        mo_occ = scf_data["mo_occ"]

        files = []
        for task in self.tasks:
            if self._stop_requested:
                self._log("Property generation stopped by user.\n")
                break
            if task == "ESP":
                files += self._make_esp(tools, mol, mo_coeff, mo_occ)
            elif task == "SpinDensity":
                files += self._make_spin_density(tools, mol, mo_coeff, mo_occ)
            elif isinstance(task, str):
                files += self._make_orbital(tools, mol, mo_coeff, mo_occ, task)
        return {"files": files}

    @staticmethod
    def _unique_path(path):
        # deferred: the tests load worker.py outside its package
        from .utils import get_unique_path

        return get_unique_path(path)

    def _make_esp(self, tools, mol, mo_coeff, mo_occ):
        n = 0
        while True:
            suffix = f"_{n}" if n else ""
            f_esp = os.path.join(self.out_dir, f"esp{suffix}.cube")
            f_dens = os.path.join(self.out_dir, f"density{suffix}.cube")
            if not os.path.exists(f_esp) and not os.path.exists(f_dens):
                break
            n += 1
        # Total density for the MEP, for RHF / UHF / ROHF alike
        dm_a, dm_b = self._spin_density_matrices(mo_coeff, mo_occ)
        dm = dm_a + dm_b
        self._log(f"Generating ESP ({os.path.basename(f_esp)})...\n")
        tools.cubegen.mep(mol, f_esp, dm, **cube_grid(mol))
        self._log(f"Generating Density ({os.path.basename(f_dens)})...\n")
        tools.cubegen.density(mol, f_dens, dm, **cube_grid(mol))
        return [f_esp, f_dens]

    def _make_spin_density(self, tools, mol, mo_coeff, mo_occ):
        if not (self._is_uhf_coeff(mo_coeff) or self._is_open_shell_occ(mo_occ)):
            self._log(
                "Skipping Spin Density (Not an open-shell calculation or format unknown).\n"
            )
            return []
        dm_a, dm_b = self._spin_density_matrices(mo_coeff, mo_occ)
        f_spin = self._unique_path(os.path.join(self.out_dir, "spin_density.cube"))
        self._log(f"Generating Spin Density ({os.path.basename(f_spin)})...\n")
        tools.cubegen.density(mol, f_spin, dm_a - dm_b, **cube_grid(mol))
        return [f_spin]

    def _make_orbital(self, tools, mol, mo_coeff, mo_occ, task):
        """Cube of one MO. Task forms: see orbital_index(), each with an
        optional "_A" / "_B" spin suffix (UHF; alpha by default)."""
        is_uhf = self._is_uhf_coeff(mo_coeff)
        use_beta = "_B" in task or "Beta" in task
        if use_beta:
            task = task.replace("_B", "").replace("Beta", "").strip()
            spin_suffix = "_B"
        elif "_A" in task or "Alpha" in task:
            task = task.replace("_A", "").replace("Alpha", "").strip()
            spin_suffix = "_A"
        else:
            spin_suffix = "_A" if is_uhf else ""

        if is_uhf:
            channel = 1 if use_beta else 0
            coeff, occ = mo_coeff[channel], mo_occ[channel]
        else:
            coeff = mo_coeff
            # a 2-D (alpha, beta) occupation: HOMO/LUMO follow alpha
            occ = mo_occ[0] if np.ndim(mo_occ) == 2 else mo_occ
        homo_idx, lumo_idx = self._find_homo_lumo_1d(occ, 0.1)

        rohf_occ = None if is_uhf or np.ndim(mo_occ) != 1 else occ
        try:
            idx = self.orbital_index(task, homo_idx, lumo_idx, occ=rohf_occ)
        except (ValueError, IndexError) as e:
            self._log(f"Error parsing orbital: {task} ({e})\n")
            return []
        if idx < 0 or idx >= coeff.shape[1]:
            self._log(f"Orbital index {idx} out of bounds for {task}\n")
            return []

        # restricted open-shell: name a SOMO "SOMO", as the diagram does
        label = self.relative_label(idx, homo_idx, lumo_idx, rohf_occ)
        spin_char = ("b" if use_beta else "a") if is_uhf else ""
        fname = f"{idx + 1:03d}{spin_char}_{label}.cube"  # 1-based in the name
        f_path = self._unique_path(os.path.join(self.out_dir, fname))
        self._log(
            f"Generating {os.path.basename(f_path)} (Index {idx}{spin_suffix})...\n"
        )
        tools.cubegen.orbital(mol, f_path, coeff[:, idx], **cube_grid(mol))
        return [f_path]


class LoadWorker(QThread):
    finished_signal = Signal(dict)
    error_signal = Signal(str)

    def __init__(self, chkfile):
        super().__init__()
        self.chkfile = chkfile
        self._stop_requested = False

    @staticmethod
    def load_scan_type(result_dir):
        """Scanned coordinate type ("Dist" / "Angle" / "Dihedral") recorded
        in scan_info.json, or None for older results."""
        try:
            with open(
                os.path.join(result_dir, "scan_info.json"), encoding="utf-8"
            ) as fh:
                return json.load(fh).get("type")
        except (OSError, ValueError, AttributeError):
            return None

    @staticmethod
    def _load_scan_csv(path):
        """Reload a scan from its CSV.

        Keys are lower-cased to match what the live scan emits ("energy",
        "value", ...); the CSV header is capitalised, so a reloaded scan used
        to raise KeyError as soon as the viewer asked for r["energy"].
        """
        scan_res = []
        with open(path, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                item = {}
                for k, v in row.items():
                    if k is None:
                        continue
                    key = k.strip().lower()
                    if key == "converged":
                        item[key] = str(v).strip().lower() in ("yes", "true", "1")
                        continue
                    if key == "step":
                        try:
                            item[key] = int(float(v))
                            continue
                        except (TypeError, ValueError):
                            pass
                    try:
                        item[key] = float(v)
                    except (TypeError, ValueError):
                        item[key] = v
                scan_res.append(item)
        return scan_res

    # Auxiliary result files next to the checkpoint.
    _AUX_FILES = (
        "scan_results.csv",
        "tddft_results.json",
        "freq_analysis.json",
        "properties.json",
    )

    def _load_checkpoint(self, lib, scf):
        """MO data and geometry from pyscf.chk, or None if stopped."""
        mol = lib.chkfile.load_mol(self.chkfile)
        if self._stop_requested:
            return None
        scf_data = scf.chkfile.load(self.chkfile, "scf")
        if not isinstance(scf_data, dict):
            scf_data = {}
        scf_type, mo_energy, mo_occ = classify_mo_data(
            scf_data.get("mo_energy"), scf_data.get("mo_occ")
        )
        coords = mol.atom_coords(unit="Ang")
        xyz_lines = [f"{mol.natm}", "Loaded from Checkpoint"]
        for i, c in enumerate(coords):
            xyz_lines.append(
                f"{_atom_symbol(mol, i)} {c[0]:.6f} {c[1]:.6f} {c[2]:.6f}"
            )
        out = {
            "mo_energy": mo_energy,
            "mo_occ": mo_occ,
            "scf_type": scf_type,
            "loaded_xyz": "\n".join(xyz_lines),
            "chkfile": self.chkfile,
        }
        mol_charge = getattr(mol, "charge", None)
        if isinstance(mol_charge, (int, np.integer)) and not isinstance(
            mol_charge, bool
        ):
            out["charge"] = int(mol_charge)
        if scf_type == "ROKS":
            try:
                ab = lib.chkfile.load(self.chkfile, _CHK_MO_ENERGY_AB)
            except (KeyError, OSError, ValueError) as exc:
                logger.info("no ROHF alpha/beta energies in checkpoint: %s", exc)
                ab = None
            if ab is not None and np.ndim(ab) == 2 and len(ab) == 2:
                out["mo_energy_ab"] = np.asarray(ab, dtype=float).tolist()
        return out

    @staticmethod
    def _read_json(path):
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            raise TypeError("Result JSON must contain an object")
        return data

    def _load_aux_files(self, base_dir, results):
        """Merge scan / TDDFT / frequency / property files into results.
        A damaged file is logged and skipped, never fatal."""
        loaders = {
            "scan_results.csv": lambda p: {
                "scan_results": self._load_scan_csv(p),
                "scan_type": self.load_scan_type(base_dir),
            },
            "tddft_results.json": lambda p: {
                k: v for k, v in self._read_json(p).items() if k == "tddft_data"
            },
            # the viewer reads freq_data["freqs"]: unpack the file's two keys
            "freq_analysis.json": lambda p: {
                k: v
                for k, v in self._read_json(p).items()
                if k in ("freq_data", "thermo_data")
            },
            "properties.json": self._read_json,
            _JOB_STATUS_FILE: lambda p: {"job_status": self._read_json(p)},
        }
        for name, loader in loaders.items():
            path = os.path.join(base_dir, name)
            if not os.path.exists(path):
                continue
            try:
                results.update(loader(path))
            except (OSError, ValueError, KeyError, TypeError, csv.Error) as exc:
                logger.warning("LoadWorker: failed to load %s: %s", name, exc)
        traj = os.path.join(base_dir, "scan_trajectory.xyz")
        if os.path.exists(traj):
            results["scan_trajectory_path"] = traj

    def run(self):
        if pyscf is None:
            self.error_signal.emit("PySCF not found.")
            return

        try:
            from pyscf import lib, scf

            base_dir = os.path.dirname(self.chkfile)
            results = {"out_dir": base_dir}
            has_aux = any(
                os.path.exists(os.path.join(base_dir, n)) for n in self._AUX_FILES
            )
            # A scan / TDDFT / frequency folder may have no checkpoint; with
            # neither, loading the checkpoint raises the error the user sees.
            if os.path.exists(self.chkfile) or not has_aux:
                chk = self._load_checkpoint(lib, scf)
                if chk is None:
                    return
                results.update(chk)
            self._load_aux_files(base_dir, results)

            if self._stop_requested:
                return
            self.finished_signal.emit(results)

        except Exception as e:  # noqa: BLE001 -- thread boundary: report, never raise
            if self._stop_requested:
                return
            self.error_signal.emit(str(e) + "\n" + traceback.format_exc())
