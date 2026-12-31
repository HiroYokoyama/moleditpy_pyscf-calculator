import logging
import math
import os

from rdkit import Chem

logger = logging.getLogger(__name__)


def validate_scan_params(params, natm):
    """Reject invalid/stale atom selections and nonphysical scan bounds."""
    sizes = {"Dist": 2, "Angle": 3, "Dihedral": 4}
    kind = params.get("type")
    atoms = params.get("atoms", [])
    if kind not in sizes or len(atoms) != sizes[kind]:
        raise ValueError("Select the correct number of atoms for the scan coordinate.")
    if any(not isinstance(a, int) or isinstance(a, bool) or not 0 <= a < natm for a in atoms) or len(set(atoms)) != len(atoms):
        raise ValueError("Scan atoms must be distinct indices in the current molecule. Reconfigure the scan.")
    steps = params.get("steps")
    if not isinstance(steps, int) or isinstance(steps, bool) or steps < 2:
        raise ValueError("Scan steps must be an integer >= 2.")
    for key in ("start", "end"):
        value = float(params[key])
        if not math.isfinite(value):
            raise ValueError("Scan bounds must be finite numbers.")
        if kind == "Dist" and value <= 0:
            raise ValueError("Bond distances must be positive.")
        if kind == "Angle" and not 0 < value < 180:
            raise ValueError("Bond angles must be between 0 and 180 degrees.")


def atom_order_signature(mol):
    """Element sequence plus numbered bond list: it changes when the atoms
    are renumbered, which canonical SMILES (order-independent) does not, so
    a scan's stored atom indices can be checked against it."""
    elems = ",".join(str(a.GetAtomicNum()) for a in mol.GetAtoms())
    bonds = sorted(
        tuple(sorted((b.GetBeginAtomIdx(), b.GetEndAtomIdx()))) for b in mol.GetBonds()
    )
    return elems + "|" + ";".join(f"{i}-{j}" for i, j in bonds)


def scan_signature_matches(params, mol):
    """False when the scan was configured on a different molecule or atom
    numbering. Older settings carry only the SMILES signature."""
    smiles = params.get("molecule_signature")
    if smiles is not None and smiles != Chem.MolToSmiles(mol):
        return False
    order = params.get("atom_signature")
    return order is None or order == atom_order_signature(mol)


def _with_new_coordinates(old_mol, new_mol):
    """old_mol (bonds, charges, radicals, isotopes kept) with new_mol's
    coordinates, or None when the two do not have the same atoms in order
    or the new geometry's connectivity differs from old_mol's bonds."""
    try:
        if old_mol is None or old_mol.GetNumAtoms() != new_mol.GetNumAtoms():
            return None
        if any(
            a.GetAtomicNum() != b.GetAtomicNum()
            for a, b in zip(old_mol.GetAtoms(), new_mol.GetAtoms())
        ):
            return None
        from rdkit.Chem import rdDetermineBonds

        conn = Chem.Mol(new_mol)
        rdDetermineBonds.DetermineConnectivity(conn)

        def _pairs(m):
            return sorted(
                tuple(sorted((b.GetBeginAtomIdx(), b.GetEndAtomIdx())))
                for b in m.GetBonds()
            )

        if _pairs(conn) != _pairs(old_mol):
            return None
        new_conf = new_mol.GetConformer()
        mol = Chem.Mol(old_mol)
        if mol.GetNumConformers():
            conf = mol.GetConformer()
        else:
            conf = Chem.Conformer(mol.GetNumAtoms())
            conf.Set3D(True)
            mol.AddConformer(conf, assignId=True)
            conf = mol.GetConformer()
        for i in range(mol.GetNumAtoms()):
            conf.SetAtomPosition(i, new_conf.GetAtomPosition(i))
        conf.Set3D(True)
        return mol
    except (AttributeError, ImportError, RuntimeError, TypeError, ValueError) as exc:
        logger.warning("Could not reuse the current molecule's bonds: %s", exc)
        return None


def get_unique_path(path):
    """
    Returns a unique path (file or directory). If path exists, returns path_1, path_2, etc.
    """
    if not os.path.exists(path):
        return path

    base, ext = os.path.splitext(path)
    n = 1
    while True:
        new_path = f"{base}_{n}{ext}"
        if not os.path.exists(new_path):
            return new_path
        n += 1


def read_xyz_frames(path):
    """The frames of a multi-frame XYZ file, each as an XYZ block string.
    Parsing stops at the first line that does not start a frame."""
    with open(path, encoding="utf-8") as f:
        lines = f.read().splitlines()
    frames, idx = [], 0
    while idx < len(lines):
        head = lines[idx].strip()
        if not head:
            idx += 1
            continue
        if not head.isdigit():
            break
        n_atoms = int(head)
        if n_atoms < 1 or idx + n_atoms + 2 > len(lines):
            raise ValueError("Incomplete XYZ trajectory frame")
        frames.append("\n".join(lines[idx : idx + n_atoms + 2]))
        idx += n_atoms + 2
    return frames


def rdkit_to_xyz(mol):
    """
    Convert RDKit molecule to XYZ string format for PySCF.
    """
    if not mol:
        return ""

    # Ensure standard handling
    # PySCF expects:
    # Symbol x y z
    conf = mol.GetConformer()
    lines = []
    num_atoms = mol.GetNumAtoms()
    lines.append(str(num_atoms))
    lines.append("Generated by PySCF Plugin")

    for i in range(num_atoms):
        pos = conf.GetAtomPosition(i)
        sym = mol.GetAtomWithIdx(i).GetSymbol()
        lines.append(f"{sym} {pos.x:.6f} {pos.y:.6f} {pos.z:.6f}")

    return "\n".join(lines)


def mol_from_xyz_block(xyz_text):
    """
    Unbonded RDKit molecule from XYZ text, with the numbers parsed in Python.

    Accepts a standard XYZ block or bare "symbol x y z" lines; returns None when
    an atom line cannot be read. Chem.MolFromXYZBlock is avoided: under a numeric
    locale with a comma decimal separator it drops the fractional part of every
    coordinate, which corrupts bond perception (HiroYokoyama/python_molecular_editor#185).
    """
    from rdkit.Geometry import Point3D

    lines = xyz_text.strip().split("\n")
    if len(lines) > 2 and lines[0].strip().isdigit():
        lines = lines[2 : 2 + int(lines[0].strip())]

    rows = []
    for line in lines:
        parts = line.split()
        if not parts:
            continue
        if len(parts) < 4:
            return None
        try:
            atom = Chem.Atom(parts[0])
            x, y, z = (float(v) for v in parts[1:4])
        except (RuntimeError, ValueError, TypeError):
            return None
        rows.append((atom, x, y, z))
    if not rows:
        return None

    mol = Chem.RWMol()
    conf = Chem.Conformer(len(rows))
    for atom, x, y, z in rows:
        idx = mol.AddAtom(atom)
        conf.SetAtomPosition(idx, Point3D(x, y, z))
    mol.AddConformer(conf, assignId=True)
    return mol.GetMol()


def _read_structure(xyz_content):
    """RDKit molecule from PDB or XYZ text (no bonds for XYZ), or None."""
    if any(
        ln.startswith(("ATOM  ", "HETATM")) for ln in xyz_content.splitlines()
    ):
        return Chem.MolFromPDBBlock(xyz_content)
    # Standard XYZ block or bare atom lines
    return mol_from_xyz_block(xyz_content)


def has_atoms_of_xyz(mol, xyz_content):
    """True when mol has the elements of xyz_content in the same order."""
    other = mol_from_xyz_block(xyz_content)
    if mol is None or other is None:
        return False
    return [a.GetAtomicNum() for a in mol.GetAtoms()] == [
        a.GetAtomicNum() for a in other.GetAtoms()
    ]


def update_molecule_from_xyz(context, xyz_content, mark_modified=True, charge=None):
    """
    Update the current molecule in context with new coordinates from XYZ content.
    mark_modified: If True (default), allows the main window to mark the project as 'dirty' (*).
                   If False, suppresses the dirty flag (useful for transient viewing).
    charge: Optional formal charge to use when determining bond orders from XYZ.
            When None, inherits the replaced molecule's charge only if the two
            molecules have the same element composition.
    """
    # This is tricky because recreating the molecule destroys properties.
    # We should try to align conformers if possible, or just load fresh.
    # Simple approach: Load new mol from XYZ block

    # Depending on format (PDB or XYZ), we might need parsing.
    # PySCF might return PDB format from 'to_pdb()'.

    # If xyz_content looks like PDB:
    new_mol = _read_structure(xyz_content)

    # Same atoms in the same order (an optimized or scanned geometry of the
    # current molecule): move them and keep its bonds, formal charges and
    # radicals. Re-perceiving from XYZ turned the methyl radical into CH3-.
    old_mol = getattr(context, "current_molecule", None)
    reused = _with_new_coordinates(old_mol, new_mol) if new_mol else None
    if reused is not None:
        _replace_molecule(context, reused, mark_modified)
        return

    if new_mol:
        # Compare element composition/order with the molecule being replaced so
        # an unrelated molecule with the same atom count does not inherit a
        # formal charge, and isotopes survive connectivity changes.
        same_order = False
        same_composition = False
        if old_mol is not None:
            try:
                if old_mol.GetNumAtoms() == new_mol.GetNumAtoms():
                    old_z = [a.GetAtomicNum() for a in old_mol.GetAtoms()]
                    new_z = [a.GetAtomicNum() for a in new_mol.GetAtoms()]
                    if len(old_z) == len(new_z):
                        same_order = old_z == new_z
                        same_composition = sorted(old_z) == sorted(new_z)
            except (AttributeError, RuntimeError, TypeError, ValueError) as _e:
                logger.warning("Could not compare molecule composition: %s", _e)

        # The XYZ carries no charge; take it from the explicit parameter or
        # from the molecule being replaced (same composition). With charge=0
        # an ion either fails bond-order assignment or comes back as a spurious
        # neutral radical.
        if charge is None:
            resolved_charge = 0
            if same_composition:
                try:
                    resolved_charge = int(Chem.GetFormalCharge(old_mol))
                except (AttributeError, RuntimeError, TypeError, ValueError) as _e:
                    logger.warning(
                        "Could not read the current molecule's charge: %s", _e
                    )
        else:
            resolved_charge = int(charge)

        # determine bond and bond order by rdkit
        try:
            from rdkit.Chem import rdDetermineBonds

            rdDetermineBonds.DetermineConnectivity(new_mol)
            rdDetermineBonds.DetermineBondOrders(new_mol, charge=resolved_charge)
        except ImportError:
            # Fallback for older RDKit?
            pass
        # bond orders are optional: whatever RDKit raises, keep a
        # connectivity-only molecule
        except Exception as e:  # noqa: BLE001
            logger.warning("Could not determine bonds: %s", e)
            # A failed DetermineBondOrders leaves the molecule half-modified
            # (NO2 came back as [O-][N-][O-]): start again from the bare
            # coordinates and add connectivity only.
            fresh = _read_structure(xyz_content)
            if fresh is not None and fresh is not new_mol:
                try:
                    rdDetermineBonds.DetermineConnectivity(fresh)
                except Exception as e2:  # noqa: BLE001
                    logger.warning("Could not determine connectivity: %s", e2)
                new_mol = fresh
            new_mol.SetIntProp(UNKNOWN_BONDS_PROP, 1)

        # Preserve isotope labels when atom identities and order match even if
        # connectivity changed and bond determination ran from scratch.
        if same_order and old_mol is not None:
            try:
                for old_atom, new_atom in zip(old_mol.GetAtoms(), new_mol.GetAtoms()):
                    iso = int(old_atom.GetIsotope() or 0)
                    if iso > 0:
                        new_atom.SetIsotope(iso)
            except (AttributeError, RuntimeError, TypeError, ValueError) as _e:
                logger.warning("Could not preserve isotope labels: %s", _e)

        _replace_molecule(context, new_mol, mark_modified)


# MoleditPy's own mark of a molecule whose bonds come from the distances alone.
UNKNOWN_BONDS_PROP = "_xyz_skip_checks"


def show_molecule(context, mol):
    """Make *mol* MoleditPy's molecule and tell it whether bond orders are unknown.

    It then offers no 3D optimization, as for an XYZ file read without them. A
    molecule without the mark only takes back what a marked one before it set.
    """
    mw = context.get_main_window()
    known = getattr(mw, "is_xyz_derived", False)
    if mw is not None and mol is not None:
        before = getattr(context, "current_molecule", None)
        if mol.HasProp(UNKNOWN_BONDS_PROP):
            mw.is_xyz_derived = True
        elif before is not None:
            get_bonds = getattr(before, "GetNumBonds", None)
            before_unbonded = callable(get_bonds) and get_bonds() == 0
            if before.HasProp(UNKNOWN_BONDS_PROP) or before_unbonded:
                mw.is_xyz_derived = False
    context.current_molecule = mol
    if getattr(mw, "is_xyz_derived", False) != known:
        # MoleditPy reads the flag only when it sets its buttons.
        context.set_3d_features_enabled(True)


def _replace_molecule(context, new_mol, mark_modified):
    """Set the host's molecule, keeping its dirty flag when asked."""
    # Preserve Dirty State if requested NOT to mark modified
    mw = context.get_main_window()
    was_dirty = False
    should_suppress = not mark_modified

    if should_suppress:
        sm = getattr(mw, "state_manager", None)
        if sm:
            try:
                was_dirty = getattr(sm, "has_unsaved_changes", False)
            except (AttributeError, RuntimeError, TypeError) as _e:
                logger.warning(
                    "Failed to check dirty state in StateManager: %s", _e
                )

    show_molecule(context, new_mol)
    if mark_modified:
        context.mark_project_modified()

    # Restore Dirty State
    if should_suppress:
        sm = getattr(mw, "state_manager", None)
        if sm:
            try:
                if hasattr(sm, "has_unsaved_changes"):
                    sm.has_unsaved_changes = was_dirty
                if hasattr(sm, "update_window_title"):
                    sm.update_window_title()
            except (AttributeError, RuntimeError, TypeError) as _e:
                logger.warning(
                    "Failed to restore dirty state in StateManager: %s", _e
                )


# Spin density is a difference of densities: its values are about ten
# times smaller than an orbital's, so 0.04 shows next to nothing.
_ISO_DEFAULT = 0.04
_ISO_SPIN_DENSITY = 0.005


def default_isovalue(path):
    """Starting isovalue for a cube file, by what the file holds."""
    name = os.path.basename(str(path)).lower()
    if name.startswith("spin_density"):
        return _ISO_SPIN_DENSITY
    return _ISO_DEFAULT


def hidden_hydrogen_count(mol):
    """Hydrogens the molecule carries only as implicit/explicit H counts,
    not as atoms. The calculation sees atoms only, so these would silently
    turn the molecule into a radical."""
    if mol is None:
        return 0
    total = 0
    for atom in mol.GetAtoms():
        try:
            total += int(atom.GetTotalNumHs(includeNeighbors=False))
        except (AttributeError, RuntimeError, TypeError):
            continue
    return total


def isotope_masses(mol):
    """{atom index: mass in amu} for atoms with an isotope label (e.g. D or
    13C), for vibrational frequencies and thermochemistry."""
    if mol is None:
        return {}
    table = Chem.GetPeriodicTable()
    out = {}
    for atom in mol.GetAtoms():
        iso = int(atom.GetIsotope() or 0)
        if iso <= 0:
            continue
        mass = float(table.GetMassForIsotope(atom.GetAtomicNum(), iso))
        if mass > 0:
            out[atom.GetIdx()] = mass
    return out


def order_scan_atoms(mol, atoms):
    """Atoms of an unordered 3D selection in scan order, by bonds:
    an angle as end-vertex-end, a dihedral as a bonded chain a-b-c-d.
    Two atoms come back as given. None when the bonds do not fix a single
    order (no bonds, a ring, a branch), so the caller can ask for the atoms
    to be picked in order instead."""
    atoms = [int(a) for a in atoms]
    if len(atoms) == 2:
        return atoms
    if mol is None or len(atoms) not in (3, 4) or len(set(atoms)) != len(atoms):
        return None

    def bonded(i, j):
        return mol.GetBondBetweenAtoms(int(i), int(j)) is not None

    if len(atoms) == 3:
        vertices = [
            v for v in atoms if all(bonded(v, o) for o in atoms if o != v)
        ]
        if len(vertices) != 1:
            return None
        ends = [a for a in atoms if a != vertices[0]]
        return [ends[0], vertices[0], ends[1]]

    from itertools import permutations

    chains = set()
    for p in permutations(atoms):
        if bonded(p[0], p[1]) and bonded(p[1], p[2]) and bonded(p[2], p[3]):
            chains.add(min(p, p[::-1]))
    if len(chains) != 1:
        return None
    return list(next(iter(chains)))
