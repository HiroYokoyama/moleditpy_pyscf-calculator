"""
tests/test_utils.py
Unit tests for pyscf_calculator utilities.
"""

import importlib.util
import os
import sys
import unittest
from unittest.mock import MagicMock, patch


def _load_module_direct(relpath, module_name):
    src = os.path.join(os.path.dirname(__file__), "..", relpath)
    src = os.path.normpath(src)
    spec = importlib.util.spec_from_file_location(module_name, src)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    return mod


# Mock rdkit heavily because we want tests to pass purely standalone
sys.modules["rdkit"] = MagicMock()
sys.modules["rdkit.Chem"] = MagicMock()

utils = _load_module_direct(
    os.path.join("pyscf_calculator", "utils.py"),
    "pyscf_calculator_utils_under_test",
)


class TestUtils(unittest.TestCase):
    def test_get_unique_path_new(self):
        with patch("os.path.exists", return_value=False):
            self.assertEqual(utils.get_unique_path("test.xyz"), "test.xyz")

    def test_get_unique_path_existing(self):
        def _mock_exists(p):
            # simulate "test.xyz" exists, but "test_1.xyz" does not
            if p == "test.xyz":
                return True
            return False

        with patch("os.path.exists", side_effect=_mock_exists):
            self.assertEqual(utils.get_unique_path("test.xyz"), "test_1.xyz")

    def test_rdkit_to_xyz_none(self):
        self.assertEqual(utils.rdkit_to_xyz(None), "")

    def test_rdkit_to_xyz_valid_mol(self):
        # Create a mock rdkit Mol object
        mol_mock = MagicMock()
        mol_mock.GetNumAtoms.return_value = 2

        conf_mock = MagicMock()

        pos0 = MagicMock()
        pos0.x, pos0.y, pos0.z = 0.1, -0.2, 0.3
        pos1 = MagicMock()
        pos1.x, pos1.y, pos1.z = 1.25, 2.5, -3.75
        conf_mock.GetAtomPosition.side_effect = [pos0, pos1]

        mol_mock.GetConformer.return_value = conf_mock

        atom0 = MagicMock()
        atom0.GetSymbol.return_value = "H"
        atom1 = MagicMock()
        atom1.GetSymbol.return_value = "O"
        mol_mock.GetAtomWithIdx.side_effect = [atom0, atom1]

        xyz = utils.rdkit_to_xyz(mol_mock)
        lines = xyz.split("\n")
        self.assertEqual(lines[0], "2")
        self.assertEqual(
            lines[2:],
            ["H 0.100000 -0.200000 0.300000", "O 1.250000 2.500000 -3.750000"],
        )

    def test_update_molecule_from_xyz_pdb_format(self):
        context = MagicMock()
        mw = MagicMock()
        mw.state_manager = MagicMock()
        mw.state_manager.has_unsaved_changes = False
        context.get_main_window.return_value = mw

        pdb_mol = MagicMock()
        utils.Chem.MolFromPDBBlock = MagicMock(return_value=pdb_mol)

        utils.update_molecule_from_xyz(context, "ATOM 1 H", mark_modified=True)

        utils.Chem.MolFromPDBBlock.assert_called_with("ATOM 1 H")
        self.assertIs(context.current_molecule, pdb_mol)

    def test_update_molecule_from_xyz_standard_xyz(self):
        context = MagicMock()
        context.get_main_window.return_value = None

        xyz_block = "2\ncomment\nH 0 0 0\nO 1 0 0"

        with patch.object(utils, "mol_from_xyz_block", return_value="xyz_mol") as reader:
            utils.update_molecule_from_xyz(context, xyz_block, mark_modified=False)

        reader.assert_called_with(xyz_block)
        self.assertEqual(context.current_molecule, "xyz_mol")

    def test_update_molecule_from_xyz_raw_atoms(self):
        context = MagicMock()
        context.get_main_window.return_value = None

        raw_block = "H 0 0 0\nO 1 0 0"

        with patch.object(utils, "mol_from_xyz_block", return_value="raw_mol") as reader:
            utils.update_molecule_from_xyz(context, raw_block)

        # Bare atom lines go to the reader as-is; it handles both layouts.
        reader.assert_called_with(raw_block)
        self.assertEqual(context.current_molecule, "raw_mol")


class TestShowMolecule(unittest.TestCase):
    """The host must know when a molecule has no bond orders."""

    def flag(self, new, before, flag):
        def mol(marked):
            return MagicMock(**{"HasProp.return_value": marked})

        context = MagicMock()
        context.get_main_window.return_value.is_xyz_derived = flag
        context.current_molecule = None if before is None else mol(before)
        utils.show_molecule(context, mol(new))
        changed = context.get_main_window.return_value.is_xyz_derived is not flag
        self.assertEqual(context.set_3d_features_enabled.called, changed)
        return context.get_main_window.return_value.is_xyz_derived

    def test_marked_molecule_sets_it(self):
        self.assertIs(self.flag(True, None, False), True)

    def test_known_orders_take_back_only_our_mark(self):
        self.assertIs(self.flag(False, True, True), False)
        self.assertIs(self.flag(False, False, True), True)


class TestReadXyzFrames(unittest.TestCase):
    def _write(self, text):
        import tempfile

        fd, path = tempfile.mkstemp(suffix=".xyz")
        os.close(fd)
        with open(path, "w") as fh:
            fh.write(text)
        self.addCleanup(os.remove, path)
        return path

    @staticmethod
    def _text(*lines):
        return "\n".join(lines) + "\n"

    def test_frames_split_on_atom_counts(self):
        path = self._write(
            self._text(
                "2",
                "f1",
                "H 0 0 0",
                "H 0 0 0.7",
                "",
                "2",
                "f2",
                "H 0 0 0",
                "H 0 0 0.8",
            )
        )
        frames = utils.read_xyz_frames(path)
        self.assertEqual(len(frames), 2)
        self.assertTrue(frames[1].startswith("2\nf2"))

    def test_trailing_garbage_ends_the_trajectory(self):
        path = self._write(self._text("1", "f1", "H 0 0 0", "not a frame"))
        self.assertEqual(len(utils.read_xyz_frames(path)), 1)

    def test_empty_file(self):
        self.assertEqual(utils.read_xyz_frames(self._write("")), [])


class TestBondOrderCharge(unittest.TestCase):
    """Bond orders for a loaded XYZ must use the molecule's real charge."""

    def _update(self, old_charge, old_natoms=3, new_natoms=3):
        new_mol = MagicMock()
        new_mol.GetNumAtoms.return_value = new_natoms
        old_mol = MagicMock()
        old_mol.GetNumAtoms.return_value = old_natoms
        context = MagicMock()
        context.current_molecule = old_mol
        det = MagicMock()
        # The keep-the-old-bonds path needs real RDKit; this tests the
        # bond-perception fallback.
        with patch.object(utils, "Chem") as chem, patch.object(
            utils, "mol_from_xyz_block", return_value=new_mol
        ), patch.object(utils, "_with_new_coordinates", return_value=None):
            chem.GetFormalCharge.return_value = old_charge
            with patch.dict(
                sys.modules,
                {"rdkit.Chem": MagicMock(rdDetermineBonds=det)},
            ):
                xyz = chr(10).join(["3", "c", "O 0 0 0", "H 0 0 1", "H 0 1 0"])
                utils.update_molecule_from_xyz(context, xyz)
        return det.DetermineBondOrders.call_args

    def test_anion_charge_is_passed_through(self):
        self.assertEqual(self._update(-1).kwargs["charge"], -1)

    def test_mismatched_atom_count_falls_back_to_neutral(self):
        self.assertEqual(self._update(-1, old_natoms=5).kwargs["charge"], 0)



class TestScanSignature(unittest.TestCase):
    """5.0.4: a scan's atom indices must be checked against the atom order,
    not only the (order-independent) canonical SMILES."""

    def _mol(self, nums, bonds):
        mol = MagicMock()
        atoms = []
        for n in nums:
            a = MagicMock()
            a.GetAtomicNum.return_value = n
            atoms.append(a)
        mol.GetAtoms.return_value = atoms
        bl = []
        for i, j in bonds:
            b = MagicMock()
            b.GetBeginAtomIdx.return_value = i
            b.GetEndAtomIdx.return_value = j
            bl.append(b)
        mol.GetBonds.return_value = bl
        return mol

    def test_signature_changes_with_atom_order(self):
        a = self._mol([8, 1, 1], [(0, 1), (0, 2)])
        b = self._mol([1, 8, 1], [(1, 0), (1, 2)])
        self.assertNotEqual(utils.atom_order_signature(a), utils.atom_order_signature(b))

    def test_matches_checks_atom_order(self):
        a = self._mol([8, 1, 1], [(0, 1), (0, 2)])
        b = self._mol([1, 8, 1], [(1, 0), (1, 2)])
        params = {"atom_signature": utils.atom_order_signature(a)}
        with patch.object(utils.Chem, "MolToSmiles", return_value="O"):
            params["molecule_signature"] = "O"
            self.assertTrue(utils.scan_signature_matches(params, a))
            self.assertFalse(utils.scan_signature_matches(params, b))

    def test_old_settings_without_atom_signature_use_smiles(self):
        a = self._mol([8, 1, 1], [(0, 1), (0, 2)])
        with patch.object(utils.Chem, "MolToSmiles", return_value="O"):
            self.assertTrue(utils.scan_signature_matches({"molecule_signature": "O"}, a))
            self.assertFalse(utils.scan_signature_matches({"molecule_signature": "C"}, a))


if __name__ == "__main__":
    unittest.main()
