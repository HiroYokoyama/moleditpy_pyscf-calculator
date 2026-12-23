"""XYZ coordinates must survive a comma-decimal numeric locale.

RDKit's Chem.MolFromXYZBlock parses numbers through the C runtime locale and,
under e.g. de_DE, truncates every coordinate to its integer part
(HiroYokoyama/python_molecular_editor#185). utils.mol_from_xyz_block parses the
numbers in Python instead. The locale is process-wide, so each check runs in a
fresh interpreter.
"""

import os
import shutil
import subprocess
import sys
import textwrap

import pytest

pytest.importorskip("rdkit")

UTILS = os.path.normpath(
    os.path.join(os.path.dirname(__file__), "..", "pyscf_calculator", "utils.py")
)

NO_COMMA_LOCALE = 78

SCRIPT = textwrap.dedent(
    f"""
    import importlib.util, locale, sys

    spec = importlib.util.spec_from_file_location("utils_under_test", sys.argv[1])
    utils = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(utils)

    for name in ("xx_comma", "de_DE.UTF-8", "de_DE.utf8", "de_DE", "de-DE", "German"):
        try:
            locale.setlocale(locale.LC_NUMERIC, name)
        except locale.Error:
            continue
        if locale.localeconv()["decimal_point"] == ",":
            break
    else:
        sys.exit({NO_COMMA_LOCALE})

    atoms = "O 0.0000 0.0000 0.1173\\nH 0.0000 0.7572 -0.4692\\nH 0.0000 -0.7572 -0.4692"
    for text in ("3\\nwater\\n" + atoms, atoms):
        mol = utils.mol_from_xyz_block(text)
        assert mol is not None and mol.GetNumAtoms() == 3
        y = mol.GetConformer().GetAtomPosition(1).y
        assert abs(y - 0.7572) < 1e-9, y
    assert utils.mol_from_xyz_block("3\\nbad\\nO 0 0") is None
    assert utils.mol_from_xyz_block("Xx 0 0 0") is None
    print("ok")
    """
)

COMMA_LOCALE = """comment_char %
escape_char /
LC_NUMERIC
decimal_point ","
thousands_sep ""
grouping -1
END LC_NUMERIC
"""


@pytest.fixture
def comma_locale_env(tmp_path):
    """The environment, plus a comma-decimal locale where glibc can build one:
    a stock Linux image or CI runner has none installed."""
    env = dict(os.environ)
    localedef = shutil.which("localedef")
    if sys.platform.startswith("linux") and localedef:
        source = tmp_path / "comma.src"
        source.write_text(COMMA_LOCALE, encoding="ascii")
        # -c: the other categories are left undefined, which is only a warning
        # (and exit status 1).
        subprocess.run(
            [localedef, "-c", "-i", str(source), str(tmp_path / "xx_comma")],
            capture_output=True,
            check=False,
            timeout=60,
        )
        if (tmp_path / "xx_comma" / "LC_NUMERIC").exists():
            env["LOCPATH"] = str(tmp_path)
    return env


def test_mol_from_xyz_block_keeps_fractional_coordinates_under_comma_locale(
    comma_locale_env,
):
    proc = subprocess.run(
        [sys.executable, "-I", "-c", SCRIPT, UTILS],
        capture_output=True,
        check=False,
        env=comma_locale_env,
        text=True,
        timeout=120,
    )
    if proc.returncode == NO_COMMA_LOCALE:
        pytest.skip("no comma-decimal locale is installed and none could be built")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert proc.stdout.strip() == "ok"
