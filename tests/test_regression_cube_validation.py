import pytest

from audit_helpers import load_module


@pytest.mark.parametrize("dimensions,data", [
    ((0, 1, 1), ""), ((1000, 1000, 1000), "0"),
    ((2, 1, 1), "0"), ((1, 1, 1), "nan"), ((1, 1, 1), "broken"),
])
def test_invalid_cube_rejected_before_rendering(monkeypatch, tmp_path, dimensions, data):
    mod = load_module(monkeypatch, "vis")
    path = tmp_path / "invalid.cube"
    nx, ny, nz = dimensions
    path.write_text(f"comment\ncomment\n0 0 0 0\n{nx} 1 0 0\n{ny} 0 1 0\n{nz} 0 0 1\n{data}", encoding="utf-8")
    with pytest.raises(ValueError):
        mod.parse_cube_data(str(path))


@pytest.mark.parametrize("origin,atom,dataset,data", [
    ("nan 0 0", "1 0 0 0 0", "1 1", "0"),
    ("0 0 0", "1 0 inf 0 0", "1 1", "0"),
    ("0 0 0", "1 0 0 0 0", "1 bogus", "0"),
    ("0 0 0", "1 0 0 0 0", "1 1", "garbage\n0"),
])
def test_malformed_cube_metadata_is_rejected(monkeypatch, tmp_path, origin, atom, dataset, data):
    mod = load_module(monkeypatch, "vis")
    path = tmp_path / "metadata.cube"
    path.write_text(f"comment\ncomment\n-1 {origin}\n1 1 0 0\n1 0 1 0\n1 0 0 1\n{atom}\n{dataset}\n{data}", encoding="utf-8")
    with pytest.raises(ValueError):
        mod.parse_cube_data(str(path))


def test_non_utf8_comment_and_invalid_fifth_token_and_mixed_axis_signs(monkeypatch, tmp_path):
    mod = load_module(monkeypatch, "vis")
    # Non-UTF-8 bytes in comments are replaced cleanly instead of raising UnicodeDecodeError
    p_bytes = tmp_path / "latin1.cube"
    p_bytes.write_bytes(
        b"caf\xe9 cube\ncomment 2\n1 0 0 0\n1 1 0 0\n1 0 1 0\n1 0 0 1\n1 0 0 0 0\n0.5\n"
    )
    meta = mod.parse_cube_data(str(p_bytes))
    assert meta["dims"] == (1, 1, 1)

    # Invalid 5th token on line 3 raises clean Header parsing ValueError
    p_bad_tok = tmp_path / "bad_nval.cube"
    p_bad_tok.write_text(
        "c1\nc2\n1 0 0 0 bogus\n1 1 0 0\n1 0 1 0\n1 0 0 1\n1 0 0 0 0\n0.5\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Header parsing failed"):
        mod.parse_cube_data(str(p_bad_tok))

    # Per-axis Bohr/Angstrom signs: nx < 0 (Angstrom), ny > 0 (Bohr), nz > 0 (Bohr)
    from types import SimpleNamespace

    p_mixed = tmp_path / "mixed.cube"
    p_mixed.write_text(
        "c1\nc2\n1 0 0 0\n-2 1.0 0 0\n2 0 1.0 0\n2 0 0 1.0\n1 0 0 0 0\n"
        + " ".join(["0.0"] * 8)
        + "\n",
        encoding="utf-8",
    )
    grid = SimpleNamespace(point_data={})
    mod.pv.StructuredGrid.return_value = grid
    meta_mixed = mod.parse_cube_data(str(p_mixed))
    assert meta_mixed["axis_angstrom"] == (True, False, False)
    mod.build_grid_from_meta(meta_mixed)
    pts = grid.points
    # x step = 1.0 Angstrom (not scaled), y & z steps = 1.0 Bohr = 0.529177... Angstrom
    assert pts[:, 0].max() == pytest.approx(1.0, abs=1e-9)
    assert pts[:, 1].max() == pytest.approx(0.529177210903, abs=1e-9)
    assert pts[:, 2].max() == pytest.approx(0.529177210903, abs=1e-9)
