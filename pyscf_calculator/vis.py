import logging
import os

import numpy as np
import pyvista as pv
from PySide6.QtGui import QColor

logger = logging.getLogger(__name__)


def parse_cube_data(filename):
    """
    Parses a Gaussian Cube file and returns raw data structures.
    Robust version with strict checks for file format.
    """
    if not filename or not os.path.exists(filename):
        raise FileNotFoundError(f"File not found: {filename}")
    if os.path.getsize(filename) > 256 * 1024 * 1024:
        raise ValueError("Cube file exceeds the 256 MiB loading limit.")

    with open(filename, "r") as f:
        lines = f.readlines()

    if len(lines) < 6:
        raise ValueError("File too short to be a Cube file.")

    # --- Header Parsing ---
    try:
        # Line 3: Natoms, Origin
        tokens = lines[2].split()
        if len(tokens) < 4:
            raise ValueError("Invalid Origin line")
        n_atoms_raw = int(tokens[0])
        n_atoms = abs(n_atoms_raw)
        origin_raw = np.array(
            [float(t.replace("D", "E").replace("d", "e")) for t in tokens[1:4]]
        )

        def parse_vec(line):
            t = line.split()
            if len(t) < 4:
                raise ValueError("Invalid Axis line")
            return int(t[0]), np.array(
                [float(v.replace("D", "E").replace("d", "e")) for v in t[1:4]]
            )

        nx, x_vec_raw = parse_vec(lines[3])
        ny, y_vec_raw = parse_vec(lines[4])
        nz, z_vec_raw = parse_vec(lines[5])

        is_angstrom_header = nx < 0 or ny < 0 or nz < 0
        nx, ny, nz = abs(nx), abs(ny), abs(nz)
        if not all(
            np.all(np.isfinite(v))
            for v in (origin_raw, x_vec_raw, y_vec_raw, z_vec_raw)
        ):
            raise ValueError("Cube header contains nonfinite coordinates.")
        if min(nx, ny, nz) == 0 or nx * ny * nz > 2_000_000:
            raise ValueError("Cube grid must contain 1 to 2,000,000 points.")

    except (ValueError, IndexError) as e:
        raise ValueError(f"Header parsing failed: {e}") from e

    # --- Atoms Parsing ---
    atoms = []
    current_line = 6

    for _ in range(n_atoms):
        if current_line >= len(lines):
            raise ValueError("Incomplete cube atom block")
        line = lines[current_line].split()
        current_line += 1

        try:
            if len(line) < 5:
                # Potentially empty line or malformed
                raise ValueError("Malformed cube atom line")
            atomic_num = int(line[0])
            charge, x, y, z = [
                float(v.replace("D", "E").replace("d", "e")) for v in line[1:5]
            ]
            if not np.all(np.isfinite([charge, x, y, z])):
                raise ValueError("Nonfinite cube atom coordinates")
            atoms.append((atomic_num, np.array([x, y, z])))
        except (ValueError, IndexError) as exc:
            raise ValueError("Malformed cube atom line") from exc

    # A negative atom count means the cube holds several data sets. The
    # DSET_IDS block (count + that many ids, possibly wrapped) sits *after*
    # the atom lines -- skipping a line before them consumed the first atom.
    n_datasets = int(tokens[4]) if len(tokens) > 4 else 1
    identifiers = []
    if n_atoms_raw < 0 and current_line < len(lines):
        try:
            parts = lines[current_line].split()
            n_datasets = int(parts[0])
            identifiers = [int(value) for value in parts[1:]]
            current_line += 1
            while len(identifiers) < n_datasets and current_line < len(lines):
                identifiers.extend(int(value) for value in lines[current_line].split())
                current_line += 1
            if len(identifiers) != n_datasets:
                raise ValueError("Incomplete cube dataset identifiers")
        except (ValueError, IndexError) as exc:
            raise ValueError("Malformed cube dataset identifiers") from exc
    if n_datasets < 1 or nx * ny * nz * n_datasets > 2_000_000:
        raise ValueError("Cube dataset size exceeds the loading limit.")

    # --- Volumetric Data Parsing ---
    # Find start of data
    while current_line < len(lines):
        line_content = lines[current_line].strip()
        parts = line_content.split()
        if not parts:
            current_line += 1
            continue

        break

    if current_line >= len(lines):
        # Allow header-only validation if explicitly requested?
        # But for 'data', we need data.
        # Fallback for empty data
        raise ValueError("Cube contains no volumetric data")
    else:
        # (np.fromstring with sep= is deprecated; this also stops at the
        # first non-number, as it did.)
        tokens = " ".join(lines[current_line:]).split()
        try:
            data_values = np.array(
                [t.replace("D", "E").replace("d", "e") for t in tokens], dtype=float
            )
        except ValueError as exc:
            raise ValueError("Malformed cube volumetric data") from exc

    n_points = nx * ny * nz
    expected_size = n_points * n_datasets
    actual_size = len(data_values)

    if actual_size != expected_size:
        raise ValueError(
            f"Cube data size mismatch: expected {expected_size}, found {actual_size}"
        )
    if not np.all(np.isfinite(data_values)):
        raise ValueError("Cube contains nonfinite volumetric values")

    if n_datasets > 1:
        # Values are interleaved point by point; the first n_points of the
        # mixed stream belong to no single orbital.
        data_values = data_values[0 : n_points * n_datasets : n_datasets]

    return {
        "atoms": atoms,
        "origin": origin_raw,
        "x_vec": x_vec_raw,
        "y_vec": y_vec_raw,
        "z_vec": z_vec_raw,
        "dims": (nx, ny, nz),
        "data_flat": data_values,
        "is_angstrom_header": is_angstrom_header,
        # Only the first data set is kept (above); callers report which.
        "n_datasets": n_datasets,
        "dataset_ids": identifiers,
    }


def atom_coordinates(meta):
    """(N, 3) atom positions of a parsed cube, in Angstrom."""
    coords = np.array([xyz for _z, xyz in meta["atoms"]], dtype=float).reshape(-1, 3)
    return coords if meta["is_angstrom_header"] else coords * 0.529177210903


def dataset_note(meta, filename=None):
    """A line saying which data set of a multi-data-set cube is shown,
    or None for an ordinary single-data-set cube."""
    n_datasets = meta.get("n_datasets", 1) if meta else 1
    if n_datasets <= 1:
        return None
    ids = meta.get("dataset_ids") or []
    name = os.path.basename(filename) if filename else "cube"
    which = f"dataset id {ids[0]}" if ids else "the first dataset"
    return f"{name} holds {n_datasets} datasets; showing {which} (1 of {n_datasets})."


def build_grid_from_meta(meta):
    """
    Reconstructs the PyVista grid.
    """
    nx, ny, nz = meta["dims"]
    origin = meta["origin"].copy()
    x_vec = meta["x_vec"].copy()
    y_vec = meta["y_vec"].copy()
    z_vec = meta["z_vec"].copy()

    # Units Handling
    BOHR_TO_ANGSTROM = 0.529177210903
    convert_to_ang = True
    if meta["is_angstrom_header"]:
        convert_to_ang = False

    if convert_to_ang:
        origin *= BOHR_TO_ANGSTROM
        x_vec *= BOHR_TO_ANGSTROM
        y_vec *= BOHR_TO_ANGSTROM
        z_vec *= BOHR_TO_ANGSTROM

    # Grid Points Generation
    x_range = np.arange(nx)
    y_range = np.arange(ny)
    z_range = np.arange(nz)

    gx, gy, gz = np.meshgrid(x_range, y_range, z_range, indexing="ij")

    gx_f = gx.flatten(order="F")
    gy_f = gy.flatten(order="F")
    gz_f = gz.flatten(order="F")

    points = (
        origin + np.outer(gx_f, x_vec) + np.outer(gy_f, y_vec) + np.outer(gz_f, z_vec)
    )

    grid = pv.StructuredGrid()
    grid.points = points
    grid.dimensions = [nx, ny, nz]

    # Data Mapping
    raw_data = meta["data_flat"]
    vol_3d = raw_data.reshape((nx, ny, nz), order="C")
    grid.point_data["values"] = vol_3d.flatten(order="F")

    return grid


# What tearing down a pyvista actor can raise: the render window is already
# gone (RuntimeError) or the host has no 3D manager (AttributeError).
_GONE = (RuntimeError, AttributeError)
# What reading / gridding a cube can raise.
_CUBE_ERRORS = (OSError, ValueError, KeyError, IndexError)


class _Visualizer:
    """Common plotter lookup. Never cache the plotter: the host can rebuild
    it, and a cached one outlives its render window."""

    def __init__(self, mw):
        self.mw = mw

    @property
    def plotter(self):
        plotter = getattr(getattr(self.mw, "view_3d_manager", None), "plotter", None)
        if plotter is None:
            return None
        try:
            return plotter if plotter.ren_win else None
        except _GONE as exc:  # render window already closed
            logger.debug("plotter unavailable: %s", exc)
            return None


class CubeVisualizer(_Visualizer):
    def __init__(self, mw):
        super().__init__(mw)
        self.current_grid = None
        self.actors = {}  # Store actors by key
        self.data_max = 1.0
        # Why the last load failed / what it chose to show, for the UI log.
        self.last_error = None
        self.load_note = None
        self.dataset_ids = []

    def load_file(self, filename):
        self.current_grid = self.atom_coords = None
        self.last_error = self.load_note = None
        self.dataset_ids = []
        try:
            meta = parse_cube_data(filename)
            self.current_grid = build_grid_from_meta(meta)
            self.atom_coords = atom_coordinates(meta)
        except _CUBE_ERRORS as e:
            logger.warning("Error loading cube: %s", e)
            self.last_error = str(e) or type(e).__name__
            return False
        self.dataset_ids = list(meta.get("dataset_ids") or [])
        self.load_note = dataset_note(meta, filename)
        if self.load_note:
            logger.info("%s", self.load_note)
        flat_data = self.current_grid.point_data["values"]
        self.data_max = float(np.max(np.abs(flat_data))) if len(flat_data) else 1.0
        return True

    def update_iso(self, isovalue, color_p, color_n, opacity, use_comp_color=False):
        if not self.current_grid:
            return
        self.clear_actors()
        if isovalue is None or not isinstance(isovalue, (int, float)):
            return
        plotter = self.plotter
        if plotter is None:
            return

        if use_comp_color:
            c = QColor(color_p)
            color_n = QColor.fromHsv(
                (c.hue() + 180) % 360, c.saturation(), c.value()
            ).name()

        # Driven by the isovalue / opacity controls (Qt slots): a VTK error
        # must be logged, not escape and abort the host application.
        try:
            for key, level, color in (
                ("p", isovalue, color_p),
                ("n", -isovalue, color_n),
            ):
                iso = self.current_grid.contour(isosurfaces=[level])
                if iso.n_points > 0:
                    self.actors[key] = plotter.add_mesh(
                        iso,
                        color=color,
                        opacity=opacity,
                        name=f"pyscf_iso_{key}",
                        reset_camera=False,
                    )
            plotter.render()
        except Exception:
            logger.exception("isosurface update failed")

    def clear_actors(self):
        plotter = self.plotter
        if plotter is not None:
            for name in ("pyscf_iso_p", "pyscf_iso_n"):
                try:
                    plotter.remove_actor(name)
                except _GONE as exc:
                    logger.debug("remove %s skipped: %s", name, exc)
        self.actors.clear()
        # No render here: the caller renders, and rendering while the
        # dialog closes crashes VTK.


class MappedVisualizer(_Visualizer):
    def __init__(self, mw):
        super().__init__(mw)
        self.grid_surf = None
        self.grid_prop = None
        self.actor = None
        self.data_surf_max = 1.0
        self.data_prop_range = (-0.1, 0.1)
        # Why the last load / range / draw failed, and what a multi-data-set
        # cube shows, for the UI log (otherwise only in the Python log).
        self.last_error = None
        self.load_note = None

    def load_files(self, surf_file, prop_file):
        self.grid_surf = self.grid_prop = self.atom_coords = None
        self.last_error = self.load_note = None
        try:
            meta_surf = parse_cube_data(surf_file)
            meta_prop = parse_cube_data(prop_file)
            grid_surf = build_grid_from_meta(meta_surf)
            grid_prop = build_grid_from_meta(meta_prop)
        except _CUBE_ERRORS as e:
            logger.warning("Error loading mapped cubes: %s", e)
            self.last_error = str(e) or type(e).__name__
            return False
        notes = [
            n
            for n in (
                dataset_note(meta_surf, surf_file),
                dataset_note(meta_prop, prop_file),
            )
            if n
        ]
        self.load_note = " ".join(notes) or None
        self.grid_surf, self.grid_prop = grid_surf, grid_prop
        self.atom_coords = atom_coordinates(meta_surf)
        flat_s = self.grid_surf.point_data["values"]
        if len(flat_s) > 0:
            self.data_surf_max = float(np.max(np.abs(flat_s)))
        flat_p = self.grid_prop.point_data["values"]
        if len(flat_p) > 0:
            self.data_prop_range = (float(np.min(flat_p)), float(np.max(flat_p)))
        return True

    def _sampled_surface(self, iso_val):
        """The iso_val surface of the density with the property sampled
        onto it (point data "values"), or None when there is no surface."""
        iso = self.grid_surf.contour([iso_val], scalars="values")
        if iso.n_points == 0:
            return None
        mapped = iso.sample(self.grid_prop)
        if mapped is None or mapped.n_points == 0:
            return None
        valid = mapped.point_data.get("vtkValidPointMask")
        if valid is not None and not np.all(valid):
            raise ValueError(
                "The property cube does not cover the complete density surface."
            )
        return mapped

    def get_mapped_range(self, iso_val):
        """(min, max) of the property on the isosurface; (-0.1, 0.1) when
        there is none."""
        if not self.grid_surf or not self.grid_prop:
            return (-0.1, 0.1)
        try:
            mapped = self._sampled_surface(iso_val)
        except (ValueError, RuntimeError, TypeError) as exc:
            logger.warning("mapped range unavailable: %s", exc)
            self.last_error = str(exc) or type(exc).__name__
            return (-0.1, 0.1)
        mvals = None if mapped is None else mapped.point_data.get("values")
        if mvals is None or len(mvals) == 0:
            return (-0.1, 0.1)
        return (float(mvals.min()), float(mvals.max()))

    def update_mesh(self, iso_val, opacity, cmap="jet", clim=None, title="ESP (a.u.)"):
        """Draw the mapped surface. False when it could not be drawn (the
        reason is in last_error); True otherwise, also for no surface."""
        if not self.grid_surf or not self.grid_prop:
            return False
        self.clear_actors()
        plotter = self.plotter
        if plotter is None:
            return True
        raw = self.data_prop_range if clim is None else clim
        # VTK falls back to the data range for a reversed (min > max) range.
        lo, hi = sorted((float(raw[0]), float(raw[1])))
        if hi - lo < 1e-12:
            lo, hi = lo - 1e-6, hi + 1e-6
        clim = [lo, hi] if isinstance(raw, list) else (lo, hi)
        # Driven by the ESP mapping controls (Qt slots): log, never raise.
        try:
            mapped = self._sampled_surface(iso_val)
            if mapped is None:
                return True
            self.actor = plotter.add_mesh(
                mapped,
                scalars="values",
                cmap=cmap,
                clim=clim,
                smooth_shading=True,
                opacity=opacity,
                name="pyscf_mapped",
                reset_camera=False,
                scalar_bar_args={"title": title},
            )
            plotter.render()
        except Exception as exc:
            logger.exception("mapped surface update failed")
            self.last_error = str(exc) or type(exc).__name__
            return False
        self.last_error = None
        return True

    def clear_actors(self):
        plotter = self.plotter
        if plotter is None:
            return
        try:
            if self.actor:
                plotter.remove_actor(self.actor)
                self.actor = None
            plotter.remove_actor("pyscf_mapped")
        except _GONE as exc:
            logger.debug("mapped actor removal skipped: %s", exc)
        # No render here (see CubeVisualizer.clear_actors).
