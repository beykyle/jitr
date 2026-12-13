"""Convert a directory of ASCII ``.rad`` density tables into one packaged ``.npz``.

Usage::

    python scripts/convert_density_tables.py <rad_dir> <out.npz>

``<rad_dir>`` holds one ``<Symbol>.rad`` file per element. Each file is a
sequence of blocks: a header line ``Z A n_points dr`` followed by ``n_points``
rows of 11 whitespace-separated columns, of which column 0 (radius in fm),
column 1 (proton density) and column 6 (neutron density) are used. Only those
densities are kept, as float32, on the uniform grid ``np.arange(n_points) * dr``.

The original ``bskg3`` and ``d1m`` tables were committed to the jitr repository
in commit ``71e4ea0`` under ``src/data/densities/<model>/`` and were replaced by
``src/jitr/data/densities/<model>.npz`` (``src/data/`` before 4.0) to stay
under PyPI's file-size limit::

    git show 71e4ea0:src/data/densities/bskg3/Pb.rad

The model name used at runtime is the ``.npz`` file stem.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import periodictable

from jitr.utils.density import DensityTable


def read_rad_file(path: Path, model: str) -> list[DensityTable]:
    """Parse all nuclide blocks from an ASCII ``.rad`` density table.

    The runtime loader (``jitr.utils.density``) reads the packaged ``.npz``
    files instead. Each block starts with a
    header line ``Z A n_points dr`` followed by ``n_points`` rows of 11 columns,
    of which column 0 (radius), column 1 (proton density) and column 6 (neutron
    density) are used. The file stem must be the element symbol for ``Z``.

    Args:
        path: Path to the ``.rad`` file.
        model: Density-model identifier for the parsed tables.

    Returns:
        Parsed density-table records from ``path``.

    Raises:
        ValueError: If the file contents are malformed.
    """

    lines = [line for line in path.read_text().splitlines() if line.strip()]
    symbol = path.stem
    tables: list[DensityTable] = []
    i = 0

    while i < len(lines):
        header = lines[i].split()
        if len(header) != 4:
            raise ValueError(f"Malformed density header in {path}: {lines[i]!r}")

        Z = int(header[0])
        A = int(header[1])
        n_points = int(header[2])
        dr = float(header[3])
        i += 1

        block_lines = lines[i : i + n_points]
        if len(block_lines) != n_points:
            raise ValueError(f"Density block for A={A}, Z={Z} in {path} is truncated.")

        block = np.array(
            [[float(value) for value in line.split()] for line in block_lines],
            dtype=float,
        )
        if block.shape[1] < 7:
            raise ValueError(f"Density block for A={A}, Z={Z} in {path} is malformed.")

        radial_grid = np.ascontiguousarray(block[:, 0], dtype=float)
        proton_density_grid = np.ascontiguousarray(block[:, 1], dtype=float)
        neutron_density_grid = np.ascontiguousarray(block[:, 6], dtype=float)
        expected_symbol = str(periodictable.elements[Z])
        if expected_symbol != symbol:
            raise ValueError(
                f"Density table {path} encodes Z={Z}, "
                f"which maps to {expected_symbol!r}, not {symbol!r}."
            )
        if not np.all(np.diff(radial_grid) > 0.0):
            raise ValueError(f"Radial grid for A={A}, Z={Z} in {path} must increase.")

        tables.append(
            DensityTable(
                A=A,
                Z=Z,
                model=model,
                symbol=symbol,
                dr=dr,
                radial_grid=radial_grid,
                proton_density_grid=proton_density_grid,
                neutron_density_grid=neutron_density_grid,
            )
        )
        i += n_points

    return tables


def write_density_npz(tables: list[DensityTable], path: Path) -> None:
    """Pack density tables into a compressed ``.npz`` file.

    The radial grid is not stored: every table must be tabulated on a uniform
    grid ``np.arange(n_points) * dr`` (checked here), so it is rebuilt on load.
    Densities are stored as float32; nuclides may have different ``n_points``.

    Layout (``format_version`` = 1)::

        Z, A, n_points : int16   (N,)
        dr             : float64 (N,)
        offsets        : int64   (N + 1,)   cumulative n_points, starting at 0
        rho_p, rho_n   : float32 (M,)       densities of nuclide i are
                                            rho[offsets[i]:offsets[i + 1]]

    Args:
        tables: Density tables to pack.
        path: Output ``.npz`` path.

    Raises:
        ValueError: If a table is not on a uniform radial grid or if two tables
            share the same ``(A, Z)``.
    """

    seen: set[tuple[int, int]] = set()
    n_points = np.empty(len(tables), dtype=np.int64)
    for i, table in enumerate(tables):
        key = (table.A, table.Z)
        if key in seen:
            raise ValueError(f"Duplicate density table for A={table.A}, Z={table.Z}.")
        seen.add(key)
        n = table.radial_grid.size
        expected = np.arange(n, dtype=float) * table.dr
        if not np.allclose(table.radial_grid, expected, rtol=0.0, atol=1e-9):
            raise ValueError(
                f"Density table for A={table.A}, Z={table.Z} is not on a uniform "
                f"radial grid with dr={table.dr}."
            )
        n_points[i] = n

    offsets = np.concatenate(([0], np.cumsum(n_points)))
    np.savez_compressed(
        path,
        format_version=np.int64(1),
        Z=np.array([t.Z for t in tables], dtype=np.int16),
        A=np.array([t.A for t in tables], dtype=np.int16),
        n_points=n_points.astype(np.int16),
        dr=np.array([t.dr for t in tables], dtype=np.float64),
        offsets=offsets.astype(np.int64),
        rho_p=np.concatenate([t.proton_density_grid for t in tables]).astype(
            np.float32
        ),
        rho_n=np.concatenate([t.neutron_density_grid for t in tables]).astype(
            np.float32
        ),
    )


def convert(rad_dir: Path, out_path: Path) -> int:
    """Read every ``*.rad`` in ``rad_dir`` and write ``out_path``.

    Returns:
        Number of nuclides written.
    """

    model = out_path.stem
    tables: list[DensityTable] = []
    rad_files = sorted(rad_dir.glob("*.rad"))
    if not rad_files:
        raise FileNotFoundError(f"No .rad files found in {rad_dir}")
    for path in rad_files:
        tables.extend(read_rad_file(path, model=model))
    write_density_npz(tables, out_path)
    return len(tables)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("rad_dir", type=Path, help="directory of <Symbol>.rad files")
    parser.add_argument("out", type=Path, help="output .npz path; stem = model name")
    args = parser.parse_args(argv)
    n = convert(args.rad_dir, args.out)
    print(f"wrote {n} nuclides to {args.out} ({args.out.stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
