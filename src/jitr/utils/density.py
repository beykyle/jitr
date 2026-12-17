"""Analytic and tabulated proton/neutron density utilities.

Tabulated densities ship with the package as one compressed ``.npz`` file per
density model under ``data/densities/`` (e.g. ``d1m.npz``, ``bskg3.npz``).
Each file stores the proton and neutron densities of every nuclide on a
uniform radial grid as float32 (the source tables carry 5-6 significant
digits). The original 11-column ASCII ``.rad`` tables can be converted with
``scripts/convert_density_tables.py`` (see :func:`read_rad_file` and
:func:`write_density_npz`).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import TypeAlias

import numpy as np
import periodictable
from numpy.typing import ArrayLike, NDArray
from scipy.interpolate import PchipInterpolator

from ..data import data_dir

FloatArray: TypeAlias = NDArray[np.float64]
DensityResult: TypeAlias = tuple[FloatArray, FloatArray]
RadialDensity: TypeAlias = Callable[[float | ArrayLike], FloatArray]

DEFAULT_DENSITY_MODEL = "d1m"

# The packaged density tables, loaded on first use by init_density_db().
__DENSITY_MODELS__: list[str] = []
__DENSITY_DB__: dict[str, dict[tuple[int, int], DensityTable]] | None = None
__DENSITY_DIR__ = data_dir / "densities"


@dataclass(frozen=True)
class TwoParameterFermiDensity:
    """Callable two-parameter Fermi density profile.

    Args:
        R: Half-density radius in fm.
        a: Surface diffuseness in fm.
        rho0: Central density normalization. Mutually exclusive with ``N``.
        N: Integrated particle number. Mutually exclusive with ``rho0``.

    Raises:
        ValueError: If neither ``rho0`` nor ``N`` is provided.
    """

    R: float
    a: float
    rho0: float | None = None
    N: float | None = None

    def __post_init__(self) -> None:
        """Validate that at least one normalization is supplied."""
        if self.rho0 is None and self.N is None:
            raise ValueError("Must provide either `rho0` or `N`.")

    def __call__(self, r: float | ArrayLike) -> FloatArray:
        """Evaluate the density on a radial grid.

        Args:
            r: Radial coordinate or coordinates in fm.

        Returns:
            Density values sampled at ``r``.
        """

        return two_parameter_fermi(r, R=self.R, a=self.a, rho0=self.rho0, N=self.N)


def two_parameter_fermi(
    r: float | ArrayLike,
    R: float,
    a: float,
    rho0: float | None = None,
    N: float | None = None,
) -> FloatArray:
    """Return a two-parameter Fermi density.

    Args:
        r: Radial coordinate or coordinates in fm.
        R: Half-density radius in fm.
        a: Surface diffuseness in fm.
        rho0: Central density normalization. Mutually exclusive with ``N``.
        N: Integrated particle number used to normalize the profile.

    Returns:
        Density values sampled at ``r``.

    Raises:
        ValueError: If neither ``rho0`` nor ``N`` is provided.
    """

    r_array = np.asarray(r, dtype=float)
    shape = 1.0 / (1.0 + np.exp((r_array - R) / a))
    if rho0 is None:
        if N is None:
            raise ValueError("Must provide either `rho0` or `N`.")
        rmax = max(R + 20.0 * a, 25.0)
        radial_grid = np.linspace(0.0, rmax, 8001)
        shape_grid = 1.0 / (1.0 + np.exp((radial_grid - R) / a))
        norm = 4.0 * np.pi * np.trapezoid(radial_grid**2 * shape_grid, radial_grid)
        normalization = float(N / norm)
    else:
        normalization = float(rho0)
    return np.asarray(normalization * shape, dtype=float)


def density_from_array(
    r_array: float | ArrayLike,
    rho_array: float | ArrayLike,
    clip_negative: bool = True,
) -> RadialDensity:
    """Wrap a tabulated radial density as a callable interpolator.

    Args:
        r_array: Strictly increasing tabulated radii in fm.
        rho_array: Density values sampled on ``r_array``.
        clip_negative: Whether to clip interpolated negative values to zero.

    Returns:
        A callable density interpolator that returns zero outside the tabulated
        range and exposes ``r_max`` as the maximum tabulated radius.

    Raises:
        ValueError: If the tabulated arrays have different shapes or the radial
            grid is not strictly increasing.
    """

    radii = np.asarray(r_array, dtype=float)
    densities = np.asarray(rho_array, dtype=float)
    if radii.shape != densities.shape:
        raise ValueError("r_array and rho_array must have the same shape.")
    if not np.all(np.diff(radii) > 0):
        raise ValueError("r_array must be strictly increasing.")
    if radii[0] > 1e-12:
        radii = np.concatenate(([0.0], radii))
        densities = np.concatenate(([densities[0]], densities))

    interpolator = PchipInterpolator(radii, densities, extrapolate=False)
    r_max = float(radii[-1])

    def rho(r: float | ArrayLike) -> FloatArray:
        """Evaluate the interpolated density on a radial grid."""

        r_values = np.asarray(r, dtype=float)
        out = np.zeros_like(r_values)
        mask = (r_values >= 0.0) & (r_values <= r_max)
        if mask.any():
            out[mask] = interpolator(r_values[mask])
        if clip_negative:
            out = np.where(out < 0.0, 0.0, out)
        return np.asarray(out, dtype=float)

    rho.r_max = r_max  # type: ignore[attr-defined]
    return rho


@dataclass(frozen=True)
class DensityTable:
    """Tabulated proton and neutron densities for a single nuclide.

    Args:
        A: Atomic mass number.
        Z: Atomic number.
        model: Density-model identifier.
        symbol: Chemical symbol used by the packaged table.
        dr: Nominal radial-grid spacing in fm.
        radial_grid: Tabulated radial grid in fm.
        proton_density_grid: Proton density sampled on ``radial_grid``.
        neutron_density_grid: Neutron density sampled on ``radial_grid``.
    """

    A: int
    Z: int
    model: str
    symbol: str
    dr: float
    radial_grid: FloatArray
    proton_density_grid: FloatArray
    neutron_density_grid: FloatArray

    @cached_property
    def _proton_interpolator(self) -> RadialDensity:
        """The proton-density interpolator, built on first use."""
        return density_from_array(self.radial_grid, self.proton_density_grid)

    @cached_property
    def _neutron_interpolator(self) -> RadialDensity:
        """The neutron-density interpolator, built on first use."""
        return density_from_array(self.radial_grid, self.neutron_density_grid)

    @property
    def N(self) -> int:
        """Return the neutron number."""

        return self.A - self.Z

    def densities(self, r: float | ArrayLike) -> DensityResult:
        """Return proton and neutron densities on the requested radial grid.

        Args:
            r: Radial coordinate or coordinates in fm.

        Returns:
            Tuple of proton and neutron density arrays.
        """

        return self.proton_density(r), self.neutron_density(r)

    def proton_density(self, r: float | ArrayLike) -> FloatArray:
        """Return the proton density on the requested radial grid.

        Args:
            r: Radial coordinate or coordinates in fm.

        Returns:
            Proton density values sampled at ``r``.
        """

        return self._proton_interpolator(np.asarray(r, dtype=float))

    def neutron_density(self, r: float | ArrayLike) -> FloatArray:
        """Return the neutron density on the requested radial grid.

        Args:
            r: Radial coordinate or coordinates in fm.

        Returns:
            Neutron density values sampled at ``r``.
        """

        return self._neutron_interpolator(np.asarray(r, dtype=float))

    def matter_density(self, r: float | ArrayLike) -> FloatArray:
        """Return the total matter density on the requested radial grid.

        Args:
            r: Radial coordinate or coordinates in fm.

        Returns:
            Matter density values sampled at ``r``.
        """

        return self.proton_density(r) + self.neutron_density(r)


def _load_density_npz(path: Path, model: str) -> dict[tuple[int, int], DensityTable]:
    """Load a packaged ``.npz`` density file (written by
    ``scripts/convert_density_tables.py``).

    Args:
        path: Path to the ``.npz`` file.
        model: Density-model identifier for the loaded tables.

    Returns:
        Density tables keyed by ``(A, Z)``.

    Raises:
        ValueError: If the contents are inconsistent.
    """

    with np.load(path) as data:
        Z_arr = data["Z"].astype(int)
        A_arr = data["A"].astype(int)
        n_points = data["n_points"].astype(int)
        dr_arr = data["dr"].astype(float)
        offsets = data["offsets"].astype(int)
        rho_p = data["rho_p"]
        rho_n = data["rho_n"]

    if not (
        Z_arr.shape == A_arr.shape == n_points.shape == dr_arr.shape
        and offsets.shape == (Z_arr.size + 1,)
        and rho_p.shape == rho_n.shape == (offsets[-1],)
    ):
        raise ValueError(f"Density file {path} has inconsistent array shapes.")

    tables: dict[tuple[int, int], DensityTable] = {}
    for i in range(Z_arr.size):
        Z = int(Z_arr[i])
        A = int(A_arr[i])
        key = (A, Z)
        if key in tables:
            raise ValueError(
                f"Duplicate density table for A={A}, Z={Z} in model {model!r}."
            )
        start, stop = int(offsets[i]), int(offsets[i + 1])
        n = int(n_points[i])
        if stop - start != n:
            raise ValueError(f"Density block for A={A}, Z={Z} in {path} is truncated.")
        dr = float(dr_arr[i])
        tables[key] = DensityTable(
            A=A,
            Z=Z,
            model=model,
            symbol=str(periodictable.elements[Z]),
            dr=dr,
            radial_grid=np.arange(n, dtype=float) * dr,
            proton_density_grid=np.asarray(rho_p[start:stop], dtype=float),
            neutron_density_grid=np.asarray(rho_n[start:stop], dtype=float),
        )

    return tables


def init_density_db() -> None:
    """Load the packaged density tables into memory if needed: one model per
    ``<model>.npz`` file."""
    global __DENSITY_DB__
    if __DENSITY_DB__ is not None:
        return
    paths = sorted(__DENSITY_DIR__.glob("*.npz"))
    __DENSITY_MODELS__[:] = [path.stem for path in paths]
    __DENSITY_DB__ = {path.stem: _load_density_npz(path, path.stem) for path in paths}


def density_models() -> list[str]:
    """Return the list of available density models."""

    init_density_db()
    return __DENSITY_MODELS__.copy()


def density_targets(
    model: str = DEFAULT_DENSITY_MODEL,
    Z: int | None = None,
) -> list[tuple[int, int]]:
    """Return the available nuclides for a density model.

    Args:
        model: Density-model identifier.
        Z: Optional atomic-number filter.

    Returns:
        Sorted ``(A, Z)`` target tuples available for ``model``.
    """

    tables = _model_density_tables(model)
    targets = sorted(tables)
    if Z is None:
        return targets
    return [target for target in targets if target[1] == Z]


def density_table(A: int, Z: int, model: str = DEFAULT_DENSITY_MODEL) -> DensityTable:
    """Return the tabulated density table for a nuclide.

    Args:
        A: Atomic mass number.
        Z: Atomic number.
        model: Density-model identifier.

    Returns:
        The packaged density table for ``(A, Z)``.

    Raises:
        KeyError: If no table exists for the requested nuclide/model.
    """

    tables = _model_density_tables(model)
    key = (A, Z)
    if key not in tables:
        raise KeyError(f"No density table for A={A}, Z={Z} in model {model!r}.")
    return tables[key]


def densities(
    A: int,
    Z: int,
    r: float | ArrayLike,
    model: str = DEFAULT_DENSITY_MODEL,
) -> DensityResult:
    """Return proton and neutron densities on the requested radial grid.

    Args:
        A: Atomic mass number.
        Z: Atomic number.
        r: Radial coordinate or coordinates in fm.
        model: Density-model identifier.

    Returns:
        Tuple of proton and neutron density arrays.
    """

    return density_table(A, Z, model=model).densities(r)


def _model_density_tables(model: str) -> dict[tuple[int, int], DensityTable]:
    """Return the loaded density tables for a model."""

    init_density_db()
    if model not in __DENSITY_DB__:
        raise KeyError(f"Unknown density model {model!r}.")
    return __DENSITY_DB__[model]


__all__ = [
    "DEFAULT_DENSITY_MODEL",
    "DensityResult",
    "DensityTable",
    "TwoParameterFermiDensity",
    "densities",
    "density_from_array",
    "density_models",
    "density_table",
    "density_targets",
    "init_density_db",
    "two_parameter_fermi",
]
