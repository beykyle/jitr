"""Mass-table accessors and simple derived nuclear-mass observables."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..data import data_dir
from .constants import AMU, MASS_E, MASS_N, MASS_P

MassResult = tuple[float, float | None]

# The packaged mass tables, loaded on first use by _mass_db().
__MASS_MODELS__: list[str] = []
__MASS_DB__: pd.DataFrame | None = None
__MASS_DIR__ = data_dir / "mass_data"


def _read_table(path: Path, name: str) -> pd.DataFrame:
    """One mass-excess table: columns ``Z, A, <name>, err_<name>`` in MeV."""
    return pd.read_csv(
        path,
        header=None,
        names=["Z", "A", name, f"err_{name}"],
        dtype={"A": "int", "Z": "int", name: "float", f"err_{name}": "float"},
        sep=r"\s+",
    )


def init_mass_db() -> None:
    """Load the packaged mass tables into memory if needed: every
    ``mass_<model>.dat`` merged on ``(A, Z)``, BMA first."""
    global __MASS_DB__
    if __MASS_DB__ is not None:
        return
    __MASS_MODELS__[:] = ["BMA"]
    table = _read_table(__MASS_DIR__ / "mass_BMA.dat", "BMA")
    for path in sorted(__MASS_DIR__.glob("mass_*.dat")):
        name = path.stem.removeprefix("mass_")
        if name == "BMA":
            continue
        __MASS_MODELS__.append(name)
        table = pd.merge(_read_table(path, name), table, on=["A", "Z"], how="outer")
    __MASS_DB__ = table


def mass_db_row(A: int, Z: int) -> pd.DataFrame:
    """Return the matching mass-table row for a nuclide."""
    init_mass_db()
    return __MASS_DB__[(__MASS_DB__["A"] == A) & (__MASS_DB__["Z"] == Z)]


def mass_models() -> list[str]:
    """Return the list of available mass models."""
    init_mass_db()
    return list(__MASS_MODELS__)


def mass_excess(A: int, Z: int, model: str = "ame2020") -> MassResult:
    """Return the mass excess and uncertainty in MeV.

    The uncertainty is ``None`` when the mass table does not include an
    uncertainty for the requested model, or when the nuclide is not found.
    """
    row = mass_db_row(A, Z)
    if row.empty:
        return np.nan, None
    value = float(row[model].iloc[0])
    raw_err = row[f"err_{model}"].iloc[0]
    err: float | None = (
        None if (raw_err is None or np.isnan(raw_err)) else float(raw_err)
    )
    return value, err


def mass(A: int, Z: int, **kwargs: str) -> MassResult:
    """Return the nuclear mass and uncertainty in MeV/c^2."""
    excess = mass_excess(A, Z, **kwargs)
    return A * AMU + excess[0] - Z * MASS_E, excess[1]


def _scale_or_none(value: float | None, scale: float) -> float | None:
    """Multiply ``value`` by ``scale``, or return ``None`` if ``value`` is ``None``."""
    return None if value is None else value * scale


#: Correlation models for the uncertainty of a difference of two tabulated masses.
MASS_CORRELATIONS = ("independent", "cumulative")


def mass_difference_uncertainty(
    u_a: float | None, u_b: float | None, correlation: str = "independent"
) -> float | None:
    """Return the 1-sd uncertainty of ``M_a - M_b`` from the marginal uncertainties.

    Mass tables such as BMA ship one mean and one uncertainty per nucleus but no
    covariance, so the uncertainty of a mass difference (a separation energy, a
    Fermi energy, an isobaric gap) needs an assumption about how the errors of the
    two nuclei are correlated:

    ``"independent"`` (default)
        The two errors are uncorrelated: ``sqrt(u_a**2 + u_b**2)``. This is the
        right choice when nothing is known about the correlation, and it is an
        upper bound for positively correlated errors.

    ``"cumulative"``
        The errors accumulate step by step away from the measured region, like a
        random walk along a line of the chart, so the nucleus with the smaller
        uncertainty shares its whole error with the one further out:
        ``Var(M_a - M_b) = |u_a**2 - u_b**2|``. This is exact for a random walk
        whose marginals are the tabulated ones, and lies between full correlation
        (``(u_a - u_b)**2``) and independence. It is motivated by the smooth,
        monotonic growth of model-averaged errors (e.g. BMA) beyond the last
        measured mass; it is an assumption, not information carried by the table.
        For two nuclei with equal uncertainties it gives zero.

    Returns ``None`` if either uncertainty is missing.
    """
    if correlation not in MASS_CORRELATIONS:
        raise ValueError(
            f"unknown correlation {correlation!r}; expected one of {MASS_CORRELATIONS}"
        )
    if u_a is None or u_b is None:
        return None
    if correlation == "independent":
        return float(np.sqrt(u_a**2 + u_b**2))
    return float(np.sqrt(abs(u_a**2 - u_b**2)))


def neutron_separation_energy(
    A: int, Z: int, correlation: str = "independent", **kwargs: str
) -> MassResult:
    """Return the one-neutron separation energy and uncertainty in MeV.

    ``S_n(A, Z) = M(A-1, Z) + m_n - M(A, Z)``; the uncertainty combines the two
    masses with :func:`mass_difference_uncertainty` under ``correlation``.
    """
    mf = mass(A - 1, Z, **kwargs)
    m0 = mass(A, Z, **kwargs)
    return mf[0] + MASS_N - m0[0], mass_difference_uncertainty(
        mf[1], m0[1], correlation
    )


def proton_separation_energy(
    A: int, Z: int, correlation: str = "independent", **kwargs: str
) -> MassResult:
    """Return the one-proton separation energy and uncertainty in MeV.

    ``S_p(A, Z) = M(A-1, Z-1) + m_p - M(A, Z)``; the uncertainty combines the two
    masses with :func:`mass_difference_uncertainty` under ``correlation``.
    """
    mf = mass(A - 1, Z - 1, **kwargs)
    m0 = mass(A, Z, **kwargs)
    return mf[0] + MASS_P - m0[0], mass_difference_uncertainty(
        mf[1], m0[1], correlation
    )


def neutron_fermi_energy(
    A: int, Z: int, correlation: str = "independent", **kwargs: str
) -> MassResult:
    """Return the neutron Fermi-energy estimate and uncertainty in MeV.

    ``E_F^n = -[S_n(A, Z) + S_n(A+1, Z)] / 2 = -[M(A-1, Z) - M(A+1, Z) + 2 m_n] / 2``.
    The mass of the nucleus itself cancels, so the uncertainty is half that of the
    difference of the two outer masses, ``M(A+1, Z) - M(A-1, Z)``, under
    ``correlation`` (see :func:`mass_difference_uncertainty`):
    ``"independent"`` gives ``0.5 * sqrt(u(A-1)**2 + u(A+1)**2)``,
    ``"cumulative"`` gives ``0.5 * sqrt(|u(A+1)**2 - u(A-1)**2|)``.
    """
    separation_a = neutron_separation_energy(A, Z, **kwargs)
    separation_a1 = neutron_separation_energy(A + 1, Z, **kwargs)
    return -0.5 * (separation_a[0] + separation_a1[0]), _scale_or_none(
        mass_difference_uncertainty(
            mass(A + 1, Z, **kwargs)[1], mass(A - 1, Z, **kwargs)[1], correlation
        ),
        0.5,
    )


def proton_fermi_energy(
    A: int, Z: int, correlation: str = "independent", **kwargs: str
) -> MassResult:
    """Return the proton Fermi-energy estimate and uncertainty in MeV.

    ``E_F^p = -[S_p(A, Z) + S_p(A+1, Z+1)] / 2``
    ``= -[M(A-1, Z-1) - M(A+1, Z+1) + 2 m_p] / 2`` (isotonic line, N fixed).
    The mass of the nucleus itself cancels, so the uncertainty is half that of
    ``M(A+1, Z+1) - M(A-1, Z-1)`` under ``correlation``
    (see :func:`mass_difference_uncertainty`).
    """
    separation_a = proton_separation_energy(A, Z, **kwargs)
    separation_a1 = proton_separation_energy(A + 1, Z + 1, **kwargs)
    return -0.5 * (separation_a[0] + separation_a1[0]), _scale_or_none(
        mass_difference_uncertainty(
            mass(A + 1, Z + 1, **kwargs)[1],
            mass(A - 1, Z - 1, **kwargs)[1],
            correlation,
        ),
        0.5,
    )
