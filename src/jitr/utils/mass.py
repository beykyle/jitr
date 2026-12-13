"""Mass-table accessors and simple derived nuclear-mass observables."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .constants import AMU, MASS_E, MASS_N, MASS_P

MassResult = tuple[float, float | None]

# Mass table database initialized at import time from ``utils.__init__``.
__MASS_MODELS__: list[str] = []
__MASS_DB__: pd.DataFrame | None = None
__MASS_DIR__ = (
    Path(__file__).parent.resolve() / Path("./../../data/mass_data/")
).resolve()


def init_mass_db() -> None:
    """Load the packaged mass tables into memory if needed."""
    global __MASS_MODELS__
    global __MASS_DIR__
    global __MASS_DB__

    if __MASS_DIR__ is None:
        __MASS_DIR__ = (
            Path(__file__).parent.resolve() / Path("./../../data/mass_data/")
        ).resolve()
        assert __MASS_DIR__.is_dir()

    if __MASS_DB__ is None:
        __MASS_MODELS__ = ["BMA"]

        mass_excess_table = pd.read_csv(
            __MASS_DIR__ / "mass_BMA.dat",
            header=None,
            names=["Z", "A", "BMA", "err_BMA"],
            dtype={
                "A": "int",
                "Z": "int",
                "BMA": "float",
                "Uncertainty_BMA": "float",
            },
            sep=r"\s+",
        )

        for file in __MASS_DIR__.iterdir():
            if file.is_file() and file.suffix == ".dat" and "BMA" not in file.name:
                name = str(file.with_suffix("").name).removeprefix("mass_")
                __MASS_MODELS__.append(name)
                mass_excess_table = pd.merge(
                    pd.read_csv(
                        file,
                        header=None,
                        names=["Z", "A", f"{name}", f"err_{name}"],
                        dtype={
                            "A": "int",
                            "Z": "int",
                            f"{name}": "float",
                            f"err_{name}": "float",
                        },
                        sep=r"\s+",
                    ),
                    mass_excess_table,
                    on=["A", "Z"],
                    how="outer",
                )

        __MASS_MODELS__ += ["ame2020", "ame2020_est"]
        db = pd.merge(mass_excess_table, read_ame2020(), on=["A", "Z"], how="outer")
        estimated = db["ame2020_estimated"]
        db["ame2020_estimated"] = estimated.astype("boolean").fillna(False)
        __MASS_DB__ = db


#: AME2020 mass table (Wang et al., Chin. Phys. C 45, 030003 (2021)), as distributed
#: by the AMDC: https://www-nds.iaea.org/amdc/ame2020/mass_1.mas20.txt
AME2020_FILE = "mass_1.mas20.txt"


def read_ame2020(path: Path | None = None) -> pd.DataFrame:
    """Read the AME2020 mass excesses (MeV) with their uncertainties.

    Returns one row per nuclide with columns ``A``, ``Z``, ``ame2020`` and
    ``err_ame2020`` (measured values only, NaN for an AME estimate),
    ``ame2020_est`` and ``err_ame2020_est`` (every value, the estimates
    included) and ``ame2020_estimated`` (True for a '#' value: estimated from
    systematic trends, not measured).
    """
    path = __MASS_DIR__.parent / AME2020_FILE if path is None else path
    rows = []
    for line in path.read_text().splitlines()[36:]:
        try:
            Z, A = int(line[9:14]), int(line[14:19])
        except ValueError:
            continue
        value, err = line[28:42], line[42:54]
        rows.append(
            (
                A,
                Z,
                float(value.replace("#", ".")) * 1e-3,
                float(err.replace("#", ".")) * 1e-3,
                "#" in value,
            )
        )
    table = pd.DataFrame(
        rows, columns=["A", "Z", "ame2020_est", "err_ame2020_est", "ame2020_estimated"]
    )
    measured = ~table["ame2020_estimated"]
    table["ame2020"] = table["ame2020_est"].where(measured)
    table["err_ame2020"] = table["err_ame2020_est"].where(measured)
    return table


def mass_db_row(A: int, Z: int) -> pd.DataFrame:
    """Return the matching mass-table row for a nuclide."""
    if __MASS_DB__ is None:
        init_mass_db()
    assert __MASS_DB__ is not None
    return __MASS_DB__[(__MASS_DB__["A"] == A) & (__MASS_DB__["Z"] == Z)]


def mass_models() -> list[str]:
    """Return the list of available mass models."""
    if __MASS_MODELS__ is None:
        init_mass_db()
    assert __MASS_MODELS__ is not None
    return __MASS_MODELS__


def mass_excess(A: int, Z: int, model: str = "ame2020") -> MassResult:
    """Return the mass excess and uncertainty in MeV.

    ``model`` is a column of the mass database (:func:`mass_models`).
    ``"ame2020"`` holds the measured AME2020 values only (NaN for nuclides
    AME2020 estimates); ``"ame2020_est"`` adds the estimates, which
    :func:`is_estimated` flags.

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


def binding_energy(A: int, Z: int, **kwargs: str) -> MassResult:
    """Return the total binding energy and uncertainty in MeV."""
    nuclear_mass = mass(A, Z, **kwargs)
    return -nuclear_mass[0] + Z * MASS_P + (A - Z) * MASS_N, nuclear_mass[1]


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


def is_estimated(A: int, Z: int) -> bool:
    """True if the AME2020 mass of ``(A, Z)`` is an estimate ('#' in the table:
    from systematic trends, not measured); False for a measured mass or a
    nuclide outside AME2020."""
    row = mass_db_row(A, Z)
    return bool(not row.empty and row["ame2020_estimated"].iloc[0])


def two_neutron_separation_energy(
    A: int, Z: int, correlation: str = "independent", **kwargs: str
) -> MassResult:
    """Return the two-neutron separation energy and uncertainty in MeV.

    ``S_2n(A, Z) = M(A-2, Z) + 2 m_n - M(A, Z)``.
    """
    mf = mass(A - 2, Z, **kwargs)
    m0 = mass(A, Z, **kwargs)
    return mf[0] + 2 * MASS_N - m0[0], mass_difference_uncertainty(
        mf[1], m0[1], correlation
    )


def two_proton_separation_energy(
    A: int, Z: int, correlation: str = "independent", **kwargs: str
) -> MassResult:
    """Return the two-proton separation energy and uncertainty in MeV.

    ``S_2p(A, Z) = M(A-2, Z-2) + 2 m_p - M(A, Z)``.
    """
    mf = mass(A - 2, Z - 2, **kwargs)
    m0 = mass(A, Z, **kwargs)
    return mf[0] + 2 * MASS_P - m0[0], mass_difference_uncertainty(
        mf[1], m0[1], correlation
    )


def _separation_energies(A: int, Z: int, model: str) -> list[float]:
    """S_n, S_p, S_2n and S_2p of ``(A, Z)``; a NaN where the daughter is not
    in the table."""
    return [
        f(A, Z, model=model)[0]
        for f in (
            neutron_separation_energy,
            proton_separation_energy,
            two_neutron_separation_energy,
            two_proton_separation_energy,
        )
    ]


def is_bound(A: int, Z: int, model: str = "HFB24") -> bool:
    """True if ``(A, Z)`` is in the model's table and every computable one- and
    two-nucleon separation energy (``S_n``, ``S_p``, ``S_2n``, ``S_2p``) is
    positive: the criterion of :func:`drip_lines` with ``criterion="all"``.

    A separation energy whose daughter is missing from the table is not
    counted: model tables extend past the drip lines, so a missing daughter is
    on the far side (or below the table's lowest Z).
    """
    if np.isnan(mass_excess(A, Z, model=model)[0]):
        return False
    s = [x for x in _separation_energies(A, Z, model) if not np.isnan(x)]
    return bool(s) and all(x > 0 for x in s)


def drip_lines(
    Z: int, model: str = "HFB24", criterion: str = "two_nucleon"
) -> tuple[int | None, int | None]:
    """Return the drip lines ``(A_min, A_max)`` of element ``Z``: its lightest
    and heaviest isotopes in the model's table that are bound by ``criterion``.

    * ``"two_nucleon"`` (default, the conventional two-nucleon drip lines, as
      ELM's ``nuclides.drip_lines``): even A with ``S_2n > 0`` and
      ``S_2p > 0``. A non-computable ``S_2x``, whose daughter is missing from
      the table, is not counted, but at least one must be computable.
    * ``"all"``: any A bound by :func:`is_bound` (every computable one- and
      two-nucleon separation energy positive). These lie at or inside the
      two-nucleon drip lines, or at odd A next to them.

    Unbound pockets inside the range are not reported. ``(None, None)`` if no
    isotope qualifies.
    """
    if criterion not in ("two_nucleon", "all"):
        raise ValueError(f"criterion must be 'two_nucleon' or 'all', not {criterion!r}")
    if __MASS_DB__ is None:
        init_mass_db()
    assert __MASS_DB__ is not None
    db = __MASS_DB__
    As = sorted(int(a) for a in db.loc[(db["Z"] == Z) & db[model].notna(), "A"])
    if criterion == "all":
        bound = [a for a in As if is_bound(a, Z, model=model)]
    else:
        bound = []
        for a in (a for a in As if a % 2 == 0):
            s2n = two_neutron_separation_energy(a, Z, model=model)[0]
            s2p = two_proton_separation_energy(a, Z, model=model)[0]
            if np.isnan(s2n) and np.isnan(s2p):
                continue
            if not (s2n <= 0 or s2p <= 0):
                bound.append(a)
    return (min(bound), max(bound)) if bound else (None, None)


def sample_fermi_energies(
    A: int,
    Z: int,
    n: int,
    model: str = "BMA",
    correlation: str = "independent",
    seed: int | np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Draw ``n`` samples of the neutron and proton Fermi energies (MeV).

    Each is Gaussian with the mean and standard deviation of
    :func:`neutron_fermi_energy` / :func:`proton_fermi_energy` under
    ``correlation`` (see :func:`mass_difference_uncertainty`).

    Assumption: E_F^n and E_F^p are drawn independently. They are differences
    of disjoint pairs of masses (``M(A+1, Z) - M(A-1, Z)`` and
    ``M(A+1, Z+1) - M(A-1, Z-1)``), so this is exact if the four mass errors
    are independent. It ignores the covariances of the mass evaluation (AME
    masses are fitted jointly) and, under ``"cumulative"``, any correlation
    between neighbouring isotopic and isotonic chains.

    Returns:
        ``(E_F^n, E_F^p)``, each of shape ``(n,)``.

    Raises:
        ValueError: if the model has no uncertainty for one of the masses.
    """
    rng = np.random.default_rng(seed)
    out = []
    for fermi_energy in (neutron_fermi_energy, proton_fermi_energy):
        mean, sd = fermi_energy(A, Z, correlation=correlation, model=model)
        if sd is None or np.isnan(mean):
            raise ValueError(
                f"{fermi_energy.__name__}({A}, {Z}) has no {model} uncertainty"
            )
        out.append(mean + sd * rng.standard_normal(n))
    return out[0], out[1]
