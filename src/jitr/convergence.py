r"""Choose and check the mesh of an R-matrix calculation.

A calculation is set by three numbers, kept in :class:`MeshSettings`: the
channel radius ``a``, the number of Lagrange-Legendre basis functions ``N`` and
the largest partial wave ``lmax``.

:func:`suggest_mesh` gives a starting point from the physics:

* ``a`` = ``1.2 A^{1/3} + margin_fm``. The R-matrix matching is exact anywhere
  outside the nuclear potential, so the radius only has to contain the
  potential's tail, at every energy. (A margin of a few wavelengths would grow
  without bound at low energy: 900 fm per wavelength at 1 keV.)
* ``N`` = ``zeros_per_node * ceil(k_in a / pi)``, with the largest *local*
  wavenumber ``k_in = sqrt(k^2 + 2 mu V_0) / hbar c`` inside a well of depth
  ``V_0`` (``depth_MeV``). The asymptotic ``k`` alone undersamples the interior
  at low energy (``k -> 0`` at keV energies while ``k_in`` stays near
  1.5 fm^-1).
* ``lmax`` = :func:`jitr.utils.suggest_lmax` at the largest ``k``.

:func:`converge` then checks the settings against refinements, one axis at a
time (a larger radius, more basis functions, more partial waves), and refines
every axis whose refinement changes the observables by more than ``rtol``,
until none does, and then requires the result to agree with a much larger
:func:`reference_mesh` to ``rtol`` (else :class:`ConvergenceError`). The
metric (:func:`max_deviation`) is the largest relative deviation of positive
observables (cross sections, transmission coefficients) and the largest
absolute deviation of signed, bounded ones (``A_y``).

The result is a small, JSON-serialisable :class:`MeshSettings`: the settings a
campaign shares between its likelihood evaluations.

Kinematics: :meth:`jitr.reactions.Reaction.kinematics` uses the
semi-relativistic (Ingemarsson) wavenumber and reduced mass by default, so the
Schrodinger equation is solved with the relativistic CM momentum. For
n + 208Pb the classical ``k`` is 0.8 % smaller at 30 MeV, 2.5 % at 100 MeV and
7 % at 300 MeV; the mesh sizes follow ``k``, so check with the kinematics used
in production.
"""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Callable, Mapping

import numpy as np

from .utils.constants import HBARC
from .utils.utils import suggest_lmax


@dataclasses.dataclass(frozen=True)
class MeshSettings:
    """Channel radius (fm), number of basis functions and largest partial wave."""

    radius_fm: float
    nbasis: int
    lmax: int

    def __post_init__(self):
        # plain Python types, so that the settings serialise to JSON; integers
        # must be integral (numpy integers are accepted)
        for name in ("nbasis", "lmax"):
            value = getattr(self, name)
            if int(value) != value:
                raise ValueError(f"{name} must be an integer, not {value}")
            object.__setattr__(self, name, int(value))
        object.__setattr__(self, "radius_fm", float(self.radius_fm))

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, d: Mapping) -> MeshSettings:
        return cls(float(d["radius_fm"]), int(d["nbasis"]), int(d["lmax"]))

    def to_json(self) -> str:
        return json.dumps(self.to_dict())

    @classmethod
    def from_json(cls, s: str) -> MeshSettings:
        return cls.from_dict(json.loads(s))


def suggest_mesh(
    A: int,
    kinematics,
    margin_fm: float = 9.0,
    depth_MeV: float = 50.0,
    zeros_per_node: int = 4,
    lmax_margin: int = 5,
) -> MeshSettings:
    """Starting mesh for a target of mass number ``A`` at ``kinematics`` (one
    energy or an energy grid: the largest wavenumber sizes the mesh). See the
    module docstring for the rules."""
    k = np.atleast_1d(np.asarray(kinematics.k, float))
    mu = np.atleast_1d(np.asarray(kinematics.mu, float))
    radius = 1.2 * A ** (1 / 3) + margin_fm
    k_in = np.max(np.sqrt(k**2 + 2 * mu * depth_MeV / HBARC**2))
    nbasis = zeros_per_node * int(np.ceil(k_in * radius / np.pi))
    return MeshSettings(float(radius), nbasis, suggest_lmax(k, radius, lmax_margin))


#: observables compared by absolute rather than relative deviation (signed and
#: bounded by 1, so relative deviations blow up at their zeros)
ABSOLUTE = ("Ay",)

#: floors below which an observable is compared absolutely (deviation relative
#: to the floor): integrated cross sections (mb), e.g. the reaction cross
#: section of a proton far below the Coulomb barrier, which is zero to
#: numerical precision; and ``dsdo`` (mb/sr), whose deep backward minima at
#: high energy fall far below what elastic-scattering measurements reach
#: (about 1e-4 mb/sr): 1e-7 mb/sr at 150-180 deg for p + 208Pb at 200 MeV,
#: 1e-12 mb/sr for n + 208Pb at 300 MeV, where converging them relatively
#: would take meshes far larger than any measured angle needs. ``Ay`` is not
#: compared at angles where ``dsdo`` is below its floor. Pass other floors
#: (``functools.partial(max_deviation, floors=...)``) to change this.
FLOORS = {"rxn": 1e-3, "t": 1e-3, "dsdo": 1e-4}


def deviations(
    y: Mapping[str, np.ndarray],
    y_ref: Mapping[str, np.ndarray],
    absolute=ABSOLUTE,
    floors: Mapping[str, float] = FLOORS,
) -> dict[str, float]:
    """Largest deviation of ``y`` from ``y_ref``, per observable.

    Relative, ``|y - y_ref| / max(|y_ref|, floors.get(name, 0))``, except for
    the names in ``absolute``: ``|y - y_ref|``. Non-finite values give ``inf``.
    With a ``"dsdo"`` floor, ``"Ay"`` is left out at the angles where the
    reference ``"dsdo"`` is below it. Every angle is judged by its own cross
    section, so the result does not depend on which other angles are in the
    grid (e.g. on a Coulomb forward peak).
    """
    out = {}
    for name, ref in y_ref.items():
        a, b = np.asarray(y[name]), np.asarray(ref)
        d = np.abs(a - b)
        if name not in absolute:
            d = d / np.maximum(np.abs(b), floors.get(name, 0.0))
        if name == "Ay" and "dsdo" in y_ref and "dsdo" in floors:
            d = d[np.asarray(y_ref["dsdo"]) >= floors["dsdo"]]
        out[name] = (
            float(np.max(d, initial=0.0)) if np.all(np.isfinite(d)) else float("inf")
        )
    return out


def max_deviation(
    y: Mapping[str, np.ndarray],
    y_ref: Mapping[str, np.ndarray],
    absolute=ABSOLUTE,
    floors: Mapping[str, float] = FLOORS,
) -> float:
    """Largest deviation of ``y`` from ``y_ref`` over every observable
    (:func:`deviations`)."""
    return max(deviations(y, y_ref, absolute, floors).values(), default=0.0)


class ConvergenceError(RuntimeError):
    """:func:`converge` failed; ``report`` holds what it found."""

    def __init__(self, message: str, report: dict):
        super().__init__(message)
        self.report = report


#: one refinement step per axis: radius + 3 fm, basis x 1.25, lmax + 5
def _refine(s: MeshSettings, axis: str) -> MeshSettings:
    if axis == "radius_fm":
        # keep the points per fm when the radius grows
        n = int(np.ceil(s.nbasis * (s.radius_fm + 3.0) / s.radius_fm))
        return MeshSettings(s.radius_fm + 3.0, n, s.lmax)
    if axis == "nbasis":
        return dataclasses.replace(s, nbasis=int(np.ceil(1.25 * s.nbasis)))
    return dataclasses.replace(s, lmax=s.lmax + 5)


AXES = ("radius_fm", "nbasis", "lmax")


def reference_mesh(s: MeshSettings) -> MeshSettings:
    """A much larger mesh to check ``s`` against: radius + 6 fm, twice the
    basis functions per fm, lmax + 20 (as ELM's convergence references)."""
    radius = s.radius_fm + 6.0
    nbasis = int(np.ceil(2 * s.nbasis * radius / s.radius_fm))
    return MeshSettings(radius, nbasis, s.lmax + 20)


def converge(
    observables: Callable[[MeshSettings], Mapping[str, np.ndarray]],
    start: MeshSettings,
    rtol: float = 1e-3,
    max_steps: int = 8,
    metric: Callable = max_deviation,
) -> tuple[MeshSettings, dict]:
    """Refine ``start`` until a refinement of each axis changes
    ``observables(settings)`` by less than ``rtol`` under ``metric(y, y_ref)``
    (:func:`max_deviation`; use :func:`functools.partial` to change its
    options); then require agreement with :func:`reference_mesh` to ``rtol``.

    Returns the converged settings and a report: ``history`` (per step, the
    settings and the deviation caused by refining each axis), ``reference``
    (the reference settings) and ``reference_deviation``.

    Raises :class:`ConvergenceError` if not converged within ``max_steps``,
    or if the reference deviates by ``rtol`` or more (a contribution that a
    single refinement step does not reach, e.g. partial waves above
    ``lmax + 5``). The message names the axes (the deviation with each axis
    set alone to its reference value) and the observables.
    """
    s, history = start, []
    y = observables(s)
    for _ in range(max_steps):
        devs = {axis: metric(observables(_refine(s, axis)), y) for axis in AXES}
        history.append(dict(settings=s.to_dict(), deviation=devs))
        failing = [axis for axis in AXES if not devs[axis] < rtol]
        if not failing:
            break
        for axis in failing:
            s = _refine(s, axis)
        y = observables(s)
    else:
        raise ConvergenceError(
            f"not converged to {rtol} in {max_steps} steps: {history}",
            dict(history=history, rtol=rtol),
        )
    ref = reference_mesh(s)
    y_ref = observables(ref)
    report = dict(
        history=history,
        rtol=rtol,
        reference=ref.to_dict(),
        reference_deviation=metric(y, y_ref),
    )
    if not report["reference_deviation"] < rtol:
        by_axis = {axis: metric(observables(_toward(s, ref, axis)), y) for axis in AXES}
        by_observable = deviations(y, y_ref)
        raise ConvergenceError(
            f"{s} passes each refinement step but deviates from the reference "
            f"{ref} by {report['reference_deviation']:.2e} >= rtol = {rtol}; "
            f"by axis (alone at its reference value): {by_axis}; "
            f"by observable: {by_observable}",
            report | dict(reference_deviation_by_axis=by_axis),
        )
    return s, report


def _toward(s: MeshSettings, ref: MeshSettings, axis: str) -> MeshSettings:
    """``s`` with one axis at its value in ``ref`` (the radius keeping the
    basis functions per fm)."""
    if axis == "radius_fm":
        n = int(np.ceil(s.nbasis * ref.radius_fm / s.radius_fm))
        return MeshSettings(ref.radius_fm, n, s.lmax)
    if axis == "nbasis":
        n = int(np.ceil(ref.nbasis * s.radius_fm / ref.radius_fm))
        return dataclasses.replace(s, nbasis=n)
    return dataclasses.replace(s, lmax=ref.lmax)


def elastic_observables(
    reaction,
    kinematics,
    potential: Callable,
    angles=None,
    absorption: bool = True,
) -> Callable[[MeshSettings], dict[str, np.ndarray]]:
    """``observables(settings)`` for :func:`converge`: elastic ``dsdo`` and
    ``Ay`` at ``angles`` (c.m. radians), the reaction cross section (if
    ``absorption``), and, for neutral projectiles, the total cross section.

    ``potential(r, reaction, kinematics)`` returns ``(central, spin_orbit,
    coulomb)`` on the mesh ``r``, e.g. a bound optical model::

        potential = lambda r, rxn, kin: model(r, rxn, kin, *params)
    """
    from .xs import elastic
    from .xs.coupled import Potential

    def observables(s: MeshSettings) -> dict[str, np.ndarray]:
        ws = elastic.Workspace(
            reaction, kinematics, s.radius_fm, s.lmax, s.nbasis, angles=angles
        )
        central, spin_orbit, coulomb = potential(ws.r, reaction, kinematics)
        xs = ws.xs(Potential(central=central, spin_orbit=spin_orbit, coulomb=coulomb))
        out = {}
        if angles is not None:
            out["dsdo"] = np.asarray(xs.dsdo)
            if ws.s == 0.5:
                out["Ay"] = np.asarray(xs.Ay)
        if absorption:
            out["rxn"] = np.asarray(xs.rxn)
        if reaction.projectile.Z == 0:
            out["t"] = np.asarray(xs.t)
        return out

    return observables
