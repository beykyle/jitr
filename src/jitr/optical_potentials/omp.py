"""Base classes and helpers for single-channel optical potentials."""

from __future__ import annotations

import dataclasses
import functools

import numpy as np

from .._types import ArrayOrScalar, PotentialArray
from ..data import data_dir
from ..reactions import reaction
from ..utils import kinematics
from ..utils.constants import WAVENUMBER_PION
from .potential_forms import (
    _complex,
    _xp,
    coulomb_charged_sphere,
    thomas_safe,
    woods_saxon_prime_safe,
    woods_saxon_safe,
)


def energy_grid(evaluate):
    """Let ``evaluate`` take kinematics over an energy grid.

    With scalar kinematics, ``evaluate`` is called as is. With kinematics
    over ``NE`` energies (``Reaction.kinematics(np.array([...]))``), it is
    called once per energy and every returned term is stacked to
    ``(NE, *rgrid.shape)``, ready for :class:`jitr.xs.coupled.Potential` on a
    workspace over the same energies. ``rgrid`` may have any shape, e.g.
    ``(N, N)`` for the arguments of a nonlocal form. The models themselves
    only ever see one energy.
    """

    @functools.wraps(evaluate)
    def wrapper(self, rgrid, reaction, kinematics, *params):
        if np.ndim(kinematics.Elab) != 1:
            return evaluate(self, rgrid, reaction, kinematics, *params)
        # the kinematic fields that vary with energy
        names = [field.name for field in dataclasses.fields(kinematics)]
        by_energy = [name for name in names if np.ndim(getattr(kinematics, name)) == 1]
        per_energy = []
        for energy in range(np.size(kinematics.Elab)):
            values = {name: getattr(kinematics, name)[energy] for name in by_energy}
            at_energy = dataclasses.replace(kinematics, **values)
            per_energy.append(evaluate(self, rgrid, reaction, at_energy, *params))
        # each term (central, spin-orbit, Coulomb) stacked over energies;
        # scalar terms (e.g. no Coulomb) broadcast to the grid first
        return tuple(
            _stack([_xp(term).broadcast_to(term, np.shape(rgrid)) for term in terms])
            for terms in zip(*per_energy, strict=True)
        )

    return wrapper


def _stack(terms):
    """One array ``(NE, ...)`` from per-energy terms: a writable numpy array,
    or a jax array if any term is one."""
    return _xp(*terms).stack(terms)


class SingleChannelOpticalModel:
    """Base class for local single-channel optical potentials.

    Subclasses implement :meth:`evaluate`; decorated with :func:`energy_grid`,
    it accepts kinematics at one energy (terms shaped like ``rgrid``) or over
    an energy grid (terms ``(NE, *rgrid.shape)``).
    """

    def __init__(self, params: list[str]) -> None:
        self.params = params
        self.n_params = len(params)

    def evaluate(
        self,
        rgrid: ArrayOrScalar,
        reaction: reaction.Reaction,
        kinematics: kinematics.ChannelKinematics,
        *params: float,
    ) -> tuple[PotentialArray, PotentialArray, PotentialArray | ArrayOrScalar]:
        """Evaluate central, spin-orbit, and Coulomb terms on ``rgrid``, at one
        energy or, with :func:`energy_grid`, over an energy grid."""
        raise NotImplementedError("Subclasses must implement the evaluate method.")

    def __call__(
        self,
        rgrid: ArrayOrScalar,
        reaction: reaction.Reaction,
        kinematics: kinematics.ChannelKinematics,
        *params: float,
    ) -> tuple[PotentialArray, PotentialArray, PotentialArray | ArrayOrScalar]:
        return self.evaluate(rgrid, reaction, kinematics, *params)


def posterior_samples(directory: str, count: int, load) -> np.ndarray:
    """Parameter samples ``data_dir/directory/{0..count-1}/parameters.json``,
    one row each, read by ``load(path)`` (a model's ``Global``)."""
    paths = (data_dir / directory / str(i) / "parameters.json" for i in range(count))
    return np.array([list(load(path).params.values()) for path in paths])


def posterior_directory(model: str, posterior: str) -> str:
    """``f"{model}Federal"`` or ``f"{model}Democratic"`` from a posterior name."""
    if posterior not in ("federal", "democratic"):
        raise ValueError("posterior must be either 'federal' or 'democratic'")
    return model + posterior.capitalize()


def central(
    r: ArrayOrScalar,
    Vv: float,
    Rv: float,
    av: float,
    Wv: float,
    Rw: float,
    aw: float,
    Wd: float,
    Vd: float,
    Rd: float,
    ad: float,
) -> PotentialArray:
    """Evaluate the default Woods-Saxon central potential."""
    result = (
        -Vv * woods_saxon_safe(r, Rv, av)
        - 1j * Wv * woods_saxon_safe(r, Rw, aw)
        - (-4 * ad) * Vd * woods_saxon_prime_safe(r, Rd, ad)
        - 1j * (-4 * ad) * Wd * woods_saxon_prime_safe(r, Rd, ad)
    )
    return _complex(result)


def spin_orbit(
    r: ArrayOrScalar, Vso: float, Wso: float, Rso: float, aso: float
) -> PotentialArray:
    """Evaluate the default Thomas-form spin-orbit potential."""
    result = (Vso + 1j * Wso) / WAVENUMBER_PION**2 * thomas_safe(r, Rso, aso)
    return _complex(result)


class LocalOpticalPotential(SingleChannelOpticalModel):
    """Simple local optical potential with optional nucleus-nucleus radius scaling."""

    def __init__(self, scale_radii_by_At_and_Ap: bool = False) -> None:
        self.central_params = [
            "Vv",
            "rv",
            "av",
            "Wv",
            "rw",
            "aw",
            "Wd",
            "Vd",
            "rd",
            "ad",
        ]
        self.spin_orbit_params = ["Vso", "Wso", "rso", "aso"]
        self.coulomb_params = ["rC"]
        super().__init__(
            params=self.central_params + self.spin_orbit_params + self.coulomb_params
        )
        self.scale_radii_by_At_and_Ap = scale_radii_by_At_and_Ap

    def radius_factor(self, reaction_model: reaction.Reaction) -> float:
        """Return the radius scaling factor for the current reaction."""
        target_mass = reaction_model.target.A
        projectile_mass = reaction_model.projectile.A
        if self.scale_radii_by_At_and_Ap:
            return target_mass ** (1 / 3) + projectile_mass ** (1 / 3)
        return target_mass ** (1 / 3)

    @energy_grid
    def evaluate(  # type: ignore[override]
        self,
        rgrid: ArrayOrScalar,
        reaction_model: reaction.Reaction,
        kinematics_model: kinematics.ChannelKinematics,  # noqa: ARG002
        Vv: float,
        rv: float,
        av: float,
        Wv: float,
        rw: float,
        aw: float,
        Wd: float,
        Vd: float,
        rd: float,
        ad: float,
        Vso: float,
        Wso: float,
        rso: float,
        aso: float,
        rC: float,
    ) -> tuple[PotentialArray, PotentialArray, PotentialArray | ArrayOrScalar]:
        """Evaluate the local optical-potential terms on ``rgrid``."""
        radius_factor = self.radius_factor(reaction_model)
        Rv = rv * radius_factor
        Rw = rw * radius_factor
        Rd = rd * radius_factor
        Rso = rso * radius_factor
        RC = rC * radius_factor
        zz = reaction_model.target.Z * reaction_model.projectile.Z

        central_term = central(rgrid, Vv, Rv, av, Wv, Rw, aw, Wd, Vd, Rd, ad)
        spin_orbit_term = spin_orbit(rgrid, Vso, Wso, Rso, aso)
        coulomb_term = coulomb_charged_sphere(rgrid, zz, RC)
        return central_term, spin_orbit_term, coulomb_term
