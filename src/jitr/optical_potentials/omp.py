"""Base classes and helpers for single-channel optical potentials.

Energy dependence
-----------------
A model is called as ``model(rgrid, reaction, kinematics, *params)`` and
returns ``(central, spin_orbit, coulomb)``, the three terms of a
:class:`jitr.xs.coupled.Potential`. ``kinematics`` (from
:meth:`jitr.reactions.Reaction.kinematics`) is at one energy or over ``NE``
energies:

- one energy (scalar ``Elab``): each term has the shape of ``rgrid``;
- ``NE`` energies (1-D ``Elab``): each term is ``(NE, *rgrid.shape)``, the
  layout a workspace built over the same energies takes.

Models are written once, vectorized in the energy, and evaluated once per
call either way; see :class:`SingleChannelOpticalModel` for how to write one.
"""

from __future__ import annotations

import dataclasses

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


class SingleChannelOpticalModel:
    """Base class for local single-channel optical potentials.

    Call a model, ``model(rgrid, reaction, kinematics, *params)``, to get its
    ``(central, spin_orbit, coulomb)`` terms at one energy or over a grid of
    energies (see :meth:`__call__`). Subclasses implement :meth:`evaluate`.

    **Writing a model**

    1. Subclass, pass the parameter names to ``super().__init__(params=[...])``
       and implement :meth:`evaluate`.
    2. In :meth:`evaluate`, read the energy from ``kinematics`` (``Elab``,
       ``Ecm``, ``k``, ``eta``, ``mu``). Write it for one energy, but
       *element-wise in the energy*: on an energy grid, :meth:`__call__`
       hands it these fields as columns ``(NE, 1, ..., 1)``, which broadcast
       against ``rgrid`` to ``(NE, *rgrid.shape)``. So:

       - do: arithmetic, ``np.exp`` and the like, and
         ``np.where(Elab < 40, a, b)`` for a branch in the energy (or
         ``jnp.where`` for jax inputs);
       - don't: ``if Elab < 40:``, ``float(depth)``, ``len(Elab)``, or
         indexing by energy. Each fails or silently picks one energy on a grid.

    3. Return ``(central, spin_orbit, coulomb)``. Each term only has to
       broadcast against the full shape: a term that does not depend on the
       energy may keep the shape of ``rgrid``, and an absent one may be a
       scalar, e.g. ``0.0`` for Coulomb with neutrons, or ``None``.
       :meth:`__call__` broadcasts every term but ``None`` to
       ``rgrid.shape``, or ``(NE, *rgrid.shape)``.
    4. The shapes in :mod:`jitr.optical_potentials.potential_forms`
       (``woods_saxon_safe``, ``thomas_safe``, ``coulomb_charged_sphere``,
       ...) work on numpy and jax arrays alike, so a model built from them is
       differentiable in its parameters.
    5. Test it: on an energy grid the model must equal its single-energy
       evaluations, stacked (as ``tests/test_optical_potentials_energy_grid.py``
       does for the built-in models).

    A depth linear in the energy and surface absorption below 40 MeV::

        import numpy as np
        from jitr.optical_potentials import SingleChannelOpticalModel
        from jitr.optical_potentials.potential_forms import (
            woods_saxon_prime_safe,
            woods_saxon_safe,
        )

        class LinearDepth(SingleChannelOpticalModel):
            def __init__(self):
                super().__init__(params=["V0", "V1", "Wd", "r0", "a0"])

            def evaluate(self, rgrid, reaction, kinematics, V0, V1, Wd, r0, a0):
                E = kinematics.Elab  # scalar, or (NE, 1) on an energy grid
                R = r0 * reaction.target.A ** (1 / 3)
                V = V0 - V1 * E
                W = np.where(E < 40, Wd, 0.0)  # not `if E < 40`
                central = -V * woods_saxon_safe(rgrid, R, a0) + 4j * a0 * W * (
                    woods_saxon_prime_safe(rgrid, R, a0)
                )
                return central, 0.0, 0.0  # no spin-orbit, no Coulomb

    See the "Write your own energy-dependent optical potential" example
    notebook for a full walk through, to total cross sections.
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
        """Evaluate the central, spin-orbit and Coulomb terms on ``rgrid``.

        Implemented by subclasses; see "Writing a model" in the class
        docstring. Callers should call the model instead (:meth:`__call__`).

        .. warning::
           Don't pass kinematics over an energy grid here: a 1-D ``Elab``
           would broadcast against the radial axis, pairing energy ``i`` with
           radius ``i`` (silently, when ``NE`` equals the grid size).
           :meth:`__call__` first turns the energy axis into a leading one.

        Args:
            rgrid: Radial grid in fm, any shape (e.g. ``(N,)``, or ``(N, N)``
                for the arguments of a nonlocal form).
            reaction: The reaction (target, projectile).
            kinematics: Kinematics at one energy, or with each energy-dependent
                field a column ``(NE, 1, ..., 1)`` broadcastable against
                ``rgrid``.
            *params: The model parameters, in the order of ``self.params``.

        Returns:
            ``(central, spin_orbit, coulomb)`` in MeV, each broadcastable to
            ``rgrid.shape``, or to ``(NE, *rgrid.shape)`` on an energy grid.
        """
        raise NotImplementedError("Subclasses must implement the evaluate method.")

    def __call__(
        self,
        rgrid: ArrayOrScalar,
        reaction: reaction.Reaction,
        kinematics: kinematics.ChannelKinematics,
        *params: float,
    ) -> tuple[PotentialArray, PotentialArray, PotentialArray | ArrayOrScalar]:
        """Evaluate the model at one energy or over a grid of energies.

        With kinematics over ``NE`` energies, each energy-dependent kinematic
        field is reshaped to a column ``(NE, 1, ..., 1)`` and :meth:`evaluate`
        runs once, broadcasting the energies against ``rgrid``.

        Args:
            rgrid: Radial grid in fm, any shape (e.g. a workspace mesh
                ``ws.r``, or ``(N, N)`` for a nonlocal form).
            reaction: The reaction (target, projectile).
            kinematics: ``reaction.kinematics(Elab)`` for a scalar ``Elab``, or
                a 1-D array of ``NE`` energies.
            *params: The model parameters, in the order of ``self.params``.

        Returns:
            ``(central, spin_orbit, coulomb)`` in MeV, each of the shape of
            ``rgrid`` at one energy, or ``(NE, *rgrid.shape)`` on an energy
            grid (scalar terms from :meth:`evaluate` included), ready for
            :class:`jitr.xs.coupled.Potential`.

        Examples:
            At one energy and on the energy grid of a workspace::

                from jitr.optical_potentials import kduq
                from jitr.xs.coupled import Potential

                model, params = kduq.KDUQ((1, 0)), kduq.get_kd03((1, 0))

                kinematics = reaction.kinematics(14.0)
                central, so, coulomb = model(ws.r, reaction, kinematics, *params)
                central.shape  # (N,)

                kinematics = reaction.kinematics(np.geomspace(1, 200, 40))
                central, so, coulomb = model(ws.r, reaction, kinematics, *params)
                central.shape  # (40, N)

                # for a workspace built with the same kinematics
                xs = ws.xs(Potential(central, so, coulomb))
                xs.t  # total cross section at each of the 40 energies
        """
        if np.ndim(kinematics.Elab) != 1:
            terms = self.evaluate(rgrid, reaction, kinematics, *params)
            # terms constant on the grid (e.g. 0 for no Coulomb) fill it; the
            # shape also covers energies already broadcast against rgrid, as
            # when a model calls another inside its evaluate on an energy grid
            shape = np.broadcast_shapes(
                np.shape(rgrid), *(np.shape(t) for t in terms if t is not None)
            )
            return tuple(_broadcast(term, shape) for term in terms)
        # one evaluation, with the energies along a leading axis of the grid
        column = (-1,) + (1,) * np.ndim(rgrid)
        by_energy = {
            field.name: _xp(value).reshape(value, column)
            for field in dataclasses.fields(kinematics)
            if np.ndim(value := getattr(kinematics, field.name)) == 1
        }
        at_energies = dataclasses.replace(kinematics, **by_energy)
        terms = self.evaluate(rgrid, reaction, at_energies, *params)
        # terms without energy dependence (e.g. Coulomb) fill the energy axis
        shape = (np.size(kinematics.Elab), *np.shape(rgrid))
        return tuple(_broadcast(term, shape) for term in terms)


def _broadcast(term, shape):
    """``term`` broadcast to ``shape``: a writable numpy array, or a jax array.
    A term that already has the shape, or is ``None`` (absent, as
    :class:`jitr.xs.coupled.Potential` takes it), is returned as is."""
    if term is None or np.shape(term) == shape:
        return term
    xp = _xp(term)
    full = xp.broadcast_to(term, shape)
    return np.array(full) if xp is np else full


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
    """Simple local optical potential with optional nucleus-nucleus radius scaling.

    Its parameters do not depend on the energy: on an energy grid each term is
    the same at every energy.
    """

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
