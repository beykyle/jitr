r"""Low-energy neutron observables: transmission coefficients, strength
functions and the potential-scattering radius.

The average resonance parameters of the evaluations (Mughabghab, *Atlas of
Neutron Resonances*, 6th ed., Elsevier 2018; RIPL-3, Capote et al., Nucl. Data
Sheets 110, 3107 (2009), Sec. 5) relate to the optical model through the
transmission coefficients of the shape-elastic S-matrix, in the limit of
small transmission:

.. math::
    T_l(E) = 2\pi\, S_l\, v_l(ka) \sqrt{E / 1\,\mathrm{eV}},
    \qquad
    v_0 = 1,\quad v_1 = \frac{(ka)^2}{1 + (ka)^2},\quad
    v_2 = \frac{(ka)^4}{9 + 3(ka)^2 + (ka)^4},

with ``E`` the laboratory neutron energy, ``k`` the c.m. wavenumber and ``a``
the radius the evaluation computes the penetrabilities ``v_l`` with (the Atlas
and TALYS use ``a = 1.35 A^{1/3}`` fm; pass the evaluator's own). ``T_l`` is
the average over ``j = l +- 1/2``, weighted by ``2j + 1``. The
potential-scattering radius is ``R' = sqrt(sigma_SE / 4 pi)`` with the
shape-elastic cross section ``sigma_SE = sigma_T - sigma_R`` of the optical
model at the same energy (``sigma_SE -> 4 pi R'^2`` as ``E -> 0``). These are
the definitions of TALYS 2.2 (``spr.f90``). Strength functions are usually
quoted in units of ``1e-4``.
"""

from __future__ import annotations

import numpy as np

from .coupled import Potential
from .elastic import Workspace


def transmission_coefficients(ws: Workspace, S) -> np.ndarray:
    """``T_l``, ``(NE, lmax + 1)``: ``1 - |S_lj|^2`` averaged over ``j`` with
    weights ``2j + 1`` (spin-1/2 projectile)."""
    if ws.s != 0.5:
        raise ValueError("transmission_coefficients is for spin-1/2 projectiles")
    T = 1 - np.abs(np.asarray(ws.to_lj(S))) ** 2  # [E, l, (j = l + 1/2, l - 1/2)]
    l = np.arange(ws.lmax + 1)
    return (T[:, :, 0] * (2 * l + 2) + T[:, :, 1] * 2 * l) / (2 * (2 * l + 1))


def penetrability_factor(l: int, ka) -> np.ndarray:
    """``v_l(ka)`` of the module docstring, for ``l = 0, 1, 2``."""
    x2 = np.asarray(ka) ** 2
    if l == 0:
        return np.ones_like(x2)
    if l == 1:
        return x2 / (1 + x2)
    if l == 2:
        return x2**2 / (9 + 3 * x2 + x2**2)
    raise ValueError("penetrability factors are given for l <= 2")


def strength_functions(T, Elab_MeV, k, radius_fm, lmax: int = 2) -> np.ndarray:
    """Strength functions ``S_l``, ``(NE, lmax + 1)`` (dimensionless; multiply
    by ``1e4`` for the usual units), from ``T`` ``(NE, >= lmax + 1)``.

    Args:
        T: transmission coefficients (:func:`transmission_coefficients`).
        Elab_MeV: laboratory energies ``(NE,)``.
        k: c.m. wavenumbers ``(NE,)`` in fm^-1.
        radius_fm: the radius of the penetrabilities (the evaluator's).
    """
    T = np.asarray(T)
    if T.shape[-1] < lmax + 1:
        raise ValueError(f"lmax = {lmax} needs T up to l = {lmax}: {T.shape}")
    E_eV = 1e6 * np.asarray(Elab_MeV, float).reshape(-1)
    ka = np.asarray(k, float).reshape(-1) * radius_fm
    v = np.stack([penetrability_factor(l, ka) for l in range(lmax + 1)], axis=-1)
    return T[:, : lmax + 1] / (2 * np.pi * np.sqrt(E_eV)[:, None] * v)


def potential_scattering_radius(sigma_t_mb, sigma_r_mb) -> np.ndarray:
    """``R' = sqrt((sigma_T - sigma_R) / 4 pi)`` in fm (cross sections in mb)."""
    shape_elastic_fm2 = 0.1 * (np.asarray(sigma_t_mb) - np.asarray(sigma_r_mb))
    return np.sqrt(shape_elastic_fm2 / (4 * np.pi))


def low_energy_neutron_observables(
    reaction,
    kinematics,
    potential,
    mesh,
    radius_fm: float | None = None,
    lmax: int = 2,
) -> dict[str, np.ndarray]:
    """``T_l``, ``S_l`` and ``R'`` of a neutron reaction over an energy grid.

    Args:
        reaction: a neutron elastic reaction.
        kinematics: entrance kinematics over the energies (keV energies for
            comparison with the average resonance parameters).
        potential: ``potential(r, reaction, kinematics)`` returning
            ``(central, spin_orbit, coulomb)`` on the mesh ``r``.
        mesh: :class:`jitr.convergence.MeshSettings`; check it with
            :func:`jitr.convergence.converge`.
        radius_fm: radius of the penetrabilities; default ``1.35 A^{1/3}``
            (the Atlas and TALYS). Pass the evaluator's radius when
            comparing with an evaluation that used another.
        lmax: largest ``l`` of the strength functions.

    Returns:
        ``{"T": (NE, lmax + 1), "S": (NE, lmax + 1), "Rprime": (NE,)}``: an
        ``observables(settings)`` for :func:`jitr.convergence.converge` as is
        (``T`` and ``S`` keep their shape as ``mesh.lmax`` is refined).
    """
    if reaction.projectile.Z != 0:
        raise ValueError("strength functions are defined for neutrons")
    if radius_fm is None:
        radius_fm = 1.35 * reaction.target.A ** (1 / 3)
    ws = Workspace(reaction, kinematics, mesh.radius_fm, mesh.lmax, mesh.nbasis)
    central, spin_orbit, coulomb = potential(ws.r, reaction, kinematics)
    S = ws.smatrix(Potential(central=central, spin_orbit=spin_orbit, coulomb=coulomb))
    xs = ws.xs_from_smatrix(S)
    T = transmission_coefficients(ws, S)[:, : lmax + 1]
    return dict(
        T=T,
        S=strength_functions(T, kinematics.Elab, kinematics.k, radius_fm, lmax),
        Rprime=potential_scattering_radius(xs.t, xs.rxn),
    )
