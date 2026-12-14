"""Free-particle and Coulomb asymptotic solutions."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
import scipy.special as sc
from mpmath import coulombf, coulombg, whitw

from .._types import ComplexArray, FloatArray


class CoulombHankelTable(NamedTuple):
    r"""Coulomb-Hankel functions :math:`H^\pm = G \pm iF` and derivatives for
    ``l = 0..lmax``."""

    Hp: ComplexArray
    Hm: ComplexArray
    Hpp: ComplexArray
    Hmp: ComplexArray


def _coulomb_FG(rho: float, eta: float, l: int) -> tuple[float, float]:
    """Return the regular and irregular Coulomb functions from :mod:`mpmath`.

    This is the only place the Coulomb functions are evaluated directly; the
    tables below anchor their recurrences on it and fall back to it.
    """
    return float(coulombf(l, eta, rho)), float(coulombg(l, eta, rho))


def _riccati_bessel_table(rho: float, lmax: int) -> tuple[FloatArray, FloatArray]:
    """Return ``F_l = rho j_l(rho)`` and ``G_l = -rho y_l(rho)`` for ``l = 0..lmax``."""
    ls = np.arange(lmax + 1)
    return rho * sc.spherical_jn(ls, rho), -rho * sc.spherical_yn(ls, rho)


def _coulomb_recurrence_table(
    rho: float, eta: float, lmax: int
) -> tuple[FloatArray, FloatArray]:
    """Return ``F_l`` and ``G_l`` for ``l = 0..lmax`` from the three-term recurrence.

    The recurrence is Abramowitz & Stegun 14.2.3, anchored on :func:`_coulomb_FG`
    at ``l = 0, 1`` (so ``lmax >= 1``).  ``G`` is recurred upward (stable: it is
    the dominant solution above the turning point).  ``F`` is recurred downward
    from ``l_top > max(lmax, rho)`` with an arbitrary start and normalised to the
    anchor at ``l = 0`` (Miller's algorithm; stable because ``F`` is the minimal
    solution).
    """
    assert lmax >= 1
    n_l = lmax + 1

    # A&S 14.2.3: next(L) u_{L+1} = this(L) u_L - previous(L) u_{L-1}
    def next_coeff(L):
        return L * np.sqrt((L + 1) ** 2 + eta**2)

    def this_coeff(L):
        return (2 * L + 1) * (eta + L * (L + 1) / rho)

    def previous_coeff(L):
        return (L + 1) * np.sqrt(L**2 + eta**2)

    F0, G0 = _coulomb_FG(rho, eta, 0)
    _, G1 = _coulomb_FG(rho, eta, 1)

    # G upward from the anchors
    G = np.empty(n_l)
    G[0], G[1] = G0, G1
    for L in range(1, n_l - 1):
        G[L + 1] = (this_coeff(L) * G[L] - previous_coeff(L) * G[L - 1]) / next_coeff(L)

    # F downward (Miller), with rescaling against overflow
    l_top = int(max(n_l + 1, rho + 10.0 * np.sqrt(rho) + 20))
    u_next, u = 0.0, 1e-30
    F = np.zeros(l_top + 1)
    F[l_top] = u
    for L in range(l_top, 0, -1):
        u_prev = (this_coeff(L) * u - next_coeff(L) * u_next) / previous_coeff(L)
        u_next, u = u, u_prev
        F[L - 1] = u
        if abs(u) > 1e200:
            F[L - 1 :] /= 1e200
            u_next /= 1e200
            u /= 1e200
    F = F[:n_l] * (F0 / F[0])
    return F, G


def _derivative_table(u: FloatArray, rho: float, eta: float) -> FloatArray:
    """Return ``u'_l`` for ``l = 0..len(u) - 2`` from ``u_l`` and ``u_{l+1}``.

    Abramowitz & Stegun 14.2.1 applied to a table of ``F`` or ``G``.
    """
    L = np.arange(u.size - 1, dtype=np.float64)
    # u'_L = ((L+1)/rho + eta/(L+1)) u_L - sqrt(1 + eta^2/(L+1)^2) u_{L+1}
    u_L, u_next = u[:-1], u[1:]
    return ((L + 1) / rho + eta / (L + 1)) * u_L - np.sqrt(
        1 + eta**2 / (L + 1) ** 2
    ) * u_next


def coulomb_hankel_table(
    rho: float, eta: float, lmax: int, wronskian_tol: float = 1e-8
) -> CoulombHankelTable:
    """Return ``H+``, ``H-``, ``H+'`` and ``H-'`` at ``rho`` for ``l = 0..lmax``.

    For ``eta == 0`` the functions are Riccati-Bessel functions from
    :mod:`scipy`; otherwise ``F`` and ``G`` come from the three-term recurrence
    anchored on two :mod:`mpmath` evaluations.  The derivatives follow from the
    exact recurrence.  Every ``l`` is verified against the Wronskian
    ``F' G - F G' = 1``; any ``l`` failing ``wronskian_tol`` is recomputed with
    :mod:`mpmath` directly.
    """
    # one extra l for the derivatives
    if eta == 0.0:
        F, G = _riccati_bessel_table(rho, lmax + 1)
    else:
        F, G = _coulomb_recurrence_table(rho, eta, lmax + 1)
    Fp, Gp = _derivative_table(F, rho, eta), _derivative_table(G, rho, eta)
    F, G = F[: lmax + 1], G[: lmax + 1]
    bad = np.flatnonzero(np.abs(Fp * G - F * Gp - 1.0) > wronskian_tol)
    for l in bad.tolist():
        # (F, G) at l and l + 1 from mpmath, enough for the derivative at l
        FG = np.array([_coulomb_FG(rho, eta, l), _coulomb_FG(rho, eta, l + 1)])
        F[l], G[l] = FG[0]
        Fp[l] = _derivative_table(FG[:, 0], rho, eta)[0]
        Gp[l] = _derivative_table(FG[:, 1], rho, eta)[0]
    return CoulombHankelTable(
        Hp=(G + 1j * F).astype(np.complex128),
        Hm=(G - 1j * F).astype(np.complex128),
        Hpp=(Gp + 1j * Fp).astype(np.complex128),
        Hmp=(Gp - 1j * Fp).astype(np.complex128),
    )


def whittaker_log_derivative(l: int, eta: float, z: float) -> float:
    r"""Return ``z W'(z) / W(z)`` for the Whittaker function ``W_{-eta, l+1/2}``.

    A closed channel with ``kappa = sqrt(-k^2)`` decays as ``W(2 kappa r)``, so
    this is its logarithmic derivative ``a u'(a) / u(a)`` at ``z = 2 kappa a``:
    the Bloch constant ``B_c`` that removes the channel from the matching. By
    DLMF 13.15.23, ``z W'_{k,m} = (z/2 - k) W_{k,m} - W_{k+1,m}``, so only a
    ratio of Whittaker functions is needed, which stays finite where ``W``
    itself underflows.
    """
    m = l + 0.5
    return float(z / 2 + eta - whitw(1 - eta, m, z) / whitw(-eta, m, z))
