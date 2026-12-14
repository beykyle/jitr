"""Analytic local and nonlocal optical-potential building blocks."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from scipy import special as sc

from .._types import ArrayOrScalar, PotentialArray
from ..utils.constants import ALPHA, HBARC

MAX_ARG = np.log(1 / 1e-16)


def perey_buck_nonlocal(
    r: ArrayOrScalar, rp: ArrayOrScalar, *params: float
) -> ArrayOrScalar:
    r"""Return the partial-wave Perey-Buck nonlocality kernel :math:`h_l(r, r')`.

    The partial-wave projection of
    :math:`H(s) = \pi^{-3/2}\beta^{-3} e^{-s^2/\beta^2}`, acting on the reduced
    radial wavefunction :math:`u_l(r)`:

    .. math::
        h_l(r, r') = \frac{e^{-(r^2 + r'^2)/\beta^2}}{\beta\sqrt{\pi}}
        \, 2 z\, i_l(z), \qquad z = \frac{2 r r'}{\beta^2},

    with :math:`i_l` the modified spherical Bessel function. It tends to
    :math:`\delta(r - r')` as :math:`\beta \to 0`; multiply by
    :math:`U((r + r')/2)` for the full nonlocal potential. Evaluated with the
    exponentially scaled Bessel function, :math:`2 z i_l(z) e^{-z} =
    \sqrt{2\pi z}\, I_{l+1/2}(z) e^{-z}`, so it stays finite at large radii.

    Parameters
    ----------
    r, rp : float or array
        Radial coordinates [fm]; broadcast against each other.
    beta : float
        Nonlocality range [fm].
    ell : int
        Orbital angular momentum.
    """
    beta, ell = params
    r, rp = np.asarray(r, dtype=float), np.asarray(rp, dtype=float)
    z = 2 * r * rp / beta**2
    zs = np.where(z > 0, z, 1.0)
    kl = np.where(z > 0, np.sqrt(2 * np.pi * zs) * sc.ive(ell + 0.5, zs), 0.0)
    return _real(np.exp(-(((r - rp) / beta) ** 2)) * kl / (beta * np.sqrt(np.pi)))


def _xp(*args):
    """``jax.numpy`` if any argument is a jax array (or tracer), else ``numpy``.

    The shapes below work on both, for two reasons:

    - Gradients: with a traced argument (a radius, a depth under
      :func:`jax.grad` or :func:`jax.jit`) the shape is a jax expression, so
      a potential is differentiable in its parameters.
    - Speed: outside jit, numpy is much faster on these small arrays. An eager
      ``jnp`` Woods-Saxon on 200 points takes about 15x as long as numpy's
      (dispatch overhead per operation), and UQ loops evaluate a potential
      for every parameter sample without jit.

    Working only in ``jnp`` would be simpler, but it would make every eager
    potential evaluation in a sampling loop that much slower.
    """
    return jnp if any(isinstance(a, jax.Array) for a in args) else np


def _real(f):
    """Python float for a scalar numpy result; arrays (numpy or jax) as is."""
    return f if isinstance(f, jax.Array) or np.ndim(f) else float(f)


def _complex(f):
    """Complex counterpart of :func:`_real`."""
    if isinstance(f, jax.Array):
        return f.astype(jnp.complex128)
    return np.asarray(f, dtype=np.complex128) if np.ndim(f) else complex(f)


def woods_saxon_potential(r: ArrayOrScalar, *params: float) -> PotentialArray:
    """Return a Woods-Saxon potential with complex depth ``V + iW``."""
    V, W, R, a = params
    return _complex((V + 1j * W) * woods_saxon_safe(r, R, a))


def woods_saxon_prime(r: ArrayOrScalar, *params: float) -> PotentialArray:
    """Return the radial derivative of a Woods-Saxon potential."""
    V, W, R, a = params
    return _complex((V + 1j * W) * woods_saxon_prime_safe(r, R, a))


def woods_saxon_safe(r: ArrayOrScalar, R: float, a: float) -> ArrayOrScalar:
    """Evaluate a Woods-Saxon shape while avoiding overflow in ``exp``."""
    xp = _xp(r, R, a)
    x = (r - R) / a
    return _real(xp.where(x <= MAX_ARG, 1 / (1 + xp.exp(xp.minimum(x, MAX_ARG))), 0.0))


def woods_saxon_prime_safe(r: ArrayOrScalar, R: float, a: float) -> ArrayOrScalar:
    """Evaluate the radial derivative of the Woods-Saxon shape safely."""
    xp = _xp(r, R, a)
    x = (r - R) / a
    exp_x = xp.exp(xp.minimum(x, MAX_ARG))
    return _real(xp.where(x <= MAX_ARG, -exp_x / (a * (1 + exp_x) ** 2), 0.0))


def woods_saxon_central(
    r: ArrayOrScalar,
    V: float,
    Rv: float,
    av: float,
    W: complex,
    Rw: float,
    aw: float,
    D: complex,
    Rd: float,
    ad: float,
) -> PotentialArray:
    r"""The central form shared by the global optical potentials,

    .. math::

        U(r) = -V f(r; R_v, a_v) - W f(r; R_w, a_w)
               + 4 a_d D \frac{d}{dr} f(r; R_d, a_d),

    with ``f`` the Woods-Saxon shape. ``V`` is the real volume depth; ``W``
    and ``D`` are complex depths, so a purely absorptive term is passed as
    ``1j * W`` and a dispersive correction as its real part. Since
    ``df/dr < 0``, a positive ``Im D`` absorbs, peaked at the surface.
    """
    volume = V * woods_saxon_safe(r, Rv, av) + W * woods_saxon_safe(r, Rw, aw)
    # -4 a_d f'(r) is the surface-peaked shape, normalized to 1 at r = R_d
    surface = -4 * ad * D * woods_saxon_prime_safe(r, Rd, ad)
    return _complex(-volume - surface)


def thomas_safe(r: ArrayOrScalar, R: float, a: float) -> ArrayOrScalar:
    """Evaluate the Thomas spin-orbit shape without overflow issues."""
    return _real(woods_saxon_prime_safe(r, R, a) / r)


def surface_peaked_gaussian_potential(
    r: ArrayOrScalar, *params: float
) -> PotentialArray:
    """Return a simple surface-peaked Gaussian potential."""
    V, W, R, a = params
    xp = _xp(r, R, a)
    return _complex((V + 1j * W) * xp.exp(-((r - R) ** 2) / (2 * np.pi * a) ** 2))


def woods_saxon_volume_integral(V: float, R: float, a: float) -> float:
    """Return the volume integral for a Woods-Saxon term."""
    return 4 * np.pi / 3 * (V * R**3) * (1 + (np.pi * a / R) ** 2)


def woods_saxon_mean_square_radius(R: float, a: float) -> float:
    """Return the mean-square radius for a Woods-Saxon term."""
    return 3.0 / 5 * R**2 * (1 + 7.0 / 3 * (np.pi * a / R) ** 2)


def woods_saxon_prime_volume_integral(V: float, R: float, a: float) -> float:
    """Return the volume integral for a derivative Woods-Saxon term."""
    return (
        (4 * np.pi / 3) * V * R**3 * 12 * a / R * (1 + 1.0 / 3 * (np.pi * a / R) ** 2)
    )


def woods_saxon_prime_mean_square_radius(R: float, a: float) -> float:
    """Return the mean-square radius for a derivative Woods-Saxon term."""
    return R**2 * (1 + 5.0 / 3 * (np.pi * a / R) ** 2)


def thomas_volume_integral(V: float, R: float, a: float) -> float:
    """Return the volume integral for the Thomas spin-orbit shape."""
    return 4 * np.pi * V * (R + a * np.log(1 + np.exp(-R / a)))


def thomas_mean_square_radius(R: float, a: float) -> float:
    """Return the mean-square radius for the Thomas spin-orbit shape."""
    return R**2 * (1 + 7.0 / 3.0 * (np.pi * a / R) ** 2)


def coulomb_charged_sphere(r: ArrayOrScalar, zz: float, r_c: float) -> ArrayOrScalar:
    """Return the Coulomb potential of a uniformly charged sphere."""
    if zz == 0:
        return _real(0.0 * r)
    return _real(zz * ALPHA * HBARC * regular_inverse_r(r, r_c))


def coulomb_correction(Zz: float, RC: float) -> float:
    """Coulomb correction ``6 Zz e^2 / (5 RC)`` in MeV to the energy at which
    a proton potential's depths are evaluated (Zz the product of charges)."""
    return 6.0 * Zz * ALPHA * HBARC / (5 * RC)


def regular_inverse_r(r: ArrayOrScalar, r_c: float) -> ArrayOrScalar:
    """Return ``1/r`` regularized inside a sphere of radius ``r_c``."""
    xp = _xp(r, r_c)
    inside = (3 - (r / r_c) ** 2) / (2 * r_c)
    return _real(xp.where(r <= r_c, inside, 1 / xp.maximum(r, r_c)))


def yamaguchi_potential(r: float, rp: float, *params: float) -> float:
    """Return the Yamaguchi separable nonlocal potential."""
    W0, beta, alpha = params
    return -W0 * 2 * beta * (beta + alpha) ** 2 * np.exp(-beta * (r + rp))


def yamaguchi_swave_delta(k: float, *params: float) -> np.float64:
    r"""Return the analytic s-wave phase shift (degrees, modulo 180) for the
    Yamaguchi potential whose bound state has wavenumber ``alpha``:
    :math:`k \cot\delta = -1/a_s + \dots` with a positive scattering length
    :math:`a_s = 2(\alpha+\beta)^2 / (\alpha\beta(\alpha+2\beta))`."""
    _, b, a = params
    denominator = 2 * (a + b) ** 2

    kcotdelta = (
        -a * b * (a + 2 * b) / denominator
        + (a**2 + 2 * a * b + 3 * b**2) * k**2 / (b * denominator)
        + k**4 / (b * denominator)
    )
    return np.rad2deg(np.arctan(k / kcotdelta))
