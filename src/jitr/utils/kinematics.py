"""Kinematic helpers for entrance, exit, and frame-conversion calculations."""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
import numpy.typing as npt

from .._types import ArrayOrScalar, FloatArray
from .constants import ALPHA, HBARC


@dataclass
class ChannelKinematics:
    """Kinematic quantities for a single reaction channel.

    Each field is a scalar, or an array of the shape of the energies the
    kinematics were computed for.

    Attributes:
        Elab: Laboratory-frame kinetic energy in MeV.
        Ecm: Center-of-mass kinetic energy in MeV.
        mu: Reduced mass in MeV/c^2.
        k: Center-of-mass wavenumber in fm^-1.
        eta: Sommerfeld parameter.
    """

    Elab: ArrayOrScalar
    Ecm: ArrayOrScalar
    mu: ArrayOrScalar
    k: ArrayOrScalar
    eta: ArrayOrScalar


# A pytree, so that ChannelKinematics can be passed through jax.jit.
jax.tree_util.register_dataclass(
    ChannelKinematics,
    data_fields=["Elab", "Ecm", "mu", "k", "eta"],
    meta_fields=[],
)


def semi_relativistic_kinematics(
    mass_target: float,
    mass_projectile: float,
    Elab: ArrayOrScalar,
    Zz: int = 0,
) -> ChannelKinematics:
    """Compute semi-relativistic entrance-channel kinematics.

    Uses the approximation from Ingemarsson (1974) for a projectile scattering
    from a fixed target.

    Args:
        mass_target: Target rest mass in MeV/c^2.
        mass_projectile: Projectile rest mass in MeV/c^2.
        Elab: Laboratory-frame kinetic energy in MeV.
        Zz: Product of projectile and target charges.

    Returns:
        A populated :class:`ChannelKinematics` instance.
    """
    m_t = mass_target
    m_p = mass_projectile

    Ecm = m_t / (m_t + m_p) * Elab
    Ep = Ecm + m_p

    k = (
        m_t
        * np.sqrt(Elab * (Elab + 2 * m_p))
        / np.sqrt((m_t + m_p) ** 2 + 2 * m_t * Elab)
        / HBARC
    )
    mu = k**2 * Ep / (Ep**2 - m_p * m_p) * HBARC**2
    eta = (ALPHA * Zz * mu / HBARC) / k

    return ChannelKinematics(Elab, Ecm, mu, k, eta)


def classical_kinematics(
    mass_target: float,
    mass_projectile: float,
    Elab: ArrayOrScalar,
    Zz: int = 0,
) -> ChannelKinematics:
    """Compute non-relativistic kinematics from a laboratory energy.

    Args:
        mass_target: Target rest mass in MeV/c^2.
        mass_projectile: Projectile rest mass in MeV/c^2.
        Elab: Laboratory-frame kinetic energy in MeV.
        Zz: Product of projectile and target charges.

    Returns:
        A populated :class:`ChannelKinematics` instance.
    """
    mu = mass_target * mass_projectile / (mass_target + mass_projectile)
    Ecm = mass_target / (mass_target + mass_projectile) * Elab
    k = np.sqrt(2 * Ecm * mu) / HBARC
    eta = (ALPHA * Zz) * mu / (HBARC * k)
    return ChannelKinematics(Elab, Ecm, mu, k, eta)


def classical_kinematics_cm(
    mass_target: float,
    mass_projectile: float,
    Ecm: ArrayOrScalar,
    Zz: int = 0,
) -> ChannelKinematics:
    """Compute non-relativistic kinematics from a center-of-mass energy.

    Args:
        mass_target: Target rest mass in MeV/c^2.
        mass_projectile: Projectile rest mass in MeV/c^2.
        Ecm: Center-of-mass kinetic energy in MeV.
        Zz: Product of projectile and target charges.

    Returns:
        A populated :class:`ChannelKinematics` instance.
    """
    mu = mass_target * mass_projectile / (mass_target + mass_projectile)
    Elab = (mass_target + mass_projectile) / mass_target * Ecm
    k = np.sqrt(2 * Ecm * mu) / HBARC
    eta = (ALPHA * Zz) * mu / (HBARC * k)
    return ChannelKinematics(Elab, Ecm, mu, k, eta)


def level_kinematics(
    entrance: ChannelKinematics, Ex: npt.ArrayLike
) -> tuple[FloatArray, FloatArray, FloatArray]:
    r"""Wavenumbers, reduced masses and Sommerfeld parameters of target levels.

    Each level at excitation energy ``Ex`` shares the entrance channel's
    reduced mass and has kinetic energy ``E - Ex``, where
    ``E = hbar^2 k^2 / (2 mu)`` is the entrance channel's:
    ``k_Ex^2 = k^2 - 2 mu Ex / hbar^2``. The level with ``Ex = 0`` reproduces
    the entrance channel exactly, whatever kinematics made it (classical,
    semi-relativistic or relativistic). The shift by ``Ex`` is non-relativistic:
    it neglects the change of the reduced mass with the target's excitation
    (order ``Ex / (m c^2)``) and, for relativistic kinematics, of ``mu`` with
    the kinetic energy. That is the usual coupled-channels approximation, good
    while ``Ex`` is small compared with the projectile energy and masses.
    Below threshold ``k^2 < 0`` and the Sommerfeld parameter is computed with
    ``|k|``.

    Args:
        entrance: Entrance-channel kinematics, scalar or arrays over energy.
        Ex: Excitation energy of each level in MeV, shape ``(nlev,)``.

    Returns:
        ``(k2, mu, eta)``, each of shape ``(NE, nlev)``.
    """
    # energies down the rows, levels across the columns: (NE, nlev)
    k0 = np.atleast_1d(entrance.k)[:, None]
    eta0 = np.atleast_1d(entrance.eta)[:, None]
    mu0 = np.broadcast_to(np.reshape(entrance.mu, (-1, 1)), k0.shape)
    mu = mu0 * np.ones(np.size(Ex))
    Ex = np.asarray(Ex, dtype=np.float64)
    k2 = k0**2 - 2 * mu * Ex / HBARC**2
    # eta k is fixed by the charges and mu, so eta scales as 1/|k|
    eta = eta0 * k0 / np.sqrt(np.abs(k2))
    return k2, mu, eta


# ---------------------------------------------------------------------------
# Lab <-> c.m. frame transformations
#
# For a + b -> c + d with b at rest, the angle of ejectile c in the two frames
# is fixed by two numbers per energy (:class:`Boost`): g, the c.m. velocity
# over the speed of c in the c.m. frame, and gamma, the Lorentz factor of the
# c.m. frame. Written in jax.numpy, so jit and vmap apply from outside.
#
# Shapes: the energies occupy the leading axes of every output and the angles
# the trailing ones, ``(*E_shape, *angles_shape)``. Invalid entries are NaN
# (closed exit channel, non-positive energy, angle outside [0, 180] degrees,
# and lab -> c.m. where the map is double valued, g >= 1); see Boost.check.
# ---------------------------------------------------------------------------


def _f64(x: npt.ArrayLike) -> jax.Array:
    return jnp.asarray(x, dtype=jnp.float64)


def _radians(angles_deg: npt.ArrayLike) -> jax.Array:
    """Radians, NaN outside [0, 180] degrees."""
    angles = _f64(angles_deg)
    in_range = (angles >= 0.0) & (angles <= 180.0)
    return jnp.where(in_range, jnp.deg2rad(angles), jnp.nan)


def _to_lab(theta_cm, g, gamma):
    """``tan(theta_lab) = sin(theta_cm) / (gamma (cos(theta_cm) + g))``."""
    return jnp.arctan2(jnp.sin(theta_cm), gamma * (jnp.cos(theta_cm) + g))


def _to_cm(theta_lab, g, gamma):
    """Inverse of :func:`_to_lab` for ``g < 1`` (NaN otherwise): scaling
    ``tan(theta_lab)`` by ``gamma`` gives the classical map with ``rho = g``,
    inverted by ``theta_cm = theta' + arcsin(g sin theta')``."""
    ok = g < 1.0
    theta_p = jnp.arctan2(gamma * jnp.sin(theta_lab), jnp.cos(theta_lab))
    sin = jnp.clip(jnp.where(ok, g, 0.0) * jnp.sin(theta_p), -1.0, 1.0)
    return jnp.where(ok, theta_p + jnp.arcsin(sin), jnp.nan)


def _jacobian(theta_cm, g, gamma):
    """``d cos(theta_lab) / d cos(theta_cm)``, from
    ``cos(theta_lab) = gamma (c + g) / D``, ``c = cos(theta_cm)``."""
    c, s = jnp.cos(theta_cm), jnp.sin(theta_cm)
    return jnp.abs(gamma * (1.0 + g * c)) / (gamma**2 * (c + g) ** 2 + s**2) ** 1.5


@dataclass(frozen=True)
class Boost:
    r"""The c.m. -> lab boost of ejectile ``c`` in ``a + b -> c + d``.

    ``g`` is the c.m. velocity over the speed of ``c`` in the c.m. frame and
    ``gamma`` the Lorentz factor of the c.m. frame, each of the shape of the
    energies. The angles then map as

    .. math::

        \tan\theta_{lab} = \frac{\sin\theta_{cm}}{\gamma(\cos\theta_{cm} + g)},
        \qquad
        J = \frac{d\Omega_{lab}}{d\Omega_{cm}}
          = \frac{\gamma\, |1 + g\cos\theta_{cm}|}
                 {[\gamma^2 (\cos\theta_{cm} + g)^2 + \sin^2\theta_{cm}]^{3/2}},

    and since the number of ejectiles in corresponding solid angles is frame
    independent, :math:`d\sigma/d\Omega_{cm} = J\, d\sigma/d\Omega_{lab}`.
    Non-relativistically (:meth:`classical`) ``gamma = 1`` and ``g`` is
    :math:`\rho = \sqrt{m_a m_c E_{cm} / (m_b m_d (E_{cm} + Q))}`; for elastic
    scattering :math:`\rho = m_a/m_b`, so :math:`J(0) = 1/(1 + \rho)^2`: the
    lab cone is compressed forward. The c.m. -> lab map is single valued for
    any ``g``; lab -> c.m. only for ``g < 1``.

    A pytree: it passes through :func:`jax.jit` and :func:`jax.vmap`.

    References:
        G. R. Satchler, *Introduction to Nuclear Reactions*, 2nd ed.
        (Macmillan, 1990), Appendix A. R. Hagedorn, *Relativistic Kinematics*
        (Benjamin, 1963), ch. 7.
    """

    g: jax.Array
    gamma: jax.Array

    @classmethod
    def classical(cls, ma, mb, mc, md, Ecm, Q) -> Boost:
        """Non-relativistic boost from the entrance c.m. energy ``Ecm`` (MeV);
        ``Ecm + Q`` is then the exit c.m. energy. ``Q`` includes any
        excitation energy of the products."""
        E, Q = jnp.broadcast_arrays(_f64(Ecm), _f64(Q))
        is_open = (E > 0.0) & (E + Q > 0.0)
        ratio = jnp.where(is_open, E / jnp.where(is_open, E + Q, 1.0), 1.0)
        rho = jnp.where(is_open, jnp.sqrt(ma * mc / (mb * md) * ratio), jnp.nan)
        return cls(rho, jnp.ones_like(rho))

    @classmethod
    def relativistic(cls, ma, mb, mc, Elab, Q) -> Boost:
        """Exact two-body boost from the invariant mass
        ``s = (ma + mb)^2 + 2 mb Elab``, with the residual mass
        ``ma + mb - mc - Q`` (so ``Q`` fixes the exit channel)."""
        Elab, Q = jnp.broadcast_arrays(_f64(Elab), _f64(Q))
        md = ma + mb - mc - Q
        s = (ma + mb) ** 2 + 2.0 * mb * Elab
        sqrt_s = jnp.sqrt(jnp.where(s > 0.0, s, 1.0))
        ok = (Elab > 0.0) & (s > 0.0) & (sqrt_s > mc + md)
        e_tot = Elab + ma + mb
        p_lab = jnp.sqrt(jnp.where(ok, Elab * (Elab + 2.0 * ma), 1.0))
        e_c = (s + mc**2 - md**2) / (2.0 * sqrt_s)
        beta_c = jnp.sqrt(jnp.where(ok, e_c**2 - mc**2, 1.0)) / e_c
        g = jnp.where(ok, (p_lab / e_tot) / beta_c, jnp.nan)
        gamma = jnp.where(ok, e_tot / sqrt_s, jnp.nan)
        return cls(g, gamma)

    def _with(self, angles_deg: npt.ArrayLike):
        """Angles in radians, and ``g``, ``gamma`` with unit axes appended so
        that the energies lead and the angles trail."""
        theta = _radians(angles_deg)
        axes = (1,) * theta.ndim
        g = jnp.reshape(self.g, jnp.shape(self.g) + axes)
        gamma = jnp.reshape(self.gamma, jnp.shape(self.gamma) + axes)
        return theta, g, gamma

    def to_lab(self, theta_cm: npt.ArrayLike) -> jax.Array:
        """Lab angles (degrees) of c.m. angles (degrees)."""
        return jnp.rad2deg(_to_lab(*self._with(theta_cm)))

    def to_cm(self, theta_lab: npt.ArrayLike) -> jax.Array:
        """c.m. angles (degrees) of lab angles (degrees); NaN where g >= 1."""
        return jnp.rad2deg(_to_cm(*self._with(theta_lab)))

    def jacobian(self, theta_cm: npt.ArrayLike) -> jax.Array:
        """``J = dOmega_lab / dOmega_cm`` at c.m. angles (degrees)."""
        return _jacobian(*self._with(theta_cm))

    def dsigma_to_cm(
        self, xs_lab: npt.ArrayLike, theta_lab: npt.ArrayLike
    ) -> tuple[jax.Array, jax.Array]:
        """``(xs_cm, theta_cm)`` from a lab cross section at lab angles
        (degrees); the factor ``J`` applies to absolute errors too."""
        theta, g, gamma = self._with(theta_lab)
        theta_cm = _to_cm(theta, g, gamma)
        return _f64(xs_lab) * _jacobian(theta_cm, g, gamma), jnp.rad2deg(theta_cm)

    def dsigma_to_lab(
        self, xs_cm: npt.ArrayLike, theta_cm: npt.ArrayLike
    ) -> tuple[jax.Array, jax.Array]:
        """``(xs_lab, theta_lab)`` from a c.m. cross section at c.m. angles
        (degrees). For ``g > 1`` it diverges at the largest lab angle
        (``J = 0``), and the two c.m. angles at one lab angle must be summed."""
        theta, g, gamma = self._with(theta_cm)
        xs_lab = _f64(xs_cm) / _jacobian(theta, g, gamma)
        return xs_lab, jnp.rad2deg(_to_lab(theta, g, gamma))

    def check(self, lab_to_cm: bool = False) -> Boost:
        """Raise ``ValueError`` where the outputs would be NaN: closed exit
        channels or non-positive energies, and with ``lab_to_cm`` a double
        valued map (``g >= 1``). Outside jit only. Returns ``self``."""
        g = np.atleast_1d(np.asarray(self.g))
        if not np.all(np.isfinite(g)):
            where = np.flatnonzero(~np.isfinite(g))
            raise ValueError(
                f"Exit channel closed or energy not positive at energy index {where}."
            )
        if lab_to_cm and np.any(g >= 1.0):
            raise ValueError(
                "The lab -> c.m. angle map is double valued (g = v_cm / v*_c >= 1)"
                f" at energy index {np.flatnonzero(g >= 1.0)}, g = {g[g >= 1.0]}."
            )
        return self


# a pytree, so that a Boost passes through jax.jit and jax.vmap
jax.tree_util.register_dataclass(Boost, data_fields=["g", "gamma"], meta_fields=[])


def cm_to_lab_frame(angles_cm_deg, ma, mb, mc, md, E, Q) -> jax.Array:
    """Non-relativistic c.m. -> lab angles in degrees, ``E`` the entrance
    c.m. energy: ``Boost.classical(ma, mb, mc, md, E, Q).to_lab(angles)``."""
    return Boost.classical(ma, mb, mc, md, E, Q).to_lab(angles_cm_deg)


def lab_to_cm_frame(angles_lab_deg, ma, mb, mc, md, E, Q) -> jax.Array:
    """Non-relativistic lab -> c.m. angles in degrees, ``E`` the entrance
    c.m. energy: ``Boost.classical(ma, mb, mc, md, E, Q).to_cm(angles)``."""
    return Boost.classical(ma, mb, mc, md, E, Q).to_cm(angles_lab_deg)
