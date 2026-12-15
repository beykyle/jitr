"""Kinematic helpers for entrance, exit, and frame-conversion calculations."""

from __future__ import annotations

from dataclasses import astuple, dataclass
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import numpy.typing as npt

from .._types import ArrayOrScalar, FloatArray
from .constants import ALPHA, AMU, HBARC, MASS_P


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

    def __iter__(self):
        """Iterate over the stored kinematic values in field order."""
        return iter(astuple(self))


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
    ``E = hbar^2 k^2 / (2 mu)`` is the entrance channel's (so the level with
    ``Ex = 0`` reproduces the entrance channel exactly, also for
    semi-relativistic kinematics). Below threshold ``k^2 < 0`` and the
    Sommerfeld parameter is computed with ``|k|``.

    Args:
        entrance: Entrance-channel kinematics, scalar or arrays over energy.
        Ex: Excitation energy of each level in MeV, shape ``(nlev,)``.

    Returns:
        ``(k2, mu, eta)``, each of shape ``(NE, nlev)``.
    """
    k0 = np.atleast_1d(entrance.k)[:, None]
    mu = np.broadcast_to(np.reshape(entrance.mu, (-1, 1)), k0.shape) * np.ones(
        np.size(Ex)
    )
    k2 = k0**2 - 2 * mu * np.asarray(Ex, dtype=np.float64) / HBARC**2
    eta = np.atleast_1d(entrance.eta)[:, None] * k0 / np.sqrt(np.abs(k2))
    return k2, mu, eta


def inverse_kinematics_energy(
    E_per_nucleon: npt.ArrayLike,
    A_beam: int,
    beam_mass: float | None = None,
    nucleon_mass: float = MASS_P,
) -> npt.ArrayLike:
    """Lab energy of a nucleon on a target at rest equivalent to a beam of
    ``A_beam`` nucleons on a nucleon target.

    Convention: ``E_per_nucleon`` is the beam's kinetic energy per nucleon,
    ``T / A_beam`` (MeV), whether or not ``beam_mass`` is given. Inverse
    kinematics conserves the Lorentz factor of the relative motion,
    ``gamma = 1 + T / M_beam``, and the equivalent nucleon has kinetic energy
    ``(gamma - 1) m``. ``beam_mass`` (MeV) defaults to ``A_beam`` atomic mass
    units, an approximation of the beam mass to its mass excess (~0.1 %; for
    this default, energy per nucleon and per u coincide); ``nucleon_mass``
    defaults to the proton mass.
    """
    M = A_beam * AMU if beam_mass is None else beam_mass
    gamma = 1.0 + np.asarray(E_per_nucleon) * A_beam / M
    return (gamma - 1.0) * nucleon_mass


# ---------------------------------------------------------------------------
# Lab <-> CM frame transformations (JAX)
#
# All functions below are written in jax.numpy and are jit compatible.
#
# Shape convention: energies (and Q) broadcast against each other and occupy
# the LEADING axes of every output; the angles occupy the trailing axes, i.e.
# outputs have shape ``(*E_shape, *theta_shape)``. Scalar energies therefore
# return arrays of the angles' shape.
#
# Invalid entries are NaN rather than errors, so that the functions can be
# traced: angles outside [0, 180] degrees, closed exit channels (Ecm + Q <= 0
# non-relativistically, sqrt(s) <= mc + md relativistically), non-positive
# energies, and -- for lab -> CM only -- double-valued maps (rho, g >= 1).
# Pass ``check=True`` (outside jit) to raise a ValueError instead.
# ---------------------------------------------------------------------------


def _f64(x: npt.ArrayLike) -> jax.Array:
    return jnp.asarray(x, dtype=jnp.float64)


def _trailing(x: jax.Array, ndim: int) -> jax.Array:
    """Append ``ndim`` unit axes so ``x`` broadcasts over the angle axes."""
    return jnp.reshape(x, jnp.shape(x) + (1,) * ndim)


def _deg_to_rad(angles_deg: npt.ArrayLike) -> jax.Array:
    a = _f64(angles_deg)
    return jnp.where((a >= 0.0) & (a <= 180.0), jnp.deg2rad(a), jnp.nan)


def _rho(ma, mb, mc, md, E, Q) -> jax.Array:
    """Non-relativistic ``rho = sqrt(ma*mc/(mb*md) * E/(E+Q))``, elementwise.

    ``E`` is the entrance-channel CM kinetic energy, so ``E + Q`` is the
    exit-channel CM kinetic energy. NaN where ``E <= 0`` or ``E + Q <= 0``.
    """
    E, Q = jnp.broadcast_arrays(_f64(E), _f64(Q))
    ok = (E > 0.0) & (E + Q > 0.0)
    ratio = jnp.where(ok, E / jnp.where(ok, E + Q, 1.0), 1.0)
    return jnp.where(ok, jnp.sqrt(ma * mc / (mb * md) * ratio), jnp.nan)


def _boost_relativistic(ma, mb, mc, Elab, Q) -> tuple[jax.Array, jax.Array]:
    """Exact ``(g, gamma)`` from the invariant mass; NaN for closed channels."""
    Elab, Q = jnp.broadcast_arrays(_f64(Elab), _f64(Q))
    md_star = ma + mb - mc - Q
    s = (ma + mb) ** 2 + 2.0 * mb * Elab
    sqrt_s = jnp.sqrt(jnp.where(s > 0.0, s, 1.0))
    ok = (Elab > 0.0) & (s > 0.0) & (sqrt_s > mc + md_star)
    e_tot = Elab + ma + mb
    p_lab = jnp.sqrt(jnp.where(ok, Elab * (Elab + 2.0 * ma), 1.0))
    e_c = (s + mc**2 - md_star**2) / (2.0 * sqrt_s)
    beta_c = jnp.sqrt(jnp.where(ok, e_c**2 - mc**2, 1.0)) / e_c
    g = jnp.where(ok, (p_lab / e_tot) / beta_c, jnp.nan)
    gamma = jnp.where(ok, e_tot / sqrt_s, jnp.nan)
    return g, gamma


def _boost(ma, mb, mc, md, Elab, Ecm, Q, relativistic: bool):
    """Return ``(g, gamma)`` for the CM -> lab boost of ejectile ``c``.

    ``g`` is the CM velocity over the ejectile speed in the CM frame and
    ``gamma`` the Lorentz factor of the CM frame.

    * Non-relativistic: ``gamma = 1`` and ``g = rho`` evaluated at ``Ecm``
      (``Elab`` is not used), exactly as in :func:`cm_to_lab_frame` /
      :func:`lab_to_cm_frame`.
    * Relativistic: exact two-body kinematics from the invariant
      ``s = (ma + mb)^2 + 2 mb Elab`` (``Ecm`` is not used). The residual mass
      is taken as ``ma + mb - mc - Q``, so that ``Q`` (which may include
      excitation energies) fixes the exit channel; ``md`` is then not used.
    """
    if relativistic:
        return _boost_relativistic(ma, mb, mc, Elab, Q)
    g = _rho(ma, mb, mc, md, Ecm, Q)
    return g, jnp.ones_like(g)


def _cm_to_lab_rad(theta_cm, g, gamma):
    """``tan(theta_lab) = sin(theta_cm) / (gamma * (cos(theta_cm) + g))``."""
    return jnp.arctan2(jnp.sin(theta_cm), gamma * (jnp.cos(theta_cm) + g))


def _lab_to_cm_rad(theta_lab, g, gamma):
    """Invert :func:`_cm_to_lab_rad` on the single-valued branch ``g < 1``.

    Scaling ``tan(theta_lab)`` by ``gamma`` reduces the relativistic map to
    the non-relativistic one with ``rho = g``, inverted in closed form by
    ``theta_cm = theta' + arcsin(g sin(theta'))``. NaN where ``g >= 1``.
    """
    ok = g < 1.0
    g_safe = jnp.where(ok, g, 0.0)
    theta_p = jnp.arctan2(gamma * jnp.sin(theta_lab), jnp.cos(theta_lab))
    theta_cm = theta_p + jnp.arcsin(jnp.clip(g_safe * jnp.sin(theta_p), -1.0, 1.0))
    return jnp.where(ok, theta_cm, jnp.nan)


def _jacobian_from_cm_rad(theta_cm, g, gamma):
    """``dOmega_lab / dOmega_cm = d cos(theta_lab) / d cos(theta_cm)``.

    Differentiating ``cos(theta_lab) = gamma (c + g) / D`` with
    ``D = sqrt(gamma^2 (c + g)^2 + 1 - c^2)`` and ``c = cos(theta_cm)`` gives
    ``gamma (1 + g c) / D^3``.
    """
    c = jnp.cos(theta_cm)
    s = jnp.sin(theta_cm)
    return jnp.abs(gamma * (1.0 + g * c)) / (gamma**2 * (c + g) ** 2 + s**2) ** 1.5


@partial(jax.jit, static_argnames="inverse")
def _frame_core(angles_deg, ma, mb, mc, md, E, Q, inverse: bool):
    theta = _deg_to_rad(angles_deg)
    rho = _trailing(_rho(ma, mb, mc, md, E, Q), theta.ndim)
    one = jnp.ones_like(rho)
    if inverse:
        return jnp.rad2deg(_lab_to_cm_rad(theta, rho, one))
    return jnp.rad2deg(_cm_to_lab_rad(theta, rho, one))


@partial(jax.jit, static_argnames="relativistic")
def _jacobian_core(angles_cm_deg, ma, mb, mc, md, Elab, Ecm, Q, relativistic: bool):
    theta = _deg_to_rad(angles_cm_deg)
    g, gamma = _boost(ma, mb, mc, md, Elab, Ecm, Q, relativistic)
    g, gamma = _trailing(g, theta.ndim), _trailing(gamma, theta.ndim)
    return _jacobian_from_cm_rad(theta, g, gamma)


@partial(jax.jit, static_argnames="relativistic")
def _dsigma_lab_to_cm_core(
    xs_lab, angles_lab_deg, ma, mb, mc, md, Elab, Ecm, Q, relativistic: bool
):
    theta_lab = _deg_to_rad(angles_lab_deg)
    g, gamma = _boost(ma, mb, mc, md, Elab, Ecm, Q, relativistic)
    g, gamma = _trailing(g, theta_lab.ndim), _trailing(gamma, theta_lab.ndim)
    theta_cm = _lab_to_cm_rad(theta_lab, g, gamma)
    xs_cm = _f64(xs_lab) * _jacobian_from_cm_rad(theta_cm, g, gamma)
    return xs_cm, jnp.rad2deg(theta_cm)


@partial(jax.jit, static_argnames="relativistic")
def _dsigma_cm_to_lab_core(
    xs_cm, angles_cm_deg, ma, mb, mc, md, Elab, Ecm, Q, relativistic: bool
):
    theta_cm = _deg_to_rad(angles_cm_deg)
    g, gamma = _boost(ma, mb, mc, md, Elab, Ecm, Q, relativistic)
    g, gamma = _trailing(g, theta_cm.ndim), _trailing(gamma, theta_cm.ndim)
    xs_lab = _f64(xs_cm) / _jacobian_from_cm_rad(theta_cm, g, gamma)
    theta_lab = _cm_to_lab_rad(theta_cm, g, gamma)
    # keep NaN for invalid CM angles (arctan2 of NaN is NaN already)
    return xs_lab, jnp.rad2deg(theta_lab)


_boost_jit = jax.jit(_boost, static_argnames="relativistic")


def _concrete(x, name: str) -> np.ndarray:
    try:
        return np.asarray(x, dtype=float)
    except (
        jax.errors.TracerArrayConversionError,
        jax.errors.ConcretizationTypeError,
    ) as err:
        raise ValueError(
            f"check=True needs concrete {name}; call it outside jax.jit "
            "(under jit, invalid entries are NaN)."
        ) from err


def _check_inputs(
    angles_deg,
    ma,
    mb,
    mc,
    md,
    Elab,
    Ecm,
    Q,
    relativistic: bool,
    single_valued: bool,
) -> None:
    """Eager validation used by ``check=True``; raises ``ValueError``."""
    a = _concrete(angles_deg, "angles")
    bad = (a < 0.0) | (a > 180.0) | ~np.isfinite(a)
    if np.any(bad):
        raise ValueError(f"angles must be in [0, 180] degrees; got {_fmt(a[bad])}.")
    E = Elab if relativistic else Ecm
    label = "Elab" if relativistic else "Ecm"
    E_arr, Q_arr = np.broadcast_arrays(_concrete(E, label), _concrete(Q, "Q"))
    g, _ = _boost_jit(ma, mb, mc, md, Elab, Ecm, Q, relativistic)
    g = np.broadcast_to(np.asarray(g), E_arr.shape)
    closed = ~np.isfinite(g)
    if np.any(closed):
        raise ValueError(
            f"Exit channel closed or energy not positive at {label} = "
            f"{_fmt(E_arr[closed])} MeV (Q = {_fmt(Q_arr[closed])} MeV)."
        )
    if single_valued and np.any(g >= 1.0):
        multi = g >= 1.0
        raise ValueError(
            "The lab -> CM angle map is double valued (g = v_cm / v*_c >= 1) "
            f"at {label} = {_fmt(E_arr[multi])} MeV (g = {_fmt(g[multi])})."
        )


def _fmt(values: np.ndarray) -> str:
    return "[" + ", ".join(f"{v:.4g}" for v in np.ravel(values)) + "]"


def cm_to_lab_frame(
    angles_cm_deg: npt.ArrayLike,
    ma: float,
    mb: float,
    mc: float,
    md: float,
    E: npt.ArrayLike,
    Q: npt.ArrayLike,
    check: bool = False,
) -> jax.Array:
    """Convert center-of-mass angles to laboratory angles (non-relativistic).

    Jit compatible and vectorized: ``E`` and ``Q`` broadcast against each
    other along the leading axes of the output, whose shape is
    ``(*E_shape, *angles_shape)``. Valid for any ``rho`` (the CM -> lab map is
    single valued). Out-of-range angles and closed exit channels give NaN.

    Args:
        angles_cm_deg: Input angles in degrees, in ``[0, 180]``.
        ma: Mass of projectile ``a``.
        mb: Mass of target ``b``.
        mc: Mass of ejectile ``c``.
        md: Mass of recoil ``d``.
        E: Entrance-channel center-of-mass kinetic energy in MeV (e.g.
            ``ChannelKinematics.Ecm``), scalar or array. The factor
            ``rho = sqrt(ma*mc/(mb*md) * E/(E+Q))`` is the ratio of the CM
            velocity to the ejectile's CM-frame speed only when ``E`` is the
            CM energy, since ``E + Q`` is then the exit-channel CM energy. For
            ``Q = 0`` the choice cancels; for ``Q != 0`` passing the lab
            energy gives a slightly wrong ``rho``.
        Q: Reaction Q-value in MeV (including any excitation energy of the
            products), scalar or broadcastable against ``E``.
        check: Validate eagerly (outside jit) and raise ``ValueError``
            instead of returning NaN.

    Returns:
        Laboratory-frame angles in degrees, shape ``(*E_shape, *angles_shape)``.
    """
    if check:
        _check_inputs(angles_cm_deg, ma, mb, mc, md, E, E, Q, False, False)
    return _frame_core(angles_cm_deg, ma, mb, mc, md, E, Q, inverse=False)


def lab_to_cm_frame(
    angles_lab_deg: npt.ArrayLike,
    ma: float,
    mb: float,
    mc: float,
    md: float,
    E: npt.ArrayLike,
    Q: npt.ArrayLike,
    check: bool = False,
) -> jax.Array:
    """Convert laboratory angles to center-of-mass angles (non-relativistic).

    Uses the closed form ``theta_cm = theta_lab + arcsin(rho sin theta_lab)``,
    valid on the single-valued branch ``rho < 1``. Jit compatible and
    vectorized like :func:`cm_to_lab_frame` (output shape
    ``(*E_shape, *angles_shape)``); entries with ``rho >= 1``, closed exit
    channels or out-of-range angles are NaN.

    Args:
        angles_lab_deg: Input angles in degrees, in ``[0, 180]``.
        ma: Mass of projectile ``a``.
        mb: Mass of target ``b``.
        mc: Mass of ejectile ``c``.
        md: Mass of recoil ``d``.
        E: Entrance-channel center-of-mass kinetic energy in MeV (e.g.
            ``ChannelKinematics.Ecm``), scalar or array; see
            :func:`cm_to_lab_frame`.
        Q: Reaction Q-value in MeV (including any excitation energy of the
            products), scalar or broadcastable against ``E``.
        check: Validate eagerly (outside jit) and raise ``ValueError``
            instead of returning NaN.

    Returns:
        Center-of-mass angles in degrees, shape ``(*E_shape, *angles_shape)``.
    """
    if check:
        _check_inputs(angles_lab_deg, ma, mb, mc, md, E, E, Q, False, True)
    return _frame_core(angles_lab_deg, ma, mb, mc, md, E, Q, inverse=True)


def jacobian_lab_to_cm(
    angles_cm_deg: npt.ArrayLike,
    ma: float,
    mb: float,
    mc: float,
    md: float,
    kinematics: ChannelKinematics,
    Q: npt.ArrayLike = 0.0,
    relativistic: bool = False,
    check: bool = False,
) -> jax.Array:
    r"""Solid-angle Jacobian :math:`J = d\Omega_{lab} / d\Omega_{cm}`.

    For a two-body reaction ``a + b -> c + d`` with ``b`` at rest, the
    number of ejectiles ``c`` scattered into corresponding solid angles is
    frame independent, so

    .. math::

        \frac{d\sigma}{d\Omega_{cm}}(\theta_{cm})
        = J(\theta_{cm}) \, \frac{d\sigma}{d\Omega_{lab}}(\theta_{lab}),
        \qquad
        J = \frac{d\Omega_{lab}}{d\Omega_{cm}}
          = \frac{d\cos\theta_{lab}}{d\cos\theta_{cm}}.

    Non-relativistically (``relativistic=False``, the default),

    .. math::

        J = \frac{|1 + \rho \cos\theta_{cm}|}
                 {(1 + \rho^2 + 2 \rho \cos\theta_{cm})^{3/2}},
        \qquad
        \rho = \sqrt{\frac{m_a m_c}{m_b m_d} \frac{E_{cm}}{E_{cm} + Q}},

    with :math:`E_{cm}` = ``kinematics.Ecm`` (the entrance-channel CM energy
    supplied by the caller); this is the same :math:`\rho` used by
    :func:`cm_to_lab_frame` and :func:`lab_to_cm_frame`, and it does not
    depend on how ``Ecm`` was obtained from ``Elab``.
    The more commonly quoted ratio
    :math:`(d\sigma/d\Omega_{lab}) / (d\sigma/d\Omega_{cm})
    = (1 + \rho^2 + 2\rho\cos\theta_{cm})^{3/2} / |1 + \rho\cos\theta_{cm}|`
    is :math:`1/J`. For elastic scattering :math:`\rho = m_a / m_b`, giving
    :math:`J(0) = 1/(1 + \rho)^2` and :math:`J(\pi) = 1/(1 - \rho)^2`: the
    lab cone is compressed forward, so forward-angle lab cross sections per
    steradian are larger than the CM ones.

    With ``relativistic=True`` the exact (special-relativistic) two-body
    result is used,

    .. math::

        J = \frac{\gamma\, |1 + g \cos\theta_{cm}|}
                 {[\gamma^2 (\cos\theta_{cm} + g)^2 + \sin^2\theta_{cm}]^{3/2}},

    where :math:`\gamma` is the Lorentz factor of the CM frame and
    :math:`g = \beta_{cm} / \beta^*_c` is the CM velocity over the ejectile
    velocity in the CM frame, computed from the invariant mass with
    :math:`E_{lab}` = ``kinematics.Elab``; the residual mass is taken as
    ``ma + mb - mc - Q``. This reduces to the non-relativistic form when
    :math:`\gamma \to 1`. Note that jitr's ``semi_relativistic_kinematics``
    (Ingemarsson 1974) concerns the wavenumber and reduced mass only; it does
    not define an angle transformation, so the non-relativistic form is the
    default and matches :func:`cm_to_lab_frame` / :func:`lab_to_cm_frame`.

    Vectorization and jit: written in ``jax.numpy`` and jit compatible
    (``ChannelKinematics`` is a pytree; ``relativistic`` and ``check`` must be
    static). The energies in ``kinematics`` (and ``Q``) may be arrays over an
    energy grid; they broadcast along the leading axes, so the output has
    shape ``(*E_shape, *angles_shape)``. Entries with a closed exit channel,
    a non-positive energy, or an angle outside ``[0, 180]`` are NaN.

    References:
        G. R. Satchler, *Introduction to Nuclear Reactions*, 2nd ed.
        (Macmillan, 1990), Appendix A (two-body kinematics).
        J. B. Marion and F. C. Young, *Nuclear Reaction Analysis: Graphs and
        Tables* (North-Holland, 1968).
        R. Hagedorn, *Relativistic Kinematics* (Benjamin, 1963), ch. 7.

    Args:
        angles_cm_deg: Center-of-mass angles of ejectile ``c`` in degrees,
            in ``[0, 180]``.
        ma: Mass of projectile ``a`` in MeV/c^2.
        mb: Mass of target ``b`` in MeV/c^2.
        mc: Mass of ejectile ``c`` in MeV/c^2.
        md: Mass of recoil ``d`` in MeV/c^2.
        kinematics: Entrance-channel kinematics, e.g. from
            :func:`classical_kinematics` or
            :func:`semi_relativistic_kinematics`, scalar or over an energy
            grid. The non-relativistic path uses only ``kinematics.Ecm``; the
            relativistic path uses only ``kinematics.Elab``.
        Q: Reaction Q-value in MeV, including any excitation energies; scalar
            or broadcastable against the energies.
        relativistic: Use exact relativistic two-body kinematics.
        check: Validate eagerly (outside jit) and raise ``ValueError`` naming
            the offending energies, instead of returning NaN.

    Returns:
        ``dOmega_lab / dOmega_cm``, shape ``(*E_shape, *angles_shape)``.
    """
    if check:
        _check_inputs(
            angles_cm_deg,
            ma,
            mb,
            mc,
            md,
            kinematics.Elab,
            kinematics.Ecm,
            Q,
            relativistic,
            False,
        )
    return _jacobian_core(
        angles_cm_deg,
        ma,
        mb,
        mc,
        md,
        kinematics.Elab,
        kinematics.Ecm,
        Q,
        relativistic=relativistic,
    )


def dsigma_lab_to_cm(
    xs_lab: npt.ArrayLike,
    angles_lab_deg: npt.ArrayLike,
    ma: float,
    mb: float,
    mc: float,
    md: float,
    kinematics: ChannelKinematics,
    Q: npt.ArrayLike = 0.0,
    relativistic: bool = False,
    check: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """Transform a lab-frame differential cross section to the CM frame.

    Converts each lab angle to the CM angle and multiplies by the solid-angle
    Jacobian ``J = dOmega_lab / dOmega_cm`` (see :func:`jacobian_lab_to_cm`),
    so ``dsigma/dOmega_cm = J * dsigma/dOmega_lab``. The same factor applies
    to absolute uncertainties. Inputs need not be sorted. Jit compatible and
    vectorized as in :func:`jacobian_lab_to_cm`; entries where the lab -> CM
    map is double valued (``g >= 1``), the exit channel is closed, or the
    angle is out of range are NaN.

    Args:
        xs_lab: ``dsigma/dOmega_lab`` at ``angles_lab_deg`` (any units per
            sr); shape ``angles_shape`` or ``(*E_shape, *angles_shape)``.
        angles_lab_deg: Lab angles of ejectile ``c`` in degrees.
        ma: Mass of projectile ``a`` in MeV/c^2.
        mb: Mass of target ``b`` in MeV/c^2.
        mc: Mass of ejectile ``c`` in MeV/c^2.
        md: Mass of recoil ``d`` in MeV/c^2.
        kinematics: Entrance-channel kinematics (see
            :func:`jacobian_lab_to_cm` for which field each path uses).
        Q: Reaction Q-value in MeV, including any excitation energies.
        relativistic: Use exact relativistic two-body kinematics.
        check: Validate eagerly (outside jit) and raise ``ValueError``
            instead of returning NaN.

    Returns:
        ``(xs_cm, angles_cm_deg)``, each of shape ``(*E_shape, *angles_shape)``.
    """
    if check:
        _check_inputs(
            angles_lab_deg,
            ma,
            mb,
            mc,
            md,
            kinematics.Elab,
            kinematics.Ecm,
            Q,
            relativistic,
            True,
        )
    return _dsigma_lab_to_cm_core(
        xs_lab,
        angles_lab_deg,
        ma,
        mb,
        mc,
        md,
        kinematics.Elab,
        kinematics.Ecm,
        Q,
        relativistic=relativistic,
    )


def dsigma_cm_to_lab(
    xs_cm: npt.ArrayLike,
    angles_cm_deg: npt.ArrayLike,
    ma: float,
    mb: float,
    mc: float,
    md: float,
    kinematics: ChannelKinematics,
    Q: npt.ArrayLike = 0.0,
    relativistic: bool = False,
    check: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """Transform a CM-frame differential cross section to the lab frame.

    Inverse of :func:`dsigma_lab_to_cm`:
    ``dsigma/dOmega_lab = dsigma/dOmega_cm / J``. Valid for any ``g``
    (``rho``), since the CM -> lab angle map is always single valued; for
    ``g > 1`` the lab cross section diverges at the maximum lab angle, where
    ``J = 0``, and the two CM angles that map to the same lab angle must be
    summed by the caller. Jit compatible and vectorized as in
    :func:`jacobian_lab_to_cm`; closed channels and out-of-range angles are
    NaN.

    Args:
        xs_cm: ``dsigma/dOmega_cm`` at ``angles_cm_deg`` (any units per sr);
            shape ``angles_shape`` or ``(*E_shape, *angles_shape)``.
        angles_cm_deg: CM angles of ejectile ``c`` in degrees.
        ma: Mass of projectile ``a`` in MeV/c^2.
        mb: Mass of target ``b`` in MeV/c^2.
        mc: Mass of ejectile ``c`` in MeV/c^2.
        md: Mass of recoil ``d`` in MeV/c^2.
        kinematics: Entrance-channel kinematics (see
            :func:`jacobian_lab_to_cm` for which field each path uses).
        Q: Reaction Q-value in MeV, including any excitation energies.
        relativistic: Use exact relativistic two-body kinematics.
        check: Validate eagerly (outside jit) and raise ``ValueError``
            instead of returning NaN.

    Returns:
        ``(xs_lab, angles_lab_deg)``, each of shape
        ``(*E_shape, *angles_shape)``.
    """
    if check:
        _check_inputs(
            angles_cm_deg,
            ma,
            mb,
            mc,
            md,
            kinematics.Elab,
            kinematics.Ecm,
            Q,
            relativistic,
            False,
        )
    return _dsigma_cm_to_lab_core(
        xs_cm,
        angles_cm_deg,
        ma,
        mb,
        mc,
        md,
        kinematics.Elab,
        kinematics.Ecm,
        Q,
        relativistic=relativistic,
    )
