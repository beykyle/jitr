"""Kinematic helpers for entrance, exit, and frame-conversion calculations."""

from __future__ import annotations

from dataclasses import astuple, dataclass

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

    def __iter__(self):
        """Iterate over the stored kinematic values in field order."""
        return iter(astuple(self))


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


def _rho(ma: float, mb: float, mc: float, md: float, E: float, Q: float) -> float:
    """Return the standard non-relativistic two-body frame-conversion factor.

    ``E`` is the entrance-channel center-of-mass kinetic energy, so ``E + Q``
    is the exit-channel center-of-mass kinetic energy.
    """
    rho = _rho_unchecked(ma, mb, mc, md, E, Q)
    if rho >= 1:
        raise ValueError("rho must be < 1 for valid angle conversion.")
    return rho


def _rho_unchecked(
    ma: float, mb: float, mc: float, md: float, E: float, Q: float
) -> float:
    """``rho = sqrt(ma*mc/(mb*md) * E/(E+Q))`` with ``E`` the entrance CM energy."""
    if E <= 0.0:
        raise ValueError("The entrance-channel CM energy must be positive.")
    if E + Q <= 0.0:
        raise ValueError("Exit channel is closed (Ecm + Q <= 0).")
    return float(np.sqrt(ma * mc / (mb * md) * E / (E + Q)))


def _validate_angles(angles: npt.ArrayLike, var_name: str) -> None:
    """Validate that an angle array is defined on ``[0, 180]`` degrees."""
    angle_array = np.asarray(angles, dtype=float)
    if np.any(angle_array < 0.0) or np.any(angle_array > 180.0):
        raise ValueError(f"{var_name} must be in the range [0, 180] degrees.")


def cm_to_lab_frame(
    angles_cm_deg: npt.ArrayLike,
    ma: float,
    mb: float,
    mc: float,
    md: float,
    E: float,
    Q: float,
) -> FloatArray:
    """Convert center-of-mass angles to laboratory angles.

    Args:
        angles_cm_deg: Input angles in degrees.
        ma: Mass of projectile ``a``.
        mb: Mass of target ``b``.
        mc: Mass of ejectile ``c``.
        md: Mass of recoil ``d``.
        E: Entrance-channel center-of-mass kinetic energy in MeV (e.g.
            ``ChannelKinematics.Ecm``). The factor
            ``rho = sqrt(ma*mc/(mb*md) * E/(E+Q))`` is the ratio of the CM
            velocity to the ejectile's CM-frame speed only when ``E`` is the
            CM energy, since ``E + Q`` is then the exit-channel CM energy. For
            ``Q = 0`` the choice cancels; for ``Q != 0`` passing the lab
            energy gives a slightly wrong ``rho``.
        Q: Reaction Q-value in MeV (including any excitation energy of the
            products).

    Returns:
        A NumPy array of laboratory-frame angles in degrees.
    """
    _validate_angles(angles_cm_deg, "angles_cm_deg")
    rho = _rho(ma, mb, mc, md, E, Q)
    theta_cm = np.deg2rad(np.asarray(angles_cm_deg, dtype=float))

    theta_lab = np.arctan2(np.sin(theta_cm), rho + np.cos(theta_cm))
    theta_lab = np.where(theta_lab < 0.0, theta_lab + 2.0 * np.pi, theta_lab)

    return np.rad2deg(theta_lab)


def lab_to_cm_frame(
    angles_lab_deg: npt.ArrayLike,
    ma: float,
    mb: float,
    mc: float,
    md: float,
    E: float,
    Q: float,
) -> FloatArray:
    """Convert laboratory angles to center-of-mass angles.

    Args:
        angles_lab_deg: Input angles in degrees.
        ma: Mass of projectile ``a``.
        mb: Mass of target ``b``.
        mc: Mass of ejectile ``c``.
        md: Mass of recoil ``d``.
        E: Entrance-channel center-of-mass kinetic energy in MeV (e.g.
            ``ChannelKinematics.Ecm``). The factor
            ``rho = sqrt(ma*mc/(mb*md) * E/(E+Q))`` is the ratio of the CM
            velocity to the ejectile's CM-frame speed only when ``E`` is the
            CM energy, since ``E + Q`` is then the exit-channel CM energy. For
            ``Q = 0`` the choice cancels; for ``Q != 0`` passing the lab
            energy gives a slightly wrong ``rho``.
        Q: Reaction Q-value in MeV (including any excitation energy of the
            products).

    Returns:
        A NumPy array of center-of-mass angles in degrees.
    """
    _validate_angles(angles_lab_deg, "angles_lab_deg")
    rho = _rho(ma, mb, mc, md, E, Q)
    theta_lab = np.deg2rad(np.asarray(angles_lab_deg, dtype=float))

    sin_lab = np.sin(theta_lab)
    cos_lab = np.cos(theta_lab)

    under_sqrt = 1.0 - (rho * sin_lab) ** 2
    under_sqrt = np.clip(under_sqrt, 0.0, None)

    k = rho * cos_lab + np.sqrt(under_sqrt)
    sin_cm = k * sin_lab
    cos_cm = k * cos_lab - rho

    sin_cm = np.clip(sin_cm, -1.0, 1.0)
    cos_cm = np.clip(cos_cm, -1.0, 1.0)

    theta_cm = np.arctan2(sin_cm, cos_cm)
    theta_cm = np.where(theta_cm < 0.0, theta_cm + 2.0 * np.pi, theta_cm)

    return np.rad2deg(theta_cm)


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


def _frame_boost(
    ma: float,
    mb: float,
    mc: float,
    md: float,
    kinematics: ChannelKinematics,
    Q: float,
    relativistic: bool = False,
) -> tuple[float, float]:
    """Return ``(g, gamma)`` describing the CM -> lab boost of ejectile ``c``.

    ``g`` is the CM-frame velocity divided by the ejectile speed in the CM
    frame and ``gamma`` is the Lorentz factor of the CM frame.

    ``kinematics`` must describe a single energy (scalar ``Elab``/``Ecm``).

    * Non-relativistic: ``gamma = 1`` and ``g = rho`` evaluated at
      ``kinematics.Ecm`` (``kinematics.Elab`` is not used), exactly as in
      :func:`cm_to_lab_frame` / :func:`lab_to_cm_frame`.
    * Relativistic: exact two-body kinematics from the invariant
      ``s = (ma + mb)^2 + 2 mb Elab`` with ``Elab = kinematics.Elab``
      (``kinematics.Ecm`` is not used). The residual mass is taken as
      ``ma + mb - mc - Q``, so that ``Q`` (which may include excitation
      energies) fixes the exit channel; ``md`` is then not used.
    """
    if np.ndim(kinematics.Ecm) != 0 or np.ndim(kinematics.Elab) != 0:
        raise ValueError(
            "Frame transformations need kinematics at a single energy; got "
            "array-valued ChannelKinematics. Call once per energy."
        )
    if not relativistic:
        return _rho_unchecked(ma, mb, mc, md, kinematics.Ecm, Q), 1.0

    Elab = kinematics.Elab
    if Elab <= 0.0:
        raise ValueError("kinematics.Elab must be positive.")
    md_star = ma + mb - mc - Q
    e_tot = Elab + ma + mb
    p_lab = np.sqrt(Elab * (Elab + 2.0 * ma))
    s = (ma + mb) ** 2 + 2.0 * mb * Elab
    sqrt_s = np.sqrt(s)
    if sqrt_s <= mc + md_star:
        raise ValueError("Exit channel is closed (sqrt(s) <= mc + md).")
    beta_cm = p_lab / e_tot
    gamma_cm = e_tot / sqrt_s
    e_c = (s + mc**2 - md_star**2) / (2.0 * sqrt_s)
    beta_c = np.sqrt(e_c**2 - mc**2) / e_c
    return float(beta_cm / beta_c), float(gamma_cm)


def _cm_to_lab_rad(theta_cm: FloatArray, g: float, gamma: float) -> FloatArray:
    """Map CM angles to lab angles (radians) for boost parameters ``g, gamma``.

    ``tan(theta_lab) = sin(theta_cm) / (gamma * (cos(theta_cm) + g))``.
    """
    return np.arctan2(np.sin(theta_cm), gamma * (np.cos(theta_cm) + g))


def _lab_to_cm_rad(theta_lab: FloatArray, g: float, gamma: float) -> FloatArray:
    """Invert :func:`_cm_to_lab_rad` (radians) on the single-valued branch g < 1.

    Scaling ``tan(theta_lab)`` by ``gamma`` reduces the relativistic map to the
    non-relativistic one with ``rho = g``, which is inverted in closed form by
    ``theta_cm = theta' + arcsin(g * sin(theta'))``.
    """
    if g >= 1.0:
        raise ValueError(
            "The lab -> CM angle map is double valued for g = v_cm / v_c* >= 1."
        )
    theta_p = np.arctan2(gamma * np.sin(theta_lab), np.cos(theta_lab))
    return theta_p + np.arcsin(np.clip(g * np.sin(theta_p), -1.0, 1.0))


def _jacobian_from_cm_rad(theta_cm: FloatArray, g: float, gamma: float) -> FloatArray:
    """``dOmega_lab / dOmega_cm = d cos(theta_lab) / d cos(theta_cm)`` (radians).

    Differentiating ``cos(theta_lab) = gamma (c + g) / D`` with
    ``D = sqrt(gamma^2 (c + g)^2 + 1 - c^2)`` and ``c = cos(theta_cm)`` gives
    ``gamma (1 + g c) / D^3``.
    """
    c = np.cos(theta_cm)
    s = np.sin(theta_cm)
    return np.abs(gamma * (1.0 + g * c)) / (gamma**2 * (c + g) ** 2 + s**2) ** 1.5


def jacobian_lab_to_cm(
    angles_cm_deg: npt.ArrayLike,
    ma: float,
    mb: float,
    mc: float,
    md: float,
    kinematics: ChannelKinematics,
    Q: float = 0.0,
    relativistic: bool = False,
) -> FloatArray:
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
            :func:`semi_relativistic_kinematics`. The non-relativistic path
            uses only ``kinematics.Ecm``; the relativistic path uses only
            ``kinematics.Elab``.
        Q: Reaction Q-value in MeV, including any excitation energies.
        relativistic: Use exact relativistic two-body kinematics.

    Returns:
        ``dOmega_lab / dOmega_cm`` at each CM angle.
    """
    _validate_angles(angles_cm_deg, "angles_cm_deg")
    g, gamma = _frame_boost(ma, mb, mc, md, kinematics, Q, relativistic)
    theta_cm = np.deg2rad(np.asarray(angles_cm_deg, dtype=float))
    return _jacobian_from_cm_rad(theta_cm, g, gamma)


def dsigma_lab_to_cm(
    xs_lab: npt.ArrayLike,
    angles_lab_deg: npt.ArrayLike,
    ma: float,
    mb: float,
    mc: float,
    md: float,
    kinematics: ChannelKinematics,
    Q: float = 0.0,
    relativistic: bool = False,
) -> tuple[FloatArray, FloatArray]:
    """Transform a lab-frame differential cross section to the CM frame.

    Converts each lab angle to the CM angle and multiplies by the solid-angle
    Jacobian ``J = dOmega_lab / dOmega_cm`` (see :func:`jacobian_lab_to_cm`),
    so ``dsigma/dOmega_cm = J * dsigma/dOmega_lab``. The same factor applies
    to absolute uncertainties. Requires ``g < 1`` (``rho < 1``), where the
    lab -> CM angle map is single valued. Inputs need not be sorted.

    Args:
        xs_lab: ``dsigma/dOmega_lab`` at ``angles_lab_deg`` (any units per sr).
        angles_lab_deg: Lab angles of ejectile ``c`` in degrees.
        ma: Mass of projectile ``a`` in MeV/c^2.
        mb: Mass of target ``b`` in MeV/c^2.
        mc: Mass of ejectile ``c`` in MeV/c^2.
        md: Mass of recoil ``d`` in MeV/c^2.
        kinematics: Entrance-channel kinematics, e.g. from
            :func:`classical_kinematics` or
            :func:`semi_relativistic_kinematics`. The non-relativistic path
            uses only ``kinematics.Ecm``; the relativistic path uses only
            ``kinematics.Elab``.
        Q: Reaction Q-value in MeV, including any excitation energies.
        relativistic: Use exact relativistic two-body kinematics.

    Returns:
        ``(xs_cm, angles_cm_deg)``.
    """
    _validate_angles(angles_lab_deg, "angles_lab_deg")
    g, gamma = _frame_boost(ma, mb, mc, md, kinematics, Q, relativistic)
    theta_lab = np.deg2rad(np.asarray(angles_lab_deg, dtype=float))
    theta_cm = _lab_to_cm_rad(theta_lab, g, gamma)
    xs_cm = np.asarray(xs_lab, dtype=float) * _jacobian_from_cm_rad(theta_cm, g, gamma)
    return xs_cm, np.rad2deg(theta_cm)


def dsigma_cm_to_lab(
    xs_cm: npt.ArrayLike,
    angles_cm_deg: npt.ArrayLike,
    ma: float,
    mb: float,
    mc: float,
    md: float,
    kinematics: ChannelKinematics,
    Q: float = 0.0,
    relativistic: bool = False,
) -> tuple[FloatArray, FloatArray]:
    """Transform a CM-frame differential cross section to the lab frame.

    Inverse of :func:`dsigma_lab_to_cm`:
    ``dsigma/dOmega_lab = dsigma/dOmega_cm / J``. Valid for any ``g``
    (``rho``), since the CM -> lab angle map is always single valued; for
    ``g > 1`` the lab cross section diverges at the maximum lab angle, where
    ``J = 0``. For ``g > 1`` the two CM angles that map to the same lab angle
    must be summed by the caller.

    Args:
        xs_cm: ``dsigma/dOmega_cm`` at ``angles_cm_deg`` (any units per sr).
        angles_cm_deg: CM angles of ejectile ``c`` in degrees.
        ma: Mass of projectile ``a`` in MeV/c^2.
        mb: Mass of target ``b`` in MeV/c^2.
        mc: Mass of ejectile ``c`` in MeV/c^2.
        md: Mass of recoil ``d`` in MeV/c^2.
        kinematics: Entrance-channel kinematics, e.g. from
            :func:`classical_kinematics` or
            :func:`semi_relativistic_kinematics`. The non-relativistic path
            uses only ``kinematics.Ecm``; the relativistic path uses only
            ``kinematics.Elab``.
        Q: Reaction Q-value in MeV, including any excitation energies.
        relativistic: Use exact relativistic two-body kinematics.

    Returns:
        ``(xs_lab, angles_lab_deg)``.
    """
    _validate_angles(angles_cm_deg, "angles_cm_deg")
    g, gamma = _frame_boost(ma, mb, mc, md, kinematics, Q, relativistic)
    theta_cm = np.deg2rad(np.asarray(angles_cm_deg, dtype=float))
    xs_lab = np.asarray(xs_cm, dtype=float) / _jacobian_from_cm_rad(theta_cm, g, gamma)
    return xs_lab, np.rad2deg(_cm_to_lab_rad(theta_cm, g, gamma))
