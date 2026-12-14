"""J^pi blocks of channels, their couplings and boundary values."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from ..utils.angular_momentum import doubled, hat, wigner_3j, wigner_6j
from ..utils.free_solutions import coulomb_hankel_table, whittaker_log_derivative

__all__ = ["Blocks", "Level", "asymptotics", "jpi_blocks", "rotor", "spin_orbit"]

# ---------------------------------------------------------------------------
# J^pi blocks
#
# A channel is (level alpha, l, j): the projectile with spin s_alpha and
# orbital angular momentum l couple to j, which couples with the spin I_alpha
# of the target state to the total J. Parity is pi_alpha (-1)^l. Total J and
# parity are conserved, so each J^pi block is an independent set of coupled
# radial equations.
# ---------------------------------------------------------------------------


class Level(NamedTuple):
    """A target state (and projectile) defining one kind of channel.

    Attributes:
        I: Spin of the target state.
        parity: Its parity, +1 or -1 (times that of the projectile).
        s: Spin of the projectile in this partition.
    """

    I: float  # noqa: E741
    parity: int = 1
    s: float = 0.0


class Blocks(NamedTuple):
    """The channels of each J^pi block, padded to a common channel count.

    ``J`` and ``parity`` have shape ``(NB,)``; ``l``, ``j``, ``level`` and
    ``active`` have shape ``(NB, nch)``, indexed ``[block, c]``. Padded
    channels are inactive, with
    ``l = 0`` and ``level = 0``; the workspace makes them decoupled closed
    channels, so they never change the active channels (``jax.vmap`` needs
    every block to have the same shape).
    """

    J: np.ndarray
    parity: np.ndarray
    l: np.ndarray
    j: np.ndarray
    level: np.ndarray
    active: np.ndarray


def jpi_blocks(levels, lmax, J=None, parity=None) -> Blocks:
    """Enumerate the J^pi blocks of channels with ``l <= lmax``.

    Args:
        levels: Sequence of :class:`Level`.
        lmax: Maximum orbital angular momentum of any channel.
        J: Optional sequence of total angular momenta to keep.
        parity: Optional parity (+1 or -1) to keep.

    Returns:
        The blocks, ordered by (J, parity), with channels ordered by
        (level, l, j) so the first level's channels come first.
    """
    # work in doubled angular momenta so half-integers are exact
    s2 = [doubled(level.s) for level in levels]
    I2 = [doubled(level.I) for level in levels]
    J2max = 2 * lmax + max(s2) + max(I2)
    wanted = None if J is None else {doubled(J_value) for J_value in np.atleast_1d(J)}
    found = []
    for J2 in range(J2max + 1):
        if wanted is not None and J2 not in wanted:
            continue
        for pi in (1, -1):
            if parity is not None and pi != parity:
                continue
            # every (alpha, l, j) coupling to J with parity pi, l <= lmax
            channels = [
                (alpha, l2 // 2, j2 / 2)
                for alpha, level in enumerate(levels)
                for j2 in range(abs(J2 - I2[alpha]), J2 + I2[alpha] + 1, 2)
                for l2 in range(abs(j2 - s2[alpha]), j2 + s2[alpha] + 1, 2)
                if l2 % 2 == 0
                and l2 // 2 <= lmax
                and level.parity * (-1) ** (l2 // 2) == pi
            ]
            if channels:
                found.append((J2 / 2, pi, sorted(channels)))
    if not found:
        raise ValueError("no J^pi block has a channel: check the J and parity filters")
    nch = max(len(channels) for _, _, channels in found)
    NB = len(found)
    l = np.zeros((NB, nch), int)
    j = np.zeros((NB, nch))
    level = np.zeros((NB, nch), int)
    active = np.zeros((NB, nch), bool)
    for block, (_, _, channels) in enumerate(found):
        for c, (alpha, l_c, j_c) in enumerate(channels):
            level[block, c], l[block, c], j[block, c] = alpha, l_c, j_c
            active[block, c] = True
    return Blocks(
        J=np.array([J_b for J_b, _, _ in found]),
        parity=np.array([pi for _, pi, _ in found]),
        l=l,
        j=j,
        level=level,
        active=active,
    )


def spin_orbit(blocks: Blocks, levels) -> np.ndarray:
    r"""``2 l.s = j(j+1) - l(l+1) - s(s+1)`` on the diagonal of each block.

    For a spin-1/2 projectile this is :math:`l\cdot\sigma`, the convention of
    jitr's spin-orbit potentials. Padded (inactive) channels are 0.
    """
    s = np.array([level.s for level in levels])[blocks.level]
    two_ls = blocks.j * (blocks.j + 1) - blocks.l * (blocks.l + 1) - s * (s + 1)
    two_ls = two_ls * blocks.active
    return two_ls[:, :, None] * np.eye(two_ls.shape[1])


def rotor(blocks: Blocks, levels, lam: int) -> np.ndarray:
    r"""Geometry of the first-order rotational coupling of multipole ``lam``.

    A rigid axial rotor deformed as :math:`R(\theta') = R\,(1 + \beta Y_{\lambda 0}(\theta'))` in its
    body frame has, to first order in :math:`\beta`, the potential
    :math:`U(r) - \beta R U'(r)\, Y_\lambda(\hat r) \cdot Q_\lambda`, where :math:`Q_\lambda` rotates between the
    states of a K = 0 band. Its matrix element between channels
    ``((l s)j, I) J`` and ``((l' s)j', I') J`` is (Edmonds, Eqs. 7.1.6-7.1.8)

    .. math::
        i^{l'-l} (-1)^{j'+I+J} \begin{Bmatrix} j & I & J \\ I' & j' & \lambda \end{Bmatrix}
        \langle (ls)j \| Y_\lambda \| (l's)j' \rangle \langle I \| Q_\lambda \| I' \rangle,

    with :math:`\langle (ls)j\|Y_\lambda\|(l's)j'\rangle = (-1)^{l+s+j'+\lambda}
    \hat j \hat j' \{l\,j\,s;\, j'\,l'\,\lambda\} \langle l\|Y_\lambda\|l'\rangle`,
    :math:`\langle l\|Y_\lambda\|l'\rangle = (-1)^l \hat l \hat \lambda \hat l'
    (l\,\lambda\,l';0\,0\,0)/\sqrt{4\pi}` and
    :math:`\langle I\|Q_\lambda\|I'\rangle = (-1)^I \hat I \hat I' (I\,\lambda\,I';0\,0\,0)`
    (:math:`\hat x = \sqrt{2x+1}`). The factor :math:`i^{l'-l}` makes the
    matrix real and symmetric. For a spin-0 projectile this is the coupling
    of Descouvemont, Comput. Phys. Commun. 200 (2016) 199, Examples 3 and 4.

    Only even multipoles are implemented. An odd ``lam`` couples channels
    with odd ``l' - l``, for which :math:`i^{l'-l}` is imaginary and the
    phase convention above does not give a real, symmetric matrix.

    Returns:
        The coupling matrix of each block, ``(NB, nch, nch)``; multiply by
        the form factor :math:`-\beta R U'(r)`.

    Raises:
        NotImplementedError: For odd ``lam``.
    """
    if lam % 2:
        raise NotImplementedError(
            f"rotor couplings are implemented for even multipoles only, got "
            f"lam = {lam}: odd multipoles need the imaginary phase i^(l'-l)"
        )
    spins_I = np.array([level.I for level in levels])
    spins_s = np.array([level.s for level in levels])
    coupling = np.zeros(blocks.l.shape + blocks.l.shape[-1:])
    # every (block, c, cp) with both channels active
    pairs = np.argwhere(blocks.active[:, :, None] & blocks.active[:, None, :])
    for block, c, cp in pairs:
        alpha, alpha_p = blocks.level[block, c], blocks.level[block, cp]
        l, j = blocks.l[block, c], blocks.j[block, c]
        lp, jp = blocks.l[block, cp], blocks.j[block, cp]
        I, Ip, s, J = spins_I[alpha], spins_I[alpha_p], spins_s[alpha], blocks.J[block]
        # the rotor changes neither the projectile nor the parity of l
        if spins_s[alpha_p] != s or (lp - l) % 2:
            continue
        geometry = (
            wigner_6j(j, I, J, Ip, jp, lam)
            * wigner_6j(l, j, s, jp, lp, lam)
            * wigner_3j(l, lam, lp, 0, 0, 0)
            * wigner_3j(I, lam, Ip, 0, 0, 0)
        )
        if geometry == 0:
            continue
        # i^(l'-l) (-1)^(j'+I+J) (-1)^(l+s+j'+lam) (-1)^l (-1)^I
        phase = (-1) ** round((lp - l) / 2 + jp + I + J + l + s + jp + lam + l + I)
        norm = hat(j) * hat(jp) * hat(l) * hat(lam) * hat(lp) * hat(I) * hat(Ip)
        coupling[block, c, cp] = phase * norm * geometry / np.sqrt(4 * np.pi)
    return coupling


def asymptotics(blocks: Blocks, k2, eta, a: float):
    """Boundary values at the channel radius ``a`` (fm), host-side.

    Args:
        blocks: The J^pi blocks.
        k2: Squared wavenumber of each level, fm^-2, shape ``(NE, nlev)``;
            negative below threshold.
        eta: Sommerfeld parameter of each level (computed with ``|k|``).
        a: Channel radius in fm.

    Returns:
        ``(H, Bc, is_open)``: ``H`` of shape ``(NE, NB, 4, nch)`` holds
        ``(H+, H-, H+', H-')`` of open channels at ``rho = k a``, ``Bc`` of
        shape ``(NE, NB, nch)`` the closed-channel Bloch constants and
        ``is_open`` the open mask. Inactive channels are closed with ``Bc = 0``.
    """
    NE, nlev = k2.shape
    NB, nch = blocks.l.shape
    # closed and inactive channels keep H = 0: rmatrix.solve masks them itself
    H = np.zeros((NE, NB, 4, nch), complex)
    Bc = np.zeros((NE, NB, nch))
    is_open = (k2[:, blocks.level] > 0) & blocks.active
    for alpha in range(nlev):
        # the (block, c) of every channel of level alpha
        block_of, c_of = np.nonzero(blocks.active & (blocks.level == alpha))
        if block_of.size == 0:
            continue
        l_values = blocks.l[block_of, c_of]
        for energy in range(NE):
            k = np.sqrt(abs(k2[energy, alpha]))
            eta_e = eta[energy, alpha]
            if k2[energy, alpha] > 0:
                problem = (
                    f"level {alpha} at energy index {energy} (Sommerfeld parameter "
                    f"{eta_e:.3g}, k a = {k * a:.3g}, lmax = {l_values.max()})"
                )
                if eta_e > 250:
                    raise ValueError(
                        f"{problem} is too close to its threshold for Coulomb "
                        "functions at the channel radius"
                    )
                table = np.array(coulomb_hankel_table(k * a, eta_e, l_values.max())[:])
                if not np.all(np.isfinite(table)):
                    raise ValueError(
                        f"{problem}: the Coulomb functions overflow at the channel "
                        "radius. Either the level is too close to threshold, or "
                        "lmax is far above k a (the irregular G_l grows like "
                        "(2l)!/(k a)^l); lower lmax towards k a + a few"
                    )
                H[energy, block_of, :, c_of] = table[:, l_values].T
            else:
                # one Whittaker log-derivative per distinct l
                distinct, where = np.unique(l_values, return_inverse=True)
                log_derivative = np.array(
                    [
                        whittaker_log_derivative(int(l), eta_e, 2 * k * a)
                        for l in distinct
                    ]
                )
                Bc[energy, block_of, c_of] = log_derivative[where]
    return H, Bc, is_open
