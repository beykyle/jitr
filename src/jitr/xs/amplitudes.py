r"""Scattering amplitudes and observables for any projectile and target spins.

This follows I. J. Thompson, "Methods of Direct Reaction Theories", ch. 3.2 in
*Scattering* (R. Pike, P. Sabatier eds., Academic Press, 2002), Sec. 3.2.6,
whose coupling order ``L + J_p = J, J + J_t = J_T`` is that of
:func:`jitr.reactions.system.jpi_blocks` (``(l, s) j`` coupled with ``I``).

For an entrance level :math:`\alpha_0` (projectile spin ``s``, target spin ``I``) and
an exit level :math:`\alpha` (``s'``, ``I'``), the amplitude for spin projections
``(m, M) -> (m', M')`` is (Thompson Eq. 38)

.. math::
    f_{m'M':mM}(\theta) = \delta_{\alpha\alpha_0}\delta_{m'm}\delta_{M'M} F_c(\theta)
        + \sum_{J^\pi}\sum_{c c_0}
        \langle L_0 0\, s\, m | j_0 m\rangle \langle j_0 m\, I M | J\, M_T\rangle
        \langle L' M_{L'}\, s' m' | j' m'_j\rangle
        \langle j' m'_j\, I' M' | J\, M_T\rangle
        \frac{\sqrt{4\pi(2L_0+1)}}{k_0} e^{i(\sigma_{c_0} + \sigma_c)}
        \frac{i}{2}(\delta_{cc_0} - S_{cc_0}) Y_{L'}^{M_{L'}}(\theta, 0),

with ``M_T = m + M`` and ``M_{L'} = M_T - m' - M'`` (the superscript of ``Y``
must agree with the Clebsch-Gordan coefficient beside it). Conventions:

* the couplings carry ``i^{l'-l}`` (as :func:`~jitr.reactions.system.rotor`
  does), so the radial functions are Thompson's :math:`f_\alpha` of Eq. 32 and
  Eq. 38 applies to our S directly;
* S is flux-normalized, so ``f`` carries ``1/k_0`` only and
  :math:`d\sigma/d\Omega = \sum |f|^2 / ((2s+1)(2I+1))` with no velocity ratio
  (Thompson's Eq. 41 carries it because his S is a ratio of wave amplitudes);
* Coulomb phases appear as :math:`e^{i(\sigma_{c_0}+\sigma_c)}` and the Coulomb
  amplitude (Eq. 40) as :math:`F_c e^{2i\sigma_0}`, a common phase of every term;
* the spherical tensor analyzing powers are
  :math:`T_{kq} = \mathrm{Tr}(f \tau_{kq} f^\dagger) / \mathrm{Tr}(f f^\dagger)` with
  ``f`` indexed ``[final, initial]`` and :math:`\tau_{kq}` acting on the initial
  projectile spin with
  :math:`\langle m''|\tau_{kq}|m\rangle = \hat k \langle s m\, k q | s m''\rangle`
  (Thompson's :math:`(\tau_{kq})_{m m''}`, so it enters the trace transposed), in the
  Madison convention with scattering in the ``xz`` plane; for spin 1/2,
  :math:`A_y = \sqrt 2\, iT_{11}`.

Only channels that are active and open enter (closed and padded channels of S are
zero, and must not contribute a :math:`\delta_{cc_0}`). Identical particles are not
symmetrized.

In the code the entrance quantum numbers are unprimed (``l`` for
:math:`L_0`, ``j`` for :math:`j_0`, ``s, I, m, M``) and the exit ones end in
``p`` (``lp`` for :math:`L'`, ``jp, sp, Ip, mp, Mp``). A transition sums over
the channel pairs ``(block, exit channel, entrance channel)`` of the blocks,
held as the arrays ``pair_block, pair_exit, pair_entrance``. The einsum
subscripts are ``e`` energy, ``f`` final and ``i``, ``a``, ``b`` initial spin
projections, ``p`` channel pair, ``l`` the exit ``l``, ``k`` the ``(k, q)``
of ``T_kq`` and ``t`` the angle.
"""

from __future__ import annotations

import copy
import dataclasses
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from scipy.special import loggamma, sph_harm_y

from ..utils.angular_momentum import clebsch_gordan


def projections(spin) -> np.ndarray:
    """The projections ``m = -spin, ..., spin`` in ascending order: the order
    of the ``m`` axes of the amplitudes ``f`` and of ``tau``."""
    return np.arange(-spin, spin + 1)


class GeometryArrays(NamedTuple):
    r"""The array part of a :class:`Geometry`: channel pairs ``(block, exit
    channel, entrance channel)``, their Clebsch-Gordan products, the
    :math:`\tau_{kq}` matrices and the spin-average normalization."""

    pair: Any  # (3, P): pair_block, pair_exit, pair_entrance
    W: Any  # (n_final, n_initial, P): Clebsch-Gordan products, sqrt(2 l + 1)
    tau: Any  # (n_kq, n_initial, n_initial): <m'', M''|tau_kq|m, M>
    norm: float  # 1 / ((2s+1)(2I+1))


class Tables(NamedTuple):
    """Geometry of one entrance -> exit transition at fixed angles and energies."""

    geometry: GeometryArrays  # as jax arrays
    Y: jax.Array  # (n_final, n_initial, lmax + 1, Ntheta): Y_lp^{M_lp}(theta, 0)
    # (P, lmax + 1) mask, True where pair p's exit l is lp: sums the pairs'
    # amplitudes into the lp index of Y (a one-hot encoding of l)
    exit_l: jax.Array
    delta: jax.Array  # (P,): delta_{c c0}, for elastic transitions only
    weight: jax.Array  # (P,): (2J+1) / ((2s+1)(2I+1))
    phase: jax.Array  # (NE, P): is_open sqrt(4 pi) e^{i(sigma_c0 + sigma_c)} (i/2) / k0
    is_open: jax.Array  # (NE, P): both channels of the pair open
    coulomb: jax.Array  # (NE, n_final, n_initial, Ntheta): delta F_c e^{2 i sigma_0}
    k0: jax.Array  # (NE,)


class AnalyzingPowers:
    """Labeled access to the analyzing powers ``T``, ``(..., n_kq, Ntheta)``, of
    a results object: :attr:`kq` labels the rows (:func:`kq_labels` of the
    projectile spin, empty for spin 0)."""

    T: jax.Array

    @property
    def kq(self) -> tuple[tuple[int, int], ...]:
        """The ``(k, q)`` of each row of ``T``, from its length: ``2s`` with
        ``2s(2s+3)/2`` rows."""
        n, two_s = self.T.shape[-2], 0
        while two_s * (two_s + 3) // 2 < n:
            two_s += 1
        return tuple(kq_labels(two_s / 2))

    def Tkq(self, k: int, q: int) -> jax.Array:
        """The complex ``T_kq``, ``(NE, Ntheta)``."""
        if (k, q) not in self.kq:
            raise KeyError(
                f"no T_{k}{q} for this projectile spin; available: {list(self.kq)}"
            )
        return self.T[..., self.kq.index((k, q)), :]

    @property
    def iT11(self) -> jax.Array:
        """Vector analyzing power ``Re(i T11)`` (Madison convention)."""
        return jnp.real(1j * self.Tkq(1, 1))

    @property
    def T20(self) -> jax.Array:
        """Tensor analyzing power ``T20`` (real)."""
        return jnp.real(self.Tkq(2, 0))

    @property
    def T21(self) -> jax.Array:
        """Tensor analyzing power ``T21`` (real in the Madison convention)."""
        return jnp.real(self.Tkq(2, 1))

    @property
    def T22(self) -> jax.Array:
        """Tensor analyzing power ``T22`` (real)."""
        return jnp.real(self.Tkq(2, 2))


def results_dataclass(cls):
    """Freeze ``cls`` as a dataclass registered with jax: it passes through
    :func:`jax.jit` and :func:`jax.vmap` like a NamedTuple (fields that are
    ``None`` are empty subtrees)."""
    cls = dataclasses.dataclass(frozen=True)(cls)
    fields = [f.name for f in dataclasses.fields(cls)]
    return jax.tree_util.register_dataclass(cls, data_fields=fields, meta_fields=[])


@results_dataclass
class XS(AnalyzingPowers):
    """Observables of one transition, the base of every results type.

    Attributes:
        dsdo: Differential cross section in mb/sr, ``(NE, Ntheta)``.
        T: Analyzing powers ``T_kq`` of the entrance projectile spin,
            ``(NE, n_kq, Ntheta)``, labeled by :attr:`kq` (see
            :class:`AnalyzingPowers` for ``Tkq``, ``iT11``, ``T20``, ...).
        sigma: Integrated cross section into the exit level in mb, ``(NE,)``
            (for elastic scattering the nuclear part only).
        f: Amplitudes ``f[energy, m', m, theta]`` in fm,
            ``(NE, n_final, n_initial, Ntheta)``.
    """

    dsdo: jax.Array
    T: jax.Array
    sigma: jax.Array
    f: jax.Array


def kq_labels(spin) -> list[tuple[int, int]]:
    """Order of the analyzing powers ``T_kq``: ``1 <= k <= 2s``, ``0 <= q <= k``."""
    return [(k, q) for k in range(1, round(2 * spin) + 1) for q in range(k + 1)]


class Geometry(NamedTuple):
    """The angle- and energy-independent part of a transition: the entrance
    and exit levels, their spin projections ``(m, M)`` and the
    :class:`GeometryArrays`."""

    entrance: int
    exit: int
    initial: list  # (m, M) of the entrance level
    final: list  # (m', M') of the exit level
    arrays: GeometryArrays


def transition_geometry(ws, entrance: int, exit: int) -> Geometry:
    """Clebsch-Gordan tables of the ``entrance -> exit`` transition of a
    :class:`jitr.xs.coupled.Workspace`, built once per workspace."""
    blocks, levels = ws.blocks, ws.levels
    s, I = levels[entrance].s, levels[entrance].I
    sp, Ip = levels[exit].s, levels[exit].I
    initial = [(m, M) for m in projections(s) for M in projections(I)]
    final = [(mp, Mp) for mp in projections(sp) for Mp in projections(Ip)]
    # every (block, exit channel, entrance channel) of the two levels
    found = []
    for block in range(blocks.l.shape[0]):
        active = blocks.active[block]
        exit_channels = np.flatnonzero(active & (blocks.level[block] == exit))
        entrance_channels = np.flatnonzero(active & (blocks.level[block] == entrance))
        found += [(block, c, c0) for c in exit_channels for c0 in entrance_channels]
    if not found:
        raise ValueError(
            f"no block of the workspace holds channels of both level {entrance} "
            f"and level {exit} (check the J and parity filters and lmax)"
        )
    pairs = np.array(found).T
    pair_block, pair_exit, pair_entrance = pairs
    n_pairs = pairs.shape[1]
    # quantum numbers of each pair, (P,)
    J = blocks.J[pair_block]
    l, j = blocks.l[pair_block, pair_entrance], blocks.j[pair_block, pair_entrance]
    lp, jp = blocks.l[pair_block, pair_exit], blocks.j[pair_block, pair_exit]

    # the four Clebsch-Gordan coefficients of the module docstring, with
    # M_T = m + M and M_lp = M_T - mp - Mp
    W = np.zeros((len(final), len(initial), n_pairs))
    for row, (mp, Mp) in enumerate(final):
        for col, (m, M) in enumerate(initial):
            M_T = m + M
            M_lp = M_T - mp - Mp
            for pair in range(n_pairs):
                if abs(M_lp) > lp[pair] or abs(M_T) > J[pair]:
                    continue
                W[row, col, pair] = (
                    clebsch_gordan(l[pair], 0, s, m, j[pair], m)
                    * clebsch_gordan(j[pair], m, I, M, J[pair], M_T)
                    * clebsch_gordan(lp[pair], M_lp, sp, mp, jp[pair], M_lp + mp)
                    * clebsch_gordan(jp[pair], M_lp + mp, Ip, Mp, J[pair], M_T)
                    * np.sqrt(2 * l[pair] + 1)
                )
    # <m'', M''|tau_kq|m, M> = sqrt(2k+1) <s m, k q|s m''> delta_{M M''}:
    # rows (m'', M''), columns (m, M), acting on the projectile spin only
    tau = np.array(
        [
            [
                [
                    np.sqrt(2 * k + 1) * clebsch_gordan(s, m, k, q, s, mpp) * (M == Mpp)
                    for (m, M) in initial
                ]
                for (mpp, Mpp) in initial
            ]
            for k, q in kq_labels(s)
        ]
    ).reshape(-1, len(initial), len(initial))
    norm = 1 / ((2 * s + 1) * (2 * I + 1))
    return Geometry(entrance, exit, initial, final, GeometryArrays(pairs, W, tau, norm))


def transition_tables(ws, geometry: Geometry, angles, energies=slice(None)) -> Tables:
    """Tables for :func:`observables` at ``angles`` (radians) and the selected
    workspace energies, from the transition's :class:`Geometry`."""
    blocks = ws.blocks
    pair_block, pair_exit, pair_entrance = geometry.arrays.pair
    lp = blocks.l[pair_block, pair_exit]
    lmax = int(blocks.l.max())
    n_initial, n_final = len(geometry.initial), len(geometry.final)

    # Y_lp^{M_lp}(theta, 0) for every (final, initial) and lp up to lmax
    Y = np.zeros((n_final, n_initial, lmax + 1, len(angles)), complex)
    for row, (mp, Mp) in enumerate(geometry.final):
        for col, (m, M) in enumerate(geometry.initial):
            M_lp = round(m + M - mp - Mp)
            for l_exit in range(abs(M_lp), lmax + 1):
                Y[row, col, l_exit] = sph_harm_y(l_exit, M_lp, angles, 0)

    k0 = np.sqrt(np.abs(ws.k2_level[energies, geometry.entrance]))
    is_open = ws.is_open[energies]
    pair_open = (
        is_open[:, pair_block, pair_exit] & is_open[:, pair_block, pair_entrance]
    )
    sigma = ws.sigma[energies]
    sigma_exit = sigma[:, pair_block, pair_exit]
    sigma_entrance = sigma[:, pair_block, pair_entrance]
    # the factors of the module docstring's sum that do not depend on S: (NE, P)
    phase = (
        pair_open
        * np.exp(1j * (sigma_entrance + sigma_exit))
        * np.sqrt(4 * np.pi)
        * 0.5j
        / k0[:, None]
    )

    # the point-Coulomb amplitude F_c e^{2 i sigma_0}, on the diagonal of
    # (final, initial) for elastic scattering of charged particles
    coulomb = np.zeros((len(k0), n_final, n_initial, len(angles)), complex)
    eta0 = ws.eta_level[energies, geometry.entrance]
    elastic = geometry.exit == geometry.entrance
    if elastic and np.any(eta0 != 0):
        eta0_e = eta0[:, None]
        sin2_half = np.sin(np.asarray(angles) / 2) ** 2
        sigma0 = loggamma(1 + 1j * eta0).imag[:, None]
        Fc = (
            -eta0_e
            / (2 * k0[:, None] * sin2_half)
            * np.exp(2j * sigma0 - 2j * eta0_e * np.log(np.sqrt(sin2_half)))
        )
        entrance_open = (ws.k2_level[energies, geometry.entrance] > 0)[:, None]
        diagonal = np.eye(n_initial)[None, :, :, None]
        coulomb = diagonal * (entrance_open * Fc)[:, None, None, :]
    return Tables(
        geometry=GeometryArrays(
            pair=jnp.asarray(geometry.arrays.pair),
            W=jnp.asarray(geometry.arrays.W),
            tau=jnp.asarray(geometry.arrays.tau),
            norm=geometry.arrays.norm,
        ),
        Y=jnp.asarray(Y),
        exit_l=jnp.asarray(lp[:, None] == np.arange(lmax + 1)),
        delta=jnp.asarray(pair_exit == pair_entrance) * elastic,
        weight=jnp.asarray((2 * blocks.J[pair_block] + 1) * geometry.arrays.norm),
        phase=jnp.asarray(phase),
        is_open=jnp.asarray(pair_open),
        coulomb=jnp.asarray(coulomb),
        k0=jnp.asarray(k0),
    )


@jax.jit
def observables(S, tables: Tables) -> XS:
    """Observables from the S-matrix ``(NE, NB, nch, nch)`` of the
    workspace (and energies) the tables were built for."""
    geometry = tables.geometry
    pair_block, pair_exit, pair_entrance = geometry.pair
    S_pairs = S[:, pair_block, pair_exit, pair_entrance]  # (NE, P)
    # (i/2)(delta - S) times the phases and 1/k0 of each pair
    X = tables.phase * (tables.delta - S_pairs)
    # with the Clebsch-Gordan products, summed into (final, initial, lp)
    B = jnp.einsum("fip,ep,pl->efil", geometry.W, X, tables.exit_l)
    # times Y_lp^{M_lp}(theta, 0), summed over lp, plus the Coulomb amplitude
    f = jnp.einsum("efil,filt->efit", B, tables.Y) + tables.coulomb
    total = jnp.sum(jnp.abs(f) ** 2, axis=(1, 2))  # Tr(f f^dagger), (NE, Ntheta)
    # Tr(f tau_kq f^dagger), tau acting on the initial spin
    traces = jnp.einsum("efat,kab,efbt->ekt", f, geometry.tau, jnp.conj(f))
    # pi/k0^2 sum_p weight |delta - S|^2 over the open pairs
    sigma = (
        jnp.pi
        / tables.k0**2
        * jnp.sum(
            tables.weight * tables.is_open * jnp.abs(tables.delta - S_pairs) ** 2,
            axis=1,
        )
    )
    # fm^2 -> mb: a factor of 10
    return XS(
        dsdo=10 * geometry.norm * total,
        T=traces / jnp.maximum(total, 1e-30)[:, None],
        sigma=10 * sigma,
        f=f,
    )


class Transition:
    """Angles of one ``entrance -> exit`` transition of a coupled-channels
    workspace: the Clebsch-Gordan :class:`Geometry` is built once, and the
    tables at the transition's angles are cached. Without angles the tables
    hold none, and only integrated cross sections are meaningful."""

    def __init__(self, ws, entrance: int, exit: int, angles=None):
        self.ws = ws
        self.geometry = transition_geometry(ws, entrance, exit)
        self._set(angles)

    def _set(self, angles):
        self.angles = None if angles is None else np.asarray(angles)
        self.tables = self.tables_at(angles)

    def tables_at(self, angles=None, energies=slice(None)) -> Tables:
        """Tables at ``angles`` (radians, or ``None`` for none) and the
        selected workspace energies."""
        empty = np.empty(0)
        return transition_tables(
            self.ws, self.geometry, empty if angles is None else angles, energies
        )

    def at_angles(self, angles) -> Transition:
        """The same transition at other angles, sharing the geometry."""
        other = copy.copy(self)
        other._set(angles)
        return other


def spin_half_polarization(xs: XS):
    r"""``(A_y, Q)`` for a spin-1/2 projectile on a spin-0 target.

    With the amplitude matrix :math:`A + B\, \boldsymbol\sigma \cdot \hat n` in the
    scattering plane, :math:`A = f_{++}` and the spin-flip :math:`f_{-+} = iB`, so
    :math:`A_y = 2\, \mathrm{Im}(A^* f_{-+}) / \Sigma`,
    :math:`Q = 2\, \mathrm{Re}(A^* f_{-+}) / \Sigma` with
    :math:`\Sigma = |A|^2 + |B|^2`; :math:`A_y = \sqrt 2\, iT_{11}`.
    """
    if xs.f.shape[1:3] != (2, 2):
        raise ValueError("A_y and Q need a spin-1/2 projectile on spin-0 states")
    # f is indexed [final, initial] in ascending m: index 1 is +1/2, 0 is -1/2
    A, flip = xs.f[:, 1, 1], xs.f[:, 0, 1]
    # Sigma = |A|^2 + |B|^2 is half of Tr(f f^dagger)
    denom = jnp.maximum(0.5 * jnp.sum(jnp.abs(xs.f) ** 2, axis=(1, 2)), 1e-30)
    return (
        2 * jnp.imag(jnp.conj(A) * flip) / denom,
        2 * jnp.real(jnp.conj(A) * flip) / denom,
    )


def integrated_cross_sections(ws, S, entrance: int = 0, energies=slice(None)):
    r""":math:`(\sigma_T, \sigma_R)` in mb for incidence in level ``entrance``:
    total (for neutral projectiles) and non-elastic (absorption plus every
    other level), from block sums with weights ``(2J+1)/((2s+1)(2I+1))``."""
    return _integrals(S, *integral_weights(ws, entrance, energies))


def integral_weights(ws, entrance: int = 0, energies=slice(None)):
    """``(pi w / k^2, open)`` per (energy, block, channel) of the entrance level,
    ``w = (2J+1)/((2s+1)(2I+1))``."""
    blocks, level = ws.blocks, ws.levels[entrance]
    is_open = ws.is_open[energies] & blocks.active & (blocks.level == entrance)
    weight = (2 * blocks.J + 1)[:, None] / ((2 * level.s + 1) * (2 * level.I + 1))
    k2 = ws.k2_level[energies, entrance][:, None, None]
    return np.pi * weight / k2, is_open


@jax.jit
def _integrals(S, weight, is_open):
    # optical theorem: sigma_T = sum 2 w (1 - Re S_cc) over entrance channels
    total = 2 * weight * is_open * (1 - jnp.diagonal(S, axis1=2, axis2=3).real)
    # flux out of each entrance channel into the open channels of its block
    out = jnp.sum(jnp.abs(S) ** 2 * is_open[..., :, None], axis=2)
    nonelastic = weight * is_open * (1 - out)
    return 10 * total.sum(axis=(1, 2)), 10 * nonelastic.sum(axis=(1, 2))
