r"""Coupled-channels workspace: every J^pi block at every energy in one call.

The channels are enumerated from a list of :class:`~jitr.reactions.Level`
(see :func:`~jitr.reactions.system.jpi_blocks`); each J^pi block is solved
with :func:`jitr.rmatrix.solve`, vectorized with ``jax.vmap`` over blocks and
energies. The interaction is a sum of terms :math:`C \otimes v`: a coupling matrix
``C`` per block, shape ``(NB, nch, nch)`` (or ``(nch, nch)`` for all blocks),
times a radial form ``v`` on the mesh, in MeV. Forms come in three layouts,
told apart by ``ndim`` alone:

* ``(N,)`` or ``(N, N)``: the same for every energy and block;
* ``(NE, N)`` or ``(NE, N, N)``: energy dependent (``NE`` may be 1);
* ``(L, NE, N)`` or ``(L, NE, N, N)``: also depending on the channel's ``l``
  (``v[l_c]``); allowed only for couplings that conserve ``l``.

Couplings are constant geometry, host-side numpy arrays such as
:func:`~jitr.reactions.system.rotor`, :func:`~jitr.reactions.system.spin_orbit`
or level projectors, so they cannot carry gradients. A parameter to
differentiate, such as a deformation :math:`\beta`, goes in the form:
``(rotor(blocks, levels, 2), beta * R * dU)``.

Results are energy first: ``S`` has shape ``(NE, NB, nch, nch)``. Blocks
with fewer channels are padded with decoupled closed channels; their rows and
columns of ``S``, like those of closed channels, are zero (so the diagonal of
``S`` there is 0, not 1: use the ``is_open`` mask in any sum over channels).

By default every block is solved padded to the largest one, ``nch``. When
block sizes differ a lot, ``block_sizes`` solves groups of blocks, each padded
only to its own largest block; every group is compiled separately, so a few
groups pay off and many cost compile time. The results are the same.

A batch of potentials (e.g. one per parameter sample) is solved in one call
with :func:`jax.vmap`, the forms carrying a leading sample axis. Each step of
the solver then holds ``batch_size`` systems per sample, so for large blocks
build the workspace with a smaller ``batch_size``.
"""

from __future__ import annotations

import inspect
from functools import partial
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from scipy.special import loggamma

from .. import rmatrix
from ..reactions.system import Blocks, asymptotics, jpi_blocks
from ..utils.constants import HBARC


class Potential(NamedTuple):
    """The terms of an optical potential, each optional, on a workspace mesh.

    Local terms are ``(N,)`` or ``(NE, N)`` in MeV; nonlocal terms are
    ``(N, N)`` or ``(NE, N, N)`` in MeV fm^-1. Either kind may carry a leading
    ``l`` axis (see the module docstring). The spin-orbit terms multiply
    ``2 l.s`` (``l.sigma`` for spin 1/2).
    """

    central: Any = None
    spin_orbit: Any = None
    coulomb: Any = None
    nonlocal_central: Any = None
    nonlocal_spin_orbit: Any = None


def potential_terms(potential: Potential, C, spin_orbit) -> tuple[list, list]:
    """``(local, nonlocal_)`` term lists of a potential acting with coupling
    ``C`` (``spin_orbit`` is the ``2 l.s`` coupling of the blocks)."""
    local = [
        (C, potential.central),
        (C, potential.coulomb),
        (C * spin_orbit, potential.spin_orbit),
    ]
    nonlocal_ = [
        (C, potential.nonlocal_central),
        (C * spin_orbit, potential.nonlocal_spin_orbit),
    ]
    return (
        [(C, v) for C, v in local if v is not None],
        [(C, v) for C, v in nonlocal_ if v is not None],
    )


def _groups(counts, block_sizes) -> tuple[tuple[tuple[int, ...], int], ...]:
    """Blocks grouped by padded size: ``((block indices), size)`` per group.

    ``counts`` is the number of active channels of each block. ``block_sizes``
    is ``None`` (one group, padded to the largest block), the largest number
    of groups (sizes chosen to minimize the padded cost, the sum over blocks
    of size cubed), or the padded sizes themselves.
    """
    counts = np.asarray(counts)
    if block_sizes is None:
        return ((tuple(range(counts.size)), int(counts.max())),)
    if isinstance(block_sizes, (int, np.integer)):
        block_sizes = _cheapest_sizes(counts, int(block_sizes))
    padded = np.sort(np.asarray(block_sizes, int))
    if padded[-1] < counts.max():
        raise ValueError(
            f"block_sizes {list(padded)} cannot hold a block of {counts.max()} channels"
        )
    # each block goes to the smallest padded size that holds it
    size_of_block = padded[np.searchsorted(padded, counts)]
    groups = []
    for size in np.unique(size_of_block):
        group_blocks = np.flatnonzero(size_of_block == size)
        groups.append((tuple(int(block) for block in group_blocks), int(size)))
    return tuple(groups)


def _cheapest_sizes(counts, max_groups: int) -> list[int]:
    """At most ``max_groups`` padded sizes minimizing the sum over blocks of
    the padded size cubed, by dynamic programming over the sorted sizes."""
    sizes, blocks_of_size = np.unique(counts, return_counts=True)
    n_sizes, n_groups = sizes.size, min(max_groups, sizes.size)
    # cost[g, end]: cheapest padding of sizes[:end] in g groups, the last of
    # which starts at start_of_last[g, end] and is padded to sizes[end - 1]
    cost = np.full((n_groups + 1, n_sizes + 1), np.inf)
    cost[0, 0] = 0.0
    start_of_last = np.zeros((n_groups + 1, n_sizes + 1), int)
    for g in range(1, n_groups + 1):
        for end in range(1, n_sizes + 1):
            for start in range(end):
                padded_cost = sizes[end - 1] ** 3 * blocks_of_size[start:end].sum()
                trial = cost[g - 1, start] + padded_cost
                if trial < cost[g, end]:
                    cost[g, end], start_of_last[g, end] = trial, start
    # walk back from the cheapest number of groups
    g, end, chosen = int(np.argmin(cost[:, n_sizes])), n_sizes, []
    while end:
        chosen.append(int(sizes[end - 1]))
        end, g = start_of_last[g, end], g - 1
    return chosen


def promote(v, is_nonlocal: bool, NE: int, lmax: int, N: int):
    """A form in one of the three layouts, as ``(L, NE or 1, N[, N])``."""
    mesh_axes = 1 + is_nonlocal
    v = jnp.asarray(v)
    if not mesh_axes <= v.ndim <= mesh_axes + 2:
        raise ValueError(
            f"form must have {mesh_axes} to {mesh_axes + 2} axes, got {v.shape}"
        )
    if v.shape[v.ndim - mesh_axes :] != (N,) * mesh_axes:
        raise ValueError(
            f"form {v.shape} does not end in the mesh size {(N,) * mesh_axes}"
        )
    # prepend unit l and energy axes as needed
    v = v.reshape((1,) * (mesh_axes + 2 - v.ndim) + v.shape)
    if v.shape[1] not in (1, NE):
        raise ValueError(f"energy axis of form {v.shape} must be 1 or NE = {NE}")
    if v.shape[0] != 1 and v.shape[0] <= lmax:
        raise ValueError(f"l-dependent form {v.shape} needs L > lmax = {lmax}")
    return v


class Workspace:
    """Precomputed channels, mesh and boundary values for a set of levels.

    The mesh, energies (``k2``, ``mu``, ``eta``) and channel radius are fixed
    when the workspace is built: the boundary values are computed host-side
    with numpy, so results are differentiable in the potential (and
    couplings) but not in the energy or the channel radius.

    Args:
        channel_radius_fm: Channel radius ``a`` in fm.
        nbasis: Number of mesh points.
        levels: Sequence of :class:`~jitr.reactions.Level`.
        lmax: Maximum orbital angular momentum.
        k2: Squared wavenumber of each level in fm^-2, ``(NE, nlev)``,
            negative for closed channels.
        mu: Reduced mass of each level in MeV, ``(NE, nlev)``.
        eta: Sommerfeld parameter of each level (computed with ``|k|``).
        J: Optional total angular momenta to keep.
        parity: Optional parity to keep.
        batch_size: Number of (energy, block) systems solved at once. The
            default keeps about 256 MB of matrices in flight (each system
            needs about three copies of its matrix): everything at once for
            single-channel problems, about ten 720 x 720 blocks at a time.
        block_sizes: How blocks are padded (see the module docstring):
            ``None`` pads every block to the largest; an ``int`` is the most
            groups of blocks to pad separately, with sizes chosen to minimize
            the work; a sequence gives the padded sizes themselves.

    Attributes:
        is_open: Mask of the open channels, ``(NE, NB, nch)``.
        blocks: The J^pi blocks (:class:`~jitr.reactions.Blocks`).
    """

    def __init__(
        self,
        channel_radius_fm,
        nbasis,
        levels,
        lmax,
        k2,
        mu,
        eta,
        J=None,
        parity=None,
        batch_size=None,
        block_sizes=None,
    ):
        k2, mu, eta = (np.atleast_2d(np.asarray(x, float)) for x in (k2, mu, eta))
        at_threshold = np.argwhere(np.abs(k2) < 1e-12)
        if at_threshold.size:
            energy, level = at_threshold[0]
            raise ValueError(
                f"level {level} is exactly at threshold at energy index {energy} "
                "(k^2 = 0): shift the energy grid off the threshold"
            )
        levels = list(levels)
        blocks = jpi_blocks(levels, lmax, J, parity)
        H, Bc, is_open = asymptotics(blocks, k2, eta, channel_radius_fm)
        # per-channel quantities gathered from the levels: (NE, NB, nch)
        eta_c = eta[:, blocks.level]
        sqrt_mu_c = np.sqrt(mu[:, blocks.level])
        # Coulomb phases arg Gamma(1 + l + i eta) of the open channels
        sigma = np.where(is_open, loggamma(1 + blocks.l + 1j * eta_c).imag, 0.0)
        # M_cc' = 2 sqrt(mu_c mu_c') / (hbar c)^2, (NE, NB, nch, nch)
        M = 2 * sqrt_mu_c[..., :, None] * sqrt_mu_c[..., None, :] / HBARC**2
        self._set(
            mesh=rmatrix.mesh(nbasis, channel_radius_fm),
            levels=levels,
            blocks=blocks,
            H=H,
            Bc=Bc,
            is_open=is_open,
            sigma=sigma,
            # padded channels are closed: k^2 = -1 keeps them decoupled
            k2=np.where(blocks.active, k2[:, blocks.level], -1.0),
            M=M,
            active2=blocks.active[:, :, None] & blocks.active[:, None, :],
            same_l=blocks.l[:, :, None] == blocks.l[:, None, :],
            k2_level=k2,
            eta_level=eta,
            groups=_groups(blocks.active.sum(1), block_sizes),
            batch_size=batch_size,
        )

    # How channel() slices the state: arrays by their number of trailing
    # channel axes, arrays by their level axis, and the state it shares or
    # rebuilds. _set takes exactly these fields (checked below the class).
    _CHANNEL_AXES = {
        "H": 1,
        "Bc": 1,
        "is_open": 1,
        "sigma": 1,
        "k2": 1,
        "M": 2,
        "active2": 2,
        "same_l": 2,
    }
    _LEVEL_AXES = ("k2_level", "eta_level")
    _OTHER = ("mesh", "levels", "blocks", "groups", "batch_size")

    def _set(
        self,
        *,
        mesh,
        levels,
        blocks,
        H,
        Bc,
        is_open,
        sigma,
        k2,
        M,
        active2,
        same_l,
        k2_level,
        eta_level,
        groups,
        batch_size,
    ):
        """Assign the whole state (every field is required, see channel)."""
        self.mesh, self.levels, self.blocks = mesh, levels, blocks
        self.H, self.Bc, self.is_open, self.sigma = H, Bc, is_open, sigma
        self.k2, self.M, self.active2, self.same_l = k2, M, active2, same_l
        self.k2_level, self.eta_level = k2_level, eta_level
        self.groups, self._batch_size = groups, batch_size

    def _batch_sizes(self):
        """Systems solved at once in each group: ``batch_size``, or about
        256 MB of matrices in flight (three copies of each)."""
        if self._batch_size:
            return tuple(self._batch_size for _ in self.groups)
        NE, N = self.k2.shape[0], self.mesh.x.size
        sizes = []
        for group_blocks, size in self.groups:
            systems = NE * len(group_blocks)
            # complex128 matrices of (size N)^2 entries, three copies each
            bytes_per_system = 3 * 16 * (size * N) ** 2
            budget = min(systems, max(1, 2**28 // bytes_per_system))
            # equal batches: a small remainder batch would cost a whole step
            n_batches = -(-systems // budget)
            sizes.append(-(-systems // n_batches))
        return tuple(sizes)

    @property
    def batch_size(self):
        """Systems solved at once (in the largest group)."""
        return self._batch_sizes()[-1]

    def channel(self, c: int) -> Workspace:
        """The one-level workspace of channel ``c`` of every block.

        Its arrays are numpy views of this workspace's (the mesh and boundary
        values are shared, not recomputed or copied). Channel ``c`` must be
        active, and of one level, in every block.
        """
        blocks = self.blocks
        alpha = int(blocks.level[0, c])
        if not (blocks.active[:, c].all() and (blocks.level[:, c] == alpha).all()):
            raise ValueError(f"channel {c} is not one level active in every block")
        # slices, not indices, so that numpy returns views
        channel_slice, level_slice = slice(c, c + 1), slice(alpha, alpha + 1)
        one_channel = Blocks(
            blocks.J,
            blocks.parity,
            blocks.l[:, channel_slice],
            blocks.j[:, channel_slice],
            0 * blocks.level[:, channel_slice],
            blocks.active[:, channel_slice],
        )
        sliced = {
            name: getattr(self, name)[(..., *(channel_slice,) * n_axes)]
            for name, n_axes in self._CHANNEL_AXES.items()
        }
        for name in self._LEVEL_AXES:
            sliced[name] = getattr(self, name)[:, level_slice]
        workspace = object.__new__(Workspace)
        workspace._set(
            mesh=self.mesh,
            levels=[self.levels[alpha]],
            blocks=one_channel,
            groups=_groups(one_channel.active.sum(1), None),
            batch_size=self._batch_size,
            **sliced,
        )
        return workspace

    @property
    def r(self):
        """Mesh points in fm."""
        return self.mesh.r

    @property
    def l(self):  # noqa: E743
        return self.blocks.l

    @property
    def j(self):
        return self.blocks.j

    @property
    def nch(self):
        return self.blocks.l.shape[1]

    def _terms(self, local, nonlocal_):
        """Masked couplings, forms promoted to ``(L, NE, ...)``, static spec."""
        NE = self.k2.shape[0]
        lmax = self.blocks.l[self.blocks.active].max()
        couplings, forms, spec = [], [], []
        for is_nonlocal, terms in ((False, local), (True, nonlocal_)):
            for C, v in terms:
                if np.shape(C)[-2:] != (self.nch, self.nch):
                    raise ValueError(
                        f"coupling {np.shape(C)} must be ({self.nch}, {self.nch}) "
                        "or one per block"
                    )
                # one coupling per block, zero on padded channels
                C = np.broadcast_to(C, self.active2.shape) * self.active2
                v = promote(v, is_nonlocal, NE, lmax, self.mesh.x.size)
                by_l, by_energy = v.shape[0] > 1, v.shape[1] > 1
                if by_l and np.any((C != 0) & ~self.same_l):
                    raise ValueError("l-dependent forms need couplings that conserve l")
                couplings.append(C)
                forms.append(v)
                spec.append((is_nonlocal, by_l, by_energy))
        return couplings, forms, tuple(spec)

    def _solve(self, local, nonlocal_, weights=None):
        couplings, forms, spec = self._terms(local, nonlocal_)
        return _solve_all(
            self.mesh,
            self.blocks.l,
            self.k2,
            self.M,
            self.H,
            self.Bc,
            self.is_open,
            couplings,
            forms,
            spec,
            weights,
            self.groups,
            self._batch_sizes(),
        )

    def smatrix(self, local=(), nonlocal_=()):
        """Flux-normalized S of every block at every energy.

        Args:
            local: Sequence of ``(C, v)`` with local forms ``v(r_n)``; the
                couplings ``C`` are constants (parameters go in ``v``).
            nonlocal_: Sequence of ``(C, v)`` with nonlocal forms
                ``v(r_n, r_m)`` in MeV fm^-1 (``nonlocal`` is a Python
                keyword, hence the underscore).

        Returns:
            ``S`` of shape ``(NE, NB, nch, nch)``; its open channels are
            ``self.is_open``, ``(NE, NB, nch)``.
        """
        return self._solve(local, nonlocal_)

    def wavefunctions(self, local=(), nonlocal_=(), weights=None):
        r"""Interior wavefunctions on the mesh and at the channel radius.

        Args:
            local, nonlocal_: The interaction, as in :meth:`smatrix`.
            weights: Flux-normalized incoming amplitudes ``(nch, nw)``:
                ``weights[c, w]`` is the incoming amplitude in channel ``c``
                of every block (the channels of :attr:`blocks`, padded ones
                included) for incoming wave ``w``. Defaults to the
                identity: a unit incoming wave in each channel in turn.

        Returns:
            ``(S, u, u_a)``, with ``u`` of shape ``(NE, NB, nw, nch, N)`` and
            ``u_a`` of shape ``(NE, NB, nw, nch)``. These are the symmetrized,
            flux-normalized waves :math:`\tilde u_c = u_c / \sqrt{\mu_c}`, with
            the incoming normalization of ``weights``: outside the potential
            :math:`\tilde u_c = k_c^{-1/2} (i/2)[w_c H^-_c - (S w)_c H^+_c]`.
        """
        if weights is None:
            weights = np.eye(self.nch)
        S, coefficients = self._solve(local, nonlocal_, jnp.asarray(weights, complex))
        mesh = self.mesh
        # u(r_n) = c_n / sqrt(a w_n); u(a) = sum_n c_n b_n / sqrt(a)
        u = coefficients / jnp.sqrt(mesh.a * mesh.w)
        u_a = coefficients @ mesh.b / jnp.sqrt(mesh.a)
        return S, u, u_a


# every field of the state is sliced or rebuilt by Workspace.channel
if set(inspect.signature(Workspace._set).parameters) - {"self"} != (
    set(Workspace._CHANNEL_AXES) | set(Workspace._LEVEL_AXES) | set(Workspace._OTHER)
):
    raise RuntimeError("Workspace._set and the channel() slicing tables disagree")


@partial(jax.jit, static_argnames=("spec", "groups", "batch_sizes"))
def _solve_all(
    mesh, l, k2, M, H, Bc, is_open, couplings, forms, spec, weights, groups, batch_sizes
):
    """Solve every (energy, block): each group of blocks padded to its own
    size, the results padded back to ``nch`` channels."""
    if len(groups) == 1 and groups[0][1] == l.shape[1]:
        return _solve_group(
            mesh,
            l,
            k2,
            M,
            H,
            Bc,
            is_open,
            couplings,
            forms,
            spec,
            weights,
            batch_sizes[0],
        )
    NE, NB, nch = k2.shape
    S = jnp.zeros((NE, NB, nch, nch), complex)
    if weights is not None:
        coefficients = jnp.zeros((NE, NB, weights.shape[1], nch, mesh.x.size), complex)
    for (group_blocks, size), batch_size in zip(groups, batch_sizes, strict=True):
        # the group's blocks, cut to its first `size` channels
        block = np.array(group_blocks)
        out = _solve_group(
            mesh,
            l[block, :size],
            k2[:, block, :size],
            M[:, block, :size, :size],
            H[:, block, :, :size],
            Bc[:, block, :size],
            is_open[:, block, :size],
            [C[block, :size, :size] for C in couplings],
            forms,
            spec,
            None if weights is None else weights[:size],
            batch_size,
        )
        if weights is None:
            S = S.at[:, block, :size, :size].set(out)
        else:
            S = S.at[:, block, :size, :size].set(out[0])
            coefficients = coefficients.at[:, block, :, :size].set(out[1])
    return S if weights is None else (S, coefficients)


def _solve_group(
    mesh, l, k2, M, H, Bc, is_open, couplings, forms, spec, weights, batch_size
):
    """Map :func:`rmatrix.solve` over every (energy, block), ``batch_size``
    at a time (vectorized within a batch); the interaction of each one is
    assembled inside the map, so only a batch of matrices is ever in memory.
    Each solve is checkpointed: reverse-mode autodiff stores only its inputs
    and recomputes the solve in the backward pass, so gradients stay within
    the same memory budget instead of keeping every LU factorization."""
    NE, NB = k2.shape[:2]

    def solve_one(energy, block):
        l_block = l[block]
        nch = l_block.shape[0]
        V = 0
        for C, v, (is_nonlocal, by_l, by_energy) in zip(
            couplings, forms, spec, strict=True
        ):
            # the form of each channel: (nch, N) or (nch, N, N)
            form = v[l_block if by_l else 0, energy if by_energy else 0]
            if not by_l:
                form = jnp.broadcast_to(form, (nch, *form.shape))
            if is_nonlocal:
                V_term = rmatrix.interaction(mesh, nonlocal_=form)
            else:
                V_term = rmatrix.interaction(mesh, local=form)
            # C_cc' v_c: row c of the coupling takes channel c's form
            V = V + C[block][:, :, None, None] * V_term[:, None]
        return rmatrix.solve(
            mesh,
            l_block,
            k2[energy, block],
            M[energy, block],
            V,
            H[energy, block],
            Bc[energy, block],
            is_open[energy, block],
            weights,
        )

    solve_one = jax.checkpoint(solve_one)
    # whole batches only (the last system repeated): lax.map's separate
    # remainder step can cost several full steps
    n_systems = NE * NB
    n_padded = -(-n_systems // batch_size) * batch_size
    system = jnp.minimum(jnp.arange(n_padded), n_systems - 1)
    out = jax.lax.map(
        lambda system: solve_one(system // NB, system % NB),
        system,
        batch_size=batch_size,
    )
    # drop the repeats, and split the system index into (energy, block)
    return jax.tree.map(lambda x: x[:n_systems].reshape(NE, NB, *x.shape[1:]), out)
