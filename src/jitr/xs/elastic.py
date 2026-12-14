r"""Elastic scattering of a projectile of any spin on a spin-0 target.

The S-matrix of each J^pi block comes from :class:`jitr.xs.coupled.Workspace`
and the observables from :mod:`jitr.xs.amplitudes` (Thompson, Eqs. 38-41):
the differential cross section, the spherical tensor analyzing powers
``T_kq`` and, for spin 1/2, the analyzing power :math:`A_y = \sqrt 2\, iT_{11}` and
the spin-rotation function ``Q``. With block weights ``(2J+1)/(2s+1)``,

.. math::
    \sigma_R = \frac{\pi}{k^2} \sum_c \frac{2J+1}{2s+1} \Big(1 - \sum_{c'} |S_{c'c}|^2\Big),
    \qquad
    \sigma_T = \frac{2\pi}{k^2} \sum_c \frac{2J+1}{2s+1} (1 - \mathrm{Re}\, S_{cc}).

Projectile spins: 1/2 for nucleons, tritons and helions, 1 for deuterons, 0
otherwise. The spin-orbit potential multiplies :math:`2\, \mathbf{l} \cdot \mathbf{s}`
(:math:`\mathbf{l} \cdot \boldsymbol\sigma` for spin 1/2). Cross sections are in mb (``10 fm^2``).
"""

from __future__ import annotations

import copy
import dataclasses

import jax
import jax.numpy as jnp
import numpy as np

from ..reactions import Level, Reaction, spin_orbit
from ..utils.kinematics import ChannelKinematics, level_kinematics
from . import amplitudes, coupled
from .coupled import Potential, potential_terms

#: projectile spins by (A, Z); all others are taken as spin 0
SPINS = {(1, 0): 0.5, (1, 1): 0.5, (3, 1): 0.5, (3, 2): 0.5, (2, 1): 1.0}


@amplitudes.results_dataclass
class ElasticXS(amplitudes.XS):
    """Elastic observables: the fields of :class:`~jitr.xs.amplitudes.XS`
    (``dsdo``, ``T``, ``sigma``, ``f``) and the elastic ones below. Angular
    fields have shape ``(NE, Ntheta)``, integrated ones ``(NE,)``. A jax pytree.

    The analyzing powers are labeled: :meth:`Tkq` or ``iT11``, ``T20``,
    ``T21``, ``T22`` (a deuteron's vector analyzing power is ``iT11``;
    ``Ay = sqrt(2) iT11`` for spin 1/2).

    Attributes:
        Ay: Analyzing power for a spin-1/2 projectile, else ``None``.
        Q: Spin-rotation function for a spin-1/2 projectile, else ``None``.
        t: Total cross section in mb (meaningful for neutral projectiles).
        rxn: Reaction cross section in mb.
        rutherford: Rutherford cross section in mb/sr at the same angles, or
            ``None`` for a neutral projectile.
    """

    Ay: jax.Array | None
    Q: jax.Array | None
    t: jax.Array
    rxn: jax.Array
    rutherford: jax.Array | None

    @property
    def ratio_to_rutherford(self) -> jax.Array:
        """``dsdo / rutherford``, ``(NE, Ntheta)``."""
        if self.rutherford is None:
            raise ValueError("no Rutherford cross section for a neutral projectile")
        return self.dsdo / self.rutherford


class Workspace:
    """Elastic scattering at one or many energies.

    Args:
        reaction: The elastic reaction.
        kinematics: Entrance kinematics, scalar or arrays over ``NE`` energies.
        channel_radius_fm: Channel radius in fm, shared by every energy.
        lmax: Maximum orbital angular momentum.
        nbasis: Number of Lagrange mesh points.
        angles: Optional c.m. angles in radians for the angular observables.
        batch_size: Passed to :class:`jitr.xs.coupled.Workspace`.
        block_sizes: Passed to :class:`jitr.xs.coupled.Workspace`; for a
            deuteron, ``2`` solves the one- and two-channel blocks apart.
    """

    def __init__(
        self,
        reaction: Reaction,
        kinematics: ChannelKinematics,
        channel_radius_fm: float,
        lmax: int,
        nbasis: int,
        angles=None,
        batch_size=None,
        block_sizes=None,
    ):
        projectile = (reaction.projectile.A, reaction.projectile.Z)
        if projectile == (reaction.target.A, reaction.target.Z):
            raise NotImplementedError("identical particles are not symmetrized")
        self.s = SPINS.get(projectile, 0.0)
        self.reaction = reaction
        self.kinematics = kinematics
        self.lmax = lmax
        k2, mu, eta = level_kinematics(kinematics, [0.0])
        self.solver = coupled.Workspace(
            channel_radius_fm,
            nbasis,
            [Level(0, 1, self.s)],
            lmax,
            k2,
            mu,
            eta,
            batch_size=batch_size,
            block_sizes=block_sizes,
        )
        self.spin_orbit = spin_orbit(self.solver.blocks, self.solver.levels)
        self.k, self.eta = np.sqrt(k2[:, 0]), eta[:, 0]
        self._transition = amplitudes.Transition(self.solver, 0, 0, angles)

    @property
    def angles(self):
        """The workspace angles in radians, or ``None``."""
        return self._transition.angles

    def at_angles(self, angles) -> Workspace:
        """The same workspace at other angles. The solver, its mesh and
        asymptotics are shared, so this is much cheaper than a new workspace."""
        workspace = copy.copy(self)
        workspace._transition = self._transition.at_angles(angles)
        return workspace

    @property
    def r(self):
        """Mesh points in fm, the grid on which potentials are evaluated."""
        return self.solver.r

    @property
    def blocks(self):
        return self.solver.blocks

    def smatrix(self, potential: Potential):
        """S-matrix of each block, ``(NE, NB, nch, nch)`` (``nch = 1`` for
        spin 0 and 1/2)."""
        if self.s == 0 and (
            potential.spin_orbit is not None
            or potential.nonlocal_spin_orbit is not None
        ):
            raise ValueError("a spin-0 projectile has no spin-orbit interaction")
        local, nonlocal_ = potential_terms(
            potential, np.eye(self.solver.nch), self.spin_orbit
        )
        return self.solver.smatrix(local, nonlocal_)

    def xs(self, potential: Potential) -> ElasticXS:
        """Observables at the workspace angles. Without angles only the
        integrated ``t`` and ``rxn`` are meaningful: the angular fields have
        shape ``(NE, 0)``."""
        return self.xs_from_smatrix(self.smatrix(potential))

    def xs_from_smatrix(self, S, angles=None) -> ElasticXS:
        """Observables from ``S`` at the workspace angles, or at ``angles``
        (radians) shared by every energy. For different angles at each
        energy, see :meth:`xs_per_energy`."""
        if angles is None:
            angles, tables = self.angles, self._transition.tables
        else:
            tables = self._transition.tables_at(angles)
        weights = amplitudes.integral_weights(self.solver, 0)
        return _elastic_xs(S, tables, weights, self._rutherford(angles), self.s == 0.5)

    def xs_per_energy(self, S, angles) -> list[ElasticXS]:
        """Observables at different angles for each energy: ``angles`` is a
        sequence of one angle array (radians) per energy, and the result one
        :class:`ElasticXS` per energy, each with ``NE = 1``. The angles are
        padded to a common length, so every call with the same longest
        array reuses one compiled function."""
        if len(angles) != S.shape[0]:
            raise ValueError("pass one angle array per energy")
        angles = [np.atleast_1d(np.asarray(theta, float)) for theta in angles]
        if any(theta.size == 0 for theta in angles):
            raise ValueError("every energy needs at least one angle")
        # pad by repeating the last angle, so every energy has Ntheta angles
        Ntheta = max(theta.size for theta in angles)
        padded = [
            np.pad(theta, (0, Ntheta - theta.size), mode="edge") for theta in angles
        ]
        per_energy = []
        for energy, theta in enumerate(padded):
            one_energy = slice(energy, energy + 1)
            per_energy.append(
                (
                    self._transition.tables_at(theta, one_energy),
                    amplitudes.integral_weights(self.solver, 0, one_energy),
                    self._rutherford(theta, one_energy),
                )
            )
        # stack each table along a new leading energy axis, for the vmap
        stacked = jax.tree.map(lambda *x: jnp.stack(x), *per_energy)
        tables, weights, rutherford = stacked
        xs = _elastic_xs_per_energy(
            S[:, None], tables, weights, rutherford, self.s == 0.5
        )
        out = []
        for energy, theta in enumerate(angles):
            row = jax.tree.map(lambda x, energy=energy: x[energy], xs)
            # drop the padding angles again
            trimmed = {
                name: getattr(row, name)[..., : theta.size]
                for name in _ANGULAR
                if getattr(row, name) is not None
            }
            out.append(dataclasses.replace(row, **trimmed))
        return out

    def to_lj(self, S):
        """``S`` (spin 0 or 1/2) indexed by ``[energy, l, j]`` with
        ``j = l + 1/2, l - 1/2`` (the undefined ``l = 0, j = -1/2`` entry is
        1), or by ``[energy, l]`` for spin 0. Transmission coefficients are
        ``1 - |to_lj(S)|^2``. Larger spins have several channels per block
        and are not supported."""
        if self.s > 0.5:
            raise ValueError("to_lj supports projectile spin 0 and 1/2 only")
        l, j = self.blocks.l[:, 0], self.blocks.j[:, 0]
        S = S[:, :, 0, 0]
        if self.s == 0:
            return S[:, np.argsort(l)]
        # column 0 for j = l + 1/2, column 1 for j = l - 1/2
        j_column = (j < l).astype(int)
        out = jnp.ones((S.shape[0], self.lmax + 1, 2), S.dtype)
        return out.at[:, l, j_column].set(S)

    def rutherford(self, angles=None):
        """Rutherford cross section (mb/sr), ``(NE, Ntheta)``, at ``angles``
        (radians; default the workspace angles), or ``None`` for a neutral
        projectile or without angles. Results carry it too, at their own
        angles: ``xs.rutherford`` and ``xs.ratio_to_rutherford``."""
        return self._rutherford(self.angles if angles is None else angles)

    def _rutherford(self, angles, energies=slice(None)):
        """Rutherford cross section (mb/sr), ``(NE, Ntheta)``, or ``None``."""
        eta = self.eta[energies]
        if angles is None or not np.any(eta):
            return None
        # (eta / (2 k sin^2(theta/2)))^2 in fm^2, times 10 for mb
        sin2_half = np.sin(np.asarray(angles) / 2) ** 2
        return 10 * (eta[:, None] / (2 * self.k[energies, None] * sin2_half)) ** 2


def _elastic_xs_impl(S, tables, weights, rutherford, spin_half) -> ElasticXS:
    xs = amplitudes.observables(S, tables)
    t, rxn = amplitudes._integrals(S, *weights)
    Ay = Q = None
    if spin_half:
        Ay, Q = amplitudes.spin_half_polarization(xs)
    return ElasticXS(
        **{f.name: getattr(xs, f.name) for f in dataclasses.fields(xs)},
        Ay=Ay,
        Q=Q,
        t=t,
        rxn=rxn,
        rutherford=rutherford,
    )


_elastic_xs = jax.jit(_elastic_xs_impl, static_argnums=4)
# one energy per row of S[:, None] and of the stacked tables, all padded to
# the same angles: one compilation for any ragged angle lists of that length
_elastic_xs_per_energy = jax.jit(
    jax.vmap(_elastic_xs_impl, in_axes=(0, 0, 0, 0, None)), static_argnums=4
)


#: ElasticXS fields with a trailing angle axis
_ANGULAR = ("dsdo", "Ay", "Q", "T", "f", "rutherford")
