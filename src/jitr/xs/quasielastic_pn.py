r"""Quasi-elastic ``(p,n)`` scattering to the isobaric analog state.

The proton (entrance) and neutron (exit, isobaric analog) channels are coupled
by the isovector Lane potential :math:`U_1`, a central plus spin-orbit term.
It conserves ``l`` and ``j``, so each J^pi block of a spin-1/2 projectile on
a 0+ target holds one proton and one neutron channel with the same ``(l, j)``:

.. math::
    \left[T_l + U_p - E_p\right] u_p + U_1 u_n = 0, \qquad
    \left[T_l + U_n - E_n\right] u_n + U_1 u_p = 0 .

:meth:`Workspace.cc` solves these coupled channels exactly; the (p,n) element
``S_np`` of each block's flux-normalized S-matrix gives the observables.
:meth:`Workspace.dwba` treats :math:`U_1` to first order: with proton and
neutron distorted waves ``u_p``, ``u_n`` normalized as
:math:`u \to (i/2)[H^- - S H^+]` outside the potential (so ``u = F_l``
without one) and without complex conjugation,

.. math::
    T = \int u_p U_1 u_n \, dr, \qquad
    S_{np} = -\frac{4 i \sqrt{\mu_p \mu_n}}{\hbar^2 \sqrt{k_p k_n}}\, T,

the first-order term of the coupled-channels ``S_np`` (from the outgoing
Green's function of the neutron channel). Both methods then share the
amplitudes of :mod:`jitr.xs.amplitudes` (entrance proton, exit neutron),
giving :math:`d\sigma/d\Omega = \tfrac12 \sum |f_{m'm}|^2`, ``A_y``, ``Q`` and the
integrated cross section :math:`(\pi/k_p^2) \sum_b \tfrac{2j+1}{2} |S_{np}|^2`. When :math:`U_1` is not given, each of
its terms defaults to ``-(U_n - U_p) sqrt(N-Z) / (N - Z - 1)`` (see
:func:`isovector_factor`, which also covers ``N - Z = 1`` targets).
"""

from __future__ import annotations

import copy
import dataclasses

import jax
import jax.numpy as jnp
import numpy as np

from .. import rmatrix
from ..reactions import Level, Reaction, spin_orbit
from ..utils.constants import HBARC
from ..utils.kinematics import ChannelKinematics
from . import amplitudes, coupled
from .coupled import Potential, potential_terms, promote

PROTON, NEUTRON = 0, 1


@amplitudes.results_dataclass
class QuasielasticPnXS(amplitudes.XS):
    """(p,n) observables: the fields of :class:`~jitr.xs.amplitudes.XS`
    (``dsdo`` in mb/sr, the proton analyzing powers ``T``, the integrated
    (p,n) cross section ``sigma`` in mb and the amplitudes ``f``), with the
    polarization ``Ay`` and ``Q`` of shape ``(NE, Ntheta)``. A jax pytree."""

    Ay: jax.Array
    Q: jax.Array

    @property
    def rxn_pn(self) -> jax.Array:
        """Integrated (p,n) cross section in mb, ``(NE,)`` (``sigma``)."""
        return self.sigma


def isovector_factor(reaction: Reaction) -> float:
    r"""Return :math:`\sqrt{N-Z}/(N-Z-1)` for the target of ``reaction``.

    With isovector terms :math:`\pm\frac{N-Z}{A} X` (+ for neutrons), the
    proton sees the target (asymmetry :math:`N-Z`) and the neutron the
    residual (asymmetry :math:`N-Z-2`), so
    :math:`U_n - U_p = 2(N-Z-1) X / A`, while the Lane coupling to the
    isobaric analog state is :math:`2\sqrt{N-Z}\, X / A`. Their ratio is this
    factor (the default :math:`U_1` carries an extra minus sign, see
    :meth:`Workspace.transition`).

    Raises:
        ValueError: If :math:`N \le Z`, where (p,n) reaches no analog state,
            or if :math:`N - Z = 1`, where the isovector parts of
            :math:`U_n` and :math:`U_p` cancel and the factor is 0/0. For
            these mirror targets (p,n) is physical, but :math:`U_1` must be
            given explicitly, e.g. from potentials of the *target*, at a
            common energy and without the proton Coulomb correction:
            :math:`U_1 = -[U_n(\text{target}) - U_p(\text{target})]/\sqrt{N-Z}`.
    """
    N, Z = reaction.target.A - reaction.target.Z, reaction.target.Z
    if N <= Z:
        raise ValueError(
            f"(p,n) on {reaction.target} (N = {N}, Z = {Z}) reaches no isobaric "
            "analog state: the target needs N > Z"
        )
    if N - Z == 1:
        raise ValueError(
            f"the default (p,n) coupling is 0/0 for N - Z = 1 targets like "
            f"{reaction.target}: the isovector parts of U_n and U_p cancel. "
            "Supply U1 explicitly, e.g. U1 = -[U_n(target) - U_p(target)] / "
            "sqrt(N - Z) with both potentials on the target at a common energy "
            "and without the proton Coulomb correction"
        )
    return float(np.sqrt(N - Z) / (N - Z - 1))


class Workspace:
    """(p,n) to the isobaric analog state at one or many energies.

    Args:
        reaction: The (p,n) reaction (target, projectile, product, residual).
        kinematics_entrance: Proton-channel kinematics (scalar or arrays).
        kinematics_exit: Neutron-channel kinematics, same shape. Its energy
            is the caller's: it must already include the Q-value of the
            transition to the isobaric analog state (Coulomb displacement
            energy minus the neutron-proton mass difference).
        channel_radius_fm: Channel radius in fm, shared by both channels.
        lmax: Maximum orbital angular momentum.
        nbasis: Number of Lagrange mesh points.
        angles: Optional c.m. angles in radians for the angular observables.
        batch_size: Passed to :class:`jitr.xs.coupled.Workspace`.
    """

    def __init__(
        self,
        reaction: Reaction,
        kinematics_entrance: ChannelKinematics,
        kinematics_exit: ChannelKinematics,
        channel_radius_fm: float,
        lmax: int,
        nbasis: int,
        angles=None,
        batch_size=None,
    ):
        if reaction.residual is None or reaction.product is None:
            raise ValueError("(p,n) needs a reaction with product and residual")
        self.reaction = reaction
        self.kinematics_entrance = kinematics_entrance
        self.kinematics_exit = kinematics_exit
        self.lmax = lmax
        level = Level(0, 1, 0.5)
        energy_shape = np.shape(kinematics_entrance.k)

        def by_channel(name):
            """(NE, 2): the proton and neutron values of a kinematic field."""
            values = [
                np.broadcast_to(getattr(kinematics, name), energy_shape)
                for kinematics in (kinematics_entrance, kinematics_exit)
            ]
            return np.stack(values, axis=-1).reshape(-1, 2)

        k, mu, eta = by_channel("k"), by_channel("mu"), by_channel("eta")
        # CC: one two-channel (p, n) block per J^pi; DWBA: its one-channel slices
        self.lane = coupled.Workspace(
            channel_radius_fm,
            nbasis,
            [level, level],
            lmax,
            k**2,
            mu,
            eta,
            batch_size=batch_size,
        )
        self.p, self.n = self.lane.channel(PROTON), self.lane.channel(NEUTRON)
        blocks = self.p.blocks
        self.l, self.j = blocks.l[:, 0], blocks.j[:, 0]
        self.ls = spin_orbit(blocks, [level])  # (NB, 1, 1): l.sigma of each block
        self.k, self.mu, self.eta = k, mu, eta
        # S_np = born T, the first-order term of the module docstring
        k_p, k_n = k[:, PROTON], k[:, NEUTRON]
        mu_p, mu_n = mu[:, PROTON], mu[:, NEUTRON]
        self.born = -4j * np.sqrt(mu_p * mu_n) / (HBARC**2 * np.sqrt(k_p * k_n))
        self._transition = amplitudes.Transition(self.lane, PROTON, NEUTRON, angles)

    @property
    def angles(self):
        """The workspace c.m. angles in radians, or ``None``."""
        return self._transition.angles

    def at_angles(self, angles) -> Workspace:
        """The same workspace at other angles, sharing the solvers."""
        workspace = copy.copy(self)
        workspace._transition = self._transition.at_angles(angles)
        return workspace

    @property
    def r(self):
        """Mesh points in fm, the grid on which potentials are evaluated."""
        return self.p.r

    def transition(self, Up: Potential, Un: Potential, U1: Potential | None = None):
        r"""The Lane coupling ``U1``: given terms as is, missing ones from the
        isovector difference of the neutron and proton potentials,
        ``-(U_n - U_p) sqrt(N-Z) / (N - Z - 1)`` (:func:`isovector_factor`;
        for ``N - Z = 1`` targets every term of ``U1`` must be given).

        That difference uses ``U_n`` and ``U_p`` as passed, each evaluated at
        its own channel energy (``E_n`` and ``E_p``). For a term with a strong
        energy dependence, the difference then holds ``U(E_n) - U(E_p)`` as
        well as the isovector part. JLMB spin-orbit is one example: there the
        difference is dominated by :math:`\lambda_{so}(E_n) - \lambda_{so}(E_p)`. For such terms,
        evaluate the isovector part at a common energy, such as
        ``E_bar = (E_p + E_n) / 2``, and pass it explicitly::

            U1 = Potential(spin_orbit=(U_so_n(E_bar) - U_so_p(E_bar)) * -factor)
            ws.cc(Up, Un, U1)  # U1.central still defaults

        with ``factor = isovector_factor(reaction)``. Any term of ``U1`` that
        is given is used as is.

        A folding potential with an explicit isovector term needs no
        differencing. JLMB is one: its Lane coupling is the folded asymmetry
        term of the target, see :func:`jitr.folding.jlm.isovector_JLMB` and
        :func:`jitr.folding.jlm.isovector_spin_orbit_jlmb`.

        ``Un`` needs at least one term other than ``coulomb``, which the
        neutron channel ignores. Every term is otherwise optional.
        """
        fields = ("central", "spin_orbit", "nonlocal_central", "nonlocal_spin_orbit")
        if all(getattr(Un, name) is None for name in fields):
            raise TypeError(
                "the neutron potential Un needs at least one of " + ", ".join(fields)
            )
        U1 = U1 or Potential()
        terms = {}
        for name in fields:
            given = getattr(U1, name)
            proton, neutron = getattr(Up, name), getattr(Un, name)
            if given is None and (proton is not None or neutron is not None):
                difference = (0 if neutron is None else neutron) - (
                    0 if proton is None else proton
                )
                given = -difference * isovector_factor(self.reaction)
            terms[name] = given
        return Potential(**terms)

    def smatrix(self, Up: Potential, Un: Potential, U1: Potential | None = None):
        """Coupled-channels S-matrix ``(NE, NB, 2, 2)``, channels ``(p, n)``."""
        U1 = self.transition(Up, Un, U1)
        # couplings in the (p, n) channel basis
        proton_only = np.diag([1.0, 0.0])
        neutron_only = np.diag([0.0, 1.0])
        exchange = np.array([[0.0, 1.0], [1.0, 0.0]])
        local, nonlocal_ = [], []
        for potential, C in (
            (Up, proton_only),
            (Un._replace(coulomb=None), neutron_only),
            (U1._replace(coulomb=None), exchange),
        ):
            local_terms, nonlocal_terms = potential_terms(potential, C, self.ls)
            local += local_terms
            nonlocal_ += nonlocal_terms
        return self.lane.smatrix(local, nonlocal_)

    def tmatrix(self, Up: Potential, Un: Potential, U1: Potential | None = None):
        r"""DWBA ``(T, Sp, Sn)``, each ``(NE, NB)``: the transition amplitude
        :math:`\int u_p U_1 u_n\,dr` (MeV fm) and the elastic S of each particle."""
        U1 = self.transition(Up, Un, U1)
        unit = np.ones((1, 1))  # one channel, one unit incoming wave
        Sp, u_p, _ = self.p.wavefunctions(
            *potential_terms(Up, unit, self.ls), weights=unit
        )
        Sn, u_n, _ = self.n.wavefunctions(
            *potential_terms(Un._replace(coulomb=None), unit, self.ls), weights=unit
        )
        mesh = self.p.mesh
        # expansion coefficients c = u~ sqrt(a w), so T = c_p^T V1 c_n with V1
        # the same Lagrange matrix the solver uses (int u_p U1 u_n dr)
        scale = jnp.sqrt(mesh.a * mesh.w)
        coeff_p = u_p[:, :, 0, 0] * scale  # (NE, NB, N)
        coeff_n = u_n[:, :, 0, 0] * scale
        NE, lmax = coeff_p.shape[0], int(self.l.max())
        ls = self.ls[:, 0, 0]  # (NB,)
        T = jnp.zeros(coeff_p.shape[:2], complex)
        for form, C, is_nonlocal in (
            (U1.central, 1.0, False),
            (U1.spin_orbit, ls, False),
            (U1.nonlocal_central, 1.0, True),
            (U1.nonlocal_spin_orbit, ls, True),
        ):
            if form is None:
                continue
            form = promote(form, is_nonlocal, NE, lmax, mesh.x.size)
            # (L, NE or 1, N[, N]) -> (NE or 1, NB or 1, N[, N]): the form of
            # each block's l if it depends on l
            by_l = form.shape[0] > 1
            form = jnp.swapaxes(form[self.l] if by_l else form, 0, 1)
            if is_nonlocal:
                V = rmatrix.interaction(mesh, nonlocal_=form)
            else:
                V = rmatrix.interaction(mesh, local=form)
            # c_p^T V c_n per (energy e, block b), over mesh points n, m
            T = T + C * jnp.einsum("ebn,ebnm,ebm->eb", coeff_p, V, coeff_n)
        # flux-normalized waves are k^{-1/2} times the F-normalized ones
        T = jnp.sqrt(self.k[:, :1] * self.k[:, 1:]) * T
        return T, Sp[:, :, 0, 0], Sn[:, :, 0, 0]

    def cc(self, Up: Potential, Un: Potential, U1: Potential | None = None):
        """Observables from the exact coupled-channels solution."""
        return self.xs_from_smatrix(self.smatrix(Up, Un, U1)[:, :, NEUTRON, PROTON])

    def dwba(self, Up: Potential, Un: Potential, U1: Potential | None = None):
        """Observables to first order in ``U1``."""
        T, _, _ = self.tmatrix(Up, Un, U1)
        return self.xs_from_smatrix(self.born[:, None] * T)

    def xs_from_smatrix(self, S_np, angles=None) -> QuasielasticPnXS:
        """Observables from the (p,n) element of S, ``(NE, NB)``, at the
        workspace angles or at ``angles`` (radians). Without either, only
        ``rxn_pn`` is meaningful: the angular fields have shape ``(NE, 0)``."""
        tables = (
            self._transition.tables
            if angles is None
            else self._transition.tables_at(angles)
        )
        return _pn_xs(S_np, tables)


@jax.jit
def _pn_xs(S_np, tables) -> QuasielasticPnXS:
    # S[exit, entrance]: the neutron row of the proton column
    S = jnp.zeros((*S_np.shape, 2, 2), complex).at[..., NEUTRON, PROTON].set(S_np)
    xs = amplitudes.observables(S, tables)
    Ay, Q = amplitudes.spin_half_polarization(xs)
    return QuasielasticPnXS(
        **{f.name: getattr(xs, f.name) for f in dataclasses.fields(xs)}, Ay=Ay, Q=Q
    )
