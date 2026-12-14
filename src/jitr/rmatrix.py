r"""R-matrix solution of coupled radial equations on a Lagrange-Legendre mesh.

One :class:`Mesh` of ``N`` points ``r_n = a x_n`` on ``[0, a]`` (``a`` in fm)
serves every channel and every energy. The basis functions are the
x-regularized Lagrange-Legendre functions of Baye, Phys. Rep. 565 (2015),
Eq. 3.122, normalized on ``[0, a]``:

.. math::
    \varphi_n(r_m) = \frac{\delta_{nm}}{\sqrt{a w_n}}, \qquad
    \varphi_n(a) = \frac{b_n}{\sqrt a}, \qquad
    b_n = \frac{(-1)^{N-n}}{\sqrt{x_n (1 - x_n)}},

with ``(x_n, w_n)`` the Gauss-Legendre nodes and weights on ``(0, 1)``.

**Interior problem.** In a block of channels ``c`` with orbital angular
momentum ``l_c``, wavenumber ``k_c`` (``k_c^2 < 0`` when closed) and reduced
mass ``mu_c``, the radial equations are

.. math::
    \left[-\frac{d^2}{dr^2} + \frac{l_c(l_c+1)}{r^2} - k_c^2\right] u_c
    + \sum_{c'} \frac{2\mu_c}{\hbar^2} V_{cc'} u_{c'} = 0 .

Writing :math:`u_c = \sqrt{\mu_c}\, \tilde u_c` makes the coupling symmetric,
:math:`M_{cc'} = 2 \sqrt{\mu_c \mu_{c'}} / (\hbar c)^2`. Adding the Bloch operator
:math:`L_c = \delta(r - a)(d/dr - B_c/a)` to both sides (Descouvemont, Comput. Phys.
Commun. 200 (2016) 199, Sec. 2) and projecting on the basis gives

.. math::
    \tilde A c = \frac{b}{\sqrt a}\,\left(\tilde u'(a) - \frac{B}{a}\tilde u(a)\right),
    \qquad
    \tilde A_{cc'} = \delta_{cc'}\left[\frac{F}{a^2}
        + \frac{l_c(l_c+1)}{r^2} - k_c^2 - \frac{B_c}{a^2} b b^T\right]
        + M_{cc'} \mathcal V_{cc'} ,

where ``F`` is the matrix of :math:`-d^2/dx^2 + \delta(x - 1)\, d/dx` at ``a = 1``
(Baye, Eqs. 3.128-3.129), exact under ``r = a x`` because both terms scale as
``1/a^2``. :math:`\mathcal V` is the Lagrange matrix of the interaction in MeV:
``diag(v(r_n))`` for a local term and ``a sqrt(w_n w_m) v(r_n, r_m)`` for a
nonlocal one (Gauss quadrature of :math:`\langle \varphi_n | V | \varphi_m \rangle`).

**Open channels** use ``B_c = 0``; the right-hand side is then
:math:`\varphi(a)\, \tilde u'(a)` and :math:`\tilde u(a) = a R\, \tilde u'(a)` with the
dimensionless, symmetric R-matrix

.. math::
    R = \frac{1}{a^2}\, b^T \tilde A^{-1} b .

**Closed channels** use ``B_c = z W'(z) / W(z)`` at :math:`z = 2 \kappa_c a`, the
logarithmic derivative of their decaying Whittaker tail, so their right-hand
side vanishes identically and they drop out of the matching while still
coupling in the interior. Eliminating them from the B=0 R-matrix instead gives
``R_oo + R_oc B (1 - R_cc B)^{-1} R_co`` (Woodbury), which is the same thing.

**Matching.** Outside ``a`` an open channel with flux-normalized incoming
amplitudes ``w`` is :math:`\tilde u_c = k_c^{-1/2} (i/2)[w_c H^-_c - (S w)_c H^+_c]`
with :math:`H^\pm = G \pm iF` at :math:`\rho = k_c r`. Inserting it in
:math:`\tilde u(a) = a R\, \tilde u'(a)` and multiplying by ``K = diag(sqrt k)`` gives

.. math::
    S = Z_+^{-1} Z_-, \qquad
    Z_\pm = \mathrm{diag}(H^\pm) - a\,K R K\,\mathrm{diag}(H^{\pm\prime}),

with ``'`` the derivative with respect to :math:`\rho`. This S is flux-normalized
(unitary and symmetric for real potentials) for any per-channel ``k``, ``mu``
and Sommerfeld parameter; ``H^-`` is used explicitly rather than ``conj(H^+)``.

**Wavefunctions.** The interior coefficients for incoming weights ``w`` are
:math:`c = \tilde A^{-1} (b/\sqrt a)\, \tilde u'(a)` with
:math:`\tilde u'_c(a) = \sqrt{k_c}\, (i/2)[w_c H^{-\prime}_c - (S w)_c H^{+\prime}_c]`,
so :math:`\tilde u_c(r_n) = c_{c,n} / \sqrt{a w_n}`.

**Vectorizing.** :func:`solve` is a jitted function of arrays, so
:func:`jax.vmap` batches it. Over energies, map the arguments that carry a
leading energy axis and keep the rest fixed::

    batched = jax.vmap(solve, in_axes=(None, None, 0, None, 0, 0, 0, None))
    S = batched(mesh, l, k2, M, V, H, Bc, is_open)   # (NE, nch, nch)

with ``k2``, ``V``, ``H`` and ``Bc`` of shapes ``(NE, nch)``,
``(NE, nch, nch, N, N)``, ``(NE, 4, nch)`` and ``(NE, nch)``.
:class:`jitr.xs.coupled.Workspace` maps over J^pi blocks and energies with
``jax.lax.map(..., batch_size=...)`` instead, which vmaps within batches of
that size to bound the memory of the ``(nch N)^2`` systems.

**Notation**, here and across jitr: ``c, cp`` index the channels of a block
(``cp`` for c'), ``alpha`` the levels of the target and ``n, m`` the mesh
points; ``nch`` is the number of channels in a block, ``N`` of mesh points,
``NE`` of energies and ``NB`` of J^pi blocks. ``a`` is the channel radius in
fm. Capitals are the matrices of the papers cited (``A, R, S, Z, M, H, K``,
``F``).
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import scipy.special as sc

__all__ = [
    "Mesh",
    "fourier_bessel",
    "fourier_bessel2",
    "integrate",
    "integrate2",
    "interaction",
    "laguerre",
    "mesh",
    "solve",
]


class Mesh(NamedTuple):
    """Lagrange-Legendre mesh on ``[0, a]``: nodes, weights, kinetic matrix
    ``F`` (with Bloch term, at ``a = 1``) and boundary values ``b``."""

    x: np.ndarray
    w: np.ndarray
    a: float
    F: np.ndarray
    b: np.ndarray

    @property
    def r(self) -> np.ndarray:
        """Mesh points in fm."""
        return self.a * self.x


def mesh(n: int, a: float) -> Mesh:
    """Lagrange-Legendre mesh with ``n`` points on ``[0, a]`` (``a`` in fm)."""
    # Gauss-Legendre nodes and weights, mapped from (-1, 1) to (0, 1)
    x, w = np.polynomial.legendre.leggauss(n)
    x, w = (x + 1) / 2, w / 2
    index = np.arange(1, n + 1)
    sign = (-1.0) ** np.add.outer(index, index)  # (-1)^(n + m)
    x_n, x_m = np.meshgrid(x, x, indexing="ij")

    # kinetic energy plus Bloch d/dx at a = 1, Baye Eqs. 3.128-3.129: the
    # off-diagonal formula divides by zero on the diagonal, set just after
    with np.errstate(divide="ignore", invalid="ignore"):
        F = (
            sign
            * (
                n**2
                + n
                + 1.0
                + (x_n + x_m - 2 * x_n * x_m) / (x_n - x_m) ** 2
                - 1 / (1 - x_n)
                - 1 / (1 - x_m)
            )
            / np.sqrt(x_n * x_m * (1 - x_n) * (1 - x_m))
        )
    F[np.diag_indices(n)] = ((4 * n**2 + 4 * n + 3) * x * (1 - x) - 6 * x + 1) / (
        3 * x**2 * (1 - x) ** 2
    )
    # basis functions at the surface x = 1, Baye Eq. 3.122
    b = (-1.0) ** (n - index) / np.sqrt(x * (1 - x))
    return Mesh(x, w, float(a), F, b)


def interaction(mesh: Mesh, local=None, nonlocal_=None):
    """Lagrange matrix ``(..., N, N)`` of a local ``v(r_n)`` and/or nonlocal
    ``v(r_n, r_m)`` interaction, in MeV. A local ``v`` is in MeV; a nonlocal
    one in MeV/fm, so that ``int v(r, r') u(r') dr'`` is in MeV.

    ``nonlocal_`` ends in an underscore because ``nonlocal`` is a Python
    keyword (PEP 8's convention for such names)."""
    N = mesh.x.size
    V = jnp.zeros((N, N))
    if local is not None:
        # diag(v(r_n)), for each leading index of `local`
        V = V + local[..., :, None] * jnp.eye(N)
    if nonlocal_ is not None:
        # Gauss quadrature of <phi_n|V|phi_m>: a sqrt(w_n w_m) v(r_n, r_m)
        w = jnp.asarray(mesh.w)
        V = V + mesh.a * jnp.sqrt(jnp.outer(w, w)) * nonlocal_
    return V


@jax.jit
def solve(mesh: Mesh, l, k2, M, V, H, Bc, is_open, weights=None):
    r"""Solve one block of ``nch`` channels at one energy.

    Args:
        mesh: The Lagrange-Legendre mesh.
        l: Orbital angular momentum of each channel, shape ``(nch,)``.
        k2: Squared wavenumber in fm^-2, ``(nch,)``. Negative for closed
            channels, where it enters only the kinetic diagonal; their
            boundary condition is ``Bc``.
        M: Symmetric mass factor :math:`2 \sqrt{\mu_c \mu_{c'}} / (\hbar c)^2` in
            MeV^-1 fm^-2, ``(nch, nch)``.
        V: Lagrange matrix of the interaction in MeV, ``(nch, nch, N, N)``.
        H: ``(H^+, H^-, H^+', H^-')`` at :math:`\rho = k_c a`, shape ``(4, nch)``;
            ignored for channels that are not open.
        Bc: Bloch constant of each channel (0 for open ones), ``(nch,)``.
        is_open: Mask of open channels, ``(nch,)``.
        weights: Optional flux-normalized incoming amplitudes ``(nch, nw)``;
            if given, the interior coefficients are returned too.

    Returns:
        The flux-normalized S-matrix, zero outside the open-open block, and
        if ``weights`` is given the coefficients ``(nw, nch, N)`` so that
        :math:`\tilde u_c(r_n) = c[:, c, n] / \sqrt{a w_n}`.
    """
    nch, N, a = l.shape[0], mesh.x.size, mesh.a
    b = jnp.asarray(mesh.b)
    r = a * mesh.x

    # A is assembled as (c, cp, n, m): channels lead, mesh points trail
    delta_cc = jnp.eye(nch)
    delta_cc_nm = delta_cc[:, :, None, None]
    Bc_cc_nm = (delta_cc * Bc)[:, :, None, None]
    # centrifugal barrier minus energy, per channel and mesh point: (nch, N)
    l_c, k2_c = l[:, None], k2[:, None]
    diagonal = l_c * (l_c + 1) / r**2 - k2_c
    diagonal_nm = diagonal[:, None, :, None] * jnp.eye(N)
    A = (
        M[:, :, None, None] * V  # couplings M_cc' V_cc'
        + delta_cc_nm * (mesh.F / a**2)  # kinetic energy and Bloch d/dr
        - Bc_cc_nm * jnp.outer(b, b) / a**2  # Bloch -B_c/a at the surface
        + delta_cc_nm * diagonal_nm
    )
    # one (nch N) x (nch N) system with rows (c, n) and columns (cp, m)
    A = A.transpose(0, 2, 1, 3).reshape(nch * N, nch * N)
    # one right-hand side per channel: its surface values b_n / sqrt(a)
    b_surface = (mesh.b / jnp.sqrt(a))[None, :, None]
    B = (delta_cc[:, None, :] * b_surface).reshape(nch * N, nch)
    X = jnp.linalg.solve(A, B)  # A^-1 B, kept for the wavefunctions
    R = B.T @ X / a  # b^T A^-1 b / a^2

    # closed channels: unit H, zero H', so they sit in Z as identity rows
    Hp, Hm, Hpp, Hmp = jnp.where(is_open, H, jnp.array([1, 1, 0, 0])[:, None])
    # K = diag(sqrt(k_c)), and 1 for closed channels
    K = jnp.sqrt(jnp.sqrt(jnp.where(is_open, k2, 1.0)))
    KRK = a * K[:, None] * R * K[None, :]
    # Z_pm = diag(H^pm) - a K R K diag(H^pm'); the H' multiply columns cp
    Z_plus = jnp.diag(Hp) - KRK * Hpp
    Z_minus = jnp.diag(Hm) - KRK * Hmp
    S = jnp.linalg.solve(Z_plus, Z_minus)
    S = S * (is_open[:, None] & is_open[None, :])
    if weights is None:
        return S
    # u~'_c(a) = sqrt(k_c) (i/2) [w_c H^-'_c - (S w)_c H^+'_c], (nch, nw)
    du = K[:, None] * 0.5j * (Hmp[:, None] * weights - Hpp[:, None] * (S @ weights))
    # c = A^-1 (b / sqrt a) u~'(a), rows (c, n), split to (nw, nch, N)
    coefficients = X @ du
    return S, coefficients.T.reshape(-1, nch, N)


def integrate(mesh: Mesh, f):
    r"""Gauss quadrature of :math:`\int_0^a f(r)\,dr` from ``f(r_n)``."""
    return mesh.a * jnp.sum(mesh.w * f, axis=-1)


def integrate2(mesh: Mesh, f):
    r"""Gauss quadrature of :math:`\int_0^a\!\int_0^a f(r, r')\,dr\,dr'` from
    ``f(r_n, r_m)``."""
    return mesh.a**2 * jnp.einsum("n,m,...nm->...", mesh.w, mesh.w, f)


def fourier_bessel(mesh: Mesh, l: int, f, k):
    r""":math:`\int_0^a j_l(k r)\, r^2 f(r)\,dr` at each ``k`` (host-side, numpy:
    not traced or differentiable)."""
    r = mesh.r
    kr = np.outer(k, r)  # (Nk, N)
    return mesh.a * (sc.spherical_jn(l, kr) * r**2 * mesh.w) @ f


def fourier_bessel2(mesh: Mesh, l: int, f, k):
    r""":math:`(2/\pi) \iint j_l(k r)\, r^2 f(r, r')\, r'^2 j_l(k' r')\,dr\,dr'` on
    :math:`k \times k'` (host-side, numpy: not traced or differentiable)."""
    r = mesh.r
    kr = np.outer(k, r)  # (Nk, N)
    jl_quadrature = sc.spherical_jn(l, kr) * r**2 * mesh.w
    return (2 / np.pi) * mesh.a**2 * jl_quadrature @ f @ jl_quadrature.T


def laguerre(n: int, h: float):
    r"""Lagrange-Laguerre mesh for bound states: nodes ``h x_n``, Gauss-Laguerre
    weights, kinetic matrix (``-d^2/dr^2``, exact integrals, Baye Eqs.
    3.75-3.77) and overlap (Eq. 3.71) of the regularized basis."""
    x, w = np.polynomial.laguerre.laggauss(n)
    index = np.arange(n)
    sign = (-1.0) ** np.subtract.outer(index, index)  # (-1)^(n - m)
    x_n, x_m = np.meshgrid(x, x, indexing="ij")
    # the off-diagonal formula divides by zero on the diagonal, set just after
    with np.errstate(divide="ignore", invalid="ignore"):
        F = sign * (x_n + x_m) / np.sqrt(x_n * x_m) / (x_n - x_m) ** 2
    F[np.diag_indices(n)] = -(x**2 - 2 * (2 * n + 1) * x - 4) / (12 * x**2)
    F = (F - sign / (4 * np.sqrt(x_n * x_m))) / h**2
    overlap = np.eye(n) + sign / np.sqrt(np.outer(x, x))
    return h * x, w, F, overlap
