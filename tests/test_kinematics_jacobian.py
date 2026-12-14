"""Tests for the lab <-> CM solid-angle Jacobian and frame round trips."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose

from jitr.reactions.reaction import Reaction
from jitr.utils.kinematics import (
    ChannelKinematics,
    classical_kinematics,
    classical_kinematics_cm,
    cm_to_lab_frame,
    dsigma_cm_to_lab,
    dsigma_lab_to_cm,
    jacobian_lab_to_cm,
    lab_to_cm_frame,
    semi_relativistic_kinematics,
)

# (target, Elab [MeV], Q [MeV]) for (p,n) reactions with Q != 0
PN_CASES = [
    ((208, 82), 45.0, -18.8),  # 208Pb(p,n)208Bi(IAS)
    ((14, 6), 35.0, -2.94),  # 14C(p,n)14N(IAS)
]


def _pn(target):
    A, Z = target
    return Reaction(target, (1, 1), product=(1, 0), residual=(A, Z + 1))


def _masses(rxn):
    return (
        rxn.projectile.m0,
        rxn.target.m0,
        rxn.product.m0,
        rxn.residual.m0,
    )


def _k(rxn, Elab):
    """Entrance-channel kinematics from jitr (semi-relativistic default)."""
    return rxn.kinematics(Elab)


def _kin_masses(ma, mb, Elab=10.0):
    """Classical kinematics for bare masses (projectile ma, target mb)."""
    return classical_kinematics(mb, ma, Elab)


# ---------------------------------------------------------------------------
# Reaction.to_lab_frame / to_cm_frame energy consistency
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("target,Elab,Q", PN_CASES)
def test_reaction_frame_round_trip_with_Q(target, Elab, Q):
    """cm -> lab -> cm with Reaction methods at one physical energy.

    Both methods take the entrance-channel CM energy, so the round trip must
    be the identity.
    """
    rxn = _pn(target)
    Ecm = _k(rxn, Elab).Ecm
    theta_cm = np.array([0.0, 10.0, 45.0, 90.0, 135.0, 170.0, 180.0])
    theta_lab = rxn.to_lab_frame(theta_cm, Ecm=Ecm, Q=Q)
    assert_allclose(rxn.to_cm_frame(theta_lab, Ecm=Ecm, Q=Q), theta_cm, atol=1e-9)


@pytest.mark.parametrize("target,Elab,Q", PN_CASES)
def test_frame_functions_match_dsigma_angles(target, Elab, Q):
    """The angle maps agree with the non-relativistic dsigma helpers."""
    rxn = _pn(target)
    ma, mb, mc, md = _masses(rxn)
    k = _k(rxn, Elab)
    theta_cm = np.linspace(0.0, 180.0, 19)
    _, theta_lab = dsigma_cm_to_lab(
        np.ones_like(theta_cm), theta_cm, ma, mb, mc, md, k, Q
    )
    assert_allclose(
        cm_to_lab_frame(theta_cm, ma, mb, mc, md, k.Ecm, Q),
        theta_lab,
        atol=1e-10,
    )


def test_elastic_round_trip_reaction():
    rxn = Reaction((12, 6), (1, 0), process="El")
    Elab = 14.0
    theta_cm = np.linspace(0.0, 180.0, 37)
    Ecm = _k(rxn, Elab).Ecm
    theta_lab = rxn.to_lab_frame(theta_cm, Ecm=Ecm, Q=0.0)
    assert_allclose(rxn.to_cm_frame(theta_lab, Ecm=Ecm, Q=0.0), theta_cm, atol=1e-9)


@pytest.mark.parametrize("rho_masses", [(1.0, 12.0), (1.0, 2.0), (4.0, 5.0)])
def test_unsorted_angles_round_trip(rho_masses):
    """Frame conversions are elementwise: order and duplicates do not matter."""
    ma, mb = rho_masses
    theta = np.array([170.0, 10.0, 90.0, 45.0, 135.0, 0.0, 180.0, 90.0, 3.0])
    lab = cm_to_lab_frame(theta, ma, mb, ma, mb, 10.0, 0.0)
    assert_allclose(lab_to_cm_frame(lab, ma, mb, ma, mb, 10.0, 0.0), theta, atol=1e-9)
    # permuting the input permutes the output
    perm = np.argsort(theta)
    assert_allclose(cm_to_lab_frame(theta[perm], ma, mb, ma, mb, 10.0, 0.0), lab[perm])

    theta_lab = np.array([150.0, 5.0, 60.0, 179.0, 30.0])
    cm = lab_to_cm_frame(theta_lab, ma, mb, ma, mb, 10.0, 0.0)
    assert np.all(cm >= theta_lab)
    assert_allclose(
        cm_to_lab_frame(cm, ma, mb, ma, mb, 10.0, 0.0), theta_lab, atol=1e-9
    )


# ---------------------------------------------------------------------------
# Jacobian
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mb", [2.0, 12.0, 208.0])
def test_jacobian_elastic_analytic_limits(mb):
    """Elastic, rho = ma/mb: J(0) = 1/(1+rho)^2, J(90) = 1/(1+rho^2)^(3/2) ... ."""
    ma = 1.0
    rho = ma / mb
    k = _kin_masses(ma, mb)
    J = jacobian_lab_to_cm([0.0, 90.0, 180.0], ma, mb, ma, mb, k, 0.0)
    assert_allclose(
        J,
        [1 / (1 + rho) ** 2, 1 / (1 + rho**2) ** 1.5, 1 / (1 - rho) ** 2],
        rtol=1e-12,
    )
    # heavy target limit: J -> 1
    k = _kin_masses(1.0, 1e9)
    assert_allclose(jacobian_lab_to_cm([30.0], 1.0, 1e9, 1.0, 1e9, k, 0.0), 1.0)


@pytest.mark.parametrize("relativistic", [False, True])
@pytest.mark.parametrize(
    "target,Elab,Q",
    [((12, 6), 14.0, 0.0), ((12, 6), 200.0, 0.0), *PN_CASES],
)
def test_jacobian_finite_difference(target, Elab, Q, relativistic):
    """J equals d cos(theta_lab) / d cos(theta_cm) of the angle map."""
    if Q == 0.0:
        rxn = Reaction(target, (1, 0), process="El")
    else:
        rxn = _pn(target)
    ma, mb, mc, md = _masses(rxn)
    k = _k(rxn, Elab)
    theta_cm = np.linspace(5.0, 175.0, 35)
    h = 1e-4

    def cos_lab(t):
        _, lab = dsigma_cm_to_lab(
            np.ones_like(t), t, ma, mb, mc, md, k, Q, relativistic
        )
        return np.cos(np.deg2rad(lab))

    fd = (cos_lab(theta_cm + h) - cos_lab(theta_cm - h)) / (
        np.cos(np.deg2rad(theta_cm + h)) - np.cos(np.deg2rad(theta_cm - h))
    )
    J = jacobian_lab_to_cm(theta_cm, ma, mb, mc, md, k, Q, relativistic)
    assert_allclose(J, fd, rtol=1e-6)


@pytest.mark.parametrize("Elab", [14.0, 200.0])
def test_relativistic_angles_match_lorentz_boost(Elab):
    """Relativistic angle map agrees with an explicit four-vector boost."""
    rxn = _pn((14, 6))
    ma, mb, mc, _ = _masses(rxn)
    Q = -2.94
    md = ma + mb - mc - Q
    s = (ma + mb) ** 2 + 2 * mb * Elab
    e_c = (s + mc**2 - md**2) / (2 * np.sqrt(s))
    p_c = np.sqrt(e_c**2 - mc**2)
    p_lab = np.sqrt(Elab * (Elab + 2 * ma))
    beta = p_lab / (Elab + ma + mb)
    gamma = 1 / np.sqrt(1 - beta**2)

    theta_cm = np.linspace(0.0, 180.0, 13)
    t = np.deg2rad(theta_cm)
    pz = gamma * (p_c * np.cos(t) + beta * e_c)
    px = p_c * np.sin(t)
    expected = np.rad2deg(np.arctan2(px, pz))

    k = _k(rxn, Elab)
    _, lab = rxn.dsigma_cm_to_lab(
        np.ones_like(theta_cm), theta_cm, k, Q, relativistic=True
    )
    assert_allclose(lab, expected, atol=1e-10)
    # and the inverse
    xs, cm = rxn.dsigma_lab_to_cm(np.ones_like(lab), lab, k, Q, relativistic=True)
    assert_allclose(cm, theta_cm, atol=1e-9)


@pytest.mark.parametrize("relativistic", [False, True])
@pytest.mark.parametrize("target,Elab,Q", [((12, 6), 14.0, 0.0), *PN_CASES])
def test_integrated_cross_section_is_frame_invariant(target, Elab, Q, relativistic):
    """Integral of dsigma/dOmega over solid angle is the same in both frames."""
    rxn = Reaction(target, (1, 0), process="El") if Q == 0.0 else _pn(target)
    theta_cm = np.linspace(0.0, 180.0, 40001)
    t = np.deg2rad(theta_cm)
    xs_cm = 1.0 + 3.0 * np.cos(t) ** 2 + 2.0 * np.exp(-((t - 0.3) ** 2) / 0.05)
    k = _k(rxn, Elab)

    xs_lab, theta_lab = rxn.dsigma_cm_to_lab(
        xs_cm, theta_cm, k, Q, relativistic=relativistic
    )
    tl = np.deg2rad(theta_lab)
    # rho < 1: theta_lab is monotonic in theta_cm and also spans [0, 180]
    assert np.all(np.diff(tl) > 0)
    sigma_cm = 2 * np.pi * np.trapezoid(xs_cm * np.sin(t), t)
    sigma_lab = 2 * np.pi * np.trapezoid(xs_lab * np.sin(tl), tl)
    assert_allclose(sigma_lab, sigma_cm, rtol=1e-6)

    # lab -> cm recovers the original distribution
    xs_back, cm_back = rxn.dsigma_lab_to_cm(
        xs_lab, theta_lab, k, Q, relativistic=relativistic
    )
    assert_allclose(cm_back, theta_cm, atol=1e-8)
    assert_allclose(xs_back, xs_cm, rtol=1e-10)


def test_regression_n_12C_14MeV_15deg_lab():
    """n + 12C elastic at 14 MeV, 15 deg lab (EXFOR 22075177: 0.662 b/sr lab).

    Non-relativistic kinematics with jitr's AME masses:
    theta_cm = 15 + arcsin(rho sin 15) = 16.2469 deg,
    J = dOmega_lab/dOmega_cm = 0.855587, so dsigma/dOmega_cm = 0.566399 b/sr.
    """
    rxn = Reaction((12, 6), (1, 0), process="El")
    k = rxn.kinematics(14.0)
    xs_cm, theta_cm = rxn.dsigma_lab_to_cm(np.array([0.662]), np.array([15.0]), k)
    J = rxn.jacobian_lab_to_cm(theta_cm, k)
    assert_allclose(theta_cm, [16.246918273670374], rtol=1e-9)
    assert_allclose(J, [0.8555874820845928], rtol=1e-9)
    assert_allclose(xs_cm, [0.5663989131400005], rtol=1e-9)
    assert_allclose(xs_cm, 0.662 * J, rtol=1e-12)

    # independent closed form with rho = m_n / m_12C
    rho = rxn.projectile.m0 / rxn.target.m0
    tc = np.deg2rad(15.0) + np.arcsin(rho * np.sin(np.deg2rad(15.0)))
    J_closed = (1 + rho * np.cos(tc)) / (1 + rho**2 + 2 * rho * np.cos(tc)) ** 1.5
    assert_allclose(J, [J_closed], rtol=1e-12)

    # relativistic kinematics shift this by ~0.2% at 14 MeV
    xs_rel, _ = rxn.dsigma_lab_to_cm(
        np.array([0.662]), np.array([15.0]), k, relativistic=True
    )
    assert abs(xs_rel[0] / xs_cm[0] - 1) < 5e-3


def test_lab_to_cm_double_valued_is_nan_or_raises():
    """rho >= 1: lab -> CM is NaN under the default, ValueError with check."""
    k = _kin_masses(2.0, 1.0)
    xs_cm, cm = dsigma_lab_to_cm([1.0], [10.0], 2.0, 1.0, 2.0, 1.0, k, 0.0)
    assert np.isnan(xs_cm).all() and np.isnan(cm).all()
    assert np.isnan(lab_to_cm_frame([10.0], 2.0, 1.0, 2.0, 1.0, 5.0, 0.0)).all()
    with pytest.raises(ValueError, match="double valued"):
        dsigma_lab_to_cm([1.0], [10.0], 2.0, 1.0, 2.0, 1.0, k, 0.0, check=True)
    with pytest.raises(ValueError, match="double valued"):
        lab_to_cm_frame([10.0], 2.0, 1.0, 2.0, 1.0, 5.0, 0.0, check=True)
    # cm -> lab is fine for rho > 1
    xs_lab, lab = dsigma_cm_to_lab([1.0], [10.0], 2.0, 1.0, 2.0, 1.0, k, 0.0)
    assert np.isfinite(xs_lab).all() and np.isfinite(lab).all()
    assert np.isfinite(cm_to_lab_frame([10.0], 2.0, 1.0, 2.0, 1.0, 5.0, 0.0)).all()


def test_reaction_methods_need_product_and_residual():
    rxn = Reaction((12, 6), (1, 0), process="tot")
    with pytest.raises(ValueError):
        rxn.jacobian_lab_to_cm(np.array([10.0]), rxn.kinematics(14.0))


@pytest.mark.parametrize("target,Elab,Q", [((12, 6), 14.0, 0.0), *PN_CASES])
def test_nonrelativistic_path_depends_only_on_Ecm(target, Elab, Q):
    """Classical and semi-relativistic kinematics at the same Ecm agree exactly."""
    rxn = Reaction(target, (1, 0), process="El") if Q == 0.0 else _pn(target)
    ma, mb, mc, md = _masses(rxn)
    k_cl = classical_kinematics(mb, ma, Elab)
    k_sr = semi_relativistic_kinematics(mb, ma, Elab)
    k_cm = classical_kinematics_cm(mb, ma, k_cl.Ecm)
    assert k_cl.Ecm == k_sr.Ecm
    assert_allclose(k_cm.Ecm, k_cl.Ecm, rtol=1e-15)

    theta = np.linspace(0.0, 180.0, 37)
    xs = 1.0 + np.cos(np.deg2rad(theta)) ** 2
    ref_J = jacobian_lab_to_cm(theta, ma, mb, mc, md, k_cl, Q)
    ref_cm = dsigma_lab_to_cm(xs, theta, ma, mb, mc, md, k_cl, Q)
    ref_lab = dsigma_cm_to_lab(xs, theta, ma, mb, mc, md, k_cl, Q)
    for k in (k_sr, k_cm):
        assert_allclose(
            jacobian_lab_to_cm(theta, ma, mb, mc, md, k, Q), ref_J, rtol=1e-14
        )
        for got, ref in zip(
            dsigma_lab_to_cm(xs, theta, ma, mb, mc, md, k, Q)
            + dsigma_cm_to_lab(xs, theta, ma, mb, mc, md, k, Q),
            ref_cm + ref_lab,
            strict=True,
        ):
            assert_allclose(got, ref, rtol=1e-14)
    # Reaction methods follow the same rule
    assert_allclose(rxn.jacobian_lab_to_cm(theta, k_sr, Q), ref_J, rtol=1e-14)


def test_kinematics_fields_used_by_each_path():
    """Non-relativistic uses only ``Ecm``; relativistic uses only ``Elab``."""
    rxn = _pn((14, 6))
    ma, mb, mc, md = _masses(rxn)
    k = rxn.kinematics(35.0)
    theta = np.linspace(0.0, 180.0, 7)
    bad_elab = ChannelKinematics(k.Elab * 3, k.Ecm, k.mu, k.k, k.eta)
    bad_ecm = ChannelKinematics(k.Elab, k.Ecm * 3, k.mu, k.k, k.eta)
    nr = jacobian_lab_to_cm(theta, ma, mb, mc, md, k, -2.94)
    rel = jacobian_lab_to_cm(theta, ma, mb, mc, md, k, -2.94, relativistic=True)
    assert_allclose(jacobian_lab_to_cm(theta, ma, mb, mc, md, bad_elab, -2.94), nr)
    assert_allclose(
        jacobian_lab_to_cm(theta, ma, mb, mc, md, bad_ecm, -2.94, relativistic=True),
        rel,
    )


# ---------------------------------------------------------------------------
# JAX: autodiff, vectorization over energies, jit, NaN masking
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("relativistic", [False, True])
@pytest.mark.parametrize(
    "target,Elab,Q",
    [((12, 6), 14.0, 0.0), ((12, 6), 200.0, 0.0), *PN_CASES],
)
def test_jacobian_equals_autodiff(target, Elab, Q, relativistic):
    """J equals jax.grad of cos(theta_lab) with respect to cos(theta_cm)."""
    rxn = Reaction(target, (1, 0), process="El") if Q == 0.0 else _pn(target)
    ma, mb, mc, md = _masses(rxn)
    k = _k(rxn, Elab)

    def cos_lab(c):
        theta = jnp.rad2deg(jnp.arccos(c))
        _, lab = dsigma_cm_to_lab(1.0, theta, ma, mb, mc, md, k, Q, relativistic)
        return jnp.cos(jnp.deg2rad(lab))

    c = jnp.cos(jnp.deg2rad(jnp.linspace(5.0, 175.0, 35)))
    J_ad = jax.vmap(jax.grad(cos_lab))(c)
    J = jacobian_lab_to_cm(
        jnp.rad2deg(jnp.arccos(c)), ma, mb, mc, md, k, Q, relativistic
    )
    assert_allclose(J, J_ad, rtol=1e-12)


ELAB_GRID = np.array([10.0, 14.0, 35.0, 65.0])
ANGLES = np.array([0.0, 15.0, 60.0, 120.0, 180.0])


def _all_outputs(rxn, k, Q, relativistic):
    xs = 1.0 + np.cos(np.deg2rad(ANGLES))
    return (
        rxn.jacobian_lab_to_cm(ANGLES, k, Q, relativistic),
        *rxn.dsigma_lab_to_cm(xs, ANGLES, k, Q, relativistic),
        *rxn.dsigma_cm_to_lab(xs, ANGLES, k, Q, relativistic),
        rxn.to_lab_frame(ANGLES, Ecm=k.Ecm, Q=Q),
        rxn.to_cm_frame(ANGLES, Ecm=k.Ecm, Q=Q),
    )


@pytest.mark.parametrize("relativistic", [False, True])
@pytest.mark.parametrize("target,Q", [((12, 6), 0.0), ((14, 6), -2.94)])
def test_broadcast_over_energies_equals_loop(target, Q, relativistic):
    rxn = Reaction(target, (1, 0), process="El") if Q == 0.0 else _pn(target)
    grid = _all_outputs(rxn, rxn.kinematics(ELAB_GRID), Q, relativistic)
    for i, E in enumerate(ELAB_GRID):
        single = _all_outputs(rxn, rxn.kinematics(float(E)), Q, relativistic)
        for got, ref in zip(grid, single, strict=True):
            assert got.shape == (ELAB_GRID.size, ANGLES.size)
            assert_allclose(got[i], ref, rtol=1e-14, atol=1e-12)


@pytest.mark.parametrize("relativistic", [False, True])
def test_output_shapes(relativistic):
    rxn = _pn((14, 6))
    theta = np.linspace(0.0, 170.0, 6)
    theta_2d = theta.reshape(2, 3)
    for E, e_shape in [
        (35.0, ()),
        (np.asarray(35.0), ()),
        (np.array([20.0, 35.0, 50.0]), (3,)),
        (np.array([[20.0, 35.0], [50.0, 65.0]]), (2, 2)),
    ]:
        k = rxn.kinematics(E)
        for th in (theta, theta_2d):
            outputs = (
                rxn.jacobian_lab_to_cm(th, k, -2.94, relativistic),
                *rxn.dsigma_lab_to_cm(1.0, th, k, -2.94, relativistic),
                *rxn.dsigma_cm_to_lab(np.ones(th.shape), th, k, -2.94, relativistic),
                rxn.to_lab_frame(th, Ecm=k.Ecm, Q=-2.94),
                rxn.to_cm_frame(th, Ecm=k.Ecm, Q=-2.94),
            )
            for o in outputs:
                assert o.shape == (*e_shape, *th.shape)
                assert o.dtype == jnp.float64
    # Q can vary with energy and broadcasts with it
    k = rxn.kinematics(np.array([20.0, 35.0]))
    J = rxn.jacobian_lab_to_cm(theta, k, np.array([-2.94, 0.0]))
    assert J.shape == (2, theta.size)
    assert_allclose(J[1], rxn.jacobian_lab_to_cm(theta, rxn.kinematics(35.0), 0.0))


def test_scalar_energy_matches_previous_numpy_results():
    """Scalar energies reproduce the former NumPy implementation."""
    rxn = _pn((14, 6))
    ma, mb, mc, md = _masses(rxn)
    Ecm = rxn.kinematics(35.0).Ecm
    rho = np.sqrt(ma * mc / (mb * md) * Ecm / (Ecm + -2.94))
    th = np.linspace(0.0, 180.0, 19)
    t = np.deg2rad(th)
    lab_np = np.rad2deg(np.arctan2(np.sin(t), rho + np.cos(t)))
    tl = np.deg2rad(th)
    kk = rho * np.cos(tl) + np.sqrt(np.clip(1 - (rho * np.sin(tl)) ** 2, 0, None))
    cm_np = np.rad2deg(np.arctan2(kk * np.sin(tl), kk * np.cos(tl) - rho))
    assert_allclose(cm_to_lab_frame(th, ma, mb, mc, md, Ecm, -2.94), lab_np, atol=1e-12)
    assert_allclose(lab_to_cm_frame(th, ma, mb, mc, md, Ecm, -2.94), cm_np, atol=1e-12)
    assert cm_to_lab_frame(th, ma, mb, mc, md, Ecm, -2.94).shape == th.shape


@pytest.mark.parametrize("relativistic", [False, True])
def test_jit_matches_eager(relativistic):
    rxn = _pn((208, 82))
    ma, mb, mc, md = _masses(rxn)
    k = rxn.kinematics(np.array([30.0, 45.0, 60.0]))
    th = np.linspace(0.0, 180.0, 13)
    xs = 1.0 + np.cos(np.deg2rad(th))
    fns = [
        (jacobian_lab_to_cm, (th, ma, mb, mc, md, k, -18.8)),
        (dsigma_lab_to_cm, (xs, th, ma, mb, mc, md, k, -18.8)),
        (dsigma_cm_to_lab, (xs, th, ma, mb, mc, md, k, -18.8)),
    ]
    for f, args in fns:
        eager = f(*args, relativistic=relativistic)
        jitted = jax.jit(f, static_argnames=("relativistic", "check"))(
            *args, relativistic=relativistic
        )
        for a, b in zip(jax.tree.leaves(eager), jax.tree.leaves(jitted), strict=True):
            assert_allclose(a, b, rtol=1e-14)
    for f in (cm_to_lab_frame, lab_to_cm_frame):
        args = (th, ma, mb, mc, md, k.Ecm, -18.8)
        assert_allclose(jax.jit(f)(*args), f(*args), rtol=1e-14)
    # Reaction methods jit too (relativistic static)
    g = jax.jit(rxn.jacobian_lab_to_cm, static_argnames=("relativistic", "check"))
    assert_allclose(
        g(th, k, -18.8, relativistic=relativistic),
        rxn.jacobian_lab_to_cm(th, k, -18.8, relativistic=relativistic),
        rtol=1e-14,
    )


@pytest.mark.parametrize("relativistic", [False, True])
def test_nan_masking_closed_channels_and_bad_angles(relativistic):
    """Below threshold rows and out-of-range angles are NaN; others are not."""
    rxn = _pn((14, 6))
    ma, mb, mc, md = _masses(rxn)
    Elab = np.array([1.0, 2.0, 10.0, 35.0])  # 14C(p,n)IAS threshold ~3.2 MeV
    k = rxn.kinematics(Elab)
    th = np.array([10.0, 90.0, 170.0])
    closed = np.array([True, True, False, False])
    for out in (
        jacobian_lab_to_cm(th, ma, mb, mc, md, k, -2.94, relativistic),
        *dsigma_lab_to_cm(1.0, th, ma, mb, mc, md, k, -2.94, relativistic),
        *dsigma_cm_to_lab(1.0, th, ma, mb, mc, md, k, -2.94, relativistic),
    ):
        assert np.isnan(out[closed]).all()
        assert np.isfinite(out[~closed]).all()
    # same values as computing the open energies alone
    open_only = jacobian_lab_to_cm(
        th, ma, mb, mc, md, rxn.kinematics(Elab[~closed]), -2.94, relativistic
    )
    assert_allclose(
        jacobian_lab_to_cm(th, ma, mb, mc, md, k, -2.94, relativistic)[~closed],
        open_only,
    )
    # under jit as well
    jitted = jax.jit(jacobian_lab_to_cm, static_argnames=("relativistic", "check"))
    J = jitted(th, ma, mb, mc, md, k, -2.94, relativistic=relativistic)
    assert np.isnan(J[closed]).all() and np.isfinite(J[~closed]).all()
    # angles outside [0, 180] are NaN, valid neighbours are not
    k35 = rxn.kinematics(35.0)
    J = np.asarray(jacobian_lab_to_cm([-5.0, 30.0, 190.0], ma, mb, mc, md, k35, -2.94))
    assert np.isnan(J[[0, 2]]).all() and np.isfinite(J[1])
    lab = cm_to_lab_frame([-5.0, 30.0], ma, mb, mc, md, k35.Ecm, -2.94)
    assert np.isnan(lab[0]) and np.isfinite(lab[1])


@pytest.mark.parametrize("relativistic", [False, True])
def test_check_raises_with_offending_energies(relativistic):
    rxn = _pn((14, 6))
    ma, mb, mc, md = _masses(rxn)
    k = rxn.kinematics(np.array([1.0, 2.0, 10.0, 35.0]))
    with pytest.raises(ValueError, match="closed") as err:
        jacobian_lab_to_cm([30.0], ma, mb, mc, md, k, -2.94, relativistic, check=True)
    label = "Elab" if relativistic else "Ecm"
    assert label in str(err.value)
    bad = k.Elab[:2] if relativistic else k.Ecm[:2]
    for e in np.asarray(bad):
        assert f"{e:.4g}" in str(err.value)
    with pytest.raises(ValueError, match="closed"):
        rxn.dsigma_cm_to_lab([1.0], [30.0], k, -2.94, relativistic, check=True)
    with pytest.raises(ValueError, match="closed"):
        rxn.to_cm_frame([30.0], Ecm=k.Ecm, Q=-2.94, check=True)
    with pytest.raises(ValueError, match=r"\[0, 180\]"):
        jacobian_lab_to_cm(
            [200.0], ma, mb, mc, md, rxn.kinematics(35.0), -2.94, check=True
        )
    # valid inputs pass the check and equal the unchecked result
    k_ok = rxn.kinematics(np.array([10.0, 35.0]))
    assert_allclose(
        jacobian_lab_to_cm([30.0], ma, mb, mc, md, k_ok, -2.94, relativistic, True),
        jacobian_lab_to_cm([30.0], ma, mb, mc, md, k_ok, -2.94, relativistic),
    )
    # check=True cannot run on traced values
    with pytest.raises(ValueError, match="outside jax.jit"):
        jax.jit(jacobian_lab_to_cm, static_argnames=("relativistic", "check"))(
            [30.0], ma, mb, mc, md, k_ok, -2.94, relativistic=relativistic, check=True
        )


def test_frame_transforms_take_ecm_by_keyword_and_default_q():
    """A positional energy (a v3-style Elab) is rejected, and Q defaults to
    the reaction's own."""
    rxn = Reaction(target=(48, 20), projectile=(1, 1), process="El")
    theta = np.array([20.0, 60.0])
    with pytest.raises(TypeError):
        rxn.to_cm_frame(theta, 30.0, 0.0)
    Ecm = rxn.kinematics(30.0).Ecm
    assert_allclose(
        rxn.to_lab_frame(theta, Ecm=Ecm), rxn.to_lab_frame(theta, Ecm=Ecm, Q=rxn.Q)
    )
