"""Tests for the lab <-> CM solid-angle Jacobian and frame round trips."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose

from jitr.reactions.reaction import Reaction
from jitr.utils.kinematics import (
    Boost,
    ChannelKinematics,
    classical_kinematics,
    classical_kinematics_cm,
    cm_to_lab_frame,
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


def _rxn(target, Q):
    return Reaction(target, (1, 0), process="El") if Q == 0.0 else _pn(target)


def _masses(rxn):
    return (
        rxn.projectile.m0,
        rxn.target.m0,
        rxn.product.m0,
        rxn.residual.m0,
    )


def _classical(ma, mb, mc, md, Ecm=10.0, Q=0.0):
    return Boost.classical(ma, mb, mc, md, Ecm, Q)


# ---------------------------------------------------------------------------
# Angle maps
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("target,Elab,Q", PN_CASES)
def test_reaction_frame_round_trip_with_Q(target, Elab, Q):
    """cm -> lab -> cm with one boost at one physical energy is the identity."""
    rxn = _pn(target)
    boost = rxn.boost(rxn.kinematics(Elab), Q)
    theta_cm = np.array([0.0, 10.0, 45.0, 90.0, 135.0, 170.0, 180.0])
    assert_allclose(boost.to_cm(boost.to_lab(theta_cm)), theta_cm, atol=1e-9)


@pytest.mark.parametrize("target,Elab,Q", PN_CASES)
def test_v3_functions_match_the_boost(target, Elab, Q):
    """cm_to_lab_frame / lab_to_cm_frame are the classical boost."""
    rxn = _pn(target)
    ma, mb, mc, md = _masses(rxn)
    k = rxn.kinematics(Elab)
    boost = rxn.boost(k, Q)
    theta = np.linspace(0.0, 180.0, 19)
    assert_allclose(
        cm_to_lab_frame(theta, ma, mb, mc, md, k.Ecm, Q), boost.to_lab(theta)
    )
    assert_allclose(
        lab_to_cm_frame(theta, ma, mb, mc, md, k.Ecm, Q), boost.to_cm(theta)
    )
    _, theta_lab = boost.dsigma_to_lab(np.ones_like(theta), theta)
    assert_allclose(boost.to_lab(theta), theta_lab, atol=1e-10)


def test_elastic_round_trip_reaction():
    rxn = Reaction((12, 6), (1, 0), process="El")
    boost = rxn.boost(rxn.kinematics(14.0), 0.0)
    theta_cm = np.linspace(0.0, 180.0, 37)
    assert_allclose(boost.to_cm(boost.to_lab(theta_cm)), theta_cm, atol=1e-9)


@pytest.mark.parametrize("rho_masses", [(1.0, 12.0), (1.0, 2.0), (4.0, 5.0)])
def test_unsorted_angles_round_trip(rho_masses):
    """Frame conversions are elementwise: order and duplicates do not matter."""
    ma, mb = rho_masses
    boost = _classical(ma, mb, ma, mb)
    theta = np.array([170.0, 10.0, 90.0, 45.0, 135.0, 0.0, 180.0, 90.0, 3.0])
    lab = boost.to_lab(theta)
    assert_allclose(boost.to_cm(lab), theta, atol=1e-9)
    # permuting the input permutes the output
    perm = np.argsort(theta)
    assert_allclose(boost.to_lab(theta[perm]), lab[perm])

    theta_lab = np.array([150.0, 5.0, 60.0, 179.0, 30.0])
    cm = boost.to_cm(theta_lab)
    assert np.all(cm >= theta_lab)
    assert_allclose(boost.to_lab(cm), theta_lab, atol=1e-9)


# ---------------------------------------------------------------------------
# Jacobian
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mb", [2.0, 12.0, 208.0])
def test_jacobian_elastic_analytic_limits(mb):
    """Elastic, rho = ma/mb: J(0) = 1/(1+rho)^2, J(90) = 1/(1+rho^2)^(3/2) ... ."""
    ma = 1.0
    rho = ma / mb
    J = _classical(ma, mb, ma, mb).jacobian([0.0, 90.0, 180.0])
    assert_allclose(
        J,
        [1 / (1 + rho) ** 2, 1 / (1 + rho**2) ** 1.5, 1 / (1 - rho) ** 2],
        rtol=1e-12,
    )
    # heavy target limit: J -> 1
    assert_allclose(_classical(1.0, 1e9, 1.0, 1e9).jacobian([30.0]), 1.0)


@pytest.mark.parametrize("relativistic", [False, True])
@pytest.mark.parametrize(
    "target,Elab,Q",
    [((12, 6), 14.0, 0.0), ((12, 6), 200.0, 0.0), *PN_CASES],
)
def test_jacobian_finite_difference(target, Elab, Q, relativistic):
    """J equals d cos(theta_lab) / d cos(theta_cm) of the angle map."""
    rxn = _rxn(target, Q)
    boost = rxn.boost(rxn.kinematics(Elab), Q, relativistic)
    theta_cm = np.linspace(5.0, 175.0, 35)
    h = 1e-4

    def cos_lab(t):
        return np.cos(np.deg2rad(boost.to_lab(t)))

    fd = (cos_lab(theta_cm + h) - cos_lab(theta_cm - h)) / (
        np.cos(np.deg2rad(theta_cm + h)) - np.cos(np.deg2rad(theta_cm - h))
    )
    assert_allclose(boost.jacobian(theta_cm), fd, rtol=1e-6)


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

    boost = rxn.boost(rxn.kinematics(Elab), Q, relativistic=True)
    _, lab = boost.dsigma_to_lab(np.ones_like(theta_cm), theta_cm)
    assert_allclose(lab, expected, atol=1e-10)
    # and the inverse
    _, cm = boost.dsigma_to_cm(np.ones_like(lab), lab)
    assert_allclose(cm, theta_cm, atol=1e-9)


@pytest.mark.parametrize("relativistic", [False, True])
@pytest.mark.parametrize("target,Elab,Q", [((12, 6), 14.0, 0.0), *PN_CASES])
def test_integrated_cross_section_is_frame_invariant(target, Elab, Q, relativistic):
    """Integral of dsigma/dOmega over solid angle is the same in both frames."""
    rxn = _rxn(target, Q)
    theta_cm = np.linspace(0.0, 180.0, 40001)
    t = np.deg2rad(theta_cm)
    xs_cm = 1.0 + 3.0 * np.cos(t) ** 2 + 2.0 * np.exp(-((t - 0.3) ** 2) / 0.05)
    boost = rxn.boost(rxn.kinematics(Elab), Q, relativistic)

    xs_lab, theta_lab = boost.dsigma_to_lab(xs_cm, theta_cm)
    tl = np.deg2rad(theta_lab)
    # rho < 1: theta_lab is monotonic in theta_cm and also spans [0, 180]
    assert np.all(np.diff(tl) > 0)
    sigma_cm = 2 * np.pi * np.trapezoid(xs_cm * np.sin(t), t)
    sigma_lab = 2 * np.pi * np.trapezoid(xs_lab * np.sin(tl), tl)
    assert_allclose(sigma_lab, sigma_cm, rtol=1e-6)

    # lab -> cm recovers the original distribution
    xs_back, cm_back = boost.dsigma_to_cm(xs_lab, theta_lab)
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
    boost = rxn.boost(k)
    xs_cm, theta_cm = boost.dsigma_to_cm(np.array([0.662]), np.array([15.0]))
    J = boost.jacobian(theta_cm)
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
    xs_rel, _ = rxn.boost(k, relativistic=True).dsigma_to_cm(
        np.array([0.662]), np.array([15.0])
    )
    assert abs(xs_rel[0] / xs_cm[0] - 1) < 5e-3


def test_lab_to_cm_double_valued_is_nan_or_raises():
    """rho >= 1: lab -> CM is NaN, and check(lab_to_cm=True) raises."""
    boost = _classical(2.0, 1.0, 2.0, 1.0)
    xs_cm, cm = boost.dsigma_to_cm([1.0], [10.0])
    assert np.isnan(xs_cm).all() and np.isnan(cm).all()
    assert np.isnan(lab_to_cm_frame([10.0], 2.0, 1.0, 2.0, 1.0, 5.0, 0.0)).all()
    with pytest.raises(ValueError, match="double valued"):
        boost.check(lab_to_cm=True)
    # cm -> lab is fine for rho > 1
    assert boost.check() is boost
    xs_lab, lab = boost.dsigma_to_lab([1.0], [10.0])
    assert np.isfinite(xs_lab).all() and np.isfinite(lab).all()
    assert np.isfinite(cm_to_lab_frame([10.0], 2.0, 1.0, 2.0, 1.0, 5.0, 0.0)).all()


def test_boost_needs_product_and_residual():
    rxn = Reaction((12, 6), (1, 0), process="tot")
    with pytest.raises(ValueError, match="product and residual"):
        rxn.boost(rxn.kinematics(14.0))


def test_boost_defaults_to_the_reaction_Q():
    rxn = _pn((48, 20))
    k = rxn.kinematics(30.0)
    theta = np.array([20.0, 60.0])
    assert_allclose(rxn.boost(k).to_lab(theta), rxn.boost(k, rxn.Q).to_lab(theta))


@pytest.mark.parametrize("target,Elab,Q", [((12, 6), 14.0, 0.0), *PN_CASES])
def test_nonrelativistic_path_depends_only_on_Ecm(target, Elab, Q):
    """Classical and semi-relativistic kinematics at the same Ecm agree exactly."""
    rxn = _rxn(target, Q)
    ma, mb, _, _ = _masses(rxn)
    k_cl = classical_kinematics(mb, ma, Elab)
    k_sr = semi_relativistic_kinematics(mb, ma, Elab)
    k_cm = classical_kinematics_cm(mb, ma, k_cl.Ecm)
    assert k_cl.Ecm == k_sr.Ecm
    assert_allclose(k_cm.Ecm, k_cl.Ecm, rtol=1e-15)

    theta = np.linspace(0.0, 180.0, 37)
    xs = 1.0 + np.cos(np.deg2rad(theta)) ** 2

    def outputs(k):
        boost = rxn.boost(k, Q)
        return (
            boost.jacobian(theta),
            *boost.dsigma_to_cm(xs, theta),
            *boost.dsigma_to_lab(xs, theta),
        )

    for k in (k_sr, k_cm):
        for got, ref in zip(outputs(k), outputs(k_cl), strict=True):
            assert_allclose(got, ref, rtol=1e-14)


def test_kinematics_fields_used_by_each_path():
    """Non-relativistic uses only ``Ecm``; relativistic uses only ``Elab``."""
    rxn = _pn((14, 6))
    k = rxn.kinematics(35.0)
    theta = np.linspace(0.0, 180.0, 7)
    bad_elab = ChannelKinematics(k.Elab * 3, k.Ecm, k.mu, k.k, k.eta)
    bad_ecm = ChannelKinematics(k.Elab, k.Ecm * 3, k.mu, k.k, k.eta)
    nr = rxn.boost(k, -2.94).jacobian(theta)
    rel = rxn.boost(k, -2.94, relativistic=True).jacobian(theta)
    assert_allclose(rxn.boost(bad_elab, -2.94).jacobian(theta), nr)
    assert_allclose(rxn.boost(bad_ecm, -2.94, relativistic=True).jacobian(theta), rel)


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
    rxn = _rxn(target, Q)
    boost = rxn.boost(rxn.kinematics(Elab), Q, relativistic)

    def cos_lab(c):
        return jnp.cos(jnp.deg2rad(boost.to_lab(jnp.rad2deg(jnp.arccos(c)))))

    c = jnp.cos(jnp.deg2rad(jnp.linspace(5.0, 175.0, 35)))
    J_ad = jax.vmap(jax.grad(cos_lab))(c)
    J = boost.jacobian(jnp.rad2deg(jnp.arccos(c)))
    assert_allclose(J, J_ad, rtol=1e-12)


ELAB_GRID = np.array([10.0, 14.0, 35.0, 65.0])
ANGLES = np.array([0.0, 15.0, 60.0, 120.0, 180.0])


def _all_outputs(boost, angles=ANGLES, xs=None):
    xs = 1.0 + np.cos(np.deg2rad(angles)) if xs is None else xs
    return (
        boost.jacobian(angles),
        *boost.dsigma_to_cm(xs, angles),
        *boost.dsigma_to_lab(xs, angles),
        boost.to_lab(angles),
        boost.to_cm(angles),
    )


@pytest.mark.parametrize("relativistic", [False, True])
@pytest.mark.parametrize("target,Q", [((12, 6), 0.0), ((14, 6), -2.94)])
def test_broadcast_over_energies_equals_loop(target, Q, relativistic):
    rxn = _rxn(target, Q)
    grid = _all_outputs(rxn.boost(rxn.kinematics(ELAB_GRID), Q, relativistic))
    for i, E in enumerate(ELAB_GRID):
        single = _all_outputs(rxn.boost(rxn.kinematics(float(E)), Q, relativistic))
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
        boost = rxn.boost(rxn.kinematics(E), -2.94, relativistic)
        for th in (theta, theta_2d):
            for o in _all_outputs(boost, th, np.ones(th.shape)):
                assert o.shape == (*e_shape, *th.shape)
                assert o.dtype == jnp.float64
    # Q can vary with energy and broadcasts with it
    J = rxn.boost(rxn.kinematics(np.array([20.0, 35.0])), np.array([-2.94, 0.0]))
    J = J.jacobian(theta)
    assert J.shape == (2, theta.size)
    assert_allclose(J[1], rxn.boost(rxn.kinematics(35.0), 0.0).jacobian(theta))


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
    k = rxn.kinematics(np.array([30.0, 45.0, 60.0]))
    th = np.linspace(0.0, 180.0, 13)

    # the boost is a pytree: jit its methods, or the whole computation
    boost = rxn.boost(k, -18.8, relativistic)
    for name in ("to_lab", "to_cm", "jacobian"):
        method = getattr(Boost, name)
        assert_allclose(jax.jit(method)(boost, th), method(boost, th), rtol=1e-14)

    def all_outputs(k, Q):
        return _all_outputs(rxn.boost(k, Q, relativistic), th)

    eager = all_outputs(k, -18.8)
    jitted = jax.jit(all_outputs)(k, -18.8)
    for a, b in zip(eager, jitted, strict=True):
        assert_allclose(a, b, rtol=1e-13)


@pytest.mark.parametrize("relativistic", [False, True])
def test_nan_masking_closed_channels_and_bad_angles(relativistic):
    """Below threshold rows and out-of-range angles are NaN; others are not."""
    rxn = _pn((14, 6))
    Elab = np.array([1.0, 2.0, 10.0, 35.0])  # 14C(p,n)IAS threshold ~3.2 MeV
    th = np.array([10.0, 90.0, 170.0])
    closed = np.array([True, True, False, False])
    boost = rxn.boost(rxn.kinematics(Elab), -2.94, relativistic)
    for out in (
        boost.jacobian(th),
        *boost.dsigma_to_cm(1.0, th),
        *boost.dsigma_to_lab(1.0, th),
    ):
        assert np.isnan(out[closed]).all()
        assert np.isfinite(out[~closed]).all()
    # same values as computing the open energies alone
    open_only = rxn.boost(rxn.kinematics(Elab[~closed]), -2.94, relativistic)
    assert_allclose(boost.jacobian(th)[~closed], open_only.jacobian(th))
    # under jit as well
    J = jax.jit(Boost.jacobian)(boost, th)
    assert np.isnan(J[closed]).all() and np.isfinite(J[~closed]).all()
    # angles outside [0, 180] are NaN, valid neighbours are not
    boost35 = rxn.boost(rxn.kinematics(35.0), -2.94, relativistic)
    J = np.asarray(boost35.jacobian([-5.0, 30.0, 190.0]))
    assert np.isnan(J[[0, 2]]).all() and np.isfinite(J[1])
    lab = np.asarray(boost35.to_lab([-5.0, 30.0]))
    assert np.isnan(lab[0]) and np.isfinite(lab[1])


@pytest.mark.parametrize("relativistic", [False, True])
def test_check_raises_naming_closed_energies(relativistic):
    rxn = _pn((14, 6))
    boost = rxn.boost(
        rxn.kinematics(np.array([1.0, 2.0, 10.0, 35.0])), -2.94, relativistic
    )
    with pytest.raises(ValueError, match=r"closed .* index \[0 1\]"):
        boost.check()
    # open channels pass, and check returns the boost for chaining
    ok = rxn.boost(rxn.kinematics(np.array([10.0, 35.0])), -2.94, relativistic)
    assert_allclose(ok.check().jacobian([30.0]), ok.jacobian([30.0]))
