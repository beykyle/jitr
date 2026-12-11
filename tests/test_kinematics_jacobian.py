"""Tests for the lab <-> CM solid-angle Jacobian and frame round trips."""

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
    theta_lab = rxn.to_lab_frame(theta_cm, Ecm, Q)
    assert_allclose(rxn.to_cm_frame(theta_lab, Ecm, Q), theta_cm, atol=1e-9)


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
    theta_lab = rxn.to_lab_frame(theta_cm, Ecm, 0.0)
    assert_allclose(rxn.to_cm_frame(theta_lab, Ecm, 0.0), theta_cm, atol=1e-9)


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


def test_lab_to_cm_requires_single_valued_map():
    k = _kin_masses(2.0, 1.0)
    with pytest.raises(ValueError):
        dsigma_lab_to_cm([1.0], [10.0], 2.0, 1.0, 2.0, 1.0, k, 0.0)
    # cm -> lab is fine for rho > 1
    xs_lab, lab = dsigma_cm_to_lab([1.0], [10.0], 2.0, 1.0, 2.0, 1.0, k, 0.0)
    assert np.isfinite(xs_lab).all() and np.isfinite(lab).all()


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


def test_array_valued_kinematics_rejected():
    """ChannelKinematics over an energy grid is not a single frame boost."""
    rxn = Reaction((12, 6), (1, 0), process="El")
    k = rxn.kinematics(np.array([10.0, 14.0]))
    with pytest.raises(ValueError, match="single energy"):
        rxn.jacobian_lab_to_cm(np.array([30.0]), k)
    # a 0-d array is a single energy and is accepted
    k0 = rxn.kinematics(np.asarray(14.0))
    assert_allclose(
        rxn.jacobian_lab_to_cm(np.array([30.0]), k0),
        rxn.jacobian_lab_to_cm(np.array([30.0]), rxn.kinematics(14.0)),
    )
