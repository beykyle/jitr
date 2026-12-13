"""Low-energy neutron observables: T_l, S_0, S_1 and R' (jitr.xs.strength)."""

import numpy as np
import pytest

import jitr
from jitr import convergence as C
from jitr.optical_potentials import kduq
from jitr.xs import strength as SF

NEUTRON = (1, 0)
E_KEV = np.array([1.0, 10.0, 100.0])


def kd03(r, rxn, kin):
    return kduq.KDUQ(NEUTRON)(r, rxn, kin, *kduq.get_kd03(NEUTRON))


def observables(A, Z, radius_fm=None):
    rx = jitr.reactions.ElasticReaction(target=(A, Z), projectile=NEUTRON)
    kin = rx.kinematics(1e-3 * E_KEV)
    mesh = C.suggest_mesh(A, kin)
    return (
        rx,
        kin,
        mesh,
        SF.low_energy_neutron_observables(rx, kin, kd03, mesh, radius_fm=radius_fm),
    )


def test_penetrability_factors():
    x = np.array([0.1, 1.0, 3.0])
    np.testing.assert_allclose(SF.penetrability_factor(0, x), 1)
    np.testing.assert_allclose(SF.penetrability_factor(1, x), x**2 / (1 + x**2))
    np.testing.assert_allclose(
        SF.penetrability_factor(2, x), x**4 / (9 + 3 * x**2 + x**4)
    )
    with pytest.raises(ValueError):
        SF.penetrability_factor(3, x)


def test_definitions():
    T = np.array([[0.02, 0.003, 1e-5]])
    E, k, a = 1e-3, 0.0069, 7.0
    S = SF.strength_functions(T, np.array([E]), np.array([k]), a)
    assert S[0, 0] == pytest.approx(0.02 / (2 * np.pi * np.sqrt(1e3)))
    ka2 = (k * a) ** 2
    assert S[0, 1] == pytest.approx(
        0.003 / (2 * np.pi * np.sqrt(1e3)) * (1 + ka2) / ka2
    )
    # sigma_SE = 4 pi R'^2: 4 pi (10 fm)^2 = 1256.6 fm^2 = 12566 mb
    assert SF.potential_scattering_radius(12566.37 + 30.0, 30.0) == pytest.approx(10.0)


def test_s_wave_limit_and_radius_parameter():
    A, Z = 208, 82
    rx, kin, mesh, d = observables(A, Z)
    # T_0 grows like sqrt(E) at low energy: S_0 nearly constant over 1-10 keV
    assert d["S"][1, 0] / d["S"][0, 0] == pytest.approx(1, abs=0.03)
    assert np.all(d["T"][:, 0] < 0.2)
    # S_1 with another (the evaluator's) radius: only v_1(ka) changes
    a0, a1 = 1.35 * A ** (1 / 3), 8.0
    d1 = SF.low_energy_neutron_observables(rx, kin, kd03, mesh, radius_fm=a1)
    v = SF.penetrability_factor
    np.testing.assert_allclose(
        d1["S"][:, 1] / d["S"][:, 1], v(1, kin.k * a0) / v(1, kin.k * a1)
    )
    np.testing.assert_allclose(d1["S"][:, 0], d["S"][:, 0])


def test_stable_at_kev_energies():
    """T_l and R' at 1-100 keV are converged on the suggested mesh."""
    A, Z = 90, 40
    rx = jitr.reactions.ElasticReaction(target=(A, Z), projectile=NEUTRON)
    kin = rx.kinematics(1e-3 * E_KEV)

    def obs(s):
        d = SF.low_energy_neutron_observables(rx, kin, kd03, s)
        return {"T0": d["T"][:, 0], "T1": d["T"][:, 1], "Rprime": d["Rprime"]}

    start = C.suggest_mesh(A, kin)
    assert C.max_deviation(obs(start), obs(C.reference_mesh(start))) < 1e-3
    s, report = C.converge(obs, start, rtol=1e-4)
    assert report["reference_deviation"] < 1e-4


def test_protons_rejected():
    rx = jitr.reactions.ElasticReaction(target=(208, 82), projectile=(1, 1))
    kin = rx.kinematics(np.array([10.0]))
    with pytest.raises(ValueError):
        SF.low_energy_neutron_observables(rx, kin, kd03, C.MeshSettings(15, 40, 10))


#: TALYS 2.24 (spr.opt, KD03 global: "localomp n"; inputs "projectile n,
#: element, mass, energy, localomp n, outomp y"), spherical targets: S0 and S1
#: (1e-4, radius 1.35 A^(1/3)) and R' (fm) at 1, 10 and 100 keV. 40Ca with
#: "spherical y": by default TALYS couples its vibrational states and scales d1
#: of W_d by 0.85.
TALYS = {
    (40, 20): [
        (2.4643, 1.8361, 3.307),
        (2.3337, 1.8232, 3.217),
        (1.9664, 1.6919, 2.978),
    ],
    (90, 40): [
        (0.5842, 5.0098, 6.582),
        (0.5769, 5.0822, 6.520),
        (0.5547, 5.3715, 6.279),
    ],
    (120, 50): [
        (0.7559, 2.9792, 5.467),
        (0.7441, 2.9214, 5.414),
        (0.7109, 2.4196, 5.396),
    ],
    (208, 82): [
        (0.7327, 0.5120, 9.952),
        (0.7202, 0.5198, 9.799),
        (0.6766, 0.5827, 8.868),
    ],
}


@pytest.mark.parametrize("target", list(TALYS))
def test_kd03_against_talys(target):
    *_, d = observables(*target)
    ref = np.array(TALYS[target])
    np.testing.assert_allclose(d["S"][:, 0] * 1e4, ref[:, 0], rtol=0.01)
    np.testing.assert_allclose(d["S"][:, 1] * 1e4, ref[:, 1], rtol=0.01)
    np.testing.assert_allclose(d["Rprime"], ref[:, 2], rtol=0.002)


def test_output_goes_through_converge():
    """The output dict is an observables(settings) for converge as is: T has
    the requested lmax, not the mesh's."""
    A, Z = 208, 82
    rx = jitr.reactions.ElasticReaction(target=(A, Z), projectile=NEUTRON)
    kin = rx.kinematics(1e-3 * E_KEV)

    def obs(s):
        return SF.low_energy_neutron_observables(rx, kin, kd03, s)

    s, _ = C.converge(obs, C.suggest_mesh(A, kin), rtol=1e-4)
    assert obs(s)["T"].shape == (E_KEV.size, 3)
    with pytest.raises(ValueError, match="lmax"):
        SF.low_energy_neutron_observables(rx, kin, kd03, C.MeshSettings(15, 40, 1))
