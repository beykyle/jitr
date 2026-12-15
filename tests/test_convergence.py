"""Mesh suggestion and convergence checks (jitr.convergence)."""

import functools

import numpy as np
import pytest

import jitr
from jitr import convergence as C
from jitr.optical_potentials import kduq


def test_settings_round_trip():
    s = C.MeshSettings(16.5, 40, 12)
    assert C.MeshSettings.from_json(s.to_json()) == s
    assert C.MeshSettings.from_dict(s.to_dict()) == s


def test_suggest_mesh_low_and_high_energy():
    rx = jitr.reactions.ElasticReaction(target=(208, 82), projectile=(1, 0))
    kev = C.suggest_mesh(208, rx.kinematics(np.array([1e-3, 1e-2])))
    high = C.suggest_mesh(208, rx.kinematics(300.0))
    # the radius does not grow with the wavelength at keV energies
    assert kev.radius_fm == high.radius_fm == pytest.approx(1.2 * 208 ** (1 / 3) + 9)
    # the basis resolves the interior (k_in ~ 1.55 fm^-1 in a 50 MeV well), not k
    assert kev.nbasis >= 4 * 1.5 * kev.radius_fm / np.pi
    assert high.nbasis > kev.nbasis and high.lmax > kev.lmax


def test_max_deviation():
    ref = {"dsdo": np.array([[1e4, 1.0, 1e-9]]), "Ay": np.array([[0.0, 0.5, 0.9]])}
    y = {"dsdo": np.array([[1e4, 1.01, 2e-9]]), "Ay": np.array([[0.02, 0.5, -0.9]])}
    # Ay absolute; dsdo below its floor (1e-6 mb/sr) compared against the
    # floor, and Ay not compared there
    assert C.max_deviation(y, ref) == pytest.approx(0.02)
    assert C.max_deviation(y, ref, floors={}) == pytest.approx(1.8)
    # a reaction cross section below the floor is compared absolutely
    assert C.max_deviation({"rxn": np.array([2e-9])}, {"rxn": np.array([1e-9])}) < 1e-5
    assert C.max_deviation({"t": np.array([np.nan])}, {"t": np.array([1.0])}) == np.inf


def test_converge_on_a_model_problem():
    """Errors decaying on each axis: converge stops once every refinement
    changes the result by less than rtol."""

    def observables(s):
        # exponential, as Lagrange-mesh errors
        err = np.exp(-s.nbasis / 4) + np.exp(-s.radius_fm) + np.exp(-s.lmax)
        return {"x": np.array([1.0 + err])}

    s, report = C.converge(observables, C.MeshSettings(5.0, 10, 5), rtol=1e-4)
    assert report["reference_deviation"] < 1e-4
    x = observables(s)["x"][0]
    assert x - 1 < 1e-4
    assert len(report["history"]) > 1
    with pytest.raises(C.ConvergenceError):
        C.converge(observables, C.MeshSettings(5.0, 10, 5), rtol=1e-12, max_steps=2)


CASES = [
    ((1, 0), [1e-3, 1e-2, 0.1]),
    ((1, 0), [1.0, 10.0]),
    ((1, 0), [300.0]),
    ((1, 1), [30.0]),
]


@pytest.mark.parametrize("projectile,energies", CASES)
def test_kd03_208pb_converges(projectile, energies):
    rx = jitr.reactions.ElasticReaction(target=(208, 82), projectile=projectile)
    kin = rx.kinematics(np.array(energies))
    model, theta = kduq.KDUQ(projectile), kduq.get_kd03(projectile)
    observables = C.elastic_observables(
        rx,
        kin,
        lambda r, rxn, k: model(r, rxn, k, *theta),
        angles=np.deg2rad(np.linspace(5, 175, 35)),
    )
    rtol = 1e-3
    s, report = C.converge(observables, C.suggest_mesh(208, kin), rtol=rtol)
    assert report["reference_deviation"] < rtol
    # pure relative deviations at every angle are a stricter metric; the
    # converged mesh still meets it at low energy
    if max(energies) <= 10:
        strict = functools.partial(C.max_deviation, floors={})
        ref = observables(C.reference_mesh(s))
        assert strict(observables(s), ref) < rtol


def test_reference_check_is_enforced():
    """A contribution that only the reference mesh reaches (here above
    lmax + 5) fails the reference check: converge raises, naming the axis and
    the observable."""

    def observables(s):
        return {"x": np.array([1.0 + 0.01 * (s.lmax >= 20)])}

    with pytest.raises(C.ConvergenceError, match="lmax") as err:
        C.converge(observables, C.MeshSettings(10.0, 20, 10), rtol=1e-3)
    assert "'x'" in str(err.value)
    assert err.value.report["reference_deviation"] == pytest.approx(0.01 / 1.01)


def test_angle_floor_is_per_angle():
    """Angles are judged by their own cross section (a floor in mb/sr), not
    against the largest one in the grid: a Coulomb forward peak does not hide
    the backward angles, and only dsdo and Ay are affected."""
    ref = {"dsdo": np.array([[4.7e7, 1e-3, 1e-12]]), "Ay": np.array([[0, 0.5, 0.9]])}
    y = {"dsdo": np.array([[4.7e7, 1.01e-3, 2e-12]]), "Ay": np.array([[0, 0.5, -0.9]])}
    # dsdo at 1e-3 mb/sr is checked; Ay where dsdo is below the floor is not
    assert C.max_deviation(y, ref) == pytest.approx(0.01)
    # other observables of the same shape are never masked
    T = {"T": np.array([[1.0, 1.0, 1.0]])}
    assert C.max_deviation(y | {"T": np.array([[1.0, 1.0, 2.0]])}, ref | T) == 1.0


def test_settings_types():
    s = C.MeshSettings(np.float64(16.1), np.int64(32), np.int32(7))
    assert C.MeshSettings.from_json(s.to_json()) == s
    with pytest.raises(ValueError):
        C.MeshSettings(16.0, 32.7, 7)


def test_coulomb_peak_does_not_change_the_mesh():
    """p + 208Pb at 200 MeV: the same mesh with and without 1 deg in the grid
    (4.7e7 mb/sr), and the backward angles (43-180 deg) are compared."""
    rx = jitr.reactions.ElasticReaction(target=(208, 82), projectile=(1, 1))
    kin = rx.kinematics(np.array([200.0]))
    model, theta = kduq.KDUQ((1, 1)), kduq.get_kd03((1, 1))
    angles = np.array([10, 20, 30, 43, 60, 90, 120, 150, 180.0])
    settings = []
    for grid in (angles, np.concatenate([[1.0], angles])):
        obs = C.elastic_observables(
            rx, kin, lambda r, rxn, k: model(r, rxn, k, *theta), np.deg2rad(grid)
        )
        s, _ = C.converge(obs, C.suggest_mesh(208, kin), rtol=1e-3)
        settings.append(s)
        ref = obs(C.reference_mesh(s))
        # backward angles are compared: a 1 % change of dsdo above the floor
        # (1e-2 mb/sr at 60 deg), a change of 1 % of the floor below it
        # (1e-7 mb/sr at 150 deg)
        y = {k: v.copy() for k, v in ref.items()}
        y["dsdo"][0, grid == 60] *= 1.01
        assert C.max_deviation(y, ref) == pytest.approx(0.01)
        y = {k: v.copy() for k, v in ref.items()}
        y["dsdo"][0, grid == 150] += 0.01 * C.FLOORS["dsdo"]
        assert C.max_deviation(y, ref) == pytest.approx(0.01)
    assert settings[0] == settings[1]
