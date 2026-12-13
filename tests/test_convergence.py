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
    # Ay absolute; the angle 13 decades down is left out of dsdo and Ay
    assert C.max_deviation(y, ref) == pytest.approx(0.02)
    assert C.max_deviation(y, ref, dynamic_range=None) == pytest.approx(1.8)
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
    with pytest.raises(RuntimeError):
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
        strict = functools.partial(C.max_deviation, dynamic_range=None)
        ref = observables(C.reference_mesh(s))
        assert strict(observables(s), ref) < rtol
