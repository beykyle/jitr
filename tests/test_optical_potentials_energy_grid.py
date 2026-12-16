"""Built-in optical potentials evaluated over an energy grid equal the stacked
single-energy evaluations, with every term shaped (NE, N). (DOM: in
tests/test_dom_model.py.)"""

import numpy as np
import pytest

from jitr.optical_potentials import chuq, kduq, wlh
from jitr.optical_potentials.omp import LocalOpticalPotential
from jitr.reactions import Reaction

R = np.linspace(0.1, 12.0, 30)
NEUTRON, PROTON = (1, 0), (1, 1)


def check(model, reaction, kinematics, single, params):
    terms = model(R, reaction, kinematics, *params)
    stacked = [model(R, reaction, k, *params) for k in single]
    for t, s in zip(terms, zip(*stacked, strict=True), strict=True):
        assert np.shape(t) == (len(single), R.size)
        np.testing.assert_allclose(t, np.broadcast_to(np.array(s), np.shape(t)))


def grid(reaction, E):
    return reaction.kinematics(np.array(E)), [reaction.kinematics(e) for e in E]


@pytest.mark.parametrize(
    "model, params, projectile, target, E",
    [
        (kduq.KDUQ(NEUTRON), kduq.get_kd03(NEUTRON), NEUTRON, (56, 26), [1, 20, 150]),
        (kduq.KDUQ(PROTON), kduq.get_kd03(PROTON), PROTON, (208, 82), [10, 60]),
        (chuq.CHUQ(), chuq.get_ch89(), PROTON, (90, 40), [12, 40]),
        # the surface term switches off at 40 MeV (n) and 20 MeV (p, A > 100)
        (wlh.WLH(NEUTRON), None, NEUTRON, (90, 40), [20, 39, 41, 80]),
        (wlh.WLH(PROTON), None, PROTON, (208, 82), [15, 19, 21, 60]),
    ],
)
def test_global_potentials_on_an_energy_grid(model, params, projectile, target, E):
    if params is None:
        params = wlh.get_samples(projectile)[0]
    reaction = Reaction(target=target, projectile=projectile, process="El")
    check(model, reaction, *grid(reaction, E), params)


def test_local_potential_and_scalar_energy():
    reaction = Reaction(target=(40, 20), projectile=PROTON, process="El")
    params = [50, 1.2, 0.7, 5, 1.2, 0.7, 4, 0, 1.25, 0.6, 6, 0, 1.0, 0.6, 1.3]
    check(LocalOpticalPotential(), reaction, *grid(reaction, [10, 30]), params)
    terms = kduq.KDUQ(PROTON)(
        R, reaction, reaction.kinematics(20.0), *kduq.get_kd03(PROTON)
    )
    assert all(np.shape(t) == R.shape for t in terms)


# (r + r')/2 on a 4 x 4 grid with 4 energies: an energy axis that broadcast
# against the first grid axis would go unnoticed without the per-energy check
R2 = 0.5 * np.add.outer(np.linspace(0.5, 9, 4), np.linspace(0.5, 9, 4))


@pytest.mark.parametrize(
    "model, params",
    [
        (kduq.KDUQ(NEUTRON), kduq.get_kd03(NEUTRON)),
        (wlh.WLH(NEUTRON), wlh.get_samples(NEUTRON)[0]),
    ],
)
def test_energy_grid_on_a_two_dimensional_radial_grid(model, params):
    reaction = Reaction(target=(90, 40), projectile=NEUTRON, process="El")
    E = [5.0, 20.0, 39.0, 60.0]
    terms = model(R2, reaction, reaction.kinematics(np.array(E)), *params)
    for e, Ee in enumerate(E):
        single = model(R2, reaction, reaction.kinematics(Ee), *params)
        for t, s in zip(terms, single, strict=True):
            assert np.shape(t) == (len(E), *R2.shape)
            np.testing.assert_allclose(t[e], np.broadcast_to(s, R2.shape))


def test_energy_grid_with_jax_kinematics():
    import jax.numpy as jnp

    reaction = Reaction(target=(56, 26), projectile=NEUTRON, process="El")
    E = [5.0, 30.0]
    kin = reaction.kinematics(jnp.array(E))
    params = kduq.get_kd03(NEUTRON)
    terms = kduq.KDUQ(NEUTRON)(R, reaction, kin, *params)
    expected = kduq.KDUQ(NEUTRON)(
        R, reaction, reaction.kinematics(np.array(E)), *params
    )
    for t, s in zip(terms, expected, strict=True):
        np.testing.assert_allclose(np.asarray(t), s)


@pytest.mark.parametrize("E", [20.0, np.array([10.0, 30.0, 50.0])])
def test_wlh_is_differentiable_in_its_parameters(E):
    """The low-energy surface depth (a where on the energy) keeps a traced
    parameter traced, at a scalar energy and on an energy grid."""
    import jax

    model, reaction = (
        wlh.WLH(NEUTRON),
        Reaction(target=(208, 82), projectile=NEUTRON, process="El"),
    )
    params = np.asarray(wlh.get_samples(NEUTRON)[0])
    i = model.params.index("ud0")

    def surface(ud0):
        p = [*params[:i], ud0, *params[i + 1 :]]
        central, _, _ = model(R, reaction, reaction.kinematics(E), *p)
        return jax.numpy.sum(central.imag)

    h = 1e-4
    fd = (surface(params[i] + h) - surface(params[i] - h)) / (2 * h)
    np.testing.assert_allclose(jax.grad(surface)(params[i]), fd, rtol=1e-6)
