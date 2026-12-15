"""Reference-model helpers: KDUQ/CHUQ model errors, KDUQ with Fermi energies
from masses, the JLMB optical model and the inverse-kinematics energy."""

import numpy as np
import pytest

import jitr
from jitr.folding import JLMB
from jitr.optical_potentials import chuq, kduq
from jitr.utils import kinematics, mass
from jitr.utils.constants import AMU, MASS_P

NEUTRON, PROTON = (1, 0), (1, 1)


@pytest.mark.parametrize("posterior", ["federal", "democratic"])
def test_kduq_model_errors(posterior):
    errors = kduq.get_model_errors(posterior)
    assert set(errors) == {"ECS_n", "ECS_p", "APower_n", "APower_p", "TCS_n", "RCS_p"}
    assert all(v.shape == (kduq.NUM_POSTERIOR_SAMPLES,) for v in errors.values())
    if posterior == "federal":
        assert errors["ECS_n"][0] == pytest.approx(0.313877)
        assert errors["TCS_n"][0] == pytest.approx(0.0413295)


def test_chuq_model_errors():
    errors = chuq.get_model_errors()
    assert set(errors) == {"ECS_n", "ECS_p", "APower_n", "APower_p"}
    assert errors["ECS_p"].shape == (chuq.NUM_POSTERIOR_SAMPLES,)
    assert errors["ECS_p"][0] == pytest.approx(0.338016)
    with pytest.raises(ValueError):
        chuq.get_model_errors("unknown")


@pytest.mark.parametrize("projectile", [NEUTRON, PROTON])
def test_kduq_fermi_energy_from_masses(projectile):
    A, Z = 120, 50
    reaction = jitr.reactions.ElasticReaction(target=(A, Z), projectile=projectile)
    kin = reaction.kinematics(np.array([5.0, 30.0]))
    r = np.linspace(0.1, 12, 50)
    theta = kduq.get_kd03(projectile)
    fermi = (
        mass.neutron_fermi_energy if projectile == NEUTRON else mass.proton_fermi_energy
    )
    E_F = fermi(A, Z, model="ame2020")[0]  # 120Sn and its neighbours are measured
    assert kduq.fermi_energy_from_masses(projectile, A, Z) == pytest.approx(E_F)
    by_masses = kduq.KDUQ(projectile, fermi="masses").evaluate(r, reaction, kin, *theta)
    by_hand = kduq.KDUQ(projectile).evaluate(r, reaction, kin, E_F, 0.0, *theta[2:])
    for a, b in zip(by_masses, by_hand, strict=True):
        np.testing.assert_array_equal(a, b)
    # the default is unchanged: KD's global E_F(A) differs from the mass value
    kd = kduq.KDUQ(projectile).evaluate(r, reaction, kin, *theta)
    assert not np.allclose(kd[0], by_masses[0])
    with pytest.raises(ValueError):
        kduq.KDUQ(projectile, fermi="table")


@pytest.mark.parametrize("projectile", [NEUTRON, PROTON])
def test_kduq_fermi_energy_falls_back_to_bma(projectile):
    """AME2020 where it has the masses, else BMA (no mixing of models)."""
    fermi = (
        mass.neutron_fermi_energy if projectile == NEUTRON else mass.proton_fermi_energy
    )
    measured = fermi(208, 82, model="ame2020")[0]
    assert kduq.fermi_energy_from_masses(projectile, 208, 82) == measured
    assert measured != fermi(208, 82, model="BMA")[0]
    # 60Ca: the masses of 59Ca and 61Ca (n) or 59K and 61Sc (p) are not measured
    assert np.isnan(fermi(60, 20, model="ame2020")[0])
    assert (
        kduq.fermi_energy_from_masses(projectile, 60, 20)
        == fermi(60, 20, model="BMA")[0]
    )
    with pytest.raises(ValueError):
        kduq.fermi_energy_from_masses(projectile, 400, 120)


@pytest.mark.parametrize("projectile", [NEUTRON, PROTON])
def test_jlmb_sign_convention(projectile):
    """The JLMB central potential is attractive and absorptive (both parts
    negative) inside the nucleus, as KDUQ's, and its spin-orbit term has KDUQ's
    sign at the surface."""
    target = (208, 82)
    reaction = jitr.reactions.ElasticReaction(target=target, projectile=projectile)
    kin = reaction.kinematics(20.0)
    r = np.linspace(0.05, 15, 300)
    central, spin_orbit, coulomb = JLMB(projectile).evaluate(r, reaction, kin)
    kd_central, kd_spin_orbit, _ = kduq.KDUQ(projectile).evaluate(
        r, reaction, kin, *kduq.get_kd03(projectile)
    )
    inside = r < 5
    assert np.all(central.real[inside] < 0) and np.all(central.imag[inside] < 0)
    assert np.all(np.sign(central.real[inside]) == np.sign(kd_central.real[inside]))
    assert np.all(np.sign(central.imag[inside]) == np.sign(kd_central.imag[inside]))
    surface = np.abs(r - 7.0) < 0.5
    assert np.all(spin_orbit.real[surface] < 0)
    assert np.all(
        np.sign(spin_orbit.real[surface]) == np.sign(kd_spin_orbit.real[surface])
    )
    # a realistic depth at 20 MeV
    assert -65 < central.real[0] < -35
    if projectile == PROTON:
        # Coulomb of the folded charge: Z e^2 / r outside the nucleus
        far = r > 12
        np.testing.assert_allclose(coulomb[far], 82 * 1.439964 / r[far], rtol=2e-3)
    else:
        assert np.all(coulomb == 0)


def test_jlmb_energy_grid_and_density_fallback():
    reaction = jitr.reactions.ElasticReaction(target=(12, 6), projectile=NEUTRON)
    model = JLMB(NEUTRON)
    assert model.density_model(12, 6) == "d1m"  # BSkG3 has no 12C
    assert model.density_model(208, 82) == "bskg3"
    r = np.linspace(0.1, 10, 40)
    energies = np.array([10.0, 40.0])
    terms = model.evaluate(r, reaction, reaction.kinematics(energies))
    assert all(np.shape(t) == (2, 40) for t in terms)
    single = model.evaluate(r, reaction, reaction.kinematics(40.0))
    for a, b in zip(terms, single, strict=True):
        np.testing.assert_allclose(a[1], b)


def test_inverse_kinematics_energy():
    # equal Lorentz factors: (gamma - 1) m_p = (A E/u) / (A amu) m_p
    assert kinematics.inverse_kinematics_energy(100.0, 132) == pytest.approx(
        100.0 * MASS_P / AMU
    )
    E = kinematics.inverse_kinematics_energy(np.array([50.0, 200.0]), 48, 48 * 930.0)
    np.testing.assert_allclose(E, np.array([50.0, 200.0]) * 48 / (48 * 930.0) * MASS_P)


def test_fermi_energy_projectile_forms():
    E_F = kduq.fermi_energy_from_masses((1, 0), 120, 50)
    assert kduq.fermi_energy_from_masses([1, 0], 120, 50) == E_F
    assert kduq.fermi_energy_from_masses(np.array([1, 0]), 120, 50) == E_F
    with pytest.raises(ValueError):
        kduq.fermi_energy_from_masses((2, 1), 120, 50)


def test_inverse_kinematics_one_convention():
    """Energy per nucleon, T / A_beam, with or without the beam mass: the
    default mass A_beam u gives the same as passing it."""
    E = np.array([50.0, 200.0])
    np.testing.assert_allclose(
        kinematics.inverse_kinematics_energy(E, 48, beam_mass=48 * AMU),
        kinematics.inverse_kinematics_energy(E, 48),
    )
    # 48Ca at 100 MeV/nucleon: T = 4800 MeV on its mass, gamma - 1 = T / M
    M = 44657.3  # 48Ca nuclear mass (MeV)
    E_p = kinematics.inverse_kinematics_energy(100.0, 48, beam_mass=M)
    assert E_p == pytest.approx(4800.0 / M * MASS_P)
    with pytest.raises(TypeError):
        kinematics.inverse_kinematics_energy(E_per_u=100.0, A_beam=48)
