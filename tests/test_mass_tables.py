"""AME2020 with its estimates, two-nucleon separation energies, drip lines and
the Fermi-energy sampler."""

import numpy as np
import pytest

from jitr.utils import mass


def test_ame2020_measured_and_estimated():
    # 132Sn is measured: both columns agree, with the AME2020 uncertainty (keV -> MeV)
    assert mass.mass_excess(132, 50) == pytest.approx((-76.546554, 0.001976))
    assert mass.mass_excess(132, 50, model="ame2020_est") == mass.mass_excess(132, 50)
    assert not mass.is_estimated(132, 50)
    # 60Ca is an AME2020 '#' estimate: absent from "ame2020", kept in "ame2020_est"
    assert np.isnan(mass.mass_excess(60, 20)[0])
    assert mass.mass_excess(60, 20, model="ame2020_est") == pytest.approx((11.0, 0.7))
    assert mass.is_estimated(60, 20)
    assert not mass.is_estimated(400, 120)  # not in AME2020


def test_ame2020_table_counts():
    t = mass.read_ame2020()
    assert len(t) == 3558
    assert t["ame2020_estimated"].sum() == 1008
    assert t["ame2020"].notna().sum() == 2550


def test_two_nucleon_separation_energies():
    # 48Ca, AME2020: S_2n = ME(46Ca) + 2 ME(n) - ME(48Ca) = 17.2275 MeV (jitr's
    # nucleon masses differ from AME2020's by < 1 keV each)
    s2n, u = mass.two_neutron_separation_energy(48, 20)
    assert s2n == pytest.approx(17.2279, abs=1e-3)
    assert u == pytest.approx(np.hypot(0.002234, 0.000018), rel=1e-9)
    s2p, _ = mass.two_proton_separation_energy(48, 20)
    s1 = mass.proton_separation_energy(48, 20)[0]
    s2 = mass.proton_separation_energy(47, 19)[0]
    assert s2p == pytest.approx(s1 + s2, abs=1e-9)


def test_bound_and_drip_lines():
    # HFB-24; is_bound as ELM's nuclides.is_bound (which agrees on all 5097
    # HFB-24 nuclides, Z 8-89). The drip lines include odd A (99Sn), unlike
    # ELM's even-A two-nucleon drip lines (100, 176) for Sn.
    assert mass.is_bound(48, 20)
    assert not mass.is_bound(80, 20)
    assert mass.drip_lines(20) == (36, 68)
    assert mass.drip_lines(50) == (99, 176)
    assert mass.drip_lines(82) == (180, 266)


@pytest.mark.parametrize("correlation", mass.MASS_CORRELATIONS)
def test_sample_fermi_energies(correlation):
    n = 200_000
    en, ep = mass.sample_fermi_energies(68, 20, n, correlation=correlation, seed=3)
    for f, s in ((mass.neutron_fermi_energy, en), (mass.proton_fermi_energy, ep)):
        mean, sd = f(68, 20, correlation=correlation, model="BMA")
        assert s.shape == (n,)
        assert np.mean(s) == pytest.approx(mean, abs=5 * sd / np.sqrt(n))
        assert np.std(s) == pytest.approx(sd, rel=0.01)
    assert abs(np.corrcoef(en, ep)[0, 1]) < 0.01
    again = mass.sample_fermi_energies(68, 20, n, correlation=correlation, seed=3)
    np.testing.assert_array_equal(again[0], en)


def test_sample_fermi_energies_needs_uncertainties():
    with pytest.raises(ValueError):
        mass.sample_fermi_energies(208, 82, 10, model="HFB24")


@pytest.mark.parametrize("Z", [9, 20, 21, 50, 82])
def test_drip_lines_use_is_bound(Z):
    """One criterion: the drip lines are the lightest and heaviest bound
    isotopes, and no isotope outside them is bound."""
    lo, hi = mass.drip_lines(Z)
    assert mass.is_bound(lo, Z) and mass.is_bound(hi, Z)
    outside = [*range(max(Z, 1), lo), *range(hi + 1, hi + 40)]
    assert not any(mass.is_bound(a, Z) for a in outside)
