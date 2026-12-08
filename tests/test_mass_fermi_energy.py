"""Uncertainties of mass differences (separation and Fermi energies).

The mass of the nucleus itself cancels in a Fermi energy, so only the two outer
masses contribute; the correlation option chooses how their errors combine.
"""

import numpy as np
import pytest

from jitr.utils import mass

BMA = {"model": "BMA"}


def test_mass_difference_uncertainty_models():
    assert mass.mass_difference_uncertainty(3.0, 4.0) == pytest.approx(5.0)
    assert mass.mass_difference_uncertainty(3.0, 5.0, "cumulative") == pytest.approx(
        4.0
    )
    assert mass.mass_difference_uncertainty(5.0, 3.0, "cumulative") == pytest.approx(
        4.0
    )
    assert mass.mass_difference_uncertainty(2.0, 2.0, "cumulative") == 0.0
    assert mass.mass_difference_uncertainty(None, 2.0) is None
    with pytest.raises(ValueError):
        mass.mass_difference_uncertainty(1.0, 2.0, "full")


def test_cumulative_between_full_correlation_and_independence():
    for ua, ub in [(0.1, 7.0), (2.5, 7.1), (5.0, 5.5)]:
        cum = mass.mass_difference_uncertainty(ua, ub, "cumulative")
        assert abs(ua - ub) - 1e-12 <= cum <= np.hypot(ua, ub) + 1e-12


@pytest.mark.parametrize("correlation", mass.MASS_CORRELATIONS)
@pytest.mark.parametrize("A,Z", [(68, 20), (166, 50), (48, 20), (132, 50)])
def test_neutron_fermi_energy_uses_outer_masses_only(A, Z, correlation):
    value, err = mass.neutron_fermi_energy(A, Z, correlation=correlation, **BMA)
    lo, u_lo = mass.mass(A - 1, Z, **BMA)
    hi, u_hi = mass.mass(A + 1, Z, **BMA)
    expected = mass.mass_difference_uncertainty(u_hi, u_lo, correlation)
    assert err == pytest.approx(0.5 * expected, rel=1e-12)
    assert value == pytest.approx(-0.5 * (lo - hi + 2 * mass.MASS_N), abs=1e-9)


@pytest.mark.parametrize("correlation", mass.MASS_CORRELATIONS)
@pytest.mark.parametrize("A,Z", [(36, 20), (100, 50), (48, 20)])
def test_proton_fermi_energy_uses_outer_masses_only(A, Z, correlation):
    value, err = mass.proton_fermi_energy(A, Z, correlation=correlation, **BMA)
    lo, u_lo = mass.mass(A - 1, Z - 1, **BMA)
    hi, u_hi = mass.mass(A + 1, Z + 1, **BMA)
    expected = mass.mass_difference_uncertainty(u_hi, u_lo, correlation)
    assert err == pytest.approx(0.5 * expected, rel=1e-12)
    assert value == pytest.approx(-0.5 * (lo - hi + 2 * mass.MASS_P), abs=1e-9)


def test_central_values_do_not_depend_on_correlation():
    for f in (mass.neutron_fermi_energy, mass.proton_fermi_energy):
        a = f(150, 50, correlation="independent", **BMA)[0]
        b = f(150, 50, correlation="cumulative", **BMA)[0]
        assert a == b


def test_separation_energy_correlation_option():
    s_ind = mass.neutron_separation_energy(160, 50, **BMA)
    s_cum = mass.neutron_separation_energy(160, 50, correlation="cumulative", **BMA)
    assert s_ind[0] == s_cum[0]
    assert s_cum[1] <= s_ind[1]
