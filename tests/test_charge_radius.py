"""Charge radii: the IAEA compilation and the density-model formula."""

import numpy as np
import pytest

from jitr.utils import density


def test_iaea_values():
    assert density.charge_radius(208, 82) == pytest.approx((5.5012, 0.0013))
    assert density.charge_radius(40, 20) == pytest.approx((3.4776, 0.0019))
    r, sd = density.charge_radius(60, 20)
    assert np.isnan(r) and sd is None


@pytest.mark.parametrize("model", ["bskg3", "d1m"])
def test_density_model_radius(model):
    A, Z = 208, 82
    r, sd = density.charge_radius(A, Z, model=model)
    ms = density.point_proton_ms_radius(A, Z, model)
    assert sd is None
    assert r**2 == pytest.approx(
        ms + density.R_EP2 + (A - Z) / Z * density.R_EN2 + density.DARWIN_FOLDY
    )
    # within 1 % of the measured radius
    assert r == pytest.approx(5.5012, rel=0.01)


def test_unknown_density_nuclide():
    with pytest.raises(KeyError):
        density.charge_radius(400, 120, model="bskg3")
