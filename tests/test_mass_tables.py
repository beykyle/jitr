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


#: ELM's nuclides.drip_lines (two-nucleon drip lines of even A) for HFB-24,
#: computed with elm_predict on 12-13; (None, None) for Z < 8 and Z > 110
ELM_DRIP_LINES_HFB24 = {
    8: (18, 28),
    9: (20, 30),
    10: (18, 34),
    11: (20, 38),
    12: (20, 42),
    13: (22, 46),
    14: (24, 46),
    15: (26, 48),
    16: (28, 52),
    17: (30, 58),
    18: (32, 60),
    19: (34, 66),
    20: (36, 68),
    21: (38, 72),
    22: (40, 74),
    23: (42, 78),
    24: (42, 80),
    25: (44, 82),
    26: (48, 86),
    27: (48, 88),
    28: (52, 92),
    29: (54, 96),
    30: (56, 100),
    31: (60, 106),
    32: (62, 108),
    33: (64, 112),
    34: (66, 118),
    35: (68, 120),
    36: (70, 120),
    37: (72, 122),
    38: (74, 124),
    39: (76, 126),
    40: (78, 130),
    41: (80, 134),
    42: (82, 138),
    43: (84, 138),
    44: (86, 144),
    45: (88, 148),
    46: (90, 152),
    47: (92, 156),
    48: (96, 160),
    49: (96, 164),
    50: (100, 176),
    51: (102, 178),
    52: (106, 178),
    53: (108, 180),
    54: (110, 180),
    55: (112, 182),
    56: (114, 182),
    57: (116, 186),
    58: (120, 184),
    59: (120, 194),
    60: (124, 198),
    61: (126, 200),
    62: (128, 202),
    63: (130, 212),
    64: (132, 212),
    65: (136, 220),
    66: (138, 222),
    67: (140, 224),
    68: (144, 228),
    69: (146, 230),
    70: (148, 234),
    71: (150, 236),
    72: (152, 244),
    73: (156, 246),
    74: (158, 250),
    75: (160, 252),
    76: (162, 260),
    77: (164, 260),
    78: (168, 262),
    79: (172, 262),
    80: (174, 264),
    81: (180, 268),
    82: (180, 266),
    83: (184, 270),
    84: (186, 268),
    85: (190, 274),
    86: (192, 272),
    87: (196, 284),
    88: (198, 286),
    89: (202, 288),
    90: (204, 300),
    91: (208, 304),
    92: (210, 308),
    93: (214, 308),
    94: (216, 312),
    95: (220, 316),
    96: (224, 320),
    97: (224, 320),
    98: (228, 324),
    99: (230, 324),
    100: (232, 330),
    101: (234, 332),
    102: (238, 344),
    103: (242, 346),
    104: (244, 348),
    105: (248, 350),
    106: (250, 352),
    107: (254, 360),
    108: (256, 360),
    109: (260, 358),
    110: (262, 360),
}


def test_bound_and_drip_lines():
    # HFB-24; is_bound as ELM's nuclides.is_bound (which agrees on all 5097
    # HFB-24 nuclides, Z 8-89)
    assert mass.is_bound(48, 20)
    assert not mass.is_bound(80, 20)
    for Z in range(1, 120):
        assert mass.drip_lines(Z) == ELM_DRIP_LINES_HFB24.get(Z, (None, None))
    # the strict criterion includes odd A and the one-nucleon separation
    # energies: 99Sn is bound, while the two-nucleon drip lines start at 100Sn
    assert mass.drip_lines(50, criterion="all") == (99, 176)
    with pytest.raises(ValueError):
        mass.drip_lines(50, criterion="one_nucleon")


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
def test_strict_drip_lines_use_is_bound(Z):
    """criterion="all": the drip lines are the lightest and heaviest isotopes
    bound by is_bound, and no isotope outside them is bound."""
    lo, hi = mass.drip_lines(Z, criterion="all")
    assert mass.is_bound(lo, Z) and mass.is_bound(hi, Z)
    outside = [*range(max(Z, 1), lo), *range(hi + 1, hi + 40)]
    assert not any(mass.is_bound(a, Z) for a in outside)
