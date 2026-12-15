"""The data files live inside the jitr package."""

import jitr


def test_data_dir_is_inside_the_package():
    package = jitr.data_dir.parent
    assert (package / "__init__.py").is_file() and package.name == "jitr"
    for f in ["KD_default.json", "CH89_default.json", "WLH_mean.json"]:
        assert (jitr.data_dir / f).is_file()
    for d in ["mass_data", "densities", "KDUQFederal", "CHUQFederal", "WLHSamples"]:
        assert (jitr.data_dir / d).is_dir()
