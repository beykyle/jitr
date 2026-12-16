"""The data files live inside the jitr package."""

import jitr


def test_data_dir_is_inside_the_package():
    package = jitr.data_dir.parent
    assert (package / "__init__.py").is_file() and package.name == "jitr"
    for name in [
        "KD_default",
        "CH89_default",
        "WLH_mean",
        "KDUQFederal",
        "KDUQDemocratic",
        "CHUQFederal",
        "CHUQDemocratic",
        "WLHSamples",
    ]:
        assert (jitr.data_dir / f"{name}.json").is_file()
    for d in ["mass_data", "densities"]:
        assert (jitr.data_dir / d).is_dir()
