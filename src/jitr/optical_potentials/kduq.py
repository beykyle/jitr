"""The Koning-Delaroche potential is a common optical potential for nuclear
scattering. It is provided here in simplified form specifically to address this
need.

See the [Koning-Delaroche
paper](https://www.sciencedirect.com/science/article/pii/S0375947402013210) for
details. Equation references are with respect to (w.r.t.) this paper.
"""

import json
from collections import OrderedDict
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np

from .._types import ArrayOrScalar, PotentialArray
from ..data import data_dir
from ..reactions.reaction import Reaction
from ..utils import mass
from ..utils.constants import WAVENUMBER_PION
from ..utils.kinematics import ChannelKinematics
from .omp import SingleChannelOpticalModel, _as_potential_array, energy_grid
from .potential_forms import (
    coulomb_charged_sphere,
    thomas_safe,
    woods_saxon_prime_safe,
    woods_saxon_safe,
)

NUM_POSTERIOR_SAMPLES = 416


def get_param_names(projectile: tuple[int, int]) -> list[str]:
    """
    Get the names of the parameters for the given projectile, in the
    order they are returned by :func:`get_kd03` and :func:`get_samples`.
    """
    return list(Global(projectile).params.keys())


def get_kd03(projectile: tuple[int, int]) -> np.ndarray:
    """
    Return the original KD03 frequentist parameter vector for the given projectile.

    This is the single parameter set loaded by :class:`Global` when no explicit
    ``param_fpath`` is supplied. The returned vector follows the ordering from
    :func:`get_param_names` so it can be passed directly into
    :func:`calculate_params` or compared with rows returned by :func:`get_samples`.

    Args:
        projectile: tuple ``(Ap, Zp)`` of the projectile. Must be ``(1, 0)``
            for neutron or ``(1, 1)`` for proton.

    Returns:
        A one-dimensional array containing the KD03 frequentist parameter set.
    """
    return np.asarray(list(Global(projectile).params.values()), dtype=np.float64)


def get_samples(projectile: tuple[int, int], posterior: str = "federal") -> np.ndarray:
    """
    Get the posterior samples for the given projectile (neutron or
    proton) from the KDUQ Federal or Democratic posteriors.

    These samples are distinct from the original KD03 frequentist parameter
    set returned by :func:`get_kd03`.

    See [Pruitt, et al., 2023]
    (https://journals.aps.org/prc/pdf/10.1103/PhysRevC.107.014602) for
    details on the KDUQ posteriors.

    Args:
        projectile: tuple (Ap, Zp) of the projectile. Must be ``(1, 0)``
            for neutron or ``(1, 1)`` for proton.
        posterior: Which KDUQ posterior to return samples from. Must be
            either ``"federal"`` or ``"democratic"``. Defaults to ``"federal"``.

    Returns:
        An array of shape ``(NUM_POSTERIOR_SAMPLES, num_params)`` containing
        the posterior samples for the given projectile.
    """
    directory = _posterior_dir(posterior)
    return np.array(
        [
            list(Global(projectile, directory / f"{i}/parameters.json").params.values())
            for i in range(NUM_POSTERIOR_SAMPLES)
        ]
    )


def _posterior_dir(posterior: str) -> Path:
    if posterior not in ("federal", "democratic"):
        raise ValueError("posterior must be either 'federal' or 'democratic'")
    return data_dir / f"KDUQ{posterior.capitalize()}"


def get_model_errors(posterior: str = "federal") -> dict[str, np.ndarray]:
    """
    Get the fitted fractional model errors of each KDUQ posterior sample.

    Each sample of Pruitt et al. (2023) carries, besides its parameters, one
    fractional model-error parameter per data type: ``ECS_n``, ``ECS_p``
    (elastic cross sections), ``APower_n``, ``APower_p`` (analyzing powers),
    ``TCS_n`` (neutron total) and ``RCS_p`` (proton reaction cross section).
    In the likelihood of the paper (Eq. 13) the model-error variance of a
    point is ``(f * (y_data + y_model) / 2)**2`` with ``f`` the fraction for
    its type. The k/N factors of Eqs. 15-16 temper the log-likelihood (the
    posteriors are power posteriors); some versions of the paper write them
    as a rescaling of the covariance instead, which is a typo.

    Args:
        posterior: ``"federal"`` (default) or ``"democratic"``.

    Returns:
        ``{data type: array (NUM_POSTERIOR_SAMPLES,)}``, row ``i`` belonging
        to sample ``i`` of :func:`get_samples`. Both projectiles share them.
    """
    directory = _posterior_dir(posterior)
    errors = [
        json.loads((directory / f"{i}/modelErrors.json").read_text())
        for i in range(NUM_POSTERIOR_SAMPLES)
    ]
    return {k: np.array([e[k] for e in errors]) for k in errors[0]}


def Vv(
    E: ArrayOrScalar, v1: float, v2: float, v3: float, v4: float, Ef: float
) -> ArrayOrScalar:
    r"""energy-dependent, volume-central strength - real term, Eq. (7)"""
    return v1 * (1 - v2 * (E - Ef) + v3 * (E - Ef) ** 2 - v4 * (E - Ef) ** 3)


def Wv(E: ArrayOrScalar, w1: float, w2: float, Ef: float) -> ArrayOrScalar:
    """energy-dependent, volume-central strength - imaginary term, Eq. (7)"""
    return w1 * (E - Ef) ** 2 / ((E - Ef) ** 2 + w2**2)


def Wd(E: ArrayOrScalar, d1: float, d2: float, d3: float, Ef: float) -> ArrayOrScalar:
    """energy-dependent, surface-central strength - imaginary term (no real
    term), Eq. (7)
    """
    return d1 * (E - Ef) ** 2 / ((E - Ef) ** 2 + d3**2) * np.exp(-d2 * (E - Ef))


def Vso(E: ArrayOrScalar, vso1: float, vso2: float, Ef: float) -> ArrayOrScalar:
    """energy-dependent, spin-orbit strength --- real term, Eq. (7)"""
    return vso1 * np.exp(-vso2 * (E - Ef))


def Wso(E: ArrayOrScalar, wso1: float, wso2: float, Ef: float) -> ArrayOrScalar:
    """energy-dependent, spin-orbit strength --- imaginary term, Eq. (7)"""
    return wso1 * (E - Ef) ** 2 / ((E - Ef) ** 2 + wso2**2)


def delta_VC(
    E: ArrayOrScalar,
    Vcbar: float,
    v1: float,
    v2: float,
    v3: float,
    v4: float,
    Ef: float,
) -> ArrayOrScalar:
    """energy dependent Coulomb correction term, Eq. 23"""
    return v1 * Vcbar * (v2 - 2 * v3 * (E - Ef) + 3 * v4 * (E - Ef) ** 2)


def central(
    r: float | np.ndarray,
    Vv: float,
    Rv: float,
    av: float,
    Wv: float,
    Rwv: float,
    awv: float,
    Wd: float,
    Rd: float,
    ad: float,
) -> PotentialArray:
    r"""
    Koning-Delaroche central terms at a given energy.

    This matches Eq. (7) in Koning and Delaroche (2003).

    Args:
        r: The radius at which to evaluate the potential.
        Vv: The real central depth.
        Rv: The real central radius parameter.
        av: The real central diffuseness parameter.
        Wv: The imaginary volume depth.
        Rwv: The imaginary volume radius parameter.
        awv: The imaginary volume diffuseness parameter.
        Wd: The imaginary surface depth.
        Rd: The imaginary surface radius parameter.
        ad: The imaginary surface diffuseness parameter.
    """
    result = (
        -Vv * woods_saxon_safe(r, Rv, av)
        - 1j * Wv * woods_saxon_safe(r, Rwv, awv)
        - 1j * (-4 * ad) * Wd * woods_saxon_prime_safe(r, Rd, ad)
    )
    return _as_potential_array(result)


def spin_orbit(
    r: float | np.ndarray,
    Vso: float,
    Rso: float,
    aso: float,
    Wso: float,
    Rwso: float,
    awso: float,
) -> PotentialArray:
    r"""
    Koning-Delaroche spin-orbit terms at a given energy.

    This matches Eq. (7) in Koning and Delaroche (2003).

    Args:
        r: The radius at which to evaluate the potential.
        Vso: The real spin-orbit depth.
        Rso: The real spin-orbit radius parameter.
        aso: The real spin-orbit diffuseness parameter.
        Wso: The imaginary spin-orbit depth.
        Rwso: The imaginary spin-orbit radius parameter.
        awso: The imaginary spin-orbit diffuseness parameter.
    """
    result = Vso / WAVENUMBER_PION**2 * thomas_safe(
        r, Rso, aso
    ) + 1j * Wso / WAVENUMBER_PION**2 * thomas_safe(r, Rwso, awso)
    return _as_potential_array(result)


class Global:
    r"""Global Koning-Delaroche parameters"""

    def __init__(self, projectile: tuple, param_fpath: Path | None = None):
        r"""
        Args:
            projectile: tuple (Ap, Zp) of the projectile. Must be ``(1, 0)``
                for neutron or ``(1, 1)`` for proton.
            param_fpath: Path to the JSON file containing the Koning-Delaroche
                parameters. If ``None``, defaults to ``KD_default.json`` in the
                data directory, which contains the original KD03 frequentist
                parameter set from Koning and Delaroche (2003).
        """
        if param_fpath is None:
            param_fpath = Path(__file__).parent.resolve() / Path(
                "./../../data/KD_default.json"
            )

        if projectile == (1, 0):
            tag = "_n"
        elif projectile == (1, 1):
            tag = "_p"
        else:
            raise RuntimeError(
                "kduq.Global is defined only for neutron and proton projectiles"
            )

        self.projectile = projectile
        self.params = OrderedDict()

        # fermi energy
        if self.projectile == (1, 0):
            self.params["Ef_0"] = -11.2814
            self.params["Ef_A"] = 0.02646

        else:
            self.params["Ef_0"] = -8.4075
            self.params["Ef_A"] = 0.01378

        self.param_fpath = param_fpath
        with open(self.param_fpath) as f:
            data = json.load(f)

            if "KDHartreeFock" in data:
                # real central depth
                self.params["v1_0"] = data["KDHartreeFock"]["V1_0"]
                self.params["v1_asymm"] = data["KDHartreeFock"]["V1_asymm"]
                self.params["v1_A"] = data["KDHartreeFock"]["V1_A"]
                self.params["v2_0"] = data["KDHartreeFock"]["V2_0" + tag]
                self.params["v2_A"] = data["KDHartreeFock"]["V2_A" + tag]
                self.params["v3_0"] = data["KDHartreeFock"]["V3_0" + tag]
                self.params["v3_A"] = data["KDHartreeFock"]["V3_A" + tag]
                self.params["v4_0"] = data["KDHartreeFock"]["V4_0"]

                # real central form
                self.params["rv_0"] = data["KDHartreeFock"]["r_0"]
                self.params["rv_A"] = data["KDHartreeFock"]["r_A"]
                self.params["av_0"] = data["KDHartreeFock"]["a_0"]
                self.params["av_A"] = data["KDHartreeFock"]["a_A"]

                # imag volume depth
                self.params["w1_0"] = data["KDImagVolume"]["W1_0" + tag]
                self.params["w1_A"] = data["KDImagVolume"]["W1_A" + tag]
                self.params["w2_0"] = data["KDImagVolume"]["W2_0"]
                self.params["w2_A"] = data["KDImagVolume"]["W2_A"]

                # imag surface depth
                self.params["d1_0"] = data["KDImagSurface"]["D1_0"]
                self.params["d1_asymm"] = data["KDImagSurface"]["D1_asymm"]
                self.params["d2_0"] = data["KDImagSurface"]["D2_0"]
                self.params["d2_A"] = data["KDImagSurface"]["D2_A"]
                self.params["d2_A2"] = data["KDImagSurface"]["D2_A2"]
                self.params["d2_A3"] = data["KDImagSurface"]["D2_A3"]
                self.params["d3_0"] = data["KDImagSurface"]["D3_0"]

                # imag surface form
                self.params["rd_0"] = data["KDImagSurface"]["r_0"]
                self.params["rd_A"] = data["KDImagSurface"]["r_A"]
                self.params["ad_0"] = data["KDImagSurface"]["a_0" + tag]
                self.params["ad_A"] = data["KDImagSurface"]["a_A" + tag]

                # real spin orbit depth
                self.params["Vso1_0"] = data["KDRealSpinOrbit"]["V1_0"]
                self.params["Vso1_A"] = data["KDRealSpinOrbit"]["V1_A"]
                self.params["Vso2_0"] = data["KDRealSpinOrbit"]["V2_0"]

                # imag spin orbit form
                self.params["Wso1_0"] = data["KDImagSpinOrbit"]["W1_0"]
                self.params["Wso2_0"] = data["KDImagSpinOrbit"]["W2_0"]

                # spin orbit form
                self.params["rso_0"] = data["KDRealSpinOrbit"]["r_0"]
                self.params["rso_A"] = data["KDRealSpinOrbit"]["r_A"]
                self.params["aso_0"] = data["KDRealSpinOrbit"]["a_0"]

                # Coulomb
                if self.projectile == (1, 1):
                    self.params["rc_0"] = data["KDCoulomb"]["r_C_0"]
                    self.params["rc_A"] = data["KDCoulomb"]["r_C_A"]
                    self.params["rc_A2"] = data["KDCoulomb"]["r_C_A2"]

            elif "KDHartreeFock_V1_0" in data:
                # real central depth
                self.params["v1_0"] = data["KDHartreeFock_V1_0"]
                self.params["v1_asymm"] = data["KDHartreeFock_V1_asymm"]
                self.params["v1_A"] = data["KDHartreeFock_V1_A"]
                self.params["v2_0"] = data["KDHartreeFock_V2_0" + tag]
                self.params["v2_A"] = data["KDHartreeFock_V2_A" + tag]
                self.params["v3_0"] = data["KDHartreeFock_V3_0" + tag]
                self.params["v3_A"] = data["KDHartreeFock_V3_A" + tag]
                self.params["v4_0"] = data["KDHartreeFock_V4_0"]

                # real central form
                self.params["rv_0"] = data["KDHartreeFock_r_0"]
                self.params["rv_A"] = data["KDHartreeFock_r_A"]
                self.params["av_0"] = data["KDHartreeFock_a_0"]
                self.params["av_A"] = data["KDHartreeFock_a_A"]

                # imag volume depth
                self.params["w1_0"] = data["KDImagVolume_W1_0" + tag]
                self.params["w1_A"] = data["KDImagVolume_W1_A" + tag]
                self.params["w2_0"] = data["KDImagVolume_W2_0"]
                self.params["w2_A"] = data["KDImagVolume_W2_A"]

                # imag surface depth
                self.params["d1_0"] = data["KDImagSurface_D1_0"]
                self.params["d1_asymm"] = data["KDImagSurface_D1_asymm"]
                self.params["d2_0"] = data["KDImagSurface_D2_0"]
                self.params["d2_A"] = data["KDImagSurface_D2_A"]
                self.params["d2_A2"] = data["KDImagSurface_D2_A2"]
                self.params["d2_A3"] = data["KDImagSurface_D2_A3"]
                self.params["d3_0"] = data["KDImagSurface_D3_0"]

                # imag surface form
                self.params["rd_0"] = data["KDImagSurface_r_0"]
                self.params["rd_A"] = data["KDImagSurface_r_A"]
                self.params["ad_0"] = data["KDImagSurface_a_0" + tag]
                self.params["ad_A"] = data["KDImagSurface_a_A" + tag]

                # real spin orbit depth
                self.params["Vso1_0"] = data["KDRealSpinOrbit_V1_0"]
                self.params["Vso1_A"] = data["KDRealSpinOrbit_V1_A"]
                self.params["Vso2_0"] = data["KDRealSpinOrbit_V2_0"]

                # imag spin orbit form
                self.params["Wso1_0"] = data["KDImagSpinOrbit_W1_0"]
                self.params["Wso2_0"] = data["KDImagSpinOrbit_W2_0"]

                # spin orbit form
                self.params["rso_0"] = data["KDRealSpinOrbit_r_0"]
                self.params["rso_A"] = data["KDRealSpinOrbit_r_A"]
                self.params["aso_0"] = data["KDRealSpinOrbit_a_0"]

                # Coulomb
                if self.projectile == (1, 1):
                    self.params["rc_0"] = data["KDCoulomb_r_C_0"]
                    self.params["rc_A"] = data["KDCoulomb_r_C_A"]
                    self.params["rc_A2"] = data["KDCoulomb_r_C_A2"]
            else:
                raise ValueError("Unrecognized parameter file format for KDUQ!")

    def get_params(
        self, A: int, Z: int, Elab: float
    ) -> tuple[tuple[float, ...], tuple[float, ...], tuple[float, ...]]:
        """Return Koning-Delaroche central, spin-orbit, and Coulomb parameters."""
        return calculate_params(
            self.projectile, (A, Z), Elab, *list(self.params.values())
        )


def calculate_params(
    projectile: tuple,
    target: tuple,
    Elab: ArrayOrScalar,
    Ef_0: float,
    Ef_A: float,
    v1_0: float,
    v1_asymm: float,
    v1_A: float,
    v2_0: float,
    v2_A: float,
    v3_0: float,
    v3_A: float,
    v4_0: float,
    rv_0: float,
    rv_A: float,
    av_0: float,
    av_A: float,
    w1_0: float,
    w1_A: float,
    w2_0: float,
    w2_A: float,
    d1_0: float,
    d1_asymm: float,
    d2_0: float,
    d2_A: float,
    d2_A2: float,
    d2_A3: float,
    d3_0: float,
    rd_0: float,
    rd_A: float,
    ad_0: float,
    ad_A: float,
    Vso1_0: float,
    Vso1_A: float,
    Vso2_0: float,
    Wso1_0: float,
    Wso2_0: float,
    rso_0: float,
    rso_A: float,
    aso_0: float,
    rc_0: float = 0.0,
    rc_A: float = 0.0,
    rc_A2: float = 0.0,
) -> tuple[tuple[Any, ...], tuple[Any, ...], tuple[Any, ...]]:
    """
    Calculate the arguments for the central, spin_orbit, and
    coulomb_charged_sphere functions corresponding to the KDUQ potential
    for a given projectile, target, lab energy, and the KDUQ parameters.

    Args:
        projectile: tuple (Ap, Zp) of the projectile.
        target: tuple (A, Z) of the target.
        Elab: Laboratory energy of the projectile in MeV.
        Ef_0: Base Fermi energy.
        Ef_A: Atomic mass number modifier for Fermi energy.
        v1_0, v1_asymm, ..., rc_A2: Parameters for the Koning-Delaroche
            potential. See Table V and the Appendix of `Pruitt et al., 2023
            <https://journals.aps.org/prc/pdf/10.1103/PhysRevC.107.014602>`_
            for details.

    Returns:
        ``(central_params, spin_orbit_params, coulomb_params)`` where
        ``central_params`` is ``(vv, Rv, av, wv, Rwv, awv, wd, Rd, ad)``,
        ``spin_orbit_params`` is ``(vso, Rso, aso, wso, Rwso, awso)``, and
        ``coulomb_params`` is ``(Z*Zp, RC)``.
    """

    A, Z = target
    Ap, Zp = projectile
    assert Ap == 1 and Zp in (0, 1)
    asym_factor = (A - 2 * Z) / (A)
    factor = (-1) ** (Zp + 1)  # -1 for neutron, +1 for proton
    asym_factor *= factor

    # fermi energy
    Ef = Ef_0 + Ef_A * A

    # real central depth
    v1 = v1_0 + v1_asymm * asym_factor - v1_A * A
    v2 = v2_0 + v2_A * A * factor
    v3 = v3_0 + v3_A * A * factor
    v4 = v4_0
    vv = Vv(Elab, v1, v2, v3, v4, Ef)

    # real central form
    rv = rv_0 - rv_A * A ** (-1.0 / 3.0)
    av = av_0 - av_A * A

    # imag volume depth
    w1 = w1_0 + w1_A * A
    w2 = w2_0 + w2_A * A
    wv = Wv(Elab, w1, w2, Ef)

    # imag volume form
    rwv = rv
    awv = av

    # imag surface depth
    d1 = d1_0 + d1_asymm * asym_factor
    d2 = d2_0 + d2_A / (1 + np.exp((A - d2_A3) / d2_A2))
    d3 = d3_0
    wd = Wd(Elab, d1, d2, d3, Ef)

    # imag surface form
    rd = rd_0 - rd_A * A ** (1.0 / 3.0)
    ad = ad_0 + ad_A * A * factor

    # real spin orbit depth
    vso1 = Vso1_0 + Vso1_A * A
    vso2 = Vso2_0
    vso = Vso(Elab, vso1, vso2, Ef)

    # real spin orbit form
    rso = rso_0 - rso_A * A ** (-1.0 / 3.0)
    aso = aso_0

    # imag spin orbit form
    wso1 = Wso1_0
    wso2 = Wso2_0
    wso = Wso(Elab, wso1, wso2, Ef)

    # imag spin orbit form
    rwso = rso
    awso = aso

    # Coulomb correction
    R_C = rv * A ** (1.0 / 3.0)
    if Zp == 1:
        # Coulomb radius
        rc0 = rc_0 + rc_A * A ** (-2.0 / 3.0) + rc_A2 * A ** (-5.0 / 3.0)
        R_C = rc0 * A ** (1.0 / 3.0)

        Vcbar = 1.73 / rc0 * Z * A ** (-1.0 / 3.0)
        Vc = delta_VC(Elab, Vcbar, v1, v2, v3, v4, Ef)
        vv += Vc

    coulomb_params = (Z * Zp, R_C)
    central_params = (
        vv,
        rv * A ** (1.0 / 3.0),
        av,
        wv,
        rwv * A ** (1.0 / 3.0),
        awv,
        wd,
        rd * A ** (1.0 / 3.0),
        ad,
    )
    spin_orbit_params = (
        vso,
        rso * A ** (1.0 / 3.0),
        aso,
        wso,
        rwso * A ** (1.0 / 3.0),
        awso,
    )

    return central_params, spin_orbit_params, coulomb_params


def fermi_energy_from_masses(
    projectile,
    A: int,
    Z: int,
    mass_models: tuple[str, ...] = ("ame2020", "BMA"),
) -> float:
    """The KD Fermi energy of ``(A, Z)`` from mass tables (MeV).

    Koning and Delaroche (2003), Eq. 2: ``E_F^n = -[S_n(Z, N) + S_n(Z, N+1)]/2``
    and ``E_F^p = -[S_p(Z, N) + S_p(Z+1, N)]/2``, as
    :func:`jitr.utils.mass.neutron_fermi_energy` and
    :func:`~jitr.utils.mass.proton_fermi_energy`.

    The first model of ``mass_models`` that has both masses entering E_F gives
    the value; models are not mixed. By default that is AME2020 (measured
    masses only: ``"ame2020"`` holds no '#' estimates) and BMA for nuclei whose
    neighbours AME2020 has not measured.

    ``projectile`` is ``(A, Z)`` of a neutron, ``(1, 0)``, or a proton,
    ``(1, 1)`` (any sequence); anything else raises ``ValueError``.
    """
    projectile = tuple(int(x) for x in projectile)
    if projectile not in ((1, 0), (1, 1)):
        raise ValueError(f"projectile must be (1, 0) or (1, 1), not {projectile}")
    return _fermi_energy_from_masses(projectile, A, Z, tuple(mass_models))


@cache
def _fermi_energy_from_masses(projectile, A, Z, mass_models) -> float:
    fermi_energy = (
        mass.neutron_fermi_energy if projectile == (1, 0) else mass.proton_fermi_energy
    )
    for model in mass_models:
        value = fermi_energy(A, Z, model=model)[0]
        if not np.isnan(value):
            return float(value)
    raise ValueError(f"no Fermi energy for (A, Z) = ({A}, {Z}) in {mass_models}")


class KDUQ(SingleChannelOpticalModel):
    """
    Koning-Delaroche Uncertainty Quantification (KDUQ) optical
    potential model.

    Args:
        projectile: ``(1, 0)`` or ``(1, 1)``.
        fermi: ``"kd"`` (default): the global Fermi energy
            ``Ef_0 + Ef_A * A`` of the parameters. ``"masses"``: the Fermi
            energy of the target from ``mass_models``
            (:func:`fermi_energy_from_masses`), replacing ``Ef_0`` (and
            setting ``Ef_A`` to 0) in every parameter vector passed to
            :meth:`evaluate`.
        mass_models: models of :func:`jitr.utils.mass.mass_models` tried in
            order, for ``fermi="masses"``: by default AME2020 (measured
            masses) and BMA where AME2020 lacks one.
    """

    def __init__(
        self,
        projectile: tuple,
        fermi: str = "kd",
        mass_models: tuple[str, ...] = ("ame2020", "BMA"),
    ):
        super().__init__(params=get_param_names(projectile))
        if fermi not in ("kd", "masses"):
            raise ValueError("fermi must be 'kd' or 'masses'")
        self.projectile = projectile
        self.fermi = fermi
        self.mass_models = tuple(mass_models)

    @energy_grid
    def evaluate(
        self,
        rgrid: float | np.ndarray,
        reaction: Reaction,
        kinematics: ChannelKinematics,
        *params: float,
    ) -> tuple[PotentialArray, PotentialArray, ArrayOrScalar]:
        """Evaluate the KDUQ central, spin-orbit, and Coulomb terms."""
        if self.fermi == "masses":
            A, Z = reaction.target.A, reaction.target.Z
            E_F = fermi_energy_from_masses(
                tuple(self.projectile), A, Z, self.mass_models
            )
            params = (E_F, 0.0, *params[2:])
        central_params, spin_orbit_params, coulomb_params = calculate_params(
            (reaction.projectile.A, reaction.projectile.Z),
            (reaction.target.A, reaction.target.Z),
            kinematics.Elab,
            *params,
        )
        return (
            central(rgrid, *central_params),
            spin_orbit(rgrid, *spin_orbit_params),
            coulomb_charged_sphere(rgrid, *coulomb_params),
        )
