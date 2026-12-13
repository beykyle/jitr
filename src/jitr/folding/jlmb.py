"""The JLMB folding-model optical potential as a single-channel optical model.

:class:`JLMB` folds :func:`jitr.folding.jlm.potential_JLMB` (Bauge, Delaroche
and Girod, Phys. Rev. C 58, 1118 (1998) and 63, 024607 (2001)) with tabulated
nucleon densities and applies the energy-dependent normalisations
``lambda_v0``, ``lambda_w0``, ``lambda_v1``, ``lambda_w1`` and the Scheerbaum
spin-orbit term ``(lambda_vso + i lambda_wso) * spin_orbit_jlmb``. For protons
the Coulomb potential is that of the folded proton density (``Z e^2 / r``
outside the folding grid).
"""

from __future__ import annotations

from functools import cache

import numpy as np

from ..optical_potentials.omp import SingleChannelOpticalModel
from ..utils import density
from . import jlm
from .folding import ILDAFolder

#: density models tried in order (BSkG3 starts at O; D1M covers lighter nuclei)
DENSITY_MODELS = ("bskg3", "d1m")


@cache
def _folder(A: int, n_quad: int) -> ILDAFolder:
    return ILDAFolder(r_max=max(20.0, 1.2 * A ** (1 / 3) + 8.0), n_quad=n_quad)


@cache
def _densities(A: int, Z: int, n_quad: int, models: tuple[str, ...]):
    """(rho_n, rho_p, model) on the folding grid, from the first model of
    ``models`` that tabulates ``(A, Z)``."""
    r_q = _folder(A, n_quad).r_q
    for model in models:
        if (A, Z) in density.density_targets(model, Z=Z):
            rho_p, rho_n = density.densities(A, Z, r_q, model=model)
            return np.asarray(rho_n), np.asarray(rho_p), model
    raise KeyError(f"no density for (A, Z) = ({A}, {Z}) in {models}")


class JLMB(SingleChannelOpticalModel):
    """JLMB optical potential for a nucleon projectile; no free parameters.

    Args:
        projectile: ``(1, 0)`` or ``(1, 1)``.
        density_models: density models tried in order for the target.
        w_mode: passed to :func:`jitr.folding.jlm.lambda_w0` and
            :func:`~jitr.folding.jlm.lambda_w1`.
        n_quad: points of the folding grid.

    ``evaluate(r, reaction, kinematics)`` returns ``(central, spin_orbit,
    coulomb)`` on ``r`` (shape of ``r``, or ``(NE, *r.shape)`` for kinematics
    over ``NE`` energies), in the convention of the other jitr models: an
    attractive real and an absorptive imaginary central part are negative,
    and the spin-orbit term multiplies ``l.sigma``.
    """

    def __init__(
        self,
        projectile: tuple[int, int],
        density_models: tuple[str, ...] = DENSITY_MODELS,
        w_mode: int = 0,
        n_quad: int = 200,
    ):
        super().__init__(params=[])
        if tuple(projectile) not in ((1, 0), (1, 1)):
            raise ValueError("JLMB is defined for neutrons and protons only")
        self.projectile: tuple[int, int] = (projectile[0], projectile[1])
        self.density_models = tuple(density_models)
        self.w_mode = w_mode
        self.n_quad = n_quad

    def density_model(self, A: int, Z: int) -> str:
        """The density model used for target ``(A, Z)``."""
        return _densities(A, Z, self.n_quad, self.density_models)[2]

    def _terms(self, r, A: int, Z: int, E: float):
        folder = _folder(A, self.n_quad)
        rho_n, rho_p, _ = _densities(A, Z, self.n_quad, self.density_models)
        proton = self.projectile == (1, 1)
        inside = r <= folder.r_max
        V, W = jlm.potential_JLMB(
            folder,
            rho_n,
            rho_p,
            self.projectile,
            (A, Z),
            E,
            folder.V_coulomb(rho_p) if proton else None,
            lambda_V=float(jlm.lambda_v0(E)),
            lambda_W=float(jlm.lambda_w0(E, self.w_mode)),
            lambda_V1=float(jlm.lambda_v1(E)),
            lambda_W1=float(jlm.lambda_w1(E, self.w_mode)),
            r_out=r[inside],
        )
        central = np.zeros(r.shape, complex)
        central[inside] = V + 1j * W
        form = np.zeros(r.shape)
        form[inside] = jlm.spin_orbit_jlmb(
            folder.r_q, rho_n, rho_p, self.projectile, r_out=r[inside]
        )
        spin_orbit = (float(jlm.lambda_vso(E)) + 1j * float(jlm.lambda_wso(E))) * form
        coulomb = folder.V_coulomb(rho_p, r_out=r) if proton else np.zeros(r.shape)
        return central, spin_orbit, coulomb

    def evaluate(self, rgrid, reaction, kinematics, *params):
        """Central, spin-orbit and Coulomb terms (see the class docstring)."""
        r = np.asarray(rgrid, float)
        A, Z = int(reaction.target.A), int(reaction.target.Z)
        energies = np.atleast_1d(np.asarray(kinematics.Elab, float)).ravel()
        terms = [self._terms(r, A, Z, float(E)) for E in energies]
        stacked = tuple(np.stack(t) for t in zip(*terms, strict=True))
        if np.ndim(kinematics.Elab) == 0:
            return tuple(t[0] for t in stacked)
        return stacked
