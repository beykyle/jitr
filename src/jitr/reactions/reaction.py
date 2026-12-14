"""Reaction-system models and helpers for common nuclear processes."""

from __future__ import annotations

from collections.abc import Iterator

import jax
import numpy as np
import periodictable
from numpy.typing import ArrayLike

from .._types import ArrayOrScalar
from ..utils import constants, mass
from ..utils import kinematics as frame_transforms
from ..utils.kinematics import (
    ChannelKinematics,
    classical_kinematics,
    classical_kinematics_cm,
    semi_relativistic_kinematics,
)


# TODO add GS spin and excited states from ENSDF
class Nucleus:
    """
    A nucleus with mass number A and atomic number Z; nucleons are nuclei too.

    Attributes:
        A: Atomic mass number.
        Z: Atomic number.
        m0: Rest mass in MeV/c^2.
        Efn: Neutron Fermi energy in MeV.
        Efp: Proton Fermi energy in MeV.
        mass_kwargs: Keyword arguments for the mass database.
    """

    A: int
    Z: int
    m0: float
    Efn: float
    Efp: float
    mass_kwargs: dict[str, str]

    def __init__(
        self,
        A: int,
        Z: int,
        mass_kwargs: dict[str, str] | None = None,
    ) -> None:
        """
        Args:
            A: Atomic mass number (must be greater than 0).
            Z: Atomic number (must be greater than or equal to 0).
            mass_kwargs: Keyword arguments forwarded to the mass database
                (e.g. ``{"model": "ame2020"}``).
        """
        self.mass_kwargs = {} if mass_kwargs is None else mass_kwargs
        if A > 1:
            self.m0 = mass.mass(A, Z, **self.mass_kwargs)[0]
        elif (A, Z) == (1, 1):
            self.m0 = constants.MASS_P
        elif (A, Z) == (1, 0):
            self.m0 = constants.MASS_N
        else:
            raise ValueError(f"Cannot construct a nucleus with A={A} and Z={Z}")
        self.A, self.Z = A, Z
        self.Efn = mass.neutron_fermi_energy(A, Z, **self.mass_kwargs)[0]
        self.Efp = mass.proton_fermi_energy(A, Z, **self.mass_kwargs)[0]

    @classmethod
    def parse(
        cls,
        nucleus: Nucleus | tuple[int, int],
        mass_kwargs: dict[str, str] | None = None,
    ) -> Nucleus:
        """A :class:`Nucleus` from a nucleus or an ``(A, Z)`` tuple."""
        if isinstance(nucleus, Nucleus):
            return nucleus
        if isinstance(nucleus, tuple):
            return cls(int(nucleus[0]), int(nucleus[1]), mass_kwargs=mass_kwargs)
        raise ValueError(f"Can't parse a nucleus from a {type(nucleus)}")

    def __add__(self, other: Nucleus | tuple[int, int]) -> Nucleus:
        """The nucleus with this one's nucleons plus ``other``'s."""
        A, Z = other
        return Nucleus(self.A + A, self.Z + Z, mass_kwargs=self.mass_kwargs)

    def __sub__(self, other: Nucleus | tuple[int, int]) -> Nucleus:
        """The nucleus with ``other``'s nucleons removed from this one."""
        A, Z = other
        return Nucleus(self.A - A, self.Z - Z, mass_kwargs=self.mass_kwargs)

    def latex(self) -> str:
        """LaTeX symbol: ``n, p, d, t, \\alpha`` or ``^{A}\\rm{X}``."""
        return symbol(self.A, self.Z, latex=True)

    def __eq__(self, other: object) -> bool:
        """Equal to a nucleus or ``(A, Z)`` tuple with the same A and Z."""
        if isinstance(other, (Nucleus, tuple)):
            return (self.A, self.Z) == tuple(other)
        return False

    def __hash__(self) -> int:
        return hash((self.A, self.Z))

    def __repr__(self) -> str:
        """Symbol: ``n, p, d, t, alpha`` or ``A-X``."""
        return symbol(self.A, self.Z)

    def __str__(self) -> str:
        return self.__repr__()

    def __iter__(self) -> Iterator[int]:
        """Unpack as ``(A, Z)``."""
        return iter((self.A, self.Z))


class Reaction:
    """Represents a 2-body nuclear reaction of the form A + a -> b + B.

    Attributes:
        target: The target particle.
        projectile: The projectile particle.
        product: The light product, or None for 'abs' and 'tot'.
        residual: The residual nucleus, or None for 'tot'.
        compound_system: The compound system formed by target and projectile.
        process: Short process label (e.g. ``'el'``, ``'abs'``), or ``None``.
        Q: The Q-value of the reaction in MeV. ``None`` when unspecified.
        reaction_string: The string representation of the reaction.
        reaction_latex: The LaTeX representation of the reaction.
        Ef: Fermi energy of the projectile in the target in MeV, midway between
            the two separation energies below.
        threshold: Separation energy of the projectile from the target in MeV.
        compound_system_threshold: Separation energy of the projectile from the
            compound system in MeV.
    """

    target: Nucleus
    projectile: Nucleus
    compound_system: Nucleus
    product: Nucleus | None
    residual: Nucleus | None
    process: str | None
    Q: float | None
    reaction_string: str
    reaction_latex: str
    Ef: float
    threshold: float
    compound_system_threshold: float

    def __init__(
        self,
        target: Nucleus | tuple[int, int],
        projectile: Nucleus | tuple[int, int],
        product: Nucleus | tuple[int, int] | None = None,
        residual: Nucleus | tuple[int, int] | None = None,
        process: str | None = None,
        mass_kwargs: dict[str, str] | None = None,
    ) -> None:
        """Initializes a Reaction instance.

        Args:
            target: The target particle.
            projectile: The projectile particle.
            product: The light product particle, or ``None``.
            process: Short process label (EXFOR manual,
                https://www-nds.iaea.org/nrdc/nrdc_doc/bnl-ncs-063380-200105.pdf):
                ``'el'`` (elastic), ``'inl'`` (inelastic), ``'abs'`` (absorption)
                or ``'tot'`` (total). With ``None``, ``product`` or ``residual``
                defines the reaction.
            residual: The residual nucleus, or ``None``.
            mass_kwargs: Keyword arguments forwarded to the mass database
                (e.g. ``{"model": "ame2020"}``).

        Raises:
            ValueError: For an unknown process, products inconsistent with
                the process, or nucleon number or charge not conserved.
        """
        mass_kwargs = {} if mass_kwargs is None else mass_kwargs
        self.target = Nucleus.parse(target, mass_kwargs)
        self.projectile = Nucleus.parse(projectile, mass_kwargs)
        self.compound_system = self.target + self.projectile
        self.process = None if process is None else process.lower()
        if product is not None:
            product = Nucleus.parse(product, mass_kwargs)
        if residual is not None:
            residual = Nucleus.parse(residual, mass_kwargs)

        if self.process is None:
            self._set_products(product, residual)
        else:
            self._set_process(product, residual)

        # separation energies of the projectile, and its Fermi energy midway
        self.threshold = cluster_separation_energy(
            self.target, self.projectile, **mass_kwargs
        )
        self.compound_system_threshold = cluster_separation_energy(
            self.compound_system, self.projectile, **mass_kwargs
        )
        self.Ef = -0.5 * (self.threshold + self.compound_system_threshold)

    def _set_process(self, product: Nucleus | None, residual: Nucleus | None):
        """Products, Q-value and labels from the process label."""
        if self.process in ("el", "inl"):
            if (product and product != self.projectile) or (
                residual and residual != self.target
            ):
                raise ValueError("Invalid scattering process reaction configuration.")
            self.product, self.residual, self.Q = self.projectile, self.target, 0.0
        elif self.process == "abs":
            if product or (residual and residual != self.compound_system):
                raise ValueError(
                    "Invalid 'abs' process reaction configuration: no product, "
                    f"and the residual is the compound system {self.compound_system}"
                )
            self.product, self.residual = None, self.compound_system
            self.Q = self.projectile.m0 + self.target.m0 - self.compound_system.m0
        elif self.process == "tot":
            if product or residual:
                raise ValueError(
                    "Invalid 'tot' process reaction configuration: no product "
                    "or residual"
                )
            self.product, self.residual, self.Q = None, None, None
        else:
            raise ValueError(
                f"Unknown process {self.process!r}: expected 'el', 'inl', 'abs' "
                "or 'tot', or None with a product or residual"
            )
        self.reaction_string = f"{self.target}({self.projectile},{self.process})"
        self.reaction_latex = (
            f"{self.target.latex()}({self.projectile.latex()},{self.process})"
        )

    def _set_products(self, product: Nucleus | None, residual: Nucleus | None):
        """Products and Q-value from whichever of product or residual is given."""
        if product is None and residual is None:
            raise ValueError(
                "Ambiguous reaction: one of product, residual, or process must "
                "be provided."
            )
        if product is None:
            product = self.compound_system - residual
        if residual is None:
            residual = self.compound_system - product
        A, Z = self.compound_system
        if (product.A + residual.A, product.Z + residual.Z) != (A, Z):
            raise ValueError("Nucleon number or charge not conserved in this reaction.")
        self.product, self.residual = product, residual
        self.Q = (
            self.projectile.m0 + self.target.m0 - self.residual.m0 - self.product.m0
        )
        self.reaction_string = (
            f"{self.target}({self.projectile},{self.product}){self.residual}"
        )
        self.reaction_latex = (
            f"{self.target.latex()}({self.projectile.latex()},"
            f"{self.product.latex()}){self.residual.latex()}"
        )

    def kinematics(
        self, Elab: ArrayOrScalar, relativistic: bool = True
    ) -> ChannelKinematics:
        """
        Entrance channel kinematics given projectile incident on target with
        lab energy Elab in MeV.

        Args:
            Elab: The laboratory energy of the projectile in MeV, a scalar
                or an array.
            relativistic: If True (default), use the semi-relativistic
                (Ingemarsson) prescription; otherwise use non-relativistic
                kinematics.

        Returns:
            The entrance channel kinematics.
        """
        kinematics = (
            semi_relativistic_kinematics if relativistic else classical_kinematics
        )
        return kinematics(
            self.target.m0,
            self.projectile.m0,
            Elab,
            Zz=self.target.Z * self.projectile.Z,
        )

    def kinematics_cm(
        self, Ecm: ArrayOrScalar, relativistic: bool = True
    ) -> ChannelKinematics:
        """
        Entrance channel kinematics given a kinetic energy of Ecm in the
        projectile-target center-of-mass frame.

        Args:
            Ecm: The kinetic energy in the center-of-mass frame in MeV, a
                scalar or an array.
            relativistic: If True (default), use the semi-relativistic
                (Ingemarsson) prescription; otherwise use non-relativistic
                kinematics.

        Returns:
            The entrance channel kinematics.
        """
        Zz = self.target.Z * self.projectile.Z
        if relativistic:
            Elab = Ecm * (self.target.m0 + self.projectile.m0) / self.target.m0
            result = semi_relativistic_kinematics(
                self.target.m0, self.projectile.m0, Elab, Zz=Zz
            )
        else:
            result = classical_kinematics_cm(
                self.target.m0, self.projectile.m0, Ecm, Zz=Zz
            )
        assert np.allclose(Ecm, result.Ecm)

        return result

    def kinematics_exit(
        self,
        entrance: ChannelKinematics,
        residual_excitation_energy: float = 0,
        product_excitation_energy: float = 0,
        relativistic: bool = True,
    ) -> ChannelKinematics:
        """
        Exit channel kinematics given entrance channel kinematics and
            excitation energies.

        Args:
            entrance: The entrance channel kinematics.
            residual_excitation_energy: The excitation energy of the residual
                nucleus.
            product_excitation_energy: The excitation energy of the product
                nucleus.
            relativistic: If True (default), use the semi-relativistic
                (Ingemarsson) prescription; otherwise use non-relativistic
                kinematics.

        Returns:
            The kinematics in the exit channel.
        """
        if self.Q is None:
            raise ValueError(
                "kinematics_exit() requires a defined Q-value. "
                f"This reaction ({self.reaction_string}) has Q=None."
            )
        if self.residual is None or self.product is None:
            raise ValueError(
                "kinematics_exit() requires both product and residual to be defined. "
                f"This reaction ({self.reaction_string}) does not have a defined "
                "product and/or residual."
            )
        Ecm = (
            entrance.Ecm
            + self.Q
            - residual_excitation_energy
            - product_excitation_energy
        )
        Elab = (self.residual.m0 + self.product.m0) / self.residual.m0 * Ecm
        kinematics = (
            semi_relativistic_kinematics if relativistic else classical_kinematics
        )
        return kinematics(
            self.residual.m0 + residual_excitation_energy,
            self.product.m0,
            Elab,
            Zz=self.residual.Z * self.product.Z,
        )

    def to_lab_frame(
        self,
        theta_cm: ArrayLike,
        *,
        Ecm: ArrayLike,
        Q: ArrayLike | None = None,
        check: bool = False,
    ) -> jax.Array:
        """Center-of-mass angles (degrees) to lab angles for this reaction's
        masses: :func:`jitr.utils.kinematics.cm_to_lab_frame`. ``Ecm`` is the
        entrance c.m. energy (e.g. ``self.kinematics(Elab).Ecm``), keyword-only
        so that a lab energy cannot be passed by mistake; ``Q`` defaults to
        ``self.Q``."""
        ma, mb, mc, md, Q = self._frame_masses_and_Q(Q, "to_lab_frame")
        return frame_transforms.cm_to_lab_frame(
            theta_cm, ma, mb, mc, md, Ecm, Q, check=check
        )

    def to_cm_frame(
        self,
        theta_lab: ArrayLike,
        *,
        Ecm: ArrayLike,
        Q: ArrayLike | None = None,
        check: bool = False,
    ) -> jax.Array:
        """Lab angles (degrees) to center-of-mass angles for this reaction's
        masses: :func:`jitr.utils.kinematics.lab_to_cm_frame`. ``Ecm`` and
        ``Q`` as for :meth:`to_lab_frame`."""
        ma, mb, mc, md, Q = self._frame_masses_and_Q(Q, "to_cm_frame")
        return frame_transforms.lab_to_cm_frame(
            theta_lab, ma, mb, mc, md, Ecm, Q, check=check
        )

    def _frame_masses_and_Q(
        self, Q: ArrayLike | None, caller: str
    ) -> tuple[float, float, float, float, ArrayLike]:
        """Return ``(ma, mb, mc, md, Q)`` for the lab/CM transformations."""
        if self.product is None or self.residual is None:
            raise ValueError(
                f"{caller}() requires both product and residual to be defined. "
                f"This reaction ({self.reaction_string}) does not have a defined "
                "product and/or residual."
            )
        if Q is None:
            if self.Q is None:
                raise ValueError(
                    f"{caller}() requires a Q-value; this reaction has Q=None."
                )
            Q = self.Q
        return (
            self.projectile.m0,
            self.target.m0,
            self.product.m0,
            self.residual.m0,
            Q,
        )

    def jacobian_lab_to_cm(
        self,
        theta_cm: ArrayLike,
        kinematics: ChannelKinematics,
        Q: ArrayLike | None = None,
        relativistic: bool = False,
        check: bool = False,
    ) -> jax.Array:
        """``dOmega_lab / dOmega_cm`` of the product for this reaction's
        masses: :func:`jitr.utils.kinematics.jacobian_lab_to_cm`. ``Q``
        (including excitation energies) defaults to ``self.Q``."""
        ma, mb, mc, md, Q = self._frame_masses_and_Q(Q, "jacobian_lab_to_cm")
        return frame_transforms.jacobian_lab_to_cm(
            theta_cm, ma, mb, mc, md, kinematics, Q, relativistic, check=check
        )

    def dsigma_lab_to_cm(
        self,
        xs_lab: ArrayLike,
        theta_lab: ArrayLike,
        kinematics: ChannelKinematics,
        Q: ArrayLike | None = None,
        relativistic: bool = False,
        check: bool = False,
    ) -> tuple[jax.Array, jax.Array]:
        """``(xs_cm, theta_cm)`` from a lab cross section of the product for
        this reaction's masses: :func:`jitr.utils.kinematics.dsigma_lab_to_cm`.
        ``Q`` defaults to ``self.Q``."""
        ma, mb, mc, md, Q = self._frame_masses_and_Q(Q, "dsigma_lab_to_cm")
        return frame_transforms.dsigma_lab_to_cm(
            xs_lab, theta_lab, ma, mb, mc, md, kinematics, Q, relativistic, check=check
        )

    def dsigma_cm_to_lab(
        self,
        xs_cm: ArrayLike,
        theta_cm: ArrayLike,
        kinematics: ChannelKinematics,
        Q: ArrayLike | None = None,
        relativistic: bool = False,
        check: bool = False,
    ) -> tuple[jax.Array, jax.Array]:
        """``(xs_lab, theta_lab)`` from a c.m. cross section of the product for
        this reaction's masses: :func:`jitr.utils.kinematics.dsigma_cm_to_lab`.
        ``Q`` defaults to ``self.Q``."""
        ma, mb, mc, md, Q = self._frame_masses_and_Q(Q, "dsigma_cm_to_lab")
        return frame_transforms.dsigma_cm_to_lab(
            xs_cm, theta_cm, ma, mb, mc, md, kinematics, Q, relativistic, check=check
        )

    def __repr__(self) -> str:
        """
        Returns the symbolic representation of the Reaction.

        Returns:
            Symbolic representation.
        """
        return self.reaction_string

    def __str__(self) -> str:
        return self.__repr__()

    def __eq__(self, other: object) -> bool:
        """Checks equality with another Reaction instance.

        Args:
            other: The other Reaction instance to compare.

        Returns:
            True if equal, False otherwise.
        """
        if not isinstance(other, Reaction):
            return False
        return (
            self.target,
            self.projectile,
            self.product,
            self.residual,
            self.process,
        ) == (
            other.target,
            other.projectile,
            other.product,
            other.residual,
            other.process,
        )


class ElasticReaction(Reaction):
    """
    Represents an elastic reaction.

    Args:
        target: The target nucleus.
        projectile: The projectile nucleus.
        mass_kwargs: Keyword arguments forwarded to the mass database.
    """

    def __init__(
        self,
        target: Nucleus | tuple[int, int],
        projectile: Nucleus | tuple[int, int],
        mass_kwargs: dict[str, str] | None = None,
    ) -> None:
        super().__init__(
            target,
            projectile,
            product=None,
            residual=None,
            process="el",
            mass_kwargs=mass_kwargs,
        )


# light nuclei by their usual names
_LIGHT_NUCLEI = {(1, 0): "n", (1, 1): "p", (2, 1): "d", (3, 1): "t", (4, 2): "alpha"}


def symbol(A: int, Z: int, latex: bool = False) -> str:
    """Symbol of a nucleus: ``n, p, d, t, alpha`` for light ones, else ``A-X``
    (with ``latex``, ``\\alpha`` and ``^{A}\\rm{X}``)."""
    name = _LIGHT_NUCLEI.get((A, Z))
    element = periodictable.elements[Z]
    if not latex:
        return name or f"{A}-{element}"
    if name is None:
        return f"^{{{A}}} \\rm{{{element}}}"
    return "\\alpha" if name == "alpha" else name


def cluster_separation_energy(
    target: Nucleus,
    projectile: Nucleus,
    **mass_kwargs: str,
) -> float:
    """Return the separation energy for removing ``projectile`` from ``target``."""
    mf = mass.mass(
        target.A - projectile.A,
        target.Z - projectile.Z,
        **mass_kwargs,
    )[0]
    return mf + projectile.m0 - target.m0
