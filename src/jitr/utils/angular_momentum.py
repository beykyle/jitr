"""Angular-momentum coupling coefficients for integer and half-integer spins.

Arguments are angular momenta and projections as given (``0.5``, ``1``,
``1.5``, ...). Internally they are doubled to integers, so half-integers are
exact and symbols with the same arguments are evaluated once (cached).
"""

from __future__ import annotations

import functools

import numpy as np
from sympy import Rational
from sympy.physics.wigner import wigner_3j as _sympy_3j
from sympy.physics.wigner import wigner_6j as _sympy_6j

__all__ = ["clebsch_gordan", "doubled", "hat", "wigner_3j", "wigner_6j"]


def doubled(x) -> int:
    """``2 x`` as an exact integer, for an integer or half-integer ``x``."""
    return round(2 * x)


def hat(x):
    r""":math:`\hat x = \sqrt{2x + 1}`."""
    return np.sqrt(2 * x + 1)


@functools.cache
def _symbol(kind: str, *doubled_args: int) -> float:
    args = [Rational(a, 2) for a in doubled_args]
    return float(_sympy_3j(*args) if kind == "3j" else _sympy_6j(*args))


def wigner_3j(j1, j2, j3, m1, m2, m3) -> float:
    r"""The 3j symbol :math:`\begin{pmatrix} j_1 & j_2 & j_3 \\ m_1 & m_2 & m_3
    \end{pmatrix}`."""
    return _symbol("3j", *map(doubled, (j1, j2, j3, m1, m2, m3)))


def wigner_6j(j1, j2, j3, j4, j5, j6) -> float:
    r"""The 6j symbol :math:`\begin{Bmatrix} j_1 & j_2 & j_3 \\ j_4 & j_5 & j_6
    \end{Bmatrix}`."""
    return _symbol("6j", *map(doubled, (j1, j2, j3, j4, j5, j6)))


def clebsch_gordan(j1, m1, j2, m2, j, m) -> float:
    r""":math:`\langle j_1 m_1\, j_2 m_2 | j m\rangle`, from a 3j symbol."""
    phase = (-1) ** round(j1 - j2 + m)
    return phase * hat(j) * wigner_3j(j1, j2, j, m1, m2, -m)
