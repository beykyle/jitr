"""Shared type aliases used throughout jitr."""

from __future__ import annotations

from typing import TypeAlias

import jax
import numpy as np
import numpy.typing as npt

#: 1-D array of 64-bit floats.
FloatArray: TypeAlias = npt.NDArray[np.float64]

#: 1-D (or N-D) array of 128-bit complex numbers.
ComplexArray: TypeAlias = npt.NDArray[np.complex128]

#: A real scalar or a real-valued array (numpy, or jax when traced) - used for
#: radial grid inputs and real-valued potential outputs.
ArrayOrScalar: TypeAlias = float | FloatArray | jax.Array

#: A complex scalar or a complex-valued array (numpy or jax) - used for complex
#: potential outputs.
PotentialArray: TypeAlias = complex | ComplexArray | jax.Array

#: The ``(central, spin_orbit, coulomb)`` parameter tuples that a global
#: optical model's ``calculate_params`` returns for one energy.
ModelParams: TypeAlias = tuple[tuple[float, ...], tuple[float, ...], tuple[float, ...]]
