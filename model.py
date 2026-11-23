"""Dimensionless FitzHugh–Nagumo neuron model.

The agreed equations are
    dv/dt = v - v**3 / 3 - w + I
    dw/dt = epsilon * (v + a - b*w)

The state (v, w), time t, and applied input I are dimensionless.
Do not equate v with millivolts or I with picoamperes without calibration.

Reference: report/sections/renata.tex (model definition and sources).
"""

from dataclasses import dataclass
from math import isfinite
from typing import Callable, Sequence

import numpy as np


@dataclass(frozen=True)
class FHNParameters:
    """Parameters shared across the project (dimensionless)."""

    a: float = 0.7
    b: float = 0.8
    epsilon: float = 0.08

    def __post_init__(self) -> None:
        if not all(isfinite(value) for value in (self.a, self.b, self.epsilon)):
            raise ValueError("Model parameters must be finite")
        if self.b <= 0 or self.epsilon <= 0:
            raise ValueError("This project requires b > 0 and epsilon > 0")


DEFAULT_PARAMS = FHNParameters()

# A callable input takes (time, state), supporting both pulses and feedback.
CurrentInput = float | Callable[[float, Sequence[float]], float]


def fitzhugh_nagumo_rhs(
    t: float,
    state: Sequence[float],
    current: CurrentInput,
    params: FHNParameters = DEFAULT_PARAMS,
) -> np.ndarray:
    """Return [dv/dt, dw/dt] for the dimensionless neuron model.

    Parameters
    ----------
    t : float
        Dimensionless time; used when current is time-dependent.
    state : sequence of two floats
        State [v, w], with both variables dimensionless.
    current : float or callable
        Constant dimensionless current, or function current(t, state).
        The callable convention also supports state-feedback control.
    params : FHNParameters
        Shared model parameters, defaulting to a=0.7, b=0.8,
        epsilon=0.08.

    Returns
    -------
    numpy.ndarray
        Array [dv/dt, dw/dt] suitable for scipy.integrate.solve_ivp.
    """
    v, w = state
    applied_current = current(t, state) if callable(current) else current

    dv_dt = v - v**3 / 3.0 - w + applied_current
    dw_dt = params.epsilon * (v + params.a - params.b * w)
    return np.array([dv_dt, dw_dt], dtype=float)
