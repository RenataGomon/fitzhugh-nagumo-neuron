"""Baseline RK45 simulations of the dimensionless FitzHugh–Nagumo model.

Run from the repository root:
    python simulation.py

Outputs three reproducible time-series figures in figures/.
All time, state variables, and applied currents are dimensionless.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp

from model import DEFAULT_PARAMS, FHNParameters, fitzhugh_nagumo_rhs


PROJECT_ROOT = Path(__file__).resolve().parent
FIGURE_DIR = PROJECT_ROOT / "figures"

CURRENT_VALUES = (0.0, 0.5, 1.5)
INITIAL_STATE = (-1.0, -0.5)  # [v(0), w(0)]
TIME_SPAN = (0.0, 250.0)
NUM_SAMPLES = 5001
RTOL = 1e-8
ATOL = 1e-10
MAX_STEP = 0.5


def simulate_current(
    current: float,
    initial_state=INITIAL_STATE,
    time_span=TIME_SPAN,
    params: FHNParameters = DEFAULT_PARAMS,
):
    """Solve the model for a constant dimensionless current with RK45."""
    sample_times = np.linspace(time_span[0], time_span[1], NUM_SAMPLES)

    solution = solve_ivp(
        fun=lambda t, state: fitzhugh_nagumo_rhs(
            t, state, current=current, params=params
        ),
        t_span=time_span,
        y0=initial_state,
        method="RK45",
        t_eval=sample_times,
        rtol=RTOL,
        atol=ATOL,
        max_step=MAX_STEP,
    )
    if not solution.success:
        raise RuntimeError(f"RK45 failed for I={current}: {solution.message}")
    if not np.all(np.isfinite(solution.y)):
        raise RuntimeError(f"Non-finite state values for I={current}")
    return solution


def save_time_series(solution, current: float) -> Path:
    """Plot both state variables against dimensionless model time."""
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(
        2, 1, sharex=True, figsize=(10, 6), layout="constrained"
    )

    axes[0].plot(solution.t, solution.y[0], linewidth=1.2)
    axes[0].set_ylabel("v (dimensionless)")
    axes[0].set_title(f"FitzHugh–Nagumo model — constant I = {current:g}")

    axes[1].plot(solution.t, solution.y[1], linewidth=1.2)
    axes[1].set_ylabel("w (dimensionless)")
    axes[1].set_xlabel("Time t (dimensionless)")

    for axis in axes:
        axis.grid(alpha=0.3)
        axis.set_xlim(TIME_SPAN)

    filename = f"fhn_I_{str(current).replace('.', 'p')}.png"
    destination = FIGURE_DIR / filename
    fig.savefig(destination, dpi=250, bbox_inches="tight")
    plt.close(fig)
    return destination


def main() -> None:
    print("Model: dv/dt = v - v^3/3 - w + I")
    print("       dw/dt = epsilon * (v + a - b*w)")
    print(f"Parameters: {DEFAULT_PARAMS}")
    print(f"Initial state: {INITIAL_STATE}, time span: {TIME_SPAN}")
    print(
        f"Solver: RK45, rtol={RTOL}, atol={ATOL}, "
        f"max_step={MAX_STEP}, samples={NUM_SAMPLES}"
    )
    print("All quantities are dimensionless.\n")

    for current in CURRENT_VALUES:
        solution = simulate_current(current)
        path = save_time_series(solution, current)

        # A numerical observation, NOT a formal stability classification.
        late_times = solution.t >= 150.0
        late_v = solution.y[0, late_times]
        variation = float(np.ptp(late_v))
        print(
            f"I={current:g}: success={solution.success}; "
            f"v range for 150<=t<=250: "
            f"[{late_v.min():.5f}, {late_v.max():.5f}], "
            f"variation={variation:.5f}; "
            f"saved {path.relative_to(PROJECT_ROOT)}"
        )


if __name__ == "__main__":
    main()
