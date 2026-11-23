"""Baseline RK45 simulations of the dimensionless FitzHugh–Nagumo model.

Run from the repository root:
    python simulation.py
    python simulation.py --verify

The second command runs a three-level numerical refinement check.
Outputs three reproducible time-series figures in figures/.
All time, state variables, and applied currents are dimensionless.
"""

import argparse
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
    *,
    rtol: float = RTOL,
    atol: float = ATOL,
    max_step: float = MAX_STEP,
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
        rtol=rtol,
        atol=atol,
        max_step=max_step,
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


def verify_convergence() -> None:
    """Compare successive RK45 refinements on the same 5001-point time grid.

    This is an empirical convergence check, not a rigorous bound against
    the unknown exact solution.
    """
    settings = (
        (1e-8, 1e-10, 0.5),
        (1e-10, 1e-12, 0.25),
        (1e-12, 1e-14, 0.125),
    )
    print("Numerical convergence check (RK45)")
    print("All runs: a=0.7, b=0.8, epsilon=0.08;")
    print("y(0)=(-1, -0.5); t=[0,250]; 5001 common output times.")
    print("Rows: I, max norm base/refined, max norm refined/finest,")
    print("      late-time v variation [150,250] for the three levels.\n")
    print(
        "I      max |base-refined|   max |refined-finest|"
        "      late v variation (base / refined / finest)"
    )

    for current in CURRENT_VALUES:
        solutions = [
            simulate_current(
                current, rtol=rtol, atol=atol, max_step=max_step
            )
            for rtol, atol, max_step in settings
        ]
        # Max absolute difference across both state variables and all times.
        diff_01 = float(
            np.max(np.abs(solutions[0].y - solutions[1].y))
        )
        diff_12 = float(
            np.max(np.abs(solutions[1].y - solutions[2].y))
        )
        variations = [
            float(np.ptp(sol.y[0, sol.t >= 150.0]))
            for sol in solutions
        ]

        print(
            f"{current:<4g}   {diff_01:>15.8e}   {diff_12:>19.8e}   "
            + " / ".join(f"{value:.8f}" for value in variations)
        )

    print("\nA decrease in differences supports numerical convergence,")
    print("but does not prove a rigorous global error bound.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Compare three RK45 refinement levels; do not write figures.",
    )
    args = parser.parse_args()
    if args.verify:
        verify_convergence()
    else:
        main()
