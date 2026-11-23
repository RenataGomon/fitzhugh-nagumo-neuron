"""Baseline RK45 simulations of the dimensionless FitzHugh–Nagumo model.

Run from the repository root:
    python simulation.py
    python simulation.py --verify
    python simulation.py --pulse

Default: save three constant-current time-series figures.
--verify: three-level numerical refinement check.
--pulse: simulate a finite rectangular stimulus and save an additional figure.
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

# Dimensionless, qualitative stimulus; NOT calibrated to Allen's 210 pA or 1 s.
PULSE_ON = 25.0
PULSE_OFF = 175.0
PULSE_END = 240.0
PULSE_AMPLITUDE = 0.5
PULSE_OUTPUT_STEP = 0.05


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



def simulate_rectangular_pulse(
    amplitude: float = PULSE_AMPLITUDE,
    on: float = PULSE_ON,
    off: float = PULSE_OFF,
    end: float = PULSE_END,
    initial_state=INITIAL_STATE,
    params: FHNParameters = DEFAULT_PARAMS,
):
    """Integrate a finite pulse as three contiguous constant-current problems.

    RK45 never has to step across a discontinuity: one integration ends
    exactly where the next begins, keeping (v,w) continuous at both edges.
    Returns a common time grid, state array (2,N), and input waveform (N,).
    All quantities are dimensionless.
    """
    if not (0.0 < on < off < end):
        raise ValueError("Require 0 < on < off < end")
    if not np.isfinite(amplitude):
        raise ValueError("Pulse amplitude must be finite")

    segments = (
        (0.0, on, 0.0),
        (on, off, amplitude),
        (off, end, 0.0),
    )
    all_times = []
    all_states = []
    state = np.asarray(initial_state, dtype=float)

    for index, (start, stop, current) in enumerate(segments):
        count = int(round((stop - start) / PULSE_OUTPUT_STEP)) + 1
        times = np.linspace(start, stop, count)

        solution = solve_ivp(
            fun=lambda t, x: fitzhugh_nagumo_rhs(
                t, x, current=current, params=params
            ),
            t_span=(start, stop),
            y0=state,
            t_eval=times,
            method="RK45",
            rtol=RTOL,
            atol=ATOL,
            max_step=MAX_STEP,
        )
        if not solution.success or not np.all(np.isfinite(solution.y)):
            raise RuntimeError(
                f"RK45 pulse segment {index + 1} failed: {solution.message}"
            )

        # The initial point of each later segment duplicates the previous end.
        skip = 0 if index == 0 else 1
        all_times.append(solution.t[skip:])
        all_states.append(solution.y[:, skip:])
        state = solution.y[:, -1].copy()

    time = np.concatenate(all_times)
    states = np.hstack(all_states)
    applied_current = np.where(
        (time >= on) & (time < off), amplitude, 0.0
    )
    return time, states, applied_current


def run_pulse_experiment() -> None:
    """Plot the model's response before, during, and after a finite pulse."""
    time, states, applied_current = simulate_rectangular_pulse()

    fig, axes = plt.subplots(
        3, 1, figsize=(11, 8), sharex=True,
        gridspec_kw={"height_ratios": [3, 2, 1]},
        layout="constrained",
    )

    axes[0].plot(time, states[0], lw=1.1)
    axes[0].set_ylabel("v (dimensionless)")
    axes[0].set_title(
        "FitzHugh–Nagumo response to a rectangular input (dimensionless)"
    )

    axes[1].plot(time, states[1], lw=1.1)
    axes[1].set_ylabel("w (dimensionless)")

    axes[2].step(time, applied_current, where="post", lw=1.3)
    axes[2].set_ylabel("I(t) (dimensionless)")
    axes[2].set_xlabel("Time t (dimensionless)")

    for axis in axes:
        axis.axvspan(PULSE_ON, PULSE_OFF, alpha=0.12)
        axis.set_xlim(0.0, PULSE_END)
        axis.grid(alpha=0.25)

    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    figure_path = FIGURE_DIR / "fhn_rectangular_pulse.png"
    fig.savefig(figure_path, dpi=250, bbox_inches="tight")
    plt.close(fig)

    during = (time >= PULSE_ON) & (time < PULSE_OFF)
    after = time >= PULSE_OFF
    print("Dimensionless rectangular-pulse simulation:")
    print(f"Parameters: {DEFAULT_PARAMS}")
    print(f"Initial state: {INITIAL_STATE}")
    print(f"Input: I(t)=0 before t={PULSE_ON:g},")
    print(f"       I(t)={PULSE_AMPLITUDE:g} from t={PULSE_ON:g} to {PULSE_OFF:g},")
    print(f"       I(t)=0 after t={PULSE_OFF:g}; end t={PULSE_END:g}.")
    print(f"Solver: RK45, rtol={RTOL}, atol={ATOL}, max_step={MAX_STEP}")
    print(f"Output points: {len(time)}")
    print(f"During pulse: v_min={states[0, during].min():.5f}, "
          f"v_max={states[0, during].max():.5f}")
    print(f"Final state: v={states[0, -1]:.5f}, w={states[1, -1]:.5f}")
    print(f"Post-pulse v range: {states[0, after].min():.5f} "
          f"to {states[0, after].max():.5f}")
    print(f"Figure saved: {figure_path.relative_to(PROJECT_ROOT)}")
    print("This is qualitative only; model t and I are not seconds or pA.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--verify",
        action="store_true",
        help="Compare three RK45 refinement levels; do not write figures.",
    )
    modes.add_argument(
        "--pulse",
        action="store_true",
        help="Simulate a dimensionless rectangular current pulse.",
    )
    args = parser.parse_args()
    if args.verify:
        verify_convergence()
    elif args.pulse:
        run_pulse_experiment()
    else:
        main()
