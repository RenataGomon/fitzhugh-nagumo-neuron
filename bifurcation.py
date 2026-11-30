"""Hopf bifurcation analysis of the FHN model with respect to the current I.

Analytical part (exact formulas, evaluated in floating point):
  * Hopf points: trace J = 0 on the equilibrium branch, i.e.
        v_H = +-sqrt(1 - eps*b),  I_H = v_H^3/3 + (1/b - 1) v_H + a/b,
    with omega_0^2 = det J = eps (1 - eps b^2) > 0.
  * Transversality: d Re(lambda)/dI = -v_H / (v_H^2 + 1/b - 1) != 0.
  * First Lyapunov coefficient l1 (Kuznetsov's invariant formula), both
    in closed form and from the general multilinear formula.

Numerical part (observations, not theorems):
  * forward/backward continuation sweeps in I with RK45 to locate stable
    oscillations and hysteresis;
  * unstable limit cycles via backward-time RK45 integration;
  * a bistability example close to the first Hopf point.

Run from the repository root:
    python bifurcation.py            # analysis + all figures (~1-2 min)
    python bifurcation.py --verify   # analytic checks only (fast)

All quantities are dimensionless.
"""

import argparse
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp
from scipy.signal import find_peaks

from model import DEFAULT_PARAMS, FHNParameters, fitzhugh_nagumo_rhs
from stability import (
    COLOR_MUTED,
    COLOR_STABLE,
    COLOR_UNSTABLE,
    current_for_voltage,
    equilibria,
    jacobian,
    sweep_currents,
)


PROJECT_ROOT = Path(__file__).resolve().parent
FIGURE_DIR = PROJECT_ROOT / "figures"

# Solver settings shared by all simulations in this module.
RTOL = 1e-9
ATOL = 1e-11
MAX_STEP = 0.5

# Continuation sweep: integrate T_TRANSIENT, then measure on T_MEASURE.
T_TRANSIENT = 2000.0
T_MEASURE = 300.0
OSCILLATION_THRESHOLD = 1e-3  # minimum resolved backward-time orbit extent
# Large spiking attractors have peak-to-peak v above 3 for the default model.
# At a Hopf point the finite observation window can also contain small transients.
SPIKE_RANGE_THRESHOLD = 1.0
PERTURBATION = 1e-2  # kick added to v when the current state is near an
#                      unstable equilibrium (so the sweep can leave it)

# Bistability demonstration (between the fold of cycles and I_H1).
BISTABLE_CURRENT = 0.325
BISTABLE_TIME = 600.0


@dataclass(frozen=True)
class HopfPoint:
    current: float
    v: float
    w: float
    omega: float
    transversality: float  # d Re(lambda) / dI at the Hopf point
    lyapunov_l1: float  # closed form
    lyapunov_l1_general: float  # general multilinear formula

    @property
    def kind(self) -> str:
        if self.lyapunov_l1 > 0:
            return "subcritical"
        if self.lyapunov_l1 < 0:
            return "supercritical"
        return "degenerate (l1 = 0)"


# ---------------------------------------------------------------- analytics


def hopf_points(params: FHNParameters = DEFAULT_PARAMS) -> list[HopfPoint]:
    """Hopf points of the equilibrium branch, sorted by current."""
    eps, b = params.epsilon, params.b
    if 1.0 - eps * b <= 0.0:
        return []
    omega_squared = eps * (1.0 - eps * b**2)
    if omega_squared <= 0.0:
        return []  # trace = 0 but det <= 0: not a Hopf point
    omega = float(np.sqrt(omega_squared))
    points = []
    for v_h in (-np.sqrt(1.0 - eps * b), np.sqrt(1.0 - eps * b)):
        points.append(
            HopfPoint(
                current=float(current_for_voltage(v_h, params)),
                v=float(v_h),
                w=float((v_h + params.a) / params.b),
                omega=omega,
                transversality=float(-v_h / (v_h**2 + 1.0 / b - 1.0)),
                lyapunov_l1=lyapunov_closed_form(params),
                lyapunov_l1_general=lyapunov_general(v_h, params),
            )
        )
    return sorted(points, key=lambda point: point.current)


def lyapunov_closed_form(params: FHNParameters = DEFAULT_PARAMS) -> float:
    """l1 = (2 b (1 - eps b) / (1 - eps b^2) - 1) / (2 omega (1 + eps)).

    Derived in report/sections/asya.tex with q normalized so that
    <q, q> = 1 (Kuznetsov's convention); identical at both Hopf points.
    Only the sign of l1 is invariant under rescaling q.
    """
    eps, b = params.epsilon, params.b
    omega = np.sqrt(eps * (1.0 - eps * b**2))
    bracket = 2.0 * b * (1.0 - eps * b) / (1.0 - eps * b**2) - 1.0
    return float(bracket / (2.0 * omega * (1.0 + eps)))


def _multilinear_forms(v_h: float):
    """Quadratic B and cubic C forms of the RHS at v = v_h.

    With u = v - v_h, the v-equation contains -v_h u^2 - u^3/3, so
    B(x, y) = (-2 v_h x1 y1, 0) and C(x, y, z) = (-2 x1 y1 z1, 0).
    verify() checks these against model.fitzhugh_nagumo_rhs.
    """

    def form_b(x, y):
        return np.array([-2.0 * v_h * x[0] * y[0], 0.0], dtype=complex)

    def form_c(x, y, z):
        return np.array([-2.0 * x[0] * y[0] * z[0], 0.0], dtype=complex)

    return form_b, form_c


def lyapunov_general(v_h: float, params: FHNParameters = DEFAULT_PARAMS) -> float:
    """First Lyapunov coefficient from Kuznetsov's invariant formula.

    l1 = Re[<p, C(q,q,qbar)> - 2 <p, B(q, A^{-1} B(q,qbar))>
            + <p, B(qbar, (2 i w - A)^{-1} B(q,q))>] / (2 w),
    with A q = i w q, A^T p = -i w p, <p, q> = conj(p) . q = 1.
    """
    matrix = jacobian((v_h, 0.0), params)
    omega = float(np.sqrt(np.linalg.det(matrix)))
    values, vectors = np.linalg.eig(matrix)
    q = vectors[:, np.argmax(values.imag)]
    values_t, vectors_t = np.linalg.eig(matrix.T)
    p = vectors_t[:, np.argmin(values_t.imag)]
    p = p / np.conj(np.vdot(p, q))  # enforce conj(p).q = 1
    assert abs(np.vdot(p, q) - 1.0) < 1e-12

    form_b, form_c = _multilinear_forms(v_h)
    q_bar = np.conj(q)
    term_c = np.vdot(p, form_c(q, q, q_bar))
    term_b1 = np.vdot(p, form_b(q, np.linalg.solve(matrix, form_b(q, q_bar))))
    resolvent = 2j * omega * np.eye(2) - matrix
    term_b2 = np.vdot(p, form_b(q_bar, np.linalg.solve(resolvent, form_b(q, q))))
    return float(np.real(term_c - 2.0 * term_b1 + term_b2) / (2.0 * omega))


# ------------------------------------------------------------- simulations


def _rhs(current: float, params: FHNParameters, direction: float = 1.0):
    return lambda t, state: direction * fitzhugh_nagumo_rhs(t, state, current, params)


def _integrate(current, state, t_end, params, direction=1.0, dense=False):
    solution = solve_ivp(
        _rhs(current, params, direction),
        (0.0, t_end),
        state,
        method="RK45",
        rtol=RTOL,
        atol=ATOL,
        max_step=MAX_STEP,
        dense_output=dense,
    )
    if not solution.success or not np.all(np.isfinite(solution.y)):
        raise RuntimeError(f"RK45 failed at I={current}: {solution.message}")
    return solution


def local_extrema_extent(v):
    """Return the lowest interior minimum and highest interior maximum."""
    maxima, _ = find_peaks(v)
    minima, _ = find_peaks(-v)
    if not maxima.size or not minima.size:
        return None
    return float(v[minima].min()), float(v[maxima].max())


def attractor_extent(current, state, params=DEFAULT_PARAMS):
    """Return (v_min, v_max, final_state), with NaNs for missing extrema."""
    solution = _integrate(current, state, T_TRANSIENT + T_MEASURE, params, dense=True)
    sample = np.linspace(T_TRANSIENT, T_TRANSIENT + T_MEASURE, 6001)
    v = solution.sol(sample)[0]
    extent = local_extrema_extent(v)
    if extent is None:
        extent = (np.nan, np.nan)
    return (*extent, solution.y[:, -1])


def continuation_sweep(currents, params=DEFAULT_PARAMS):
    """Natural-parameter continuation of the attractor along `currents`.

    Each run starts from the final state of the previous one. If that state
    is (numerically) an unstable equilibrium, v is kicked by PERTURBATION.
    """
    state = equilibria(float(currents[0]), params)[0]
    rows = []
    for current in currents:
        eq = equilibria(float(current), params)[0]
        eq_unstable = np.trace(jacobian(eq, params)) > 0.0
        if eq_unstable and np.linalg.norm(state - eq) < PERTURBATION:
            state = eq + np.array([PERTURBATION, 0.0])
        v_min, v_max, state = attractor_extent(float(current), state, params)
        rows.append((float(current), v_min, v_max))
    return np.array(rows)


def unstable_cycle(current, params=DEFAULT_PARAMS, t_end=4000.0, return_orbit=False):
    """Unstable limit cycle around a stable focus via backward integration.

    In reversed time the stable equilibrium repels and an unstable cycle
    attracts. Returns (v_min, v_max) or None if no bounded, settled orbit.
    """
    eq = equilibria(current, params)[0]
    if np.trace(jacobian(eq, params)) >= 0.0:
        return None
    escape = lambda t, y: abs(y[0]) - 3.0  # noqa: E731 - leaves the region
    escape.terminal = True
    solution = solve_ivp(
        _rhs(current, params, -1.0), (0.0, t_end), eq + np.array([1e-3, 0.0]),
        method="RK45", rtol=RTOL, atol=ATOL, max_step=MAX_STEP,
        events=escape, dense_output=True,
    )
    if solution.status != 0:
        return None
    late_state = solution.sol(np.linspace(t_end - 400, t_end, 4001))
    earlier = solution.sol(np.linspace(t_end - 800, t_end - 400, 4001))[0]
    late_extent = local_extrema_extent(late_state[0])
    earlier_extent = local_extrema_extent(earlier)
    if late_extent is None or earlier_extent is None:
        return None
    late_range = late_extent[1] - late_extent[0]
    earlier_range = earlier_extent[1] - earlier_extent[0]
    if late_range < OSCILLATION_THRESHOLD:
        return None
    if abs(late_range - earlier_range) > 1e-3:
        return None  # not yet converged
    if return_orbit:
        return late_state
    return late_extent


# ----------------------------------------------------------------- figures


def _sweep_grid(hopf):
    coarse = np.arange(0.0, 1.8001, 0.02)
    fine = [np.arange(h.current - 0.03, h.current + 0.03, 0.002) for h in hopf]
    return np.unique(np.round(np.concatenate([coarse, *fine]), 6))


def save_bifurcation_diagram(hopf, up, down, unstable, params=DEFAULT_PARAMS):
    currents = np.linspace(0.0, 1.8, 1801)
    branch = sweep_currents(currents, params)
    unstable_mask = (currents > hopf[0].current) & (currents < hopf[1].current)

    fig, axes = plt.subplots(
        1, 2, figsize=(12, 5), layout="constrained",
        gridspec_kw={"width_ratios": [2, 1]},
    )
    for axis in axes:
        v_stable = np.where(unstable_mask, np.nan, branch["v"])
        v_unstable = np.where(unstable_mask, branch["v"], np.nan)
        axis.plot(currents, v_stable, color=COLOR_STABLE, lw=2,
                  label="stable equilibrium")
        axis.plot(currents, v_unstable, color=COLOR_STABLE, lw=1.5, ls="--",
                  label="unstable equilibrium")
        for rows, marker, label in ((up, "^", "stable cycle, I increasing"),
                                    (down, "v", "stable cycle, I decreasing")):
            osc = rows[:, 2] - rows[:, 1] > SPIKE_RANGE_THRESHOLD
            axis.plot(rows[osc, 0], rows[osc, 2], marker, ms=4,
                      color=COLOR_UNSTABLE, mfc="none" if marker == "v" else COLOR_UNSTABLE,
                      ls="none", label=f"{label} (max/min v)")
            axis.plot(rows[osc, 0], rows[osc, 1], marker, ms=4,
                      color=COLOR_UNSTABLE, mfc="none" if marker == "v" else COLOR_UNSTABLE,
                      ls="none")
        if len(unstable):
            axis.plot(unstable[:, 0], unstable[:, 1], "o", ms=3, color=COLOR_MUTED,
                      mfc="none", ls="none", label="unstable cycle (backward time)")
            axis.plot(unstable[:, 0], unstable[:, 2], "o", ms=3, color=COLOR_MUTED,
                      mfc="none", ls="none")
        for point in hopf:
            axis.plot(point.current, point.v, "s", ms=7, color="black")
        axis.grid(alpha=0.25)
        axis.set_xlabel("Applied current I (dimensionless)")

    for point in hopf:
        axes[0].annotate(rf"$H$: $I\approx{point.current:.4f}$",
                         xy=(point.current, point.v), xytext=(6, -16),
                         textcoords="offset points", fontsize=9)
    axes[0].set_ylabel("v (dimensionless)")
    axes[0].set_xlim(0.0, 1.8)
    axes[0].set_title(f"Bifurcation diagram (a={params.a}, b={params.b}, ε={params.epsilon})")
    axes[0].legend(fontsize=8, loc="upper left")

    left = hopf[0].current
    axes[1].set_xlim(left - 0.012, left + 0.006)
    axes[1].set_ylim(-2.3, 2.3)
    axes[1].xaxis.set_major_locator(plt.MaxNLocator(4))
    axes[1].set_title("Zoom near the first Hopf point")

    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    destination = FIGURE_DIR / "bifurcation_diagram_I.png"
    fig.savefig(destination, dpi=250, bbox_inches="tight")
    plt.close(fig)
    return destination


def save_bistability_figure(params=DEFAULT_PARAMS):
    current = BISTABLE_CURRENT
    eq = equilibria(current, params)[0]
    starts = {
        "near equilibrium: (v*+0.1, w*)": eq + np.array([0.1, 0.0]),
        "far from equilibrium: (2.0, 0.5)": np.array([2.0, 0.5]),
    }
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
    styles = (COLOR_STABLE, COLOR_UNSTABLE)
    summary = []
    for (label, start), color in zip(starts.items(), styles):
        sol = _integrate(current, start, BISTABLE_TIME, params, dense=True)
        t = np.linspace(0.0, BISTABLE_TIME, 6001)
        v, w = sol.sol(t)
        axes[0].plot(t, v, color=color, lw=1.3, label=label)
        axes[1].plot(v, w, color=color, lw=1.0, label=label)
        summary.append((label, float(np.ptp(v[t > BISTABLE_TIME - 100]))))

    cycle = unstable_cycle(current, params)
    orbit = unstable_cycle(current, params, return_orbit=True)
    if orbit is not None:
        axes[1].plot(orbit[0], orbit[1], "--", color=COLOR_MUTED, lw=1.0,
                     label="unstable cycle (basin boundary)")
    axes[1].plot(eq[0], eq[1], "s", color="black", ms=4, label="stable equilibrium")
    axes[0].set_xlabel("Time t (dimensionless)")
    axes[0].set_ylabel("v (dimensionless)")
    axes[0].set_title(f"Bistability at I = {current} (< I_H1)")
    axes[1].set_xlabel("v (dimensionless)")
    axes[1].set_ylabel("w (dimensionless)")
    axes[1].set_title("Phase plane")
    for axis in axes:
        axis.grid(alpha=0.25)
        axis.legend(fontsize=8, loc="upper right")

    destination = FIGURE_DIR / "hopf_bistability.png"
    fig.savefig(destination, dpi=250, bbox_inches="tight")
    plt.close(fig)
    return destination, summary, cycle


# -------------------------------------------------------------------- main


def print_hopf(points):
    for index, point in enumerate(points, 1):
        print(f"Hopf point H{index}:")
        print(f"  I_H = {point.current:.8f},  (v_H, w_H) = ({point.v:.8f}, {point.w:.8f})")
        print(f"  eigenvalues = +-i*{point.omega:.8f},  period 2pi/omega = "
              f"{2 * np.pi / point.omega:.4f}")
        print(f"  transversality d Re(lambda)/dI = {point.transversality:+.6f}")
        print(f"  l1 closed form = {point.lyapunov_l1:+.6f},  "
              f"general formula = {point.lyapunov_l1_general:+.6f}  -> {point.kind}")


def verify(params: FHNParameters = DEFAULT_PARAMS) -> None:
    points = hopf_points(params)
    print_hopf(points)
    rng = np.random.default_rng(0)
    worst_form = 0.0
    for point in points:
        # Trace vanishes, determinant equals omega^2.
        matrix = jacobian((point.v, point.w), params)
        assert abs(np.trace(matrix)) < 1e-12
        assert abs(np.linalg.det(matrix) - point.omega**2) < 1e-12
        assert abs(point.lyapunov_l1 - point.lyapunov_l1_general) < 1e-10
        # Transversality versus a finite difference of Re(lambda)(I).
        h = 1e-6
        re = [np.max(np.linalg.eigvals(jacobian(equilibria(point.current + s, params)[0],
                                                params)).real) for s in (-h, h)]
        assert abs((re[1] - re[0]) / (2 * h) - point.transversality) < 1e-6
        # Taylor forms B, C reproduce model.py exactly (cubic RHS).
        form_b, form_c = _multilinear_forms(point.v)
        base = np.array([point.v, point.w])
        for _ in range(20):
            x = rng.normal(scale=0.3, size=2)
            exact = (fitzhugh_nagumo_rhs(0, base + x, point.current, params)
                     - fitzhugh_nagumo_rhs(0, base, point.current, params)
                     - matrix @ x)
            taylor = 0.5 * form_b(x, x).real + form_c(x, x, x).real / 6.0
            worst_form = max(worst_form, float(np.max(np.abs(exact - taylor))))
    assert worst_form < 1e-12
    print(f"\nChecks OK (trace=0, det=omega^2, l1 formulas agree, "
          f"transversality vs finite difference, max Taylor-form error {worst_form:.1e}).")


def main() -> None:
    params = DEFAULT_PARAMS
    print(f"Parameters: {params}")
    print(f"Solver: RK45, rtol={RTOL}, atol={ATOL}, max_step={MAX_STEP}; "
          f"transient {T_TRANSIENT:g}, window {T_MEASURE:g}\n")
    hopf = hopf_points(params)
    print_hopf(hopf)

    grid = _sweep_grid(hopf)
    print(f"\nContinuation sweeps over {len(grid)} values of I ...")
    up = continuation_sweep(grid, params)
    down = continuation_sweep(grid[::-1], params)[::-1]

    for direction, rows in (("increasing", up), ("decreasing", down)):
        osc = rows[rows[:, 2] - rows[:, 1] > SPIKE_RANGE_THRESHOLD, 0]
        if osc.size:
            print(f"  I {direction}: large spikes observed for I in "
                  f"[{osc.min():.3f}, {osc.max():.3f}]")
        else:
            print(f"  I {direction}: no large spikes observed")

    unstable = []
    for point in hopf:
        side = -1.0 if point.transversality > 0 else 1.0  # stable side of H
        misses = 0  # very close to H the backward orbit converges too slowly
        for offset in np.arange(0.0005, 0.03, 0.0005):
            current = point.current + side * offset
            cycle = unstable_cycle(current, params)
            if cycle is None:
                misses += 1
                if misses >= 3 and any(abs(c - point.current) < 0.05 for c, *_ in unstable):
                    break
                continue
            misses = 0
            unstable.append((current, *cycle))
    unstable = np.array(unstable)
    if len(unstable):
        for point in hopf:
            near = unstable[np.abs(unstable[:, 0] - point.current) < 0.05]
            if len(near):
                print(f"  unstable cycle near I_H={point.current:.4f}: "
                      f"found for I in [{near[:, 0].min():.4f}, {near[:, 0].max():.4f}]")

    path = save_bifurcation_diagram(hopf, up, down, unstable, params)
    print(f"Saved {path.relative_to(PROJECT_ROOT)}")
    path, summary, cycle = save_bistability_figure(params)
    for label, ptp in summary:
        print(f"  I={BISTABLE_CURRENT}, start {label}: late peak-to-peak v = {ptp:.4f}")
    print(f"  unstable cycle at I={BISTABLE_CURRENT}: v in {cycle}")
    print(f"Saved {path.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--verify", action="store_true",
                        help="Analytic checks only; no simulations or figures.")
    args = parser.parse_args()
    if args.verify:
        verify()
    else:
        main()
