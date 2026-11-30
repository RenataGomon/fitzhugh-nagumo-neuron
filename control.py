"""Feedback stabilization and parameter sensitivity analysis for FitzHugh-Nagumo model."""

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp, trapezoid

from model import DEFAULT_PARAMS, FHNParameters, fitzhugh_nagumo_rhs
from phase_portraits import find_equilibrium

FIGURES_DIR = Path("figures")


@dataclass
class StabilizationMetrics:
    """Quantitative metrics evaluating feedback controller performance."""

    gain_k: float
    residual_amplitude_v: float
    settling_time: float | None
    steady_state_error: float
    max_control_effort: float
    control_energy: float


def make_proportional_controller(
    i0: float,
    v_star: float,
    gain_k: float,
    t_activate: float = 60.0,
) -> Callable[[float, Sequence[float]], float]:
    """Construct feedback law I(t) = I0 - k * (v(t) - v_star) active for t >= t_activate."""

    def current_fn(t: float, state: Sequence[float]) -> float:
        if t < t_activate or gain_k == 0.0:
            return i0
        v = state[0]
        return i0 - gain_k * (v - v_star)

    return current_fn


def closed_loop_jacobian(
    v_star: float, gain_k: float, params: FHNParameters = DEFAULT_PARAMS
) -> np.ndarray:
    """Jacobian of the closed-loop system at equilibrium (v*, w*)."""
    return np.array(
        [
            [1.0 - v_star**2 - gain_k, -1.0],
            [params.epsilon, -params.epsilon * params.b],
        ],
        dtype=float,
    )


def compute_critical_gain(v_star: float, params: FHNParameters = DEFAULT_PARAMS) -> float:
    """Analytical stabilization threshold k_crit = max(T(v*), 1 - (v*)^2 - 1/b)."""
    k_trace = 1.0 - v_star**2 - params.epsilon * params.b
    k_det = 1.0 - v_star**2 - 1.0 / params.b
    return float(max(k_trace, k_det))


def evaluate_controller(
    i0: float = 0.5,
    gain_k: float = 1.2,
    initial_state: Sequence[float] = (-1.0, -0.4),
    t_span: tuple[float, float] = (0.0, 180.0),
    t_activate: float = 60.0,
    target_v_star: float | None = None,
    system_params: FHNParameters = DEFAULT_PARAMS,
    tol: float = 0.02,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, StabilizationMetrics]:
    """Simulate closed-loop dynamics and compute amplitude, settling time, and control energy."""
    if target_v_star is None:
        eq, _ = find_equilibrium(i0, system_params)
        target_v_star = float(eq[0])

    controller = make_proportional_controller(
        i0=i0, v_star=target_v_star, gain_k=gain_k, t_activate=t_activate
    )
    t_eval = np.linspace(t_span[0], t_span[1], 4500)
    if t_activate > t_span[1]:
        raise ValueError("The control activation time must fall before the simulation ends")
    if t_span[0] < t_activate < t_span[1]:
        t_eval = np.union1d(t_eval, [t_activate])
    sol = solve_ivp(
        fitzhugh_nagumo_rhs,
        t_span=t_span,
        y0=initial_state,
        args=(controller, system_params),
        method="RK45",
        t_eval=t_eval,
        rtol=1e-8,
        atol=1e-10,
    )
    if not sol.success or not np.all(np.isfinite(sol.y)):
        raise RuntimeError(f"RK45 integration failed for k={gain_k}: {sol.message}")

    i_applied = np.array([controller(t, [v, w]) for t, v, w in zip(sol.t, sol.y[0], sol.y[1])])
    u_effort = np.abs(i_applied - i0)

    mask_ctrl = sol.t >= t_activate
    t_ctrl = sol.t[mask_ctrl] - t_activate
    v_ctrl = sol.y[0][mask_ctrl]
    u_ctrl = u_effort[mask_ctrl]
    control_energy = float(trapezoid(u_ctrl**2, t_ctrl))

    tail_len = max(100, len(v_ctrl) // 4)
    v_tail = v_ctrl[-tail_len:]
    residual_amp = float(0.5 * (np.max(v_tail) - np.min(v_tail)))
    ss_error = float(np.mean(np.abs(v_tail - target_v_star)))

    error_curve = np.abs(v_ctrl - target_v_star)
    outside = np.where(error_curve > tol)[0]
    if len(outside) == 0:
        settling_time = 0.0
    elif outside[-1] < len(t_ctrl) - 1:
        settling_time = float(t_ctrl[outside[-1] + 1])
    else:
        settling_time = None

    metrics = StabilizationMetrics(
        gain_k=gain_k,
        residual_amplitude_v=residual_amp,
        settling_time=settling_time,
        steady_state_error=ss_error,
        max_control_effort=float(np.max(u_effort)),
        control_energy=control_energy,
    )
    return sol.t, sol.y, i_applied, metrics


def plot_gain_comparison(
    i0: float = 0.5,
    gains: Sequence[float] = (0.0, 0.5, 1.0, 2.0),
    t_activate: float = 60.0,
    params: FHNParameters = DEFAULT_PARAMS,
    save_path: Path = FIGURES_DIR / "control_gain_comparison.png",
) -> list[StabilizationMetrics]:
    """Compare uncontrolled and controlled dynamics across multiple feedback gains k."""
    save_path.parent.mkdir(parents=True, exist_ok=True)
    (v_star, w_star), _ = find_equilibrium(i0, params)
    k_crit = compute_critical_gain(v_star, params)

    fig = plt.figure(figsize=(13, 6.5))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.5, 1.0])
    ax_v = fig.add_subplot(gs[0, 0])
    ax_i = fig.add_subplot(gs[1, 0], sharex=ax_v)
    ax_phase = fig.add_subplot(gs[:, 1])

    all_metrics: list[StabilizationMetrics] = []
    for k in gains:
        t, y, i_app, m = evaluate_controller(
            i0=i0, gain_k=k, t_activate=t_activate, target_v_star=v_star, system_params=params
        )
        all_metrics.append(m)
        label = "Без керування (k = 0)" if k == 0.0 else f"k = {k}"
        ax_v.plot(t, y[0], linewidth=1.6, label=label)
        ax_i.plot(t, i_app, linewidth=1.5, label=label)

        mask = t >= t_activate
        ax_phase.plot(y[0][mask], y[1][mask], linewidth=1.5, label=label)

    ax_v.axhline(v_star, color="k", linestyle="--", alpha=0.6, label=rf"Ціль $v^* = {v_star:.3f}$")
    ax_v.axvline(t_activate, color="r", linestyle=":", label="Ввімкнення керування")
    ax_v.set_ylabel("Потенціал v(t) (безрозмірний)")
    ax_v.set_title(f"Стабілізація рівноваги при I0 = {i0} (поріг k_crit ≈ {k_crit:.3f})")
    ax_v.legend(loc="upper right", fontsize=8, ncol=2)
    ax_v.grid(True, alpha=0.3)

    ax_i.axhline(i0, color="k", linestyle="--", alpha=0.5, label=f"Базовий струм I0 = {i0}")
    ax_i.axvline(t_activate, color="r", linestyle=":")
    ax_i.set_ylabel("Струм I(t) (безрозмірний)")
    ax_i.set_xlabel("Безрозмірний час t")
    ax_i.grid(True, alpha=0.3)

    ax_phase.plot(
        v_star, w_star, "ko", markersize=8, zorder=6, label=rf"Ціль $({v_star:.3f}, {w_star:.3f})$"
    )
    ax_phase.set_xlabel("Потенціал v (безрозмірний)")
    ax_phase.set_ylabel("Змінна відновлення w (безрозмірна)")
    ax_phase.set_title("Фазові траєкторії при t >= t_on")
    ax_phase.legend(loc="upper left", fontsize=8)
    ax_phase.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    return all_metrics


def plot_parameter_sensitivity(
    i0: float = 0.5,
    gain_k: float = 1.5,
    t_activate: float = 60.0,
    nominal_params: FHNParameters = DEFAULT_PARAMS,
    save_path: Path = FIGURES_DIR / "control_sensitivity.png",
) -> None:
    """Assess sensitivity of the fixed-target controller to ±15% parameter perturbations."""
    save_path.parent.mkdir(parents=True, exist_ok=True)
    eq_nom, _ = find_equilibrium(i0, nominal_params)
    v_star_nom = float(eq_nom[0])

    scenarios = [
        ("Номінальні параметри", nominal_params),
        (
            "Збурення a (+15%)",
            FHNParameters(a=nominal_params.a * 1.15, b=nominal_params.b, epsilon=nominal_params.epsilon),
        ),
        (
            "Збурення b (-15%)",
            FHNParameters(a=nominal_params.a, b=nominal_params.b * 0.85, epsilon=nominal_params.epsilon),
        ),
        (
            "Збурення eps (+15%)",
            FHNParameters(a=nominal_params.a, b=nominal_params.b, epsilon=nominal_params.epsilon * 1.15),
        ),
    ]

    fig, ax = plt.subplots(figsize=(10, 4.8))
    for label, p_test in scenarios:
        t, y, _, m = evaluate_controller(
            i0=i0,
            gain_k=gain_k,
            t_activate=t_activate,
            target_v_star=v_star_nom,
            system_params=p_test,
        )
        t_s_str = f"{m.settling_time:.1f}" if m.settling_time is not None else "n/a"
        ax.plot(t, y[0], linewidth=1.7, label=f"{label} (t_s={t_s_str}, err={m.steady_state_error:.3f})")

    ax.axhline(v_star_nom, color="k", linestyle="--", alpha=0.6, label=rf"Номінальна ціль $v^* = {v_star_nom:.3f}$")
    ax.axvline(t_activate, color="r", linestyle=":", label="Ввімкнення керування")
    ax.set_xlabel("Безрозмірний час t")
    ax.set_ylabel("Мембранний потенціал v(t) (безрозмірний)")
    ax.set_title(f"Чутливість регулятора (k = {gain_k}) до неточності параметрів моделі (±15%)")
    ax.legend(loc="upper right", fontsize=8.5)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()


def verify(i0: float = 0.5, params: FHNParameters = DEFAULT_PARAMS) -> None:
    """Verify analytical k_crit against numerical eigenvalues of closed_loop_jacobian."""
    (v_star, w_star), eq_type = find_equilibrium(i0, params)
    k_crit = compute_critical_gain(v_star, params)
    eig_below = np.linalg.eigvals(closed_loop_jacobian(v_star, k_crit - 1e-3, params))
    eig_above = np.linalg.eigvals(closed_loop_jacobian(v_star, k_crit + 1e-3, params))
    assert np.max(eig_below.real) > 0.0, "Expected unstable equilibrium for k < k_crit"
    assert np.max(eig_above.real) < 0.0, "Expected stable equilibrium for k > k_crit"
    print(f"Target equilibrium at I0={i0}: ({v_star:.6f}, {w_star:.6f}) [{eq_type}]")
    print(f"Analytical k_crit = {k_crit:.6f}")
    print(f"  max Re(lambda) at k_crit - 1e-3: {np.max(eig_below.real):+.6e}")
    print(f"  max Re(lambda) at k_crit + 1e-3: {np.max(eig_above.real):+.6e}")
    print("Verification OK.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="Run analytical stability checks only.")
    args = parser.parse_args()
    if args.verify:
        verify()
    else:
        metrics_list = plot_gain_comparison(i0=0.5, gains=(0.0, 0.5, 1.0, 2.0))
        print("Gain comparison metrics:")
        for item in metrics_list:
            print(item)
        plot_parameter_sensitivity(i0=0.5, gain_k=1.5)
        print("Control figures generated in figures/.")