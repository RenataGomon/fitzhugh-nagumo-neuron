"""Phase portraits, nullclines, and isoclines for the FitzHugh-Nagumo model."""

from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import fsolve

from model import DEFAULT_PARAMS, FHNParameters, fitzhugh_nagumo_rhs

try:
    from stability import analyze_current
except ImportError:
    analyze_current = None

FIGURES_DIR = Path("figures")

TYPE_LABELS_UA = {
    "stable node": "стійкий вузол",
    "stable focus": "стійкий фокус",
    "unstable node": "нестійкий вузол",
    "unstable focus": "нестійкий фокус",
    "saddle": "сідло",
}


def find_equilibrium(
    current_base: float, params: FHNParameters = DEFAULT_PARAMS
) -> tuple[np.ndarray, str]:
    """Get stationary point (v*, w*) and its classification using Asya's stability module."""
    if analyze_current is not None:
        infos = analyze_current(current_base, params)
        if len(infos) == 1:
            info = infos[0]
            ua_type = TYPE_LABELS_UA.get(info.classification, info.classification)
            return np.array([info.v, info.w], dtype=float), ua_type

    eq, _, ier, msg = fsolve(
        lambda state: fitzhugh_nagumo_rhs(0.0, state, current_base, params),
        x0=np.array([0.0, 0.0]),
        full_output=True,
    )
    if ier != 1:
        raise RuntimeError(f"Equilibrium solver did not converge for I={current_base}: {msg}")
    return eq, "рівновага"


def integrate_trajectory(
    initial_state: Sequence[float],
    current_base: float,
    t_span: tuple[float, float] = (0.0, 150.0),
    num_points: int = 3000,
    params: FHNParameters = DEFAULT_PARAMS,
    rtol: float = 1e-8,
    atol: float = 1e-10,
) -> tuple[np.ndarray, np.ndarray]:
    """Integrate the ODE system using RK45 and verify solver success."""
    t_eval = np.linspace(t_span[0], t_span[1], num_points)
    sol = solve_ivp(
        fitzhugh_nagumo_rhs,
        t_span=t_span,
        y0=initial_state,
        args=(current_base, params),
        method="RK45",
        t_eval=t_eval,
        rtol=rtol,
        atol=atol,
    )
    if not sol.success or not np.all(np.isfinite(sol.y)):
        raise RuntimeError(f"RK45 integration failed: {sol.message}")
    return sol.t, sol.y


def plot_regime_comparison(
    currents: Sequence[float] = (0.0, 0.325, 0.5),
    params: FHNParameters = DEFAULT_PARAMS,
    save_path: Path = FIGURES_DIR / "phase_portraits_regimes.png",
) -> None:
    """Compare (v, w) phase portraits and nullclines across different I values.

    Includes I=0.0 (excitable stable focus), I=0.325 (subcritical Hopf bistability
    zone), and I=0.5 (self-sustained spiking around unstable focus).
    """
    save_path.parent.mkdir(parents=True, exist_ok=True)
    v_lim = (-2.3, 2.3)
    w_lim = (-0.8, 1.8)
    v_grid = np.linspace(v_lim[0], v_lim[1], 22)
    w_grid = np.linspace(w_lim[0], w_lim[1], 22)
    V, W = np.meshgrid(v_grid, w_grid)
    v_vals = np.linspace(v_lim[0], v_lim[1], 400)

    initial_conditions = [[-1.8, -0.4], [-0.9, -0.35], [0.3, 1.4], [1.9, 1.1]]

    fig, axes = plt.subplots(1, len(currents), figsize=(15.5, 5.2), sharey=True)
    if len(currents) == 1:
        axes = [axes]

    for ax, i_val in zip(axes, currents):
        dV = V - V**3 / 3.0 - W + i_val
        dW = params.epsilon * (V + params.a - params.b * W)
        ax.streamplot(V, W, dV, dW, color="lightgray", density=1.1, linewidth=0.75)

        w_v_null = v_vals - (v_vals**3) / 3.0 + i_val
        w_w_null = (v_vals + params.a) / params.b
        ax.plot(v_vals, w_v_null, "r-", linewidth=1.8, label=r"$v$-нулькліна ($\dot{v}=0$)")
        ax.plot(v_vals, w_w_null, "b-", linewidth=1.8, label=r"$w$-нулькліна ($\dot{w}=0$)")

        (v_eq, w_eq), eq_type = find_equilibrium(i_val, params)
        marker_color = "tab:blue" if "стійкий" in eq_type and "нестійкий" not in eq_type else "tab:orange"
        ax.plot(
            v_eq,
            w_eq,
            "o",
            color=marker_color,
            markeredgecolor="black",
            markersize=7.5,
            zorder=6,
            label=rf"$({v_eq:.3f}, {w_eq:.3f})$ ({eq_type})",
        )

        for idx, ic in enumerate(initial_conditions):
            _, y = integrate_trajectory(ic, i_val, t_span=(0.0, 180.0), params=params)
            ax.plot(y[0], y[1], linewidth=1.5, alpha=0.85, label=f"Траєкторія {idx + 1}")
            ax.plot(ic[0], ic[1], "o", markersize=3.5)

        ax.set_xlim(v_lim)
        ax.set_ylim(w_lim)
        ax.set_xlabel("Мембранний потенціал v (безрозмірний)")
        ax.set_title(f"I = {i_val:g} ({eq_type})")
        ax.legend(loc="upper left", fontsize=7.2)
        ax.grid(True, alpha=0.3)

    axes[0].set_ylabel("Змінна відновлення w (безрозмірна)")
    fig.suptitle(
        f"Фазові портрети моделі ФітцХ'ю — Нагумо (a={params.a}, b={params.b}, ε={params.epsilon})",
        fontsize=12,
    )
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()


def plot_isoclines_detail(
    current_base: float = 0.5,
    slopes: Sequence[float] = (-0.5, 0.5, 1.5),
    params: FHNParameters = DEFAULT_PARAMS,
    save_path: Path = FIGURES_DIR / "phase_isoclines_detail.png",
) -> None:
    """Plot family of isoclines dw/dv = m alongside nullclines and limit cycle."""
    save_path.parent.mkdir(parents=True, exist_ok=True)
    v_lim = (-2.3, 2.3)
    w_lim = (-0.8, 1.8)
    v_grid = np.linspace(v_lim[0], v_lim[1], 24)
    w_grid = np.linspace(w_lim[0], w_lim[1], 24)
    V, W = np.meshgrid(v_grid, w_grid)
    v_vals = np.linspace(v_lim[0], v_lim[1], 400)

    dV = V - V**3 / 3.0 - W + current_base
    dW = params.epsilon * (V + params.a - params.b * W)

    fig, ax = plt.subplots(figsize=(8.5, 6))
    ax.streamplot(V, W, dV, dW, color="lightgray", density=1.15, linewidth=0.8)

    ax.plot(
        v_vals,
        v_vals - v_vals**3 / 3.0 + current_base,
        "r-",
        linewidth=2.0,
        label=r"$v$-нулькліна ($\dot{v}=0$, нахил $\infty$)",
    )
    ax.plot(
        v_vals,
        (v_vals + params.a) / params.b,
        "b-",
        linewidth=2.0,
        label=r"$w$-нулькліна ($\dot{w}=0$, нахил $0$)",
    )

    palette = ["purple", "teal", "darkorange"]
    for idx, m in enumerate(slopes):
        denom = m - params.epsilon * params.b
        if np.isclose(denom, 0.0):
            continue
        w_iso = (
            m * (v_vals - v_vals**3 / 3.0 + current_base)
            - params.epsilon * (v_vals + params.a)
        ) / denom
        ax.plot(
            v_vals,
            w_iso,
            linestyle="--",
            linewidth=1.4,
            color=palette[idx % len(palette)],
            label=rf"Ізокліна $dw/dv = {m}$",
        )

    (v_eq, w_eq), eq_type = find_equilibrium(current_base, params)
    ax.plot(
        v_eq,
        w_eq,
        "o",
        color="tab:orange",
        markeredgecolor="black",
        markersize=8,
        zorder=6,
        label=rf"Рівновага $({v_eq:.3f}, {w_eq:.3f})$ ({eq_type})",
    )

    _, y_lc = integrate_trajectory([-1.0, -0.4], current_base, t_span=(0.0, 150.0), params=params)
    ax.plot(y_lc[0], y_lc[1], "k-", linewidth=1.6, alpha=0.85, label="Граничний цикл (траєкторія)")

    ax.set_xlim(v_lim)
    ax.set_ylim(w_lim)
    ax.set_xlabel("Мембранний потенціал v (безрозмірний)")
    ax.set_ylabel("Змінна відновлення w (безрозмірна)")
    ax.set_title(f"Сімейство ізоклін та нулькліни при I = {current_base} (безрозмірні величини)")
    ax.legend(loc="upper left", fontsize=8.5)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()


if __name__ == "__main__":
    plot_regime_comparison(currents=(0.0, 0.325, 0.5))
    plot_isoclines_detail(current_base=0.5, slopes=(-0.5, 0.5, 1.5))
    print("Phase portrait figures generated in figures/.")