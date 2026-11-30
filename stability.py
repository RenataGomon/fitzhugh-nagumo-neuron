"""Equilibria, Jacobian, eigenvalues and local stability of the FHN model.

Model (imported from model.py, the single source of truth):
    dv/dt = v - v**3 / 3 - w + I
    dw/dt = epsilon * (v + a - b*w)

Equilibria satisfy w = (v + a) / b and the cubic
    v**3 / 3 + (1/b - 1) * v + a/b - I = 0.
For 0 < b < 1 the cubic is strictly increasing in v, so there is exactly one
equilibrium for every I. The code nevertheless returns all real roots, so it
stays correct if other parameter values are used.

Run from the repository root:
    python stability.py            # table + figures
    python stability.py --verify   # consistency checks against model.py

All quantities are dimensionless.
"""

import argparse
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import brentq

from model import DEFAULT_PARAMS, FHNParameters, fitzhugh_nagumo_rhs


PROJECT_ROOT = Path(__file__).resolve().parent
FIGURE_DIR = PROJECT_ROOT / "figures"

# Imaginary parts below this are treated as zero when selecting real roots.
ROOT_IMAG_TOL = 1e-9
# |trace| below this is reported as non-hyperbolic (numerically on the Hopf set).
HYPERBOLICITY_TOL = 1e-10

CURRENT_RANGE = (0.0, 1.8)
TABLE_CURRENTS = (0.0, 0.2, 0.3, 0.5, 1.0, 1.4, 1.5, 1.8)

COLOR_STABLE = "#2a78d6"
COLOR_UNSTABLE = "#eb6834"
COLOR_MUTED = "#52514e"


@dataclass(frozen=True)
class EquilibriumInfo:
    """Linearization data for one equilibrium at a fixed current I."""

    current: float
    v: float
    w: float
    trace: float
    determinant: float
    discriminant: float
    eigenvalues: np.ndarray
    classification: str

    @property
    def is_stable(self) -> bool:
        return bool(np.all(self.eigenvalues.real < 0.0))


def equilibrium_voltages(
    current: float, params: FHNParameters = DEFAULT_PARAMS
) -> np.ndarray:
    """Return all real roots v* of v^3/3 + (1/b - 1) v + a/b - I = 0."""
    coefficients = [
        1.0 / 3.0,
        0.0,
        1.0 / params.b - 1.0,
        params.a / params.b - current,
    ]
    roots = np.roots(coefficients)
    real_roots = np.sort(roots[np.abs(roots.imag) < ROOT_IMAG_TOL].real)
    return real_roots


def equilibria(
    current: float, params: FHNParameters = DEFAULT_PARAMS
) -> np.ndarray:
    """Return an array of shape (n, 2) with equilibria (v*, w*)."""
    v_star = equilibrium_voltages(current, params)
    w_star = (v_star + params.a) / params.b
    return np.column_stack([v_star, w_star])


def current_for_voltage(
    v_star: float, params: FHNParameters = DEFAULT_PARAMS
) -> float:
    """Invert the equilibrium relation: the current I at which v* is at rest."""
    return v_star**3 / 3.0 + (1.0 / params.b - 1.0) * v_star + params.a / params.b


def jacobian(state, params: FHNParameters = DEFAULT_PARAMS) -> np.ndarray:
    """Analytic Jacobian of the RHS; it does not depend on I or on w."""
    v = state[0]
    return np.array(
        [
            [1.0 - v**2, -1.0],
            [params.epsilon, -params.epsilon * params.b],
        ]
    )


def jacobian_finite_difference(
    state, current: float, params: FHNParameters = DEFAULT_PARAMS, h: float = 1e-6
) -> np.ndarray:
    """Central-difference Jacobian of model.fitzhugh_nagumo_rhs (for checks)."""
    state = np.asarray(state, dtype=float)
    columns = []
    for index in range(2):
        step = np.zeros(2)
        step[index] = h
        forward = fitzhugh_nagumo_rhs(0.0, state + step, current, params)
        backward = fitzhugh_nagumo_rhs(0.0, state - step, current, params)
        columns.append((forward - backward) / (2.0 * h))
    return np.column_stack(columns)


def characteristic_coefficients(matrix: np.ndarray) -> tuple[float, float]:
    """Return (trace, determinant) so that p(lambda) = lambda^2 - T lambda + D."""
    return float(np.trace(matrix)), float(np.linalg.det(matrix))


def classify(trace: float, determinant: float) -> str:
    """Classify a planar equilibrium from the trace and determinant."""
    discriminant = trace**2 - 4.0 * determinant
    if determinant < 0.0:
        return "saddle"
    if abs(trace) < HYPERBOLICITY_TOL:
        return "non-hyperbolic (centre of linearization)"
    stability = "stable" if trace < 0.0 else "unstable"
    kind = "focus" if discriminant < 0.0 else "node"
    return f"{stability} {kind}"


def analyze_current(
    current: float, params: FHNParameters = DEFAULT_PARAMS
) -> list[EquilibriumInfo]:
    """Equilibria and their linear stability for a constant current I."""
    results = []
    for v_star, w_star in equilibria(current, params):
        matrix = jacobian((v_star, w_star), params)
        trace, determinant = characteristic_coefficients(matrix)
        results.append(
            EquilibriumInfo(
                current=current,
                v=float(v_star),
                w=float(w_star),
                trace=trace,
                determinant=determinant,
                discriminant=trace**2 - 4.0 * determinant,
                eigenvalues=np.linalg.eigvals(matrix),
                classification=classify(trace, determinant),
            )
        )
    return results


def node_focus_boundaries(params: FHNParameters = DEFAULT_PARAMS) -> list[float]:
    """Currents where trace^2 = 4 det, i.e. node <-> focus transitions.

    Along the equilibrium branch, T(v) = 1 - v^2 - eps*b and
    D(v) = eps * (1 - b + b v^2); roots of T^2 - 4D are found in v and
    then mapped to I with current_for_voltage (exact inverse relation).
    """
    eps, b = params.epsilon, params.b

    def discriminant(v: float) -> float:
        trace = 1.0 - v**2 - eps * b
        return trace**2 - 4.0 * eps * (1.0 - b + b * v**2)

    grid = np.linspace(-3.0, 3.0, 6001)
    values = np.array([discriminant(v) for v in grid])
    boundaries = []
    for left, right, f_left, f_right in zip(
        grid[:-1], grid[1:], values[:-1], values[1:]
    ):
        if f_left * f_right < 0.0:
            v_root = brentq(discriminant, left, right, xtol=1e-14)
            boundaries.append(current_for_voltage(v_root, params))
    return sorted(boundaries)


def sweep_currents(
    currents: np.ndarray, params: FHNParameters = DEFAULT_PARAMS
) -> dict[str, np.ndarray]:
    """Eigenvalues of the (unique) equilibrium along a grid of I values."""
    v_values, eig_values = [], []
    for current in currents:
        infos = analyze_current(float(current), params)
        if len(infos) != 1:
            raise RuntimeError(
                f"Expected one equilibrium at I={current}, found {len(infos)}; "
                "this sweep assumes 0 < b < 1."
            )
        info = infos[0]
        v_values.append(info.v)
        # Order eigenvalues: larger imaginary part first, then larger real part.
        ordered = sorted(info.eigenvalues, key=lambda z: (-z.imag, -z.real))
        eig_values.append(ordered)
    return {
        "current": np.asarray(currents, dtype=float),
        "v": np.asarray(v_values),
        "eigenvalues": np.asarray(eig_values),
    }


def save_eigenvalue_figure(params: FHNParameters = DEFAULT_PARAMS) -> Path:
    """Re(lambda) and Im(lambda) versus I, with the unstable range shaded."""
    from bifurcation import hopf_points  # local import avoids a cycle at load

    currents = np.linspace(*CURRENT_RANGE, 3601)
    data = sweep_currents(currents, params)
    eig = data["eigenvalues"]
    hopf = hopf_points(params)

    fig, axes = plt.subplots(
        2, 1, sharex=True, figsize=(9, 6.5), layout="constrained"
    )
    for column, style in ((0, "-"), (1, "--")):
        label = r"$\lambda_1$" if column == 0 else r"$\lambda_2$"
        axes[0].plot(
            currents, eig[:, column].real, style, color=COLOR_STABLE,
            lw=1.6, label=f"Re {label}",
        )
        axes[1].plot(
            currents, eig[:, column].imag, style, color=COLOR_STABLE,
            lw=1.6, label=f"Im {label}",
        )

    axes[0].axhline(0.0, color=COLOR_MUTED, lw=0.8)
    axes[1].axhline(0.0, color=COLOR_MUTED, lw=0.8)
    for axis in axes:
        axis.axvspan(
            hopf[0].current, hopf[1].current, color=COLOR_UNSTABLE, alpha=0.10,
            label="unstable equilibrium" if axis is axes[0] else None,
        )
        for point in hopf:
            axis.axvline(point.current, color=COLOR_UNSTABLE, lw=1.0, ls=":")
        axis.grid(alpha=0.25)

    for point in hopf:
        axes[0].annotate(
            rf"$I_H\approx{point.current:.4f}$",
            xy=(point.current, 0.0), xytext=(4, 8),
            textcoords="offset points", fontsize=9, color=COLOR_MUTED,
        )

    axes[0].set_ylabel(r"Re $\lambda$ (dimensionless)")
    axes[1].set_ylabel(r"Im $\lambda$ (dimensionless)")
    axes[1].set_xlabel("Applied current I (dimensionless)")
    axes[0].set_title(
        "Eigenvalues of the Jacobian at the equilibrium "
        f"(a={params.a}, b={params.b}, ε={params.epsilon})"
    )
    axes[0].legend(loc="lower center", fontsize=9, ncol=3)
    axes[1].legend(loc="upper right", fontsize=9)
    axes[1].set_xlim(CURRENT_RANGE)

    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    destination = FIGURE_DIR / "stability_eigenvalues_vs_I.png"
    fig.savefig(destination, dpi=250, bbox_inches="tight")
    plt.close(fig)
    return destination


def print_table(params: FHNParameters = DEFAULT_PARAMS) -> None:
    print("I       v*         w*         T=tr J     D=det J    "
          "T^2-4D      eigenvalues                       type")
    for current in TABLE_CURRENTS:
        for info in analyze_current(current, params):
            eig = ", ".join(
                f"{z.real:+.5f}{z.imag:+.5f}i" for z in info.eigenvalues
            )
            print(
                f"{current:<6g}  {info.v:+.6f}  {info.w:+.6f}  "
                f"{info.trace:+.6f}  {info.determinant:+.6f}  "
                f"{info.discriminant:+.6f}  {eig:<32}  {info.classification}"
            )


def verify(params: FHNParameters = DEFAULT_PARAMS) -> None:
    """Check equilibria and Jacobian against model.fitzhugh_nagumo_rhs."""
    max_residual = 0.0
    max_jacobian_error = 0.0
    for current in np.linspace(-1.0, 3.0, 401):
        for state in equilibria(float(current), params):
            residual = fitzhugh_nagumo_rhs(0.0, state, float(current), params)
            max_residual = max(max_residual, float(np.max(np.abs(residual))))
            error = jacobian(state, params) - jacobian_finite_difference(
                state, float(current), params
            )
            max_jacobian_error = max(max_jacobian_error, float(np.max(np.abs(error))))
    counts = {len(equilibria(float(I), params)) for I in np.linspace(-5, 5, 2001)}
    print("Verification against model.py, I in [-1, 3]:")
    print(f"  max |RHS(equilibrium)|              = {max_residual:.3e}")
    print(f"  max |J_analytic - J_finite_diff|    = {max_jacobian_error:.3e}")
    print(f"  numbers of equilibria for I in [-5,5]: {sorted(counts)}")
    if max_residual > 1e-10 or max_jacobian_error > 1e-6 or counts != {1}:
        raise RuntimeError("Verification failed")
    print("  OK")


def main() -> None:
    params = DEFAULT_PARAMS
    print("Model: dv/dt = v - v^3/3 - w + I,  dw/dt = epsilon (v + a - b w)")
    print(f"Parameters: {params}\n")
    print_table(params)
    print("\nNode/focus boundaries (T^2 = 4D) at I =",
          ", ".join(f"{value:.6f}" for value in node_focus_boundaries(params)))
    path = save_eigenvalue_figure(params)
    print(f"\nSaved {path.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--verify", action="store_true",
                        help="Check equilibria and Jacobian against model.py.")
    args = parser.parse_args()
    if args.verify:
        verify()
    else:
        main()
