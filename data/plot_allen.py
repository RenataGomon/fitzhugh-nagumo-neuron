"""Reproduce the experimental Allen Cell Types sweep 35 figure.

Run from the repository root:
    python data/plot_allen.py

Requires the locally downloaded, git-ignored NWB file:
    data/raw/464212183.nwb
"""
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
NWB_PATH = ROOT / "data" / "raw" / "464212183.nwb"
FIGURE_PATH = ROOT / "figures" / "allen_sweep35_recording.png"
SWEEP_NUMBER = 35


def load_sweep(nwb_path: Path, sweep_number: int = SWEEP_NUMBER):
    """Read time (s), membrane potential (mV) and injected current (pA)."""
    if not nwb_path.is_file():
        raise FileNotFoundError(
            f"NWB recording not found: {nwb_path}\n"
            "Download specimen 464212183 before running this script."
        )

    with h5py.File(nwb_path, "r") as nwb:
        group = nwb[f"epochs/Sweep_{sweep_number}"]
        stimulus = group["stimulus/timeseries/data"]
        response = group["response/timeseries/data"]
        starting_time = group["stimulus/timeseries/starting_time"]

        stimulus_unit = stimulus.attrs["unit"].decode("utf-8")
        response_unit = response.attrs["unit"].decode("utf-8")
        if stimulus_unit != "Amps" or response_unit != "Volts":
            raise ValueError(
                f"Unexpected NWB units: {stimulus_unit}, {response_unit}"
            )

        sampling_rate = float(starting_time.attrs["rate"])
        # For this verified IVSCC 1.0 file, both conversion attributes are 1.0.
        stimulus_conversion = float(stimulus.attrs["conversion"])
        response_conversion = float(response.attrs["conversion"])
        if stimulus_conversion != 1.0 or response_conversion != 1.0:
            raise ValueError("Verify conversion rules before using this NWB version")

        current_pa = np.asarray(stimulus[:], dtype=float) * 1e12
        voltage_mv = np.asarray(response[:], dtype=float) * 1e3

    if len(current_pa) != len(voltage_mv):
        raise ValueError("Stimulus and response lengths differ")

    # Relative time starts at the beginning of this sweep, not at NWB 1024 s.
    time_s = np.arange(len(voltage_mv)) / sampling_rate
    return time_s, voltage_mv, current_pa, sampling_rate


def plot_sweep(
    time_s: np.ndarray,
    voltage_mv: np.ndarray,
    current_pa: np.ndarray,
    sampling_rate: float,
    output_path: Path,
) -> None:
    """Save the voltage and current traces aligned on the same time axis."""
    positive_peak = float(np.max(current_pa))
    if positive_peak <= 0:
        raise ValueError("No positive current pulse detected")

    active = np.flatnonzero(current_pa > 0.5 * positive_peak)
    pulse_start = float(time_s[active[0]])
    pulse_end = float(time_s[active[-1]] + 1.0 / sampling_rate)

    # Every fifth sample is used for display only, not for measuring pulses.
    start_index = int(0.8 * sampling_rate)
    end_index = min(int(2.3 * sampling_rate), len(time_s))
    display_indices = np.arange(start_index, end_index, 5)

    fig, axes = plt.subplots(
        2, 1, figsize=(11, 7), sharex=True,
        gridspec_kw={"height_ratios": [3, 1]}
    )

    axes[0].plot(time_s[display_indices], voltage_mv[display_indices], lw=0.8)
    axes[0].set_ylabel("Membrane potential (mV)")
    axes[0].set_title(
        "Allen Cell Types Database — Specimen 464212183, Sweep 35"
    )

    axes[1].plot(time_s[display_indices], current_pa[display_indices], lw=1.3)
    axes[1].set_ylabel("Current (pA)")
    axes[1].set_xlabel("Time (s)")

    for axis in axes:
        axis.axvspan(
            pulse_start, pulse_end, alpha=0.12, label="Current injection"
        )
        axis.set_xlim(0.8, 2.3)
        axis.grid(alpha=0.25)

    axes[0].legend(loc="upper right")
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=250, bbox_inches="tight")
    plt.close(fig)

    print(f"Sampling rate: {sampling_rate:.0f} Hz")
    print(f"Current amplitude: {positive_peak:.2f} pA")
    print(f"Stimulus start: {pulse_start:.5f} s")
    print(f"Stimulus end: {pulse_end:.5f} s")
    print(f"Stimulus duration: {pulse_end - pulse_start:.5f} s")
    print(f"Figure saved: {output_path.relative_to(ROOT)}")
    print("Spike count has not been independently estimated by this script.")


def main() -> None:
    time_s, voltage_mv, current_pa, sampling_rate = load_sweep(NWB_PATH)
    plot_sweep(
        time_s, voltage_mv, current_pa, sampling_rate, FIGURE_PATH
    )


if __name__ == "__main__":
    main()
