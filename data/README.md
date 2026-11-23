# Experimental data — Allen Cell Types Database

## Selected cell and provenance

- Source: Allen Institute for Brain Science, Allen Cell Types Database.
- Electrophysiology page: https://celltypes.brain-map.org/experiment/electrophysiology/464212183
- Specimen ID: 464212183
- Organism: mouse (Mus musculus)
- Transgenic line: Sst-IRES-Cre
- Dendrite type: aspiny
- Reference sweep: 35 in the official AllenSDK notebook at https://alleninstitute.github.io/AllenSDK/_static/examples/nb/cell_types.html
- Published notebook analysis of sweep 35: spike detection window 1.02–2.02 s; average spike threshold approximately -35.5 mV; average spike width approximately 0.94 ms
- Protocol of sweep 35: Long Square (C1LSCOARSE141203[16]); sweep ID: 464306897.
- Main stimulus: +210 pA, verified from the NWB stimulus waveform and API metadata.
- Allen API reports 55 spikes for this sweep; independent spike detection has not yet been performed.
- Pulse starts at 1.02000 s, ends at 2.02000 s, and lasts 1.00000 s relative to the sweep start.

## Verified NWB measurements (2026-11-23)

- NWB file downloaded locally to data/raw/464212183.nwb (excluded from Git).
- Sampling rate: 200000 Hz (200 kHz).
- Stimulus and response arrays: 804001 samples each.
- Sample-count duration: 4.020005 s; last sample occurs at 4.020000 s relative to sweep start.
- The NWB starting_time value 1024.0 s refers to its recording timeline, not sweep-relative time.
- NWB units: Amps (stimulus), Volts (response); conversion attributes are 1.0.
- Voltage range across the full recording: -68.187505 to +23.3125 mV.
- Allen-provided metadata (not recomputed): pre_vm_mv approximately -65.401 mV; post_vm_mv approximately -66.544 mV.
- Pipeline: IVSCC version 1.0.
- Visualization used time = sample index / 200000, current × 1e12 (pA), voltage × 1e3 (mV).
- Plot window: 0.8–2.3 s; every fifth sample was used only for rendering, without filtering the original signal.
- Experimental figure tracked in Git: `figures/allen_sweep35_recording.png`; regenerate from the local NWB file with `python data/plot_allen.py`.
- The observed trace exhibits repeated action potentials during +210 pA injection and cessation of spiking after stimulus removal. Spike count 55 is sourced from metadata, not independent counting.

## Data format

Allen provides the raw patch-clamp recordings in Neurodata Without Borders (NWB) files.
Each sweep includes a stimulus waveform (A), voltage response (V), sampling rate (Hz), and sweep metadata.
For visualization, multiply current in A by 1e12 for pA, voltage in V by 1e3 for mV.
Sample time in seconds equals sample index divided by sampling frequency in Hz.

## Planned protocol and comparison

Sweep 35 has been verified as Long Square and selected for analysis. The +210 pA step lasts one second. Further analysis may independently verify the 55 spikes reported by the Allen API; do not confuse the API spike count with independent measurement.

Compare qualitative neuronal behavior, including resting response versus repetitive spiking, rather than exact membrane voltages, time constants, or injected currents without explicit nondimensional scaling.
The FitzHugh–Nagumo state v is dimensionless, and recovery variable w is not directly measured in this recording.
Use time-dependent input I(t) for an experimental current pulse.

## Reproduce the experimental figure

1. Keep the downloaded NWB file at `data/raw/464212183.nwb` (ignored by Git).
2. Install dependencies with `python -m pip install -r requirements.txt`.
3. Run `python data/plot_allen.py` from the repository root (the script also resolves paths relative to its own location).
4. The script writes `figures/allen_sweep35_recording.png`, derived directly from the raw NWB measurements. The figure is tracked in Git; the raw NWB file remains excluded.
5. The script confirms measured stimulus timing and amplitude, but does not independently detect or count spikes.

## Status

As of 2026-11-23, the NWB file has been downloaded and inspected locally, and the experimental figure was generated from its sweep 35 data. The reproducible plotting script is tracked as `data/plot_allen.py`; the figure is tracked in Git and referenced in `report/sections/renata.tex` as `fig:allen-sweep35`. Baseline RK45 simulations for constant currents, a rectangular-pulse experiment, and a three-level numerical refinement check are implemented in `simulation.py`, with generated figures stored in `figures/`. The final integrated LaTeX build and independent regeneration from the local NWB file should be checked before submission.

Keep raw files in git-ignored data/raw/. Do not commit large NWB files or unverified derived measurements.

Official documentation:
- https://alleninstitute.github.io/AllenSDK/cell_types.html
- https://brain-map.org/support/documentation/cell-types-database-api
