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
- Protocol and stimulus amplitude of sweep 35: NOT YET VERIFIED from sweep metadata.

## Data format

Allen provides the raw patch-clamp recordings in Neurodata Without Borders (NWB) files.
Each sweep includes a stimulus waveform (A), voltage response (V), sampling rate (Hz), and sweep metadata.
For visualization, multiply current in A by 1e12 for pA, voltage in V by 1e3 for mV.
Sample time in seconds equals sample index divided by sampling frequency in Hz.

## Planned protocol and comparison

Prefer a Long Square sweep (approximately one-second rectangular current injection) when evaluating response to a sustained stimulus. Verify whether reference sweep 35 uses Long Square; otherwise select an appropriate Long Square sweep for the same specimen. Record sweep number, duration, amplitude, sample rate, number of spikes, and any preprocessing.

Compare qualitative neuronal behavior, including resting response versus repetitive spiking, rather than exact membrane voltages, time constants, or injected currents without explicit nondimensional scaling.
The FitzHugh–Nagumo state v is dimensionless, and recovery variable w is not directly measured in this recording.
Use time-dependent input I(t) for an experimental current pulse.

## Status

As of 2026-11-23, a concrete cell and a published reference sweep have been identified and documented, but the raw NWB file has **not yet been downloaded or independently processed**.

Keep raw files in git-ignored data/raw/. Do not commit large NWB files or unverified derived measurements.

Official documentation:
- https://alleninstitute.github.io/AllenSDK/cell_types.html
- https://brain-map.org/support/documentation/cell-types-database-api
