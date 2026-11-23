# Experimental data

Renata is responsible for finding a reference neuronal recording from the Allen Cell Types Database.

- Document the source URL, specimen identifier, stimulus protocol, sampling units and any transformations.
- Keep raw downloads in `data/raw/` (ignored by Git); do not commit large NWB/HDF5 recordings.
- Only commit small, shareable derived datasets when their provenance and reuse conditions are clear.
- Real membrane potential is dimensional; the model's dimensionless `v` cannot be directly equated with millivolts without a documented scaling or calibration.
- Record the dataset choice and exact processing steps before making comparison plots.
