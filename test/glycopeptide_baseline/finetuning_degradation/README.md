# LiTEN-FF checkpoint transfer audit

The scripts in this directory use the frozen DFT benchmark in
`replicas_100ns/dft_benchmark`. Analysis outputs are written under
`replicas_100ns/finetuning_degradation`. The reference coordinates and
checkpoint files are read only.

## Reproduce the analysis

Run from this checkout's `test/` directory in the `liten` environment with
PyTorch, RDKit, SciPy, h5py, Pandas, and Matplotlib. `infer.py` lists the
local QCell archive and checkpoint paths. Each completed inference writes a
JSON receipt with the SHA-256 of its result files. Keep those files together
when resuming.

```bash
cd glycopeptide_baseline/finetuning_degradation
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -B infer.py inventory
python -B audit_data.py
for checkpoint in pretrained ef_best ef_last efd_best; do
  for domain in glyco qcell spice spice_supplement spice_peptide; do
    python -B infer.py "$domain" --run "$checkpoint"
  done
done
python -B summarize.py
python -B figures.py
python -B report.py
```

The SPICE selection CSV and packed NPZ are sufficient to rerun predictions.
To rebuild them, unpack the [SPICE 1](https://zenodo.org/records/15461060)
and [SPICE 2](https://zenodo.org/records/15421048) `ntc_1000` HDF5
files into the output directory with their original names. Run
`python -B spice_reference.py --target 800`, then
`python -B spice_reference.py --target 360 --supplement` to create missing
selection manifests. `python -B spice_reference.py --target 120 --peptide-only`
retrieves the isolated dipeptide subset from the official SPICE 1.1.4 file
using bounded HTTP ranges. The selection prioritizes amide chemistry and
verifies the curated reference units. Report SPICE results as a retention
benchmark because the original split and checkpoint training overlap could
not be verified.

## Published results

The public snapshot includes the report, plots, aggregate metrics, glycopeptide
predictions, SPICE selection metadata, and QCell audit tables. The public QCell
identity table omits per-record reference energies and source metadata. Raw
reference archives, packed SPICE coordinates, bulk QCell and SPICE model
predictions, and fine-tuned weights are stored separately.
