# Repository Guidelines

## Project Structure

`model/` contains the PyTorch LiTEN architecture and its message-passing blocks. `LITCalculator/` wraps the model as an ASE calculator. `md_scripts/` provides molecular dynamics, geometry optimization, and conformer generation. `dataset/` and `util/` handle structures, datasets, and neighbor graphs. Reference structures live in `example/` and distributed model weights in `checkpoints/`.

This checkout’s `test/` directory contains standalone smoke checks, QCell fine-tuning and evaluation scripts, and glycopeptide experiments. Use `glycopeptide_baseline/` for simulation workflows and `asn_bglcna_followup/` for quantum reference comparisons.

## Setup and Development

From the repository root, create and activate the pinned Python 3.10 environment.

```bash
conda env create -f environment.yml
conda activate liten_md
python -B md_scripts/LiTEN_MD.py --help
```

The ASE calculator imports NNPOps at startup. Use an environment with NNPOps installed for the ASE commands. QCell training requires CUDA, a local HDF5 dataset, and a molecule-group split. From `test/`, run a limited training pass with a fresh output directory.

```bash
python -B finetune_qcell_relative.py --smoke --data /path/to/qcell_sugars.h5 \
  --split qcell_run_01/split.json --output runs/pair_smoke
```

## Style and Verification

Use four spaces, `snake_case` for new Python modules and functions, and `CapWords` for classes. Preserve existing CLI names and checkpoint-loading interfaces. Label units explicitly in outputs, for example `force_component_mae_kcal_mol_A`.

Verification uses standalone scripts with assertions. Run `python -B test/check_pretrained_model.py` from the root to check checkpoint loading, a water forward pass, and coordinate gradients. Use `check_*.py` for additional smoke checks. For training or simulation changes, record the dataset split, seed, checkpoint, device, and relevant output metrics. Run compute jobs as a regular user and choose thread counts based on current load.

## Commits and Pull Requests

Recent Git subjects are short and plain, such as `Update README.md`. Use a concise imperative subject that names the change. In pull requests, explain the behavior changed, list verification commands and results, and link relevant issues. Include plots when they clarify a numerical change. Keep generated trajectories, scratch files, and Python caches out of commits.
