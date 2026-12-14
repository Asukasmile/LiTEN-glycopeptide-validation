# LiTEN-FF final loss and graph ablation

Run these scripts in the original LiTEN-FF checkout with the `liten` Python
environment. The code reuses the archived Task 1–6 audit and the frozen DFT
benchmark. Training reads `qcell_run_01/split.json` from `test/`. The training
directory and predictions may contain large files and remain outside the
results archive.

From `test/`, launch the one planned training run with a new output directory.

```bash
python -B -u finetune_qcell_relative.py \
  --output glycopeptide_baseline/final_ablation/training \
  --energy-weight 0 --force-weight 10 --relative-weight 1 --lr 1e-5 \
  --epochs 5 --split qcell_run_01/split.json \
  --save-every-epoch --save-steps 10 100 500
```

Use `evaluate.py` for each checkpoint. `--graph-study --domains glyco`
produces paired GPU graph predictions, graph edges, timing, allocated
memory, and the perturbation and symmetry checks. Run the graph profiles
on the same device with no simultaneous training from this experiment.
`run_evaluations.sh` contains the user-service orchestration used here.

After the evaluation receipts exist, run `analyze.py`, `report.py`, and
`archive_results.py` in that order. The archive contains scripts, validation
history, summary data, figures, and the experiment report. It excludes the
raw reference data and all weights.
