# LiTEN glycopeptide validation

This project fine-tunes the SPICE-trained [LiTEN-FF checkpoint](https://github.com/lingcon01/LiTEN-FF) on glycosylated amino acid fragments from [QCell](https://doi.org/10.5281/zenodo.18385612). It then tests whether changes in conformer energies and atomic forces transfer to the capped N-glycosylated tripeptide Ac–Asn(β-GlcNAc)–Ala–Thr–NHMe.

## QCell fine-tuning

The fine-tuning run starts from `checkpoints/LiTEN_SPICE.model`. It uses 13,500 neutral conformers from the sugar–amino acid linkage subset of `qcell_sugars.h5`, with formation energies and atomic forces as reference labels. The training objective also compares the predicted and reference energy differences between pairs of conformers of the same molecule. All conformers assigned to a molecular structure group stay in the same partition.

| Split | Structure groups | Conformers |
| --- | ---: | ---: |
| Train | 65 | 11,000 |
| Validation | 8 | 1,400 |
| Test | 8 | 1,100 |

The archived [run configuration](test/qcell_pair_relative/config.json), [split](test/qcell_pair_relative/split.json), and [training log](test/qcell_pair_relative/metrics.jsonl) document the settings for the energy-difference run.

## Evaluation

On the QCell test split, fine-tuning lowered both the within-group energy error and the force-component error. On the full tripeptide, the same fine-tuned checkpoint gave higher relative-energy and force errors against gas-phase DFT on fixed conformer geometries.

| Evaluation set | Metric | Pretrained | QCell fine-tuned |
| --- | --- | ---: | ---: |
| QCell test split, 1,100 conformers | Within-group centered energy MAE (kcal/mol) | 0.523 | 0.354 |
| QCell test split, 1,100 conformers | Force-component MAE (kcal/mol/Å) | 1.932 | 0.212 |
| Tripeptide DFT set A, 24 conformers | Relative-energy MAE (kcal/mol) | 1.609 | 1.873 |
| Tripeptide DFT set A, 24 conformers | Force-component MAE (kcal/mol/Å) | 2.059 | 5.085 |

The tripeptide benchmark also includes nine matched conformer pairs (set B). The [benchmark report](test/glycopeptide_baseline/replicas_100ns/dft_benchmark/ANALYSIS_REPORT.md) describes the PBE0-D3(BJ)/def2-TZVP reference, energy definitions, and torsional torque analysis. These comparisons evaluate energies and forces at fixed geometries. Explicit-water simulations are documented separately.

## Repository guide

| Path | Contents |
| --- | --- |
| [`test/finetune_qcell_relative.py`](test/finetune_qcell_relative.py) | QCell fine-tuning with within-molecule energy differences |
| [`test/qcell_pair_relative/test_group_metrics.json`](test/qcell_pair_relative/test_group_metrics.json) | Held-out QCell metrics by structure group |
| [`test/RESULTS.md`](test/RESULTS.md) | Explicit-water checkpoint comparisons and earlier gas-phase diagnostics |
| [`test/glycopeptide_baseline/replicas_100ns/`](test/glycopeptide_baseline/replicas_100ns/) | CHARMM conformer sampling and the 42-geometry tripeptide DFT benchmark |
| [`test/asn_bglcna_followup/`](test/asn_bglcna_followup/) | Linkage scans and follow-up quantum calculations |
| [`model/`](model/), [`LITCalculator/`](LITCalculator/), [`checkpoints/`](checkpoints/) | LiTEN-FF model code, ASE interface, and upstream checkpoints |

## QCell fine-tuning degradation analysis

A checkpoint ablation on 42 frozen glycopeptide geometries compares the pretrained model, E+F fine-tuning, and E+F+ΔE fine-tuning. The analysis includes a same-epoch comparison, force-magnitude and linkage diagnostics, a QCell data audit, and a SPICE retention benchmark with 729 conformers, including 120 dipeptide conformers. See the [analysis report](test/glycopeptide_baseline/replicas_100ns/finetuning_degradation/ANALYSIS_REPORT.md), [figures and tables](test/glycopeptide_baseline/replicas_100ns/finetuning_degradation/), and [reproduction scripts](test/glycopeptide_baseline/finetuning_degradation/).

## Final loss and neighbor graph ablations

The final experiments compare F+ΔE against existing checkpoints and test the 5 Å full graph against the archived 32-neighbor CUDA rule on 42 frozen glycopeptide geometries. The [analysis report](test/glycopeptide_baseline/final_ablation/ANALYSIS_REPORT.md) includes the early checkpoint trajectory and graph sensitivity results. Download the [complete results archive](test/glycopeptide_baseline/final_ablation/LiTEN_final_ablation_results.zip) for the tables, figures, and scripts.

## Running the fine-tuning workflow

Use the Linux/CUDA environment described in [`environment.yml`](environment.yml), and download `qcell_sugars.h5` from [QCell on Zenodo](https://doi.org/10.5281/zenodo.18385612). From the repository root, run:

```bash
cd test
python -B finetune_qcell_relative.py \
  --data /path/to/qcell_sugars.h5 \
  --split qcell_pair_relative/split.json \
  --output runs/qcell_relative_reproduction
```

Choose a new output directory for each run. The repository provides the split, inputs for selected reference calculations, and archived metrics. The fine-tuned checkpoint and full MD trajectories are stored separately from this repository.

## Credits and citation

- **LiTEN-FF.** The architecture, starting checkpoint, and upstream simulation tooling are from Su et al. (2026). [Paper](https://doi.org/10.1038/s41467-026-70377-4) · [Upstream repository](https://github.com/lingcon01/LiTEN-FF)
- **QCell.** The fine-tuning structures and quantum reference labels are from Kabylda et al. (2026). [Paper](https://doi.org/10.1088/3050-287X/ae5267) · [Dataset](https://doi.org/10.5281/zenodo.18385612)

See [LICENSE](LICENSE) for the upstream MIT license and copyright notice.
