# Final ablation experiment log

## Training and evaluation

- Trained once in a regular-user systemd service on an NVIDIA A800. Training used the original QCell split, seed, batch pair iterator, optimizer and update count.
- The new setting was an absolute energy weight of zero. Saved epochs 1–5 and optimizer steps 10, 100 and 500.
- Task 7 reused archived historical predictions. Early full-graph glycopeptide predictions were completed on CPU. Remaining evaluations moved to CUDA with the same batch sizes, after the GPU graph comparison. Numerical parity was checked separately.
- Model selection used QCell validation centered energy MAE plus ten times the force MAE, both in atomic units.
- Selected epoch 5. Retention evaluation uses three archived SPICE subsets.
- Earlier trial setup discovered the current checkpoint forward requires explicit edges. The comparison supplies the legacy radius-graph output to the same present-day forward call.

## Input identities

- Frozen geometry manifest SHA-256 `1076d0f8f345811ccd8018bde510116714ccf9ff1bc12c93cfad00952cb36d3b`. Each frozen geometry was verified by the existing loader.
- Copied QCell split file SHA-256 `889955920b88e606ee6a78b7a68e4461125ddaca5fca7977b36ac27d7b0b43a5`. It has the same JSON content as the original relative run split.
- Training history SHA-256 `f834553aae1233578adb86d07f3a523f3641b624318dac01b402172c5792c864`.
- Other model identities and checkpoint hashes appear in `checkpoint_manifest.json`.

## Archive contents

Source scripts, model selection history, aggregate and per-atom graph summaries, figures and the report are archived. Model weights, raw datasets and bulk atomwise prediction tables remain in the working directory.
