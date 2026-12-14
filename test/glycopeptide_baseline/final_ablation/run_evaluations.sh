#!/usr/bin/env bash
set -euo pipefail
base=$(cd "$(dirname "$0")" && pwd)
py=${LITEN_PYTHON:-python}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

case "$1" in
  trajectory)
    shift
    for label in "$@"; do
      while [[ ! -f "$base/training/$label.pt" ]]; do
        if ! systemctl --user is-active --quiet liten-final-ablation-training; then
          [[ -f "$base/training/$label.pt" ]] || exit 1
        fi
        sleep 15
      done
      "$py" -B -u "$base/evaluate.py" "fdelta_$label" --checkpoint "$base/training/$label.pt"
    done
    ;;
  graph)
    while systemctl --user is-active --quiet liten-final-ablation-training; do sleep 15; done
    test -f "$base/training/epoch_05.pt"
    for label in pretrained ef_best efd_best; do
      "$py" -B -u "$base/evaluate.py" "graph_$label" --domains glyco --device "$2" --graph-study
    done
    "$py" -B -u "$base/evaluate.py" graph_fdelta --checkpoint "$base/training/best.pt" --domains glyco --device "$2" --graph-study
    ;;
  gpu-trajectory)
    while systemctl --user is-active --quiet liten-final-graphs; do sleep 15; done
    test -f "$base/training/epoch_05.pt"
    "$py" -B -u "$base/check_device_parity.py"
    for label in step_000010 step_000100 step_000500 epoch_01 epoch_02 epoch_03 epoch_04 epoch_05; do
      "$py" -B -u "$base/evaluate.py" "fdelta_$label" --checkpoint "$base/training/$label.pt" --device cuda
    done
    ;;
esac
