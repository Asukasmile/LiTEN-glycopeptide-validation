#!/usr/bin/env bash
set -euo pipefail
base=$(cd "$(dirname "$0")" && pwd)
py=${LITEN_PYTHON:-python}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

while systemctl --user list-units 'liten-final-eval-*' 'liten-final-graphs.service' \
    --state=active,activating --no-legend --plain | grep -q '\.service'; do
    sleep 20
done
"$py" -B "$base/analyze.py"
"$py" -B "$base/report.py"
"$py" -B "$base/archive_results.py"
