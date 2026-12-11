"""Run selected PBE0-D3(BJ) single points and combine the pair comparisons."""

import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys

from prepare_round import HERE, WORKSPACE, read_table


def combine(pair_ids):
    rows = []
    for pair in pair_ids:
        directory = HERE / f"pair{pair}_reference_def2-tzvp"
        comparison = read_table(directory / "comparison.csv")
        if {row["model"] for row in comparison} != {"pretrained", "pair_relative"}:
            raise ValueError(f"Unexpected model comparison in {directory}")
        for row in comparison:
            ref = float(row["reference_kcal_mol"])
            predicted = float(row["model_kcal_mol"])
            rows.append({**row, "ordering_agrees": (predicted > 0) == (ref > 0)})
    staging = HERE / "comparison.csv.partial"
    with staging.open("x", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    staging.replace(HERE / "comparison.csv")
    for row in rows:
        print(f"Pair {row['pair']} {row['model']}: "
              f"DFT {float(row['reference_kcal_mol']):+.3f}, model {float(row['model_kcal_mol']):+.3f} kcal/mol",
              flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, required=True)
    parser.add_argument("--memory-mb", type=int, required=True)
    args = parser.parse_args()
    if os.geteuid() == 0 or min(args.threads, args.memory_mb) < 1:
        parser.error("Run from a regular account with positive CPU and memory settings")
    pair_ids = [int(row["pair"]) for row in read_table(HERE / "selected_pairs.csv")]
    if len(pair_ids) != len(set(pair_ids)) or not 3 <= len(pair_ids) <= 4:
        raise ValueError("Expected 3–4 distinct pairs")
    for pair in pair_ids:
        if any(HERE.glob(f"pair{pair}_reference_def2-tzvp*")):
            raise FileExistsError(f"Outputs already exist for pair {pair}")
    child_env = dict(os.environ, OMP_NUM_THREADS=str(args.threads), OPENBLAS_NUM_THREADS="1",
                     MKL_NUM_THREADS="1", BLIS_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1",
                     CUDA_VISIBLE_DEVICES="")
    jobs = {}
    for pair in pair_ids:
        log_path = HERE / f"pair{pair}_reference_def2-tzvp.log"
        with log_path.open("x") as log:
            jobs[pair] = subprocess.Popen(
                [sys.executable, "-B", "-u", str(WORKSPACE / "calculate_glycopeptide_pair_reference.py"),
                 "--pair", str(pair), "--screen", str(HERE), "--basis", "def2-tzvp",
                 "--threads", str(args.threads), "--memory-mb", str(args.memory_mb)],
                env=child_env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
            )
    (HERE / "jobs.json").write_text(json.dumps({
        "uid": os.geteuid(), "supervisor_pid": os.getpid(), "threads_per_single_point": args.threads,
        "pyscf_memory_mb_per_single_point": args.memory_mb,
        "pair_processes": {pair: proc.pid for pair, proc in jobs.items()},
    }, indent=2) + "\n")
    status = {pair: proc.wait() for pair, proc in jobs.items()}
    if any(status.values()):
        raise RuntimeError(f"At least one pair failed. See individual logs. Exit codes: {status}")
    combine(pair_ids)


if __name__ == "__main__":
    main()
