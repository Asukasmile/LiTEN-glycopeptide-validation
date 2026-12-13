"""Run and analyze the χ₂ single points one conformer pair at a time."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from compare_chi2 import GAP, HERE, PAIRS, WORKSPACE


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, required=True)
    parser.add_argument("--memory-mb", type=int, required=True)
    parser.add_argument("--screen", type=Path, default=HERE)
    parser.add_argument("--pairs", type=int, nargs="+", default=list(PAIRS))
    parser.add_argument("--delta-definition", default=GAP)
    args = parser.parse_args()
    if os.geteuid() == 0 or min(args.threads, args.memory_mb, *args.pairs) < 1:
        parser.error("Use a regular account and positive resource settings")
    screen = args.screen.resolve()
    errors = {}
    with TemporaryDirectory(prefix="liten_chi2_dft_", dir="/tmp") as tmp:
        scratch = Path(tmp)
        with (screen / "jobs.json").open("x") as handle:
            json.dump({"pid": os.getpid(), "uid": os.geteuid(), "pairs": args.pairs,
                       "threads_per_frame": args.threads, "pyscf_memory_mib_per_frame": args.memory_mb,
                       "scratch": str(scratch), "schedule": "one pair at a time"}, handle, indent=2)
        for pair in args.pairs:
            print(f"Starting pair {pair}", flush=True)
            path = scratch / f"pair{pair}"
            path.mkdir()
            env = dict(os.environ, PYSCF_TMPDIR=str(path), TMPDIR=str(path))
            with (screen / f"pair{pair}.log").open("x") as log:
                commands = [
                    ([sys.executable, "-B", "-u", str(WORKSPACE / "calculate_glycopeptide_pair_reference.py"),
                      "--pair", str(pair), "--screen", str(screen), "--basis", "def2-tzvp", "--forces",
                      "--threads", str(args.threads), "--memory-mb", str(args.memory_mb),
                      "--delta-definition", args.delta_definition], env),
                    ([sys.executable, "-B", "-u", str(HERE / "compare_chi2.py"),
                      "--analyze-pair", str(pair), "--screen", str(screen),
                      "--delta-definition", args.delta_definition], dict(env, OMP_NUM_THREADS="2")),
                ]
                try:
                    for command, settings in commands:
                        subprocess.run(command, env=settings, stdin=subprocess.DEVNULL,
                                       stdout=log, stderr=subprocess.STDOUT, check=True)
                except subprocess.CalledProcessError as exc:
                    print(f"Pair {pair} exited {exc.returncode}; see pair{pair}.log", flush=True)
                    errors[pair] = exc.returncode
                else:
                    print(f"Pair {pair} energy and χ₂ force comparison complete", flush=True)
    if errors:
        raise SystemExit(f"Pair failures: {errors}")


if __name__ == "__main__":
    main()
