"""Compare two fixed glycopeptide geometries with the existing PBE0-D3(BJ) protocol."""

import argparse
import csv
import hashlib
import json
import math
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from calculate_asn_bglcna_reference import HARTREE_TO_KCAL_MOL, single_point


BASES = {"def2-svp": "def2-SVP", "def2-tzvp": "def2-TZVP"}
DEFAULT_SCREEN = Path(__file__).resolve().parent / "asn_bglcna_followup" / "parallel_conformer_screen"


def read_pair(path, names):
    frames = {}
    with path.open() as handle:
        for line in handle:
            count = int(line)
            labels = handle.readline().split()
            atoms = [handle.readline().split() for _ in range(count)]
            if labels[0] not in names:
                continue
            name = labels[0]
            if name in frames or count != 77 or not {"charge=0", "multiplicity=1", "units=angstrom"}.issubset(labels):
                raise ValueError(f"Unexpected structure metadata for {name}")
            coordinates = [(symbol, tuple(float(value) for value in xyz)) for symbol, *xyz in atoms]
            if any(len(xyz) != 3 or not all(map(math.isfinite, xyz)) for _, xyz in coordinates):
                raise ValueError(f"Invalid coordinates for {name}")
            frames[name] = coordinates
    if set(frames) != set(names) or [a[0] for a in frames[names[0]]] != [a[0] for a in frames[names[1]]]:
        raise ValueError("The pair is incomplete or its atom orders differ")
    return frames


def evaluate(name, atoms, output, basis, threads, memory, with_forces):
    with (output / f"{name}.log").open("x", buffering=1) as log, redirect_stdout(log):
        pbe0, d3, *force_components = single_point(name, atoms, basis, threads, memory, with_forces)
    result = {"frame": name, "pbe0_hartree": pbe0, "d3bj_hartree": d3, "total_hartree": pbe0 + d3}
    if with_forces:
        pbe0_force, d3_force = force_components
        tmp = output / f"{name}_forces.tmp"
        with tmp.open("xb") as handle:
            np.savez(handle, pbe0_kcal_mol_A=pbe0_force, d3bj_kcal_mol_A=d3_force,
                     total_kcal_mol_A=pbe0_force + d3_force,
                     coordinates_A=np.array([xyz for _, xyz in atoms]), elements=[s for s, _ in atoms])
        tmp.replace(output / f"{name}_forces.npz")
    with (output / f"{name}.json").open("x") as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
        handle.write("\n")
    return result["total_hartree"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair", type=int, required=True)
    parser.add_argument("--screen", type=Path, default=DEFAULT_SCREEN)
    parser.add_argument("--basis", choices=BASES, default="def2-svp")
    parser.add_argument("--forces", action="store_true", help="Also calculate analytical nuclear forces")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--memory-mb", type=int, default=4096)
    parser.add_argument("--delta-definition", default="higher chi1 minus lower chi1",
                        help="Description of the higher-minus-lower conformer energy gap")
    args = parser.parse_args()
    if os.geteuid() == 0 or min(args.pair, args.threads, args.memory_mb) < 1:
        parser.error("Specify positive values and run from a regular user account")

    names = tuple(f"pair{args.pair}_{branch}" for branch in ("lower", "higher"))
    source = (args.screen / "glycopeptide_qm_candidates.xyz").resolve()
    frames = read_pair(source, names)
    with (args.screen / "glycopeptide_liten_scores.csv").open() as handle:
        scores, = [r for r in csv.DictReader(handle) if int(r["pair"]) == args.pair]
    if (scores["lower_frame"], scores["higher_frame"]) != names:
        raise ValueError("LiTEN-FF scores refer to different frame IDs")

    suffix = "" if args.basis == "def2-svp" else f"_{args.basis}"
    if args.forces:
        suffix += "_forces"
    output = (args.screen / f"pair{args.pair}_reference{suffix}").resolve()
    output.mkdir(exist_ok=False)
    method = f"PBE0-D3(BJ)/{BASES[args.basis]} (density fitting, pairwise D3, gas phase, fixed geometry)"
    settings = {"frames": names, "source_xyz": str(source), "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                "basis": args.basis, "threads_per_job": args.threads, "pyscf_memory_mb_per_job": args.memory_mb,
                "method": method, "uid": os.geteuid(), "submitted_utc": datetime.now(timezone.utc).isoformat()}
    if args.forces:
        settings["force_unit"] = "kcal/mol/angstrom"
        settings["grid_response"] = True
        settings["auxiliary_basis_response"] = True
    if args.delta_definition != "higher chi1 minus lower chi1":
        settings["delta_definition"] = args.delta_definition
    with (output / "settings.json").open("x") as handle:
        json.dump(settings, handle, indent=2)
        handle.write("\n")
    print(f"Calculating {names[0]} and {names[1]} with {args.threads} CPU threads each", flush=True)
    os.environ["TMPDIR"] = str(output)
    with ProcessPoolExecutor(max_workers=2, mp_context=multiprocessing.get_context("spawn")) as pool:
        jobs = [pool.submit(evaluate, name, frames[name], output, args.basis, args.threads, args.memory_mb, args.forces)
                for name in names]
        lower, higher = (j.result() for j in jobs)
    gap = (higher - lower) * HARTREE_TO_KCAL_MOL
    rows = []
    for model in ("pretrained", "pair_relative"):
        estimate = float(scores[f"{model}_delta_higher_minus_lower_kcal_mol"])
        rows.append({"pair": args.pair, "delta_definition": args.delta_definition, "reference_method": method,
                     "reference_kcal_mol": gap, "model": model, "model_kcal_mol": estimate,
                     "signed_error_kcal_mol": estimate - gap, "absolute_error_kcal_mol": abs(estimate - gap)})
    tmp = output / "comparison.tmp"
    with tmp.open("x", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(output / "comparison.csv")
    print(f"Pair {args.pair} complete: DFT gap {gap:.6f} kcal/mol", flush=True)


if __name__ == "__main__":
    main()
