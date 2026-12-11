"""Validate the gauche-minus runs and compare OD1 hydration at similar torsions."""

import argparse
import csv
import json
from pathlib import Path
import time

import numpy as np
from openmm.app import PDBFile
from scipy.optimize import linear_sum_assignment

from analyze_liten_water_nvt import read_run
from compare_liten_nvt_starts import hydration


ANGLE_FIELDS = ("phi_deg", "asn_chi1_deg", "asn_chi2_deg")
MODELS = ("charmm", "hybrid")
ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent


def wait_for_trajectories():
    pending = json.loads((ROOT / "jobs.json").read_text())
    while pending:
        still_running = []
        for job in pending:
            run = ROOT / job["label"]
            if all((run / "analysis" / name).is_file()
                   for name in ("summary.csv", "nvt_comparison.png")):
                continue
            status = Path(f"/proc/{job['worker_pid']}/stat")
            try:
                state = status.read_text().rsplit(")", 1)[1].split()[0]
            except FileNotFoundError:
                state = "exited"
            if state in {"Z", "exited"}:
                raise RuntimeError(f"{run.name} ended early. See {ROOT / job['log']}")
            still_running.append(job)
        pending = still_running
        if pending:
            time.sleep(30)


def match_frames(difference, tolerance):
    """First maximize the number of distinct pairs, then minimize torsion distance."""
    n_charmm, n_hybrid, n_angles = difference.shape
    close = np.all(difference <= tolerance, axis=2)
    cost = np.sum((difference / tolerance) ** 2, axis=2)
    unmatched_cost = 1 + n_angles * min(n_charmm, n_hybrid)
    cost[~close] = 2 * unmatched_cost
    dummy = np.full((n_charmm, n_charmm), unmatched_cost)
    left, right = linear_sum_assignment(np.column_stack((cost, dummy)))
    paired = right < n_hybrid
    return left[paired], right[paired]


def compare(path, name, water_oxygens, site):
    cfg = json.loads((path / "settings.json").read_text())
    traces = [read_run(path / model, cfg) for model in MODELS]
    duration = cfg["steps"] * cfg["dt_ps"]
    midpoint = duration / 2
    selection = [trace["time_ps"] > midpoint for trace in traces]
    times = [trace["time_ps"][keep] for trace, keep in zip(traces, selection)]
    if not np.array_equal(*times):
        raise ValueError(f"Mismatched analysis times in {path}")
    angles = [np.column_stack([trace[key][keep] for key in ANGLE_FIELDS])
              for trace, keep in zip(traces, selection)]
    water = [hydration(path / model, midpoint, water_oxygens, site)[:, 0] for model in MODELS]
    if any(len(values) != len(times[0]) for values in water):
        raise ValueError(f"Hydration and torsion frame counts differ in {path}")
    difference = np.abs((angles[0][:, None, :] - angles[1][None, :, :] + 180) % 360 - 180)
    samples = [("full_second_half", np.ones(len(times[0]), dtype=bool))]
    samples.extend((f"exclude_{begin:g}_{begin + 1:g}_ps",
                    (times[0] <= begin) | (times[0] > begin + 1))
                   for begin in np.arange(midpoint, duration))
    for window, keep in samples:
        window_water = [values[keep] for values in water]
        tolerances = (5, 10, 15) if window == "full_second_half" else (10,)
        for tolerance in tolerances:
            left, right = match_frames(difference[keep][:, keep], tolerance)
            charmm, hybrid = window_water
            mean_charmm = charmm[left].mean() if len(left) else np.nan
            mean_hybrid = hybrid[right].mean() if len(right) else np.nan
            yield {
                "start": name,
                "window": window,
                "torsion_tolerance_deg": tolerance,
                "frames_per_model": int(keep.sum()),
                "matched_pairs": len(left),
                "charmm_OD1_mean_water_count_raw": charmm.mean(),
                "hybrid_OD1_mean_water_count_raw": hybrid.mean(),
                "hybrid_minus_charmm_raw": hybrid.mean() - charmm.mean(),
                "charmm_OD1_mean_water_count_matched": mean_charmm,
                "hybrid_OD1_mean_water_count_matched": mean_hybrid,
                "hybrid_minus_charmm_matched": mean_hybrid - mean_charmm,
            }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wait", action="store_true", help="Wait for both detached jobs before analyzing")
    args = parser.parse_args()
    if args.wait:
        wait_for_trajectories()
    atoms = list(PDBFile(str(BASE / "system/solvated.pdb")).topology.atoms())
    oxygens = [atom.index for atom in atoms[77:] if atom.element.symbol == "O"]
    site = [atom.index for atom in atoms[:77] if atom.name == "OD1" and atom.residue.name == "ASN"]
    if len(oxygens) != 600 or len(site) != 1:
        raise ValueError("Unexpected Asn OD1 site or water count")
    runs = {"gauche_01": BASE / "liten_water_nvt_10ps_gauche",
            "gauche_02": ROOT / "gauche_02", "gauche_03": ROOT / "gauche_03"}
    rows = [row for name, path in runs.items() for row in compare(path, name, oxygens, site)]
    output = ROOT / "matched_OD1_hydration.csv"
    staging = output.with_suffix(".csv.partial")
    with staging.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    staging.replace(output)
    for row in rows:
        if row["window"] == "full_second_half" and row["torsion_tolerance_deg"] == 10:
            print(f'{row["start"]}: {row["matched_pairs"]} pairs, '
                  f'OD1 difference {row["hybrid_minus_charmm_matched"]:+.3f} waters', flush=True)
    print(f"Wrote {output}", flush=True)


if __name__ == "__main__":
    main()
