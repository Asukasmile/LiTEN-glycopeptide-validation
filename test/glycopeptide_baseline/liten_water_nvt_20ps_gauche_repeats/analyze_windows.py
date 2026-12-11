"""Compare torsions and OD1 hydration before and after the 10 ps restart."""

import csv
import json
from pathlib import Path
import sys

import numpy as np
from openmm.app import PDBFile

from analyze_liten_water_nvt import read_run
from compare_liten_nvt_starts import angle_quantiles, hydration


ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent
sys.path.insert(0, str(BASE / "liten_water_nvt_10ps_gauche_repeats"))
from analyze_repeats import ANGLE_FIELDS, MODELS, match_frames


WINDOWS = ((5, 10), (10, 15), (15, 20))


def compare_run(run, oxygens, sites, windows=WINDOWS):
    settings = json.loads((run / "settings.json").read_text())
    traces = {model: read_run(run / model, settings) for model in MODELS}
    times = traces["charmm"]["time_ps"]
    if not np.array_equal(times, traces["hybrid"]["time_ps"]):
        raise ValueError(f"Mismatched trajectory time grids for {run}")
    if times[-1] < windows[-1][1]:
        raise ValueError(f"Incomplete trajectory in {run}")
    first_time = windows[0][0]
    time = times[times > first_time]
    water = {model: hydration(run / model, first_time, oxygens, sites)[:, 0] for model in MODELS}
    if any(len(water[model]) != len(time) for model in MODELS):
        raise ValueError(f"Mismatched coordinate and observable counts for {run}")
    rows = []
    torsion_rows = []
    for start, end in windows:
        keep = (times > start) & (times <= end)
        select_water = (time > start) & (time <= end)
        angles = {model: np.column_stack([traces[model][name][keep] for name in ANGLE_FIELDS])
                  for model in MODELS}
        counts = {model: water[model][select_water] for model in MODELS}
        difference = np.abs((angles["charmm"][:, None, :] - angles["hybrid"][None, :, :] + 180) % 360 - 180)
        charmm, hybrid = counts["charmm"], counts["hybrid"]
        common = {"start": run.name, "from_ps_exclusive": start, "to_ps_inclusive": end,
                  "frames_per_model": int(keep.sum())}
        for tolerance in (5, 10, 15):
            left, right = match_frames(difference, tolerance)
            mean_charmm = charmm[left].mean() if len(left) else np.nan
            mean_hybrid = hybrid[right].mean() if len(right) else np.nan
            rows.append({
                **common, "torsion_tolerance_deg": tolerance, "matched_pairs": len(left),
                "charmm_OD1_mean_water_count_raw": charmm.mean(),
                "hybrid_OD1_mean_water_count_raw": hybrid.mean(),
                "hybrid_minus_charmm_raw": hybrid.mean() - charmm.mean(),
                "charmm_OD1_mean_water_count_matched": mean_charmm,
                "hybrid_OD1_mean_water_count_matched": mean_hybrid,
                "hybrid_minus_charmm_matched": mean_hybrid - mean_charmm,
            })
        for model in MODELS:
            trace = traces[model]
            row = {**common, "model": model, "mean_temperature_K": trace["temperature_K"][keep].mean(),
                   "bond_min_A": trace["glycosidic_bond_A"][keep].min(),
                   "bond_max_A": trace["glycosidic_bond_A"][keep].max()}
            for name, values in zip(ANGLE_FIELDS, angles[model].T):
                for q, value in zip(("q05","median","q95"), angle_quantiles(values)):
                    row[f"{name}_{q}"] = value
            chi1 = angles[model][:, ANGLE_FIELDS.index("asn_chi1_deg")]
            row["gauche_minus_fraction"] = ((chi1 >= -90) & (chi1 <= -35)).mean()
            row["trans_fraction"] = (np.abs(chi1) >= 150).mean()
            torsion_rows.append(row)
    return rows, torsion_rows


def write_table(path, rows):
    staging = path.with_suffix(".csv.partial")
    with staging.open("x", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    staging.replace(path)


def od1_indices():
    atoms = list(PDBFile(str(BASE / "system/solvated.pdb")).topology.atoms())
    oxygens = [atom.index for atom in atoms[77:] if atom.element.symbol == "O"]
    sites = [atom.index for atom in atoms[:77] if atom.name == "OD1" and atom.residue.name == "ASN"]
    if len(oxygens) != 600 or len(sites) != 1:
        raise ValueError("Unexpected Asn OD1 site or number of water molecules")
    return oxygens, sites


def main():
    oxygens, sites = od1_indices()
    hydration_rows, torsion_rows = [], []
    for name in ("gauche_02", "gauche_03"):
        water, torsions = compare_run(ROOT / name, oxygens, sites)
        hydration_rows.extend(water)
        torsion_rows.extend(torsions)
    write_table(ROOT / "matched_OD1_hydration_by_window.csv", hydration_rows)
    write_table(ROOT / "torsions_by_window.csv", torsion_rows)
    for r in hydration_rows:
        if r["torsion_tolerance_deg"] == 10:
            print(f"{r['start']} {r['from_ps_exclusive']}–{r['to_ps_inclusive']} ps: "
                  f"{r['matched_pairs']} matched pairs, "
                  f"hybrid − CHARMM OD1 count {r['hybrid_minus_charmm_matched']:+.3f}", flush=True)


if __name__ == "__main__":
    main()
