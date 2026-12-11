"""Validate the saved NVT blocks and summarize the matched water trajectories."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


PANELS = {"temperature_K": "Temperature (K)", "glycosidic_bond_A": "Asn–GlcNAc bond (Å)", "phi_deg": "Glycosidic φ (°)",
          "asn_chi1_deg": "Asn χ₁ (°)", "asn_chi2_deg": "Asn χ₂ (°)", "water_O_count_within_3_5_A": "Water O within 3.5 Å"}


def read_run(path, cfg):
    rows = []
    target, chunk = cfg["steps"], cfg["checkpoint_steps"]
    for start in range(0, target, chunk):
        end = min(start+chunk, target)
        d = path/f"block_{start:05d}_{end:05d}"
        with (d/"trace.csv").open() as f:
            batch = list(csv.DictReader(f))
        stride = cfg["frame_stride_steps"]
        expected = [i for i in range(start+(start > 0), end+1) if i % stride == 0 or i == end]
        if [int(r["step"]) for r in batch] != expected:
            raise ValueError(f"Missing observations in {d}")
        with np.load(d/"state.npz", allow_pickle=False) as last, np.load(d/"positions.npz", allow_pickle=False) as samples:
            x, v = last["coordinates_nm"], last["velocities_nm_ps"]
            if (int(last["step"]) != end or x.shape != (1877,3) or v.shape != x.shape
                    or not np.isfinite(x).all() or not np.isfinite(v).all()
                    or samples["coordinates_nm"].shape != (len(batch), *x.shape)
                    or not np.array_equal(samples["coordinates_nm"][-1], x.astype(np.float32))):
                raise ValueError(f"Invalid trajectory or checkpoint in {d}")
            if not np.array_equal(samples["time_ps"], np.array(expected)*cfg["dt_ps"]):
                raise ValueError(f"Incorrect snapshot times in {d}")
        rows.extend(batch)
    fields = rows[0]
    data = {k: np.array([float(r[k]) for r in rows]) for k in fields}
    if not all(np.isfinite(v).all() for v in data.values()):
        raise ValueError(f"Invalid NVT observables in {path}")
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    root = args.run
    cfg = json.loads((root/"settings.json").read_text())
    data = {m: read_run(root/m,cfg) for m in ("hybrid","charmm")}
    for field in ("temperature_K", "phi_deg", "asn_chi1_deg", "asn_chi2_deg", "glycosidic_bond_A"):
        if data["hybrid"][field][0] != data["charmm"][field][0]:
            raise ValueError(f"Mismatched starting {field}")
    summary = []
    fig, axes = plt.subplots(2,3,figsize=(12.8,6.6),layout="constrained")
    initial_chi1 = data["charmm"]["asn_chi1_deg"][0]
    fig.suptitle(f"Matched explicit-water NVT, initial Asn χ₁ = {initial_chi1:.1f}°",fontweight="bold")
    for (model, d), color, label in zip(data.items(), ("#c85012","#0072b2"), ("CHARMM + LiTEN-FF","CHARMM")):
        time = d["time_ps"]
        tail = time >= time[-1]/2
        summary.append({"model": model, "duration_ps": time[-1], "temp_mean_last_half_K": d["temperature_K"][tail].mean(),
                        "temp_sd_last_half_K": d["temperature_K"][tail].std(),
                        "bond_min_A": d["glycosidic_bond_A"].min(), "bond_max_A": d["glycosidic_bond_A"].max(),
                        "energy_minus_heat_end_kj_mol": d["energy_minus_heat_delta_kj_mol"][-1],
                        "max_constraint_residual_nm": d["water_constraint_max_error_nm"].max(),
                        "mean_linkage_water_oxygens_last_half": d["water_O_count_within_3_5_A"][tail].mean(),
                        "nearest_linkage_water_median_A": np.median(d["nearest_water_O_A"][tail]),
                        "chi1_trans_fraction_last_half": np.mean(np.abs(d["asn_chi1_deg"][tail])>=150)})
        for ax,(field,ylabel) in zip(axes.ravel(),PANELS.items()):
            y = np.rad2deg(np.unwrap(np.deg2rad(d[field]))) if field.endswith("_deg") else d[field]
            ax.plot(time,y,label=label,color=color,lw=.85,alpha=.85)
            ax.set(xlabel="Time (ps)",ylabel=ylabel)
    axes[0,0].legend(frameon=False,fontsize=8)
    out = root/"analysis"
    out.mkdir(exist_ok=False)
    with (out/"summary.csv").open("x",newline="") as f:
        w = csv.DictWriter(f,fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)
    fig.savefig(out/"nvt_comparison.png",dpi=180)
    plt.close(fig)
    print(f"Validated both NVT trajectories through {time[-1]:g} ps and wrote {out}",flush=True)


if __name__ == "__main__":
    main()
