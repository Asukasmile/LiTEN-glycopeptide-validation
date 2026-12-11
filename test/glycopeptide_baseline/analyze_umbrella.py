"""Read pilot-window traces and diagnose φ overlap and Asn side-chain sampling."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mdtraj as md
from mdtraj.formats import DCDTrajectoryFile
import numpy as np

from analyze_replicas import angle_delta, quantiles, write_rows


SIDES = {"negative": ("Negative φ start", "#0072b2"), "positive": ("Positive φ start", "#c85012")}
CUTS = (0, 50, 100)
WIDTHS = (2.5, 5.0, 10.0)
ANGLE_FIELDS = {"phi": "phi_deg", "psi": "psi_deg", "asn_chi1": "asn_chi1_deg", "asn_chi2": "asn_chi2_deg"}


def read_window(directory, job):
    config = json.loads((directory / "config.json").read_text())
    progress = json.loads((directory / "progress.json").read_text())
    duration, block_ps = config["production_ps"], config["block_ps"]
    center, strength = config["center"], config["strength"]
    if (progress["completed_ps"] != duration or duration < 5
            or center != job["center_deg"] or not (directory / "final_state.xml").is_file()):
        raise ValueError(f"Unexpected or incomplete simulation in {directory}")
    info = json.loads((Path(config["system"]) / "build.json").read_text())
    torsions = json.loads(Path(config["torsions"]).read_text())["torsions_atom_indices_zero_based"]
    rows, coords = [], []
    for begin in range(0, duration, block_ps):
        end = min(begin + block_ps, duration)
        block = directory / f"block_{begin:04d}_{end:04d}_ps"
        with (block / "trace.csv").open(newline="", encoding="utf-8") as handle:
            part = list(csv.DictReader(handle))
        if [int(row["production_ps"]) for row in part] != list(range(begin + 1, end + 1)):
            raise ValueError(f"Incomplete trace in {block}")
        rows.extend(part)
        with DCDTrajectoryFile(str(block / "trajectory.dcd")) as handle:
            xyz, box, _ = handle.read()
        if xyz.shape != ((end - begin) // 5, info["atoms"], 3) or not (np.isfinite(xyz).all() and np.isfinite(box).all()):
            raise ValueError(f"Invalid trajectory in {block}")
        coords.append(xyz[:, :info["solute_atoms"]] / 10.0)
    data = {key: np.array([float(row[key]) for row in rows]) for key in rows[0]}
    saved = data["production_ps"] % 5 == 0
    trajectory = md.Trajectory(np.concatenate(coords), topology=None)
    recomputed = np.rad2deg(md.compute_dihedrals(trajectory, [torsions[name] for name in ANGLE_FIELDS], periodic=False))
    for column, key in enumerate(ANGLE_FIELDS.values()):
        if np.abs(angle_delta(recomputed[:, column], data[key][saved])).max() > 0.05:
            raise ValueError(f"Trace disagrees with the DCD for {key} in {directory}")
    prep = json.loads((directory / "preparation.json").read_text())
    biases = [("phi", "phi_deg", center, strength)]
    for name, field in (("chi1", "asn_chi1_deg"), ("chi2", "asn_chi2_deg")):
        target = config.get(f"{name}_center")
        if target != job.get(f"{name}_center_deg"):
            raise ValueError(f"Inconsistent {name} center in {directory}")
        if target is not None:
            biases.append((name, field, target, config[f"{name}_strength"]))
    bias = np.zeros_like(data["bias_kj_mol"])
    for name, field, target, amplitude in biases:
        bias += amplitude * (1 - np.cos(np.deg2rad(data[field] - target)))
        initial = amplitude * (1 - np.cos(np.deg2rad(prep["production_start"][field] - target)))
        if not np.isclose(prep[f"{name}_force_group_energy_kj_mol"], initial, atol=1e-4, rtol=0):
            raise ValueError(f"Incorrect {name} bias at production start in {directory}")
    if not np.allclose(bias, data["bias_kj_mol"], atol=1e-7, rtol=0):
        raise ValueError(f"The logged bias does not match the intended umbrella potential in {directory}")
    return data


def overlap(a, b, width, shift):
    n = round(360 / width)
    ha = np.bincount(np.floor(((a + 180 - shift) % 360) / width).astype(int), minlength=n) / len(a)
    hb = np.bincount(np.floor(((b + 180 - shift) % 360) / width).astype(int), minlength=n) / len(b)
    return float(np.minimum(ha, hb).sum())


def plot(output, centers, traces, comparisons):
    fig, ((left, right), (joint, edges)) = plt.subplots(2, 2, figsize=(11.5, 7.8), layout="constrained")
    fig.suptitle("Pilot umbrella sampling of the Asn–GlcNAc linkage", fontweight="bold")
    palette = plt.get_cmap("viridis")
    phi_bins = np.arange(-180, 185, 5)
    for ax, (side, (label, color)) in zip((left, right), SIDES.items()):
        for index, center in enumerate(centers):
            data = traces[center, side]
            keep = data["production_ps"] > 50
            phi, chi = data["phi_deg"][keep], data["asn_chi1_deg"][keep]
            ax.hist(phi, bins=phi_bins, density=True, histtype="step", lw=1.6,
                    color=palette(.12 + .76 * index / (len(centers) - 1)), label=f"{center:+g}°")
            joint.scatter(phi, (chi + 240) % 360 - 240, color=color, alpha=.24, s=9,
                          linewidth=0, label=label if index == 0 else None)
        ax.set(title=label, xlabel="Observed φ (°)", ylabel="Probability density", xlim=(-120, 105))
        ax.legend(title="Window center", frameon=False, fontsize=8)
        pairs = [r for r in comparisons if r["kind"] == "adjacent" and r["from_start"] == side
                 and r["discard_ps"] == 50 and r["bin_deg"] == 5 and r["bin_offset_deg"] == 0]
        edges.plot(range(len(pairs)), [r["overlap"] for r in pairs], "o-", color=color, lw=1.5, label=label)
    joint.axhline(-180, color="#94a3b8", lw=.8, ls=":")
    joint.axhline(-60, color="#94a3b8", lw=.8, ls=":")
    joint.set(title="Asn χ₁ by starting ensemble", xlabel="Observed φ (°)", ylabel="Asn χ₁ (°)")
    joint.legend(frameon=False, fontsize=8, loc="center right")
    edges.set_xticks(range(len(centers) - 1), [f"{c:+g}→{d:+g}" for c, d in zip(centers, centers[1:])])
    edges.set(title="Adjacent-window φ histogram overlap", xlabel="Window centers (°)", ylabel="Shared histogram area", ylim=(-.02, 1.02))
    edges.legend(frameon=False, fontsize=8)
    for ax in (left, right, joint, edges):
        ax.grid(axis="y", alpha=.17)
    fig.savefig(output / "umbrella_diagnostics.png", dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", type=Path, default=Path(__file__).resolve().parent / "umbrella_pilot")
    parser.add_argument("--additional-pilot", type=Path, action="append", default=[])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = args.output or args.pilot / "analysis"
    jobs = [(root, job) for root in (args.pilot, *args.additional_pilot)
            for job in json.loads((root / "jobs.json").read_text())["jobs"]]
    centers = sorted({job["center_deg"] for _, job in jobs})
    if len(centers) < 2 or len(jobs) != 2 * len(centers):
        raise ValueError("Both starting sides are required for each window")
    traces = {(job["center_deg"], job["start_side"]): read_window(root / job["name"], job) for root, job in jobs}
    if set(traces) != {(center, side) for center in centers for side in SIDES}:
        raise ValueError("Incorrect pairing of positive and negative starts")
    if min(data["production_ps"][-1] for data in traces.values()) <= max(CUTS):
        raise ValueError("The production segments are shorter than the selected equilibration cuts")

    windows, comparisons = [], []
    for cut in CUTS:
        phi_by_window = {}
        for (center, side), data in traces.items():
            keep = data["production_ps"] > cut
            phi, chi = data["phi_deg"][keep], data["asn_chi1_deg"][keep]
            phi_by_window[center, side] = phi
            q05, median, q95 = quantiles(phi)
            windows.append({"center_deg": center, "start_side": side, "discard_ps": cut, "samples": len(phi),
                            "phi_min_deg": float(phi.min()), "phi_q05_deg": q05, "phi_median_deg": median,
                            "phi_q95_deg": q95, "phi_max_deg": float(phi.max()),
                            "psi_median_deg": float(np.median(data["psi_deg"][keep])),
                            "chi1_trans_fraction": float((np.abs(chi) >= 120).mean()),
                            "chi1_gauche_minus_fraction": float(((chi >= -120) & (chi < 0)).mean())})
        pairs = [("adjacent", (c, side), (d, side)) for side in SIDES for c, d in zip(centers, centers[1:])]
        pairs += [("same_center", (c, "negative"), (c, "positive")) for c in centers]
        for kind, a, b in pairs:
            for width in WIDTHS:
                for shift in (0, width / 2):
                    comparisons.append({"kind": kind, "from_center_deg": a[0], "to_center_deg": b[0],
                                        "from_start": a[1], "to_start": b[1], "discard_ps": cut,
                                        "bin_deg": width, "bin_offset_deg": shift,
                                        "overlap": overlap(phi_by_window[a], phi_by_window[b], width, shift)})
    output.mkdir(parents=True, exist_ok=False)
    write_rows(output / "window_summary.csv", windows)
    write_rows(output / "histogram_overlap.csv", comparisons)
    plot(output, centers, traces, comparisons)
    print(f"Validated {len(traces)} windows and wrote diagnostics to {output}")


if __name__ == "__main__":
    main()
