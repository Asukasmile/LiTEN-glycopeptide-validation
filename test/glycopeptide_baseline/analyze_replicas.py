"""Validate and compare independent CHARMM glycopeptide production replicas."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mdtraj as md
import numpy as np
from mdtraj.formats import DCDTrajectoryFile
from openmm.app import CharmmPsfFile


COLORS = ("#0072b2", "#008765", "#d55413")
BURN_IN_PS = 500
CORE_DEG = 25


def angle_delta(a, b):
    return (a - b + 180) % 360 - 180


def quantiles(values):
    return [float(x) for x in np.quantile(values, (0.05, 0.5, 0.95))]


def residue_indices(topology):
    residues = list(topology.residues())
    if [r.name for r in residues] != ["ASN", "ALA", "THR", "BGLCNA"]:
        raise ValueError("Unexpected glycopeptide topology")
    asn, ala, _, _ = [{a.name: a.index for a in r.atoms()} for r in residues]
    return {"asn_chi1": [asn[k] for k in ("N", "CA", "CB", "CG")],
            "asn_chi2": [asn[k] for k in ("CA", "CB", "CG", "OD1")],
            "asn_backbone_phi": [asn[k] for k in ("CY", "N", "CA", "C")],
            "asn_backbone_psi": [asn[k] for k in ("N", "CA", "C")] + [ala["N"]]}


def load_replica(directory, topology, info, torsions):
    config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    progress = json.loads((directory / "progress.json").read_text(encoding="utf-8"))
    duration, block_ps = config["production_ps"], config["block_ps"]
    if progress["completed_ps"] != duration or not (directory / "final_state.xml").is_file():
        raise ValueError(f"Incomplete production for {directory.name}")
    trace, coords = [], []
    for start in range(0, duration, block_ps):
        stop = min(start + block_ps, duration)
        block = directory / f"block_{start:05d}_{stop:05d}_ps"
        with (block / "trace.csv").open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        if [int(r["production_ps"]) for r in rows] != list(range(start + 1, stop + 1)):
            raise ValueError(f"Incomplete time records in {block}")
        trace.extend(rows)
        with DCDTrajectoryFile(str(block / "trajectory.dcd")) as handle:
            xyz, box, _ = handle.read()
        if xyz.shape != ((stop - start) // 5, info["atoms"], 3):
            raise ValueError(f"Unexpected trajectory shape in {block}")
        if not (np.isfinite(xyz).all() and np.isfinite(box).all()):
            raise ValueError(f"Non-finite trajectory coordinates in {block}")
        coords.append(xyz[:, :info["solute_atoms"]] / 10)

    data = {key: np.array([float(row[key]) for row in trace]) for key in trace[0]}
    if not all(np.isfinite(values).all() for values in data.values()):
        raise ValueError(f"Non-finite trace for {directory.name}")
    trajectory = md.Trajectory(np.concatenate(coords), topology)
    angles = np.rad2deg(md.compute_dihedrals(trajectory, list(torsions.values()), periodic=False))
    dcd = {name: angles[:, i] for i, name in enumerate(torsions)}
    every_fifth = data["production_ps"] % 5 == 0
    for angle in ("phi", "psi"):
        diff = np.abs(angle_delta(dcd[angle], data[f"{angle}_deg"][every_fifth]))
        if diff.max() > 0.05:
            raise ValueError(f"DCD and trace {angle} disagree in {directory.name}")
    dcd["time_ps"] = data["production_ps"][every_fifth]
    dcd["C1_ND2_A"] = 10 * md.compute_distances(trajectory, [torsions["phi"][1:3]], periodic=False)[:, 0]
    if np.abs(dcd["C1_ND2_A"] - data["C1_ND2_A"][every_fifth]).max() > 0.002:
        raise ValueError(f"DCD and trace C1–ND2 distances disagree in {directory.name}")
    return data, dcd


def summarize_cut(data, dcd, burn_in):
    select = data["production_ps"] > burn_in
    phi, psi = data["phi_deg"][select], data["psi_deg"][select]
    dcd_keep = dcd["time_ps"] > burn_in
    chi1 = dcd["asn_chi1"][dcd_keep]
    return {"samples_1ps": int(select.sum()), "phi_deg_q05_q50_q95": quantiles(phi),
            "psi_deg_q05_q50_q95": quantiles(psi), "phi_fraction_below_zero": float((phi < 0).mean()),
            "phi_fraction_in_negative_core": float((phi <= -CORE_DEG).mean()),
            "phi_fraction_in_positive_core": float((phi >= CORE_DEG).mean()),
            "phi_samples_in_negative_core": int((phi <= -CORE_DEG).sum()),
            "phi_samples_in_positive_core": int((phi >= CORE_DEG).sum()),
            "phi_sign_changes": int(np.count_nonzero(np.diff(phi < 0))),
            "asn_chi1_fraction_trans": float((np.abs(chi1) >= 120).mean()),
            "asn_chi1_fraction_gauche_minus": float(((chi1 >= -120) & (chi1 < 0)).mean()),
            "link_length_A_q05_q50_q95": quantiles(data["C1_ND2_A"][select])}


def core_exchanges(data, threshold):
    phi = data["phi_deg"]
    core = np.where(phi <= -threshold, -1, np.where(phi >= threshold, 1, 0))
    inside = np.flatnonzero(core)
    changes = inside[1:][core[inside[1:]] != core[inside[:-1]]]
    return [int(data["production_ps"][i]) for i in changes]


def one_ns_windows(name, data, dcd):
    rows = []
    for start in range(0, int(data["production_ps"][-1]), 1000):
        stop = min(start + 1000, int(data["production_ps"][-1]))
        keep = (data["production_ps"] > start) & (data["production_ps"] <= stop)
        keep_dcd = (dcd["time_ps"] > start) & (dcd["time_ps"] <= stop)
        low, mid, high = quantiles(data["phi_deg"][keep])
        chi2 = dcd["asn_chi2"][keep_dcd]
        chi2_mean = np.rad2deg(np.angle(np.exp(1j * np.deg2rad(chi2)).mean()))
        rows.append({"replica": name, "window_start_ns": start / 1000, "window_end_ns": stop / 1000,
                     "phi_q05_deg": low, "phi_median_deg": mid, "phi_q95_deg": high,
                     "psi_median_deg": float(np.median(data["psi_deg"][keep])),
                     "asn_chi2_circular_mean_deg": float(chi2_mean)})
    return rows


def write_rows(path, rows):
    with path.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_replicas(output, replicas, windows):
    fig, axes = plt.subplots(2, 2, figsize=(11.8, 7.3), layout="constrained")
    time_ax, joint, side, periods = axes.ravel()
    durations = {data["production_ps"][-1] / 1000 for data, _ in replicas.values()}
    length = f" | {len(replicas)} × {next(iter(durations)):g} ns" if len(durations) == 1 else ""
    fig.suptitle("N-glycosylated tripeptide in explicit water" + length, fontsize=15, fontweight="bold")
    time_ax.axvspan(0, BURN_IN_PS / 1000, color="#e2e8f0", zorder=0, label="First 0.5 ns")
    time_ax.axhspan(-CORE_DEG, CORE_DEG, color="#f1f5f9", zorder=0)
    for i, (name, (data, dcd)) in enumerate(replicas.items()):
        color, label = COLORS[i], f"Replica {i + 1}"
        time = data["production_ps"] / 1000
        phi = data["phi_deg"]
        time_ax.plot(time, phi, color=color, lw=.38, alpha=.26)
        stride = 100
        chunks = [slice(j, j + stride) for j in range(0, len(time), stride)]
        time_ax.plot([time[s].mean() for s in chunks], [np.median(phi[s]) for s in chunks],
                     color=color, label=label, lw=1.6)
        keep = dcd["time_ps"] > BURN_IN_PS
        joint.scatter(dcd["phi"][keep], dcd["psi"][keep], s=9, alpha=.16, color=color, linewidths=0)
        chi1 = (dcd["asn_chi1"][keep] + 240) % 360 - 240
        side.scatter(dcd["phi"][keep], chi1, s=9, alpha=.16, color=color, linewidths=0)
        for ax, y in ((joint, dcd["psi"][keep]), (side, chi1)):
            ax.scatter(np.median(dcd["phi"][keep]), np.median(y), color=color, s=38, marker="D",
                       edgecolor="white", linewidth=.6, label=label, zorder=3)
        rows = [row for row in windows if row["replica"] == name]
        xs = np.array([(row["window_start_ns"] + row["window_end_ns"]) / 2 for row in rows]) + (i - 1) * .1
        ys = np.array([row["phi_median_deg"] for row in rows])
        bars = [ys - [row["phi_q05_deg"] for row in rows], [row["phi_q95_deg"] for row in rows] - ys]
        periods.errorbar(xs, ys, yerr=bars, fmt="o-", capsize=2.5, color=color, lw=1.2, ms=4.3)
    time_ax.set(xlabel="Production time (ns)", ylabel="Linkage φ (°)", title="Linkage φ over time")
    time_ax.legend(frameon=False, fontsize=8, ncols=2, loc="upper right")
    joint.set(xlabel="Linkage φ (°)", ylabel="Linkage ψ (°)", title="Joint φ/ψ sampling after 0.5 ns")
    side.set(xlabel="Linkage φ (°)", ylabel="Asn side-chain χ₁ (°)", title="Joint sampling of φ and Asn χ₁")
    side.axhline(-180, color="#94a3b8", lw=.8, ls=":")
    side.axhline(-60, color="#94a3b8", lw=.8, ls=":")
    for ax in (joint, side):
        ax.axvspan(-CORE_DEG, CORE_DEG, color="#f1f5f9", zorder=0)
        ax.legend(frameon=False, fontsize=8, loc="best")
    periods.set(xlabel="Production time (ns)", ylabel="Linkage φ (°)", title="1 ns windows (median and 5–95% range)")
    end = max(row["window_end_ns"] for row in windows)
    periods.set_xticks(np.arange(.5, end, 1) if end <= 8 else np.arange(0, end + 1, 2.5))
    for ax in axes.ravel():
        ax.grid(axis="y", alpha=.18)
    fig.savefig(output / "sampling_overview.png", dpi=200)
    plt.close(fig)


def main():
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replicas", type=Path, default=here / "replicas_5ns")
    parser.add_argument("--system", type=Path, default=here / "system")
    parser.add_argument("--output", type=Path, default=here / "replicas_5ns" / "analysis")
    args = parser.parse_args()
    info = json.loads((args.system / "build.json").read_text(encoding="utf-8"))
    jobs = json.loads((args.replicas / "jobs.json").read_text(encoding="utf-8"))["jobs"]
    if len(jobs) != 3:
        parser.error("This report expects three replicas")
    topology = CharmmPsfFile(str(args.system / "solute.psf")).topology
    torsions = {"phi": info["phi_atom_indices"], "psi": info["psi_atom_indices"], **residue_indices(topology)}
    md_topology = md.Topology.from_openmm(topology)
    replicas, windows, frame_rows = {}, [], []
    report = {"default_discard_ps": BURN_IN_PS, "phi_cores_deg": [-CORE_DEG, CORE_DEG],
              "torsions_atom_indices_zero_based": torsions,
              "trace_and_dcd_intervals_ps": [1, 5], "replicas": {}}
    for job in jobs:
        name = job["name"]
        directory = args.replicas / name
        data, dcd = load_replica(directory, md_topology, info, torsions)
        replicas[name] = data, dcd
        windows.extend(one_ns_windows(name, data, dcd))
        frame_rows.extend({"replica": name, **dict(zip(dcd, values))} for values in zip(*dcd.values()))
        beginning = json.loads((directory / "preparation.json").read_text(encoding="utf-8"))["production_start"]
        report["replicas"][name] = {
            "production_start": beginning, "duration_ps": int(data["production_ps"][-1]),
            "dcd_frames": len(dcd["time_ps"]),
            "core_exchange_ps_by_threshold_deg": {str(threshold): core_exchanges(data, threshold)
                                                  for threshold in (15, CORE_DEG, 35)},
            "burn_in_sensitivity": {str(cut): summarize_cut(data, dcd, cut) for cut in (0, BURN_IN_PS, 1000)},
        }
    args.output.mkdir(parents=True, exist_ok=False)
    write_rows(args.output / "one_ns_windows.csv", windows)
    write_rows(args.output / "dcd_observables.csv", frame_rows)
    with (args.output / "summary.json").open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
        handle.write("\n")
    plot_replicas(args.output, replicas, windows)
    print(f"Validated and summarized all {len(replicas)} replicas in {args.output}")


if __name__ == "__main__":
    main()
