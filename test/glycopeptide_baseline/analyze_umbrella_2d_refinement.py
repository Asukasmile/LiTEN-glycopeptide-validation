"""Compare the χ₁ bridge windows against the original two-dimensional pilot."""

import argparse
import json
from itertools import combinations, product
from pathlib import Path

import numpy as np

from analyze_replicas import write_rows
from analyze_umbrella import overlap, read_window
from analyze_umbrella_2d import BINS, circular_mean, histogram, plt, wrap


PERIODS = {"pilot_tail": (25, 100), "refinement_tail": (25, 100),
           "refinement_early": (0, 50), "refinement_late": (50, 100)}
COLORS = {-125: "#0072b2", -115: "#9e4ab4", -105: "#d45b15"}
ORIGINS = {"lower_chi1": ("Lower χ₁ start", "#1b6a95"),
           "higher_chi1": ("Higher χ₁ start", "#c85012")}


def select(data, start, end):
    keep = (data["production_ps"] > start) & (data["production_ps"] <= end)
    if keep.sum() != end - start:
        raise ValueError(f"Missing samples for the interval {start}–{end} ps")
    return {key: values[keep] for key, values in data.items()}


def overlaps(a, b, widths, shift):
    return {"joint_overlap": float(np.minimum(histogram(a, widths, shift), histogram(b, widths, shift)).sum()),
            "phi_overlap": overlap(a["phi_deg"], b["phi_deg"], widths[0], shift * widths[0]),
            "chi1_overlap": overlap(a["asn_chi1_deg"], b["asn_chi1_deg"], widths[1], shift * widths[1]),
            "chi2_overlap": overlap(a["asn_chi2_deg"], b["asn_chi2_deg"], 15, shift * 15)}


def plot(output, jobs, periods, phis):
    fig, axes = plt.subplots(2, len(phis), figsize=(11, 7), layout="constrained", sharex="row", sharey="row")
    fig.suptitle("Asn–GlcNAc umbrella refinement", fontweight="bold")
    for i, phi in enumerate(phis):
        joint_ax, chi2_ax = axes[:, i]
        selected = [j for j in jobs if j["center_deg"] == phi]
        midpoint = [j for j in selected if j["chi1_center_deg"] == -115]
        chi2 = np.concatenate([periods[j["name"]]["refinement_tail"]["asn_chi2_deg"] for j in midpoint])
        low = 15 * np.floor((circular_mean(chi2) - 180) / 15)
        bins = np.arange(low, low + 361, 15)
        for job in selected:
            data = periods[job["name"]]["refinement_tail"]
            chi = job["chi1_center_deg"]
            joint_ax.scatter(data["phi_deg"], wrap(data["asn_chi1_deg"], -240), s=12, alpha=.32, color=COLORS[chi],
                             linewidths=0)
            if chi == -115:
                label, color = ORIGINS[job["origin"]]
                chi2_ax.hist(wrap(data["asn_chi2_deg"], low), bins=bins, density=True, histtype="step",
                             lw=1.7, label=label, color=color)
        for chi, color in COLORS.items():
            joint_ax.scatter([], [], color=color, s=18, label=f"χ₁ {chi}°")
            joint_ax.plot(phi, chi, "kx", ms=6)
        joint_ax.set(title=f"φ = {phi:g}°", xlabel="Observed φ (°)", ylabel="Observed Asn χ₁ (°)")
        chi2_ax.set(title="χ₁ = −115°", xlabel="Observed Asn χ₂ (°)", ylabel="Probability density")
        for ax in (joint_ax, chi2_ax):
            ax.legend(frameon=False, fontsize=8)
    fig.savefig(output / "refinement_overview.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refinement", type=Path, default=Path(__file__).resolve().parent / "umbrella_2d_refinement")
    args = parser.parse_args()
    manifest = json.loads((args.refinement / "jobs.json").read_text())
    jobs = manifest["jobs"]
    parent = Path(manifest["parent_pilot"])
    phis = sorted({j["center_deg"] for j in jobs})
    grouped = {(phi, chi): [j for j in jobs if (j["center_deg"], j["chi1_center_deg"]) == (phi, chi)]
               for phi, chi in product(phis, (-125, -115, -105))}
    if len(phis) != 2 or len(jobs) != 10 or any(len(grouped[phi, chi]) != n for phi in phis
                                               for chi, n in ((-125, 2), (-115, 2), (-105, 1))):
        raise ValueError("Unexpected refinement window grid")

    periods, summary = {}, []
    for job in jobs:
        name = job["name"]
        data = read_window(args.refinement / name, job)
        offset = job["target_ps"] - job["new_production_ps"]
        if data["production_ps"][-1] != job["target_ps"]:
            raise ValueError(f"Wrong production length for {name}")
        if job["type"] == "extension":
            before = read_window(parent / job["source_window"], job)
            if offset != len(before["production_ps"]) or any(not np.array_equal(v, data[k][:offset]) for k, v in before.items()):
                raise ValueError(f"The copied production prefix changed in {name}")
        periods[name] = {}
        for period, (begin, end) in PERIODS.items():
            if period == "pilot_tail" and offset == 0:
                continue
            start = 0 if period == "pilot_tail" else offset
            part = select(data, start + begin, start + end)
            periods[name][period] = part
            chis = wrap(part["asn_chi1_deg"], -240)
            summary.append({"window": name, "phi_center_deg": job["center_deg"], "chi1_center_deg": job["chi1_center_deg"],
                            "origin": job["origin"], "period": period, "begin_exclusive_ps": start + begin,
                            "end_inclusive_ps": start + end, "samples": len(chis), "chi1_median_deg": np.median(chis),
                            "chi1_lower_fraction": np.mean(chis < -115), "chi1_higher_fraction": np.mean(chis > -115),
                            "chi2_circular_mean_deg": circular_mean(part["asn_chi2_deg"])})

    pairs = []
    for phi in phis:
        left, middle, right = [grouped[phi, chi] for chi in (-125, -115, -105)]
        pairs.extend((kind, a, b) for kind, first, second in (("left_bridge", left, middle),
                     ("right_bridge", middle, right), ("direct_gap", left, right)) for a, b in product(first, second))
        pairs.extend(("same_center", a, b) for group in (left, middle) for a, b in combinations(group, 2))
    for chi in (-125, -115, -105):
        pairs.extend(("phi_neighbor", a, b) for a, b in product(*(grouped[phi, chi] for phi in phis)))
    rows, temporal = [], []
    for widths, shift in product(BINS, (0., .5)):
        bins = {"phi_bin_deg": widths[0], "chi1_bin_deg": widths[1], "bin_shift_fraction": shift}
        for kind, a, b in pairs:
            first, second = periods[a["name"]], periods[b["name"]]
            for period in PERIODS:
                if period not in first or period not in second:
                    continue
                rows.append({"kind": kind, "from_window": a["name"], "to_window": b["name"], "period": period,
                             **bins, **overlaps(first[period], second[period], widths, shift)})
        for name, periods_by_window in periods.items():
            temporal.append({"window": name, **bins, **overlaps(periods_by_window["refinement_early"],
                             periods_by_window["refinement_late"], widths, shift)})

    output = args.refinement / "analysis"
    output.mkdir(exist_ok=False)
    write_rows(output / "window_summary.csv", summary)
    write_rows(output / "joint_overlap.csv", rows)
    write_rows(output / "early_late_overlap.csv", temporal)
    plot(output, jobs, periods, phis)
    print(f"Validated {len(jobs)} refined trajectories and wrote diagnostics to {output}")


if __name__ == "__main__":
    main()
