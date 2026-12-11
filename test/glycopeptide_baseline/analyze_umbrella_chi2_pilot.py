"""Check local χ₂ window overlap and starting-state agreement."""

import argparse
import json
from itertools import combinations, product
from pathlib import Path

import numpy as np

from analyze_replicas import quantiles, write_rows
from analyze_umbrella import overlap, read_window
from analyze_umbrella_2d import plt, wrap
from analyze_umbrella_2d_refinement import select


PERIODS = {"tail": (25, 150), "earlier": (25, 75), "later": (100, 150)}
WIDTHS = ((5, 10, 10), (7.5, 15, 15))
ANGLES = ("phi_deg", "asn_chi1_deg", "asn_chi2_deg")


def histogram(data, widths, shift):
    lows = [-180 + shift * width for width in widths]
    samples = [wrap(data[key], low) for key, low in zip(ANGLES, lows)]
    edges = [np.linspace(low, low + 360, round(360 / width) + 1) for low, width in zip(lows, widths)]
    return np.histogramdd(np.column_stack(samples), bins=edges)[0] / len(samples[0])


def plot(path, groups, traces, rows):
    fig, axes = plt.subplots(2, 2, figsize=(10.6, 7), layout="constrained")
    fig.suptitle("Local Asn χ₂ umbrella pilot at φ = 0°, χ₁ = −115°", fontweight="bold")
    cmap = plt.get_cmap("viridis")
    density, joint, adjacent, paired = axes.ravel()
    centers = list(groups)
    for i, (center, jobs) in enumerate(groups.items()):
        color = cmap(.08 + .82 * i / (len(centers) - 1))
        for j, job in enumerate(jobs):
            data = traces[job["name"]]["tail"]
            values = wrap(data["asn_chi2_deg"], -150)
            style = "--" if job["origin"] == "positive" else "-"
            density.hist(values, bins=np.arange(-150, 211, 10), histtype="step", density=True, ls=style,
                         lw=1.4, color=color, label=f"{center:+g}°" if j == 0 else None)
            joint.scatter(values, wrap(data["asn_chi1_deg"], -240), color=color, s=10, linewidths=0, alpha=.28)
    density.set(title="χ₂ distributions by window", xlabel="Observed Asn χ₂ (°)", ylabel="Probability density")
    density.legend(title="χ₂ center", frameon=False, ncols=2, fontsize=8)
    joint.set(title="χ₂ and χ₁ joint samples", xlabel="Observed Asn χ₂ (°)", ylabel="Observed Asn χ₁ (°)")
    for ax in (density, joint):
        ax.set_xlim(min(centers) - 45, max(centers) + 45)

    nominal = [r for r in rows if r["period"] == "tail" and r["chi2_bin_deg"] == 10 and r["bin_shift_fraction"] == 0]
    for ax, kind in ((adjacent, "adjacent"), (paired, "same_center")):
        data = [r for r in nominal if r["kind"] == kind]
        x = [r["from_center_deg"] for r in data]
        ax.scatter(x, [r["chi2_overlap"] for r in data], s=24, color="#0072b2", label="χ₂")
        ax.scatter(x, [r["joint_overlap"] for r in data], marker="s", s=20, color="#c85012", label="φ–χ₁–χ₂")
        ax.set(xlabel="Lower χ₂ window center (°)" if kind == "adjacent" else "χ₂ window center (°)",
               ylabel="Histogram overlap", ylim=(-.03, 1.03), xticks=sorted(set(x)))
        ax.legend(frameon=False, fontsize=8)
    adjacent.set_title("Adjacent windows")
    paired.set_title("Two starts in the same window")
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=Path(__file__).resolve().parent / "umbrella_chi2_pilot")
    args = parser.parse_args()
    manifest = json.loads((args.run / "jobs.json").read_text())
    jobs = manifest["jobs"]
    groups = {c: [j for j in jobs if j["chi2_center_deg"] == c] for c in sorted(manifest["chi2_centers_deg"])}
    if not all(groups.values()) or len(groups) < 2 or any(j["target_ps"] != 150 for j in jobs):
        raise ValueError("Unexpected or incomplete χ₂ window grid")

    traces, summary = {}, []
    for job in jobs:
        name = job["name"]
        data = read_window(args.run / name, job)
        if len(data["production_ps"]) != job["target_ps"]:
            raise ValueError(f"Incorrect production length for {name}")
        traces[name] = {label: select(data, low, high) for label, (low, high) in PERIODS.items()}
        for label, part in traces[name].items():
            center = job["chi2_center_deg"]
            q05, mid, q95 = quantiles(wrap(part["asn_chi2_deg"], center - 180))
            summary.append({"window": name, "chi2_center_deg": center, "origin": job["origin"], "period": label,
                            "phi_median_deg": np.median(part["phi_deg"]), "chi1_median_deg": np.median(part["asn_chi1_deg"]),
                            "chi2_q05_deg": q05, "chi2_median_deg": mid, "chi2_q95_deg": q95})
    centers = list(groups)
    pairs = [("adjacent", a, b) for low, high in zip(centers, centers[1:]) for a, b in product(groups[low], groups[high])]
    pairs += [("same_center", a, b) for group in groups.values() for a, b in combinations(group, 2)]
    rows = []
    for (kind, a, b), period, widths, shift in product(pairs, PERIODS, WIDTHS, (0., .5)):
        x, y = traces[a["name"]][period], traces[b["name"]][period]
        row = {"kind": kind, "from_window": a["name"], "to_window": b["name"], "period": period,
               "from_center_deg": a["chi2_center_deg"], "to_center_deg": b["chi2_center_deg"], "bin_shift_fraction": shift}
        for axis, field, width in zip(("phi", "chi1", "chi2"), ANGLES, widths):
            row[f"{axis}_bin_deg"] = width
            row[f"{axis}_overlap"] = overlap(x[field], y[field], width, shift * width)
        row["joint_overlap"] = float(np.minimum(histogram(x, widths, shift), histogram(y, widths, shift)).sum())
        rows.append(row)

    output = args.run / "analysis"
    output.mkdir(exist_ok=False)
    write_rows(output / "window_summary.csv", summary)
    write_rows(output / "window_overlap.csv", rows)
    plot(output / "chi2_umbrella_diagnostics.png", groups, traces, rows)
    print(f"Validated {len(jobs)} trajectories and wrote local χ₂ umbrella diagnostics to {output}")


if __name__ == "__main__":
    main()
