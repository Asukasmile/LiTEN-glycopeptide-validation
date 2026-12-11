"""Diagnose χ₁ mixing in the continued χ₂ = −5° umbrella window."""

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np

from analyze_replicas import quantiles, write_rows
from analyze_umbrella import overlap, read_window
from analyze_umbrella_2d import plt, wrap
from analyze_umbrella_2d_refinement import select
from analyze_umbrella_chi2_extension import core_visits
from analyze_umbrella_chi2_pilot import WIDTHS, histogram


PILOT_END = 150
TARGET = 500
PERIODS = {"pilot_last_50": (100, 150), "extension_first_100": (150, 250),
           "extension_middle_100": (250, 350), "extension_last_100": (400, 500),
           "extension_last_50": (450, 500)}
ORIGINS = {"negative": ("Negative χ₂ start", "#0072b2"), "positive": ("Positive χ₂ start", "#c85012")}


def plot(path, traces, periods):
    fig = plt.figure(figsize=(10.6, 6.8), layout="constrained")
    grid = fig.add_gridspec(2, 2)
    time_ax = fig.add_subplot(grid[0, :])
    before = fig.add_subplot(grid[1, 0])
    after = fig.add_subplot(grid[1, 1], sharex=before, sharey=before)
    fig.suptitle("Asn χ₁ mixing at φ = 0°, χ₁ center = −115°, χ₂ center = −5°", fontweight="bold")
    time_ax.axvline(PILOT_END, lw=1, ls="--", color="#64748b", label="Start of continuation")
    for level in (-125, -105):
        time_ax.axhline(level, lw=1, ls=":", color="#94a3b8")
    bins = np.arange(-295, 66, 5)
    shown = []
    for origin, data in traces.items():
        label, color = ORIGINS[origin]
        time_ax.plot(data["production_ps"], wrap(data["asn_chi1_deg"], -295), color=color, lw=.9, alpha=.78, label=label)
        for ax, period in ((before, "pilot_last_50"), (after, "extension_last_50")):
            chi1 = wrap(periods[origin][period]["asn_chi1_deg"], -295)
            shown.extend(chi1)
            ax.hist(chi1, bins=bins, density=True, histtype="step", lw=1.6, color=color, label=label)
    time_ax.set(xlabel="Production time (ps)", ylabel="Asn χ₁ (°)")
    time_ax.legend(frameon=False, ncols=3, fontsize=8)
    before.set(title="101–150 ps", ylabel="Probability density", xlim=(min(shown)-8, max(shown)+8))
    after.set(title="451–500 ps")
    for ax in (before, after):
        ax.set(xlabel="Observed Asn χ₁ (°)")
        ax.legend(frameon=False, fontsize=8)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=Path(__file__).resolve().parent / "umbrella_chi2_m005_extension")
    args = parser.parse_args()
    manifest = json.loads((args.run / "jobs.json").read_text())
    parent = Path(manifest["parent_pilot"])
    jobs = manifest["jobs"]
    if (len(jobs) != 2 or {j["origin"] for j in jobs} != ORIGINS.keys()
            or any((j["center_deg"], j["chi1_center_deg"], j["chi2_center_deg"], j["start_ps"], j["target_ps"])
                   != (0, -115, -5, PILOT_END, TARGET) for j in jobs)):
        raise ValueError("Expected two continuations in the χ₂ = −5° window from 150 to 500 ps")

    traces, periods, windows, crossings = {}, {}, [], []
    for job in jobs:
        name, origin = job["name"], job["origin"]
        data = read_window(args.run / name, job)
        original = read_window(parent / job["source_window"], job)
        if len(data["production_ps"]) != TARGET or len(original["production_ps"]) != PILOT_END:
            raise ValueError(f"Unexpected trajectory length for {name}")
        if any(not np.array_equal(values, data[key][:PILOT_END]) for key, values in original.items()):
            raise ValueError(f"Original trace changed for {name}")
        traces[origin] = data
        periods[origin] = {label: select(data, begin, end) for label, (begin, end) in PERIODS.items()}
        for label, section in periods[origin].items():
            chi1 = wrap(section["asn_chi1_deg"], -295)
            lo, median, hi = quantiles(chi1)
            windows.append({"origin": origin, "period": label, "samples": len(chi1), "chi1_q05_deg": lo,
                            "chi1_median_deg": median, "chi1_q95_deg": hi, "lower_core_fraction": np.mean(chi1 <= -125),
                            "higher_core_fraction": np.mean(chi1 >= -105), "phi_median_deg": np.median(section["phi_deg"]),
                            "chi2_median_deg": np.median(section["asn_chi2_deg"])})
        chi1_offset = wrap(data["asn_chi1_deg"], -295) + 115
        for threshold, dwell in product((5, 10, 15), (5, 10)):
            visits = core_visits(data["production_ps"], chi1_offset, threshold, dwell)
            recent = [(t, state) for t, state in visits[1:] if t > PILOT_END]
            crossings.append({"origin": origin, "lower_core_max_deg": -115-threshold, "higher_core_min_deg": -115+threshold,
                              "required_consecutive_samples": dwell, "lower_to_higher": sum(state > 0 for _, state in recent),
                              "higher_to_lower": sum(state < 0 for _, state in recent),
                              "completed_round_trips": len(recent)//2,
                              "confirmation_times_ps": ";".join(f"{t}:{'higher' if s > 0 else 'lower'}" for t, s in recent)})

    comparisons = [("between_starts", period, periods["negative"][period], periods["positive"][period]) for period in PERIODS]
    comparisons += [("early_vs_late", origin, sections["extension_first_100"], sections["extension_last_100"])
                    for origin, sections in periods.items()]
    overlaps = []
    for (kind, label, a, b), widths, shift in product(comparisons, WIDTHS, (0., .5)):
        width = widths[1]
        overlaps.append({"comparison": kind, "label": label, "phi_bin_deg": widths[0], "chi1_bin_deg": width,
                         "chi2_bin_deg": widths[2], "bin_shift_fraction": shift,
                         "chi1_overlap": overlap(a["asn_chi1_deg"], b["asn_chi1_deg"], width, shift*width),
                         "joint_overlap": float(np.minimum(histogram(a, widths, shift), histogram(b, widths, shift)).sum())})

    output = args.run / "analysis"
    output.mkdir(exist_ok=False)
    write_rows(output / "chi1_blocks.csv", windows)
    write_rows(output / "chi1_crossings.csv", crossings)
    write_rows(output / "chi1_overlaps.csv", overlaps)
    plot(output / "chi1_mixing.png", traces, periods)
    print(f"Validated {len(jobs)} continuations and wrote χ₁ mixing diagnostics to {output}")


if __name__ == "__main__":
    main()
