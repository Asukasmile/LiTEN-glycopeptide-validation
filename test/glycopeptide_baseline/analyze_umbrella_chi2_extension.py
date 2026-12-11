"""Check χ₂ mixing in the two extended φ = 0°, χ₁ = −115° trajectories."""

import argparse
import json
from itertools import groupby, product
from pathlib import Path

import numpy as np

from analyze_replicas import quantiles, write_rows
from analyze_umbrella import overlap, read_window
from analyze_umbrella_2d import circular_mean, plt, wrap
from analyze_umbrella_2d_refinement import ORIGINS, overlaps, select


PERIODS = {"original_tail": (25, 100), "extension_first": (100, 200),
           "extension_second": (200, 300), "extension_tail": (225, 300)}


def core_visits(times, angles, threshold, dwell):
    """Return confirmed core entries, retaining the last core during excursions."""
    states = np.select([angles <= -threshold, angles >= threshold], [-1, 1], default=0)
    entries = []
    last = 0
    for state, group in groupby(zip(times, states), key=lambda sample: sample[1]):
        run = list(group)
        if state and state != last and len(run) >= dwell:
            entries.append((int(run[dwell - 1][0]), int(state)))
            last = state
    return entries


def plot(output, traces, periods):
    fig = plt.figure(figsize=(10.6, 6.7), layout="constrained")
    grid = fig.add_gridspec(2, 2)
    ts = fig.add_subplot(grid[0, :])
    original = fig.add_subplot(grid[1, 0])
    tail = fig.add_subplot(grid[1, 1], sharex=original, sharey=original)
    fig.suptitle("Asn χ₂ at φ = 0°, χ₁ = −115°", fontweight="bold")
    all_angles = np.concatenate([d["asn_chi2_deg"] for d in traces.values()])
    low = 15 * np.floor((circular_mean(all_angles) - 180) / 15)
    bins = np.arange(low, low + 361, 15)
    ts.axvline(100, color="#64748b", ls="--", lw=1, label="Start of extension")
    for level in (-25, 25):
        ts.axhline(level, color="#94a3b8", ls=":", lw=1)
    for origin, data in traces.items():
        label, color = ORIGINS[origin]
        ts.plot(data["production_ps"], wrap(data["asn_chi2_deg"], low), color=color, lw=1, alpha=.8, label=label)
        for ax, period in ((original, "original_tail"), (tail, "extension_tail")):
            ax.hist(wrap(periods[origin][period]["asn_chi2_deg"], low), bins=bins, density=True, histtype="step",
                    lw=1.7, color=color, label=label)
    ts.set(xlabel="Production time (ps)", ylabel="Asn χ₂ (°)")
    ts.legend(frameon=False, fontsize=8, ncols=3)
    original.set(title="26–100 ps", xlabel="Asn χ₂ (°)", ylabel="Probability density")
    tail.set(title="226–300 ps", xlabel="Asn χ₂ (°)")
    for ax in (original, tail):
        if np.ptp(wrap(all_angles, low)) < 240:
            plotted = wrap(all_angles, low)
            ax.set_xlim(min(plotted) - 12, max(plotted) + 12)
        ax.legend(frameon=False, fontsize=8)
    fig.savefig(output / "chi2_extension.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=Path(__file__).resolve().parent / "umbrella_2d_chi2_extension")
    args = parser.parse_args()
    manifest = json.loads((args.run / "jobs.json").read_text())
    parent = Path(manifest["parent_refinement"])
    jobs = manifest["jobs"]
    if (len(jobs) != 2 or {j["origin"] for j in jobs} != ORIGINS.keys()
            or any((j["center_deg"], j["chi1_center_deg"], j["start_ps"], j["target_ps"]) != (0, -115, 100, 300) for j in jobs)):
        raise ValueError("Expected two continuations of the central φ = 0° window from 100 to 300 ps")

    traces, periods, windows, transitions = {}, {}, [], []
    for j in jobs:
        origin = j["origin"]
        data = read_window(args.run / j["name"], j)
        before = read_window(parent / j["source_window"], j)
        if len(data["production_ps"]) != 300 or len(before["production_ps"]) != 100:
            raise ValueError(f"Unexpected trajectory length for {j['name']}")
        if any(not np.array_equal(values, data[key][:100]) for key, values in before.items()):
            raise ValueError(f"Original trace changed for {j['name']}")
        traces[origin] = data
        periods[origin] = {label: select(data, begin, end) for label, (begin, end) in PERIODS.items()}
        for period, section in periods[origin].items():
            chi2 = wrap(section["asn_chi2_deg"], -180)
            q05, median, q95 = quantiles(chi2)
            windows.append({"origin": origin, "period": period, "sample_count": len(chi2),
                            "chi2_q05_deg": q05, "chi2_median_deg": median, "chi2_q95_deg": q95,
                            "chi2_negative_core_fraction": np.mean(chi2 <= -25),
                            "chi2_positive_core_fraction": np.mean(chi2 >= 25),
                            "phi_median_deg": np.median(section["phi_deg"]),
                            "chi1_median_deg": np.median(section["asn_chi1_deg"])})
        for threshold, dwell in product((20, 25, 30), (5, 10)):
            visits = core_visits(data["production_ps"], wrap(data["asn_chi2_deg"], -180), threshold, dwell)
            recent = [(t, state) for t, state in visits[1:] if t > 100]
            transitions.append({"origin": origin, "core_threshold_deg": threshold, "dwell_ps": dwell,
                                "core_at_100_ps": next((state for t, state in reversed(visits) if t <= 100), 0),
                                "new_negative_to_positive": sum(s > 0 for _, s in recent),
                                "new_positive_to_negative": sum(s < 0 for _, s in recent),
                                "new_crossing_confirmation_times_ps": ";".join(str(t) for t, _ in recent)})

    comparisons = [("between_starts", period, periods["lower_chi1"][period], periods["higher_chi1"][period])
                   for period in PERIODS]
    comparisons += [("first_vs_second_extension", origin, sections["extension_first"], sections["extension_second"])
                    for origin, sections in periods.items()]
    overlap_rows = []
    for kind, label, a, b in comparisons:
        joint = overlaps(a, b, (5, 10), 0)
        for width, shift in product((10, 15, 20), (0., .5)):
            overlap_rows.append({"comparison": kind, "label": label, "chi2_bin_deg": width, "bin_shift_fraction": shift,
                                 **joint, "chi2_overlap": overlap(a["asn_chi2_deg"], b["asn_chi2_deg"], width, width * shift)})

    output = args.run / "analysis"
    output.mkdir(exist_ok=False)
    write_rows(output / "chi2_blocks.csv", windows)
    write_rows(output / "chi2_overlaps.csv", overlap_rows)
    write_rows(output / "chi2_crossings.csv", transitions)
    plot(output, traces, periods)
    print(f"Validated {len(jobs)} continued trajectories and wrote χ₂ diagnostics to {output}")


if __name__ == "__main__":
    main()
