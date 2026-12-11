"""Describe linkage and Asn rotamer sampling and locate observed basin exchanges."""

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from analyze_replicas import COLORS, CORE_DEG, core_exchanges, write_rows


def load_csv(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def core_labels(phi):
    return np.where(phi <= -CORE_DEG, "negative", np.where(phi >= CORE_DEG, "positive", "intermediate"))


def chi_labels(chi):
    return np.where(np.abs(chi) >= 120, "trans", np.where(chi < 0, "gauche_minus", "gauche_plus"))


def load_replicas(root):
    shapes = {}
    for row in load_csv(root / "analysis" / "dcd_observables.csv"):
        shapes.setdefault(row["replica"], []).append(row)
    jobs = json.loads((root / "jobs.json").read_text())["jobs"]
    replicas = {}
    for job in jobs:
        name = job["name"]
        directory = root / name
        config = json.loads((directory / "config.json").read_text())
        length = config["production_ps"]
        raw = [r for path in sorted(directory.glob("block_*_ps/trace.csv")) for r in load_csv(path)]
        trace = {k: np.array([float(r[k]) for r in raw]) for k in raw[0]}
        frames = {k: np.array([float(r[k]) for r in shapes[name]]) for k in shapes[name][0] if k != "replica"}
        if not np.array_equal(trace["production_ps"], np.arange(1, length + 1)):
            raise ValueError(f"Missing production time points for {name}")
        if not np.array_equal(frames["time_ps"], np.arange(5, length + 1, 5)):
            raise ValueError(f"Missing saved coordinates for {name}")
        replicas[name] = (trace, frames)
    return replicas


def population_rows(name, trace, frames):
    n = int(trace["production_ps"][-1])
    intervals = [(0, n)] + [(i, min(i + 5000, n)) for i in range(0, n, 5000)]
    if n > 10000:
        intervals.append((10000, n))
    phi, chi = core_labels(frames["phi"]), chi_labels(frames["asn_chi1"])
    rows = []
    for start, stop in intervals:
        time = (frames["time_ps"] > start) & (frames["time_ps"] <= stop)
        for basin in ("negative", "positive", "intermediate"):
            subset = time & (phi == basin)
            count = int(subset.sum())
            result = {"replica": name, "start_ps": start, "stop_ps": stop, "phi_core": basin,
                      "frames": count, "total_frames": int(time.sum()),
                      "phi_median_deg": float(np.median(frames["phi"][subset])) if count else "",
                      "psi_median_deg": float(np.median(frames["psi"][subset])) if count else ""}
            for rotamer in ("trans", "gauche_minus", "gauche_plus"):
                nrot = int((subset & (chi == rotamer)).sum())
                result[f"{rotamer}_frames"] = nrot
                result[f"{rotamer}_fraction_within_phi_core"] = nrot / count if count else ""
            rows.append(result)
    return rows


def event_rows(name, trace, frames):
    observations = []
    for time in core_exchanges(trace, CORE_DEG):
        j = time - 1
        previous = np.flatnonzero(np.abs(trace["phi_deg"][:j]) >= CORE_DEG)[-1]
        row = {"replica": name, "previous_core_ps": int(trace["production_ps"][previous]),
               "arrival_core_ps": time, "from_phi_deg": float(trace["phi_deg"][previous]),
               "to_phi_deg": float(trace["phi_deg"][j])}
        i = int(np.searchsorted(frames["time_ps"], time, side="left"))
        for label, index in (("previous", i - 1), ("following", i)):
            if 0 <= index < len(frames["time_ps"]):
                for field in ("time_ps", "phi", "psi", "asn_chi1", "asn_chi2"):
                    row[f"{label}_dcd_{field}"] = float(frames[field][index])
        observations.append(row)
    return observations


def plot(output, replicas, populations, events):
    fig, ((phi_ax, chi_ax), (event_ax, composition)) = plt.subplots(2, 2, figsize=(11.6, 7.6), layout="constrained")
    fig.suptitle("Linkage and Asn rotamers in three explicit-water trajectories", fontweight="bold")
    for index, (name, (trace, frames)) in enumerate(replicas.items()):
        color, label = COLORS[index], f"Replica {index + 1}"
        times = trace["production_ps"] / 1000
        phi = trace["phi_deg"]
        slices = [slice(i, i + 100) for i in range(0, len(phi), 100)]
        phi_ax.plot(times[::5], phi[::5], color=color, alpha=.17, lw=.35)
        phi_ax.plot([times[s].mean() for s in slices], [np.median(phi[s]) for s in slices], color=color, lw=1.3, label=label)
        chi = chi_labels(frames["asn_chi1"]) == "trans"
        chunks = [slice(i, i + 40) for i in range(0, len(chi), 40)]
        chi_ax.plot([frames["time_ps"][s].mean() / 1000 for s in chunks], [chi[s].mean() for s in chunks],
                    color=color, lw=1.3, alpha=.86, label=label)
        last = next(r for r in populations if r["replica"] == name and r["phi_core"] == "negative"
                    and r["start_ps"] == 10000 and r["stop_ps"] == trace["production_ps"][-1])
        bottom = 0.0
        for rotamer, fill in (("trans", "#3b7183"), ("gauche_minus", "#be6536"), ("gauche_plus", "#938451")):
            height = last[f"{rotamer}_fraction_within_phi_core"] if last["frames"] else 0.0
            composition.bar(index, height, bottom=bottom, color=fill, label=rotamer.replace("_", " ") if index == 0 else None)
            bottom += height

    phi_ax.axhspan(-CORE_DEG, CORE_DEG, color="#f1f5f9", zorder=0)
    phi_ax.set(title="Linkage φ over time", xlabel="Production time (ns)", ylabel="φ (°)")
    phi_ax.legend(frameon=False, fontsize=8)
    chi_ax.set(title="Asn χ₁ trans fraction per 200 ps", xlabel="Production time (ns)", ylabel="Fraction trans", ylim=(-.04, 1.04))
    chi_ax.legend(frameon=False, fontsize=8, loc="center right")
    composition.set_xticks(range(len(replicas)), [f"Replica {i + 1}" for i in range(len(replicas))])
    composition.set(title="Asn χ₁ in the negative φ core, 10–20 ns", ylabel="Conditional frame fraction", ylim=(0, 1.03))
    composition.legend(frameon=False, fontsize=8, loc="lower left")
    if events:
        event = events[0]
        trace, frames = replicas[event["replica"]]
        time = event["arrival_core_ps"]
        i = abs(trace["production_ps"] - time) <= 35
        j = abs(frames["time_ps"] - time) <= 35
        event_ax.plot(trace["production_ps"][i] - time, trace["phi_deg"][i], color="#0072b2", lw=1.3, label="φ (1 ps)")
        chi = (frames["asn_chi1"][j] + 240) % 360 - 240
        event_ax.plot(frames["time_ps"][j] - time, chi, "o-", color="#c85012", lw=1, ms=3.5, label="χ₁ (5 ps)")
        event_ax.axvline(0, color="#64748b", ls="--", lw=.9)
        event_ax.set(title=f"First φ core exchange at {time / 1000:.3f} ns", xlabel="Time from core arrival (ps)", ylabel="Angle (°)")
        event_ax.legend(frameon=False, fontsize=8)
    for ax in (phi_ax, chi_ax, event_ax, composition):
        ax.grid(axis="y", alpha=.18)
    fig.savefig(output / "state_history.png", dpi=200)
    plt.close(fig)


def main():
    root = Path(__file__).resolve().parent / "replicas_20ns"
    replicas = load_replicas(root)
    populations = [r for name, (trace, frames) in replicas.items() for r in population_rows(name, trace, frames)]
    events = [r for name, (trace, frames) in replicas.items() for r in event_rows(name, trace, frames)]
    output = root / "analysis" / "state_diagnostics"
    output.mkdir(exist_ok=False)
    write_rows(output / "conditional_populations.csv", populations)
    (output / "phi_core_exchanges.json").write_text(json.dumps(events, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    plot(output, replicas, populations, events)
    print(f"Analyzed {len(replicas)} replicas and found {len(events)} φ core exchange(s)")


if __name__ == "__main__":
    main()
