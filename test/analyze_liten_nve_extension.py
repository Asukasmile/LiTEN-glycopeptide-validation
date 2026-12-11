"""Summarize longer NVE trajectories and compare their first 250 fs with the pilot."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


COLORS = ("#0072b2", "#c85012", "#008562")
LABELS = {"unbiased_pair6_lower": "Unbiased pair 6, trans", "unbiased_pair6_higher": "Unbiased pair 6, gauche−",
          "umbrella_pair1_lower": "Umbrella pair 1, lower χ₁"}
FIELDS = ("time_fs", "total_delta_kcal_mol", "cumulative_switch_delta_kcal_mol", "glycosidic_bond_A",
          "minimum_pair_distance_A", "potential_kcal_mol", "kinetic_kcal_mol")


def read_table(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def data_array(rows):
    return np.array([[float(r[k]) for k in FIELDS] for r in rows])


def save(path, rows):
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot(path, traces):
    fig, axes = plt.subplots(2, 2, figsize=(10.7, 7.2), layout="constrained")
    fig.suptitle("2 ps gas-phase NVE with the 4.8–5.0 Å bias taper", fontweight="bold")
    bond_ax = axes[-1, -1]
    for ax, (name, data), color in zip(axes.ravel(), traces.items(), COLORS):
        time, delta, switches, bond = data[:, :4].T
        time = time / 1000
        ax.axvline(.25, color="#64748b", ls=":", lw=.9)
        ax.axhline(0, color="#94a3b8", lw=.8)
        ax.plot(time, delta, color=color, lw=.85, label="Total ΔH")
        ax.plot(time, switches, color="#4b5563", lw=.9, ls="--", label="Cumulative graph-switch diagnostic")
        ax.set(title=LABELS[name], xlabel="Time (ps)", ylabel="Energy change (kcal/mol)")
        ax.legend(frameon=False, fontsize=7.5)
        bond_ax.plot(time, bond, color=color, lw=.7, label=LABELS[name], alpha=.78)
    bond_ax.set(title="Asn–GlcNAc linkage", xlabel="Time (ps)", ylabel="ND2–C1 distance (Å)")
    bond_ax.legend(frameon=False, fontsize=7.5)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    root = args.run
    meta = json.loads((root / "jobs.json").read_text())
    ref = Path(meta["initial_reference"])
    pilot = json.loads((ref / "settings.json").read_text())
    pilot_rows = read_table(ref / "nve_trace.csv")
    duration = float(meta["duration_fs"])
    dt = float(meta["dt_fs"])
    if duration < 250 or duration % 250:
        raise ValueError("The extension analysis requires whole 250 fs blocks")
    expected = np.arange(round(duration / dt) + 1) * dt
    summary, blocks, traces = [], [], {}
    for job in meta["jobs"]:
        name = job["frame"]
        directory = root / name
        config = json.loads((directory / "settings.json").read_text())
        for k in ("inputs", "checkpoint", "integrator", "device", "message_bias_taper_width_A"):
            if config[k] != pilot[k]:
                raise ValueError(f"{name}: changed setting {k}")
        if config["nve_frames_and_seeds"] != {name: pilot["nve_frames_and_seeds"][name]}:
            raise ValueError(f"{name}: changed initial velocity seed")
        if config["timesteps_fs"] != [dt] or config["duration_fs"] != duration:
            raise ValueError(f"{name}: unexpected time grid")
        data = data_array(read_table(directory / "nve_trace.csv"))
        earlier = data_array([r for r in pilot_rows if r["frame"] == name and float(r["dt_fs"]) == dt])
        if not np.isfinite(data).all() or not np.array_equal(data[:, 0], expected):
            raise ValueError(f"{name}: incomplete NVE trajectory")
        time, delta, switches, bond, minimum, potential, kinetic = data.T
        if abs(potential[0] - earlier[0, 5]) > .005 or abs(kinetic[0] - earlier[0, 6]) > 1e-9:
            raise ValueError(f"{name}: starting energy differs from the pilot")
        if not np.array_equal(time[:len(earlier)], earlier[:, 0]):
            raise ValueError(f"{name}: the pilot time grid differs")
        means = []
        for end in np.arange(250, duration + 0.1, 250):
            start = end - 250
            sel = (time > start) & (time <= end)
            mu = float(delta[sel].mean())
            means.append(mu)
            blocks.append({"frame": name, "start_fs": start, "end_fs": end, "mean_delta_kcal_mol": mu,
                           "span_kcal_mol": np.ptp(delta[sel]), "last_delta_kcal_mol": delta[sel][-1],
                           "bond_min_A": bond[sel].min(), "bond_max_A": bond[sel].max()})
        summary.append({"frame": name, "gpu": job["gpu"], "duration_ps": duration/1000, "dt_fs": dt,
                        "final_delta_kcal_mol": delta[-1], "energy_span_kcal_mol": np.ptp(delta),
                        "slope_kcal_mol_ps": np.polyfit(time/1000, delta, 1)[0],
                        "last_minus_first_250fs_mean_kcal_mol": means[-1]-means[0],
                        "block_mean_span_kcal_mol": np.ptp(means), "graph_switch_sum_kcal_mol": switches[-1],
                        "pilot_prefix_energy_rmsdiff_kcal_mol": np.sqrt(np.mean((delta[:len(earlier)]-earlier[:, 1])**2)),
                        "bond_min_A": bond.min(), "bond_max_A": bond.max(), "bond_final_A": bond[-1],
                        "minimum_pair_distance_A": minimum.min()})
        traces[name] = data
    output = root / "analysis"
    output.mkdir(exist_ok=False)
    save(output / "nve_2ps_summary.csv", summary)
    save(output / "nve_250fs_blocks.csv", blocks)
    plot(output / "nve_2ps.png", traces)
    print(f"Validated {len(traces)} trajectories through {duration:g} fs and wrote diagnostics to {output}", flush=True)


if __name__ == "__main__":
    main()
