"""Check joint histogram coverage and χ₂ starting-state dependence in the 2D pilot."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from analyze_replicas import quantiles, write_rows
from analyze_umbrella import overlap, read_window


CUTS = (0, 25, 50)
BINS = ((5, 10), (7.5, 15))
COLORS = {"trans": "#0072b2", "gauche_minus": "#c85012"}


def wrap(values, lower):
    return (values - lower) % 360 + lower


def histogram(data, widths, shift):
    phi_bin, chi_bin = widths
    phi = wrap(data["phi_deg"], -180 + shift * phi_bin)
    chi = wrap(data["asn_chi1_deg"], -180 + shift * chi_bin)
    edges = [np.linspace(-180 + w * shift, 180 + w * shift, round(360 / w) + 1) for w in widths]
    return np.histogram2d(phi, chi, bins=edges)[0] / len(phi)


def circular_mean(values):
    vec = np.exp(1j * np.deg2rad(values)).mean()
    return float(np.rad2deg(np.angle(vec)))


def plot(output, jobs, traces, pairs):
    fig, ((cloud, grid), (chi_left, chi_right)) = plt.subplots(2, 2, figsize=(11.8, 8), layout="constrained")
    fig.suptitle("Asn–GlcNAc two-dimensional umbrella pilot", fontweight="bold")
    cmap = plt.get_cmap("viridis")
    phi_centers = sorted({j["center_deg"] for j in jobs})
    chi_centers = sorted({j["chi1_center_deg"] for j in jobs})
    for job in jobs:
        data = traces[job["name"]]
        keep = data["production_ps"] > 25
        i = chi_centers.index(job["chi1_center_deg"])
        color = cmap(.08 + .82 * i / (len(chi_centers) - 1))
        cloud.scatter(data["phi_deg"][keep], wrap(data["asn_chi1_deg"][keep], -240), s=10, alpha=.25,
                      color=color, linewidths=0)
        cloud.plot(job["center_deg"], job["chi1_center_deg"], "x", color="black", ms=5)
    cloud.set(title="Joint φ/χ₁ samples after 25 ps", xlabel="Observed φ (°)", ylabel="Observed Asn χ₁ (°)")
    primary = [p for p in pairs if p["primary"] and p["kind"] != "same_center"
               and p["discard_ps"] == 25 and p["phi_bin_deg"] == 5 and p["bin_shift_fraction"] == 0]
    for p in primary:
        x = [p["from_phi_deg"], p["to_phi_deg"]]
        y = [p["from_chi1_deg"], p["to_chi1_deg"]]
        value = p["joint_overlap"]
        grid.plot(x, y, lw=2.5, color=cmap(value), zorder=1)
        dx = x[1] - x[0]
        grid.annotate(f"{value:.2f}", ((x[0]+x[1])/2, (y[0]+y[1])/2),
                      xytext=(0, 4) if dx else (6, 0), textcoords="offset points", ha="center" if dx else "left",
                      fontsize=8, color="#334155")
    grid.scatter([j["center_deg"] for j in jobs], [j["chi1_center_deg"] for j in jobs], color="#172235", s=26, zorder=3)
    grid.set(title="Joint overlap between adjacent windows", xlabel="φ window center (°)", ylabel="χ₁ window center (°)",
             xticks=phi_centers, yticks=chi_centers, xlim=(min(phi_centers)-2.5, max(phi_centers)+3.0))

    for ax, phi in zip((chi_left, chi_right), phi_centers):
        selected = [j for j in jobs if j["center_deg"] == phi and j["chi1_center_deg"] == -125]
        all_chi2 = np.concatenate([traces[j["name"]]["asn_chi2_deg"] for j in selected])
        center = circular_mean(all_chi2)
        low = 15 * np.floor((center - 180) / 15)
        bins = np.arange(low, low + 361, 15)
        for job in selected:
            data = traces[job["name"]]
            values = wrap(data["asn_chi2_deg"][data["production_ps"] > 25], low)
            ax.hist(values, bins=bins, density=True, histtype="step", lw=1.6, color=COLORS[job["origin"]],
                    label="Trans start" if job["origin"] == "trans" else "Gauche− start")
        ax.set(title=f"Asn χ₂ at φ = {phi:g}°, χ₁ = −125°", xlabel="Observed Asn χ₂ (°)", ylabel="Probability density")
        ax.legend(frameon=False, fontsize=8)
    for ax in (cloud, grid, chi_left, chi_right):
        ax.grid(axis="y", alpha=.14)
    fig.savefig(output / "pilot_overview.png", dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", type=Path, default=Path(__file__).resolve().parent / "umbrella_2d_pilot")
    args = parser.parse_args()
    jobs = json.loads((args.pilot / "jobs.json").read_text())["jobs"]
    traces = {j["name"]: read_window(args.pilot / j["name"], j) for j in jobs}
    groups = {}
    for j in jobs:
        groups.setdefault((j["center_deg"], j["chi1_center_deg"]), []).append(j)
    phis, chis = [sorted({k[i] for k in groups}) for i in (0, 1)]
    if set(groups) != {(phi, chi) for phi in phis for chi in chis} or len(phis) != 2:
        raise ValueError("Missing 2D grid windows")
    if any(len(groups[phi, -125]) != 2 for phi in phis):
        raise ValueError("Expected two initial rotamers at each central χ₁ window")

    neighbors = [("phi_neighbor", (a, chi), (b, chi)) for a, b in zip(phis, phis[1:]) for chi in chis]
    neighbors += [("chi1_neighbor", (phi, a), (phi, b)) for phi in phis for a, b in zip(chis, chis[1:])]
    pairs = [(kind, a, b) for kind, x, y in neighbors for a in groups[x] for b in groups[y]]
    pairs += [("same_center", *groups[phi, -125]) for phi in phis]
    primary = {g[0]["name"] for g in groups.values()}
    summary, comparison = [], []
    for cut in CUTS:
        usable = {name: {key: val[data["production_ps"] > cut] for key, val in data.items()}
                  for name, data in traces.items()}
        for job in jobs:
            data = usable[job["name"]]
            row = {"window": job["name"], "phi_deg": job["center_deg"], "chi1_deg": job["chi1_center_deg"],
                   "origin": job["origin"], "discard_ps": cut, "samples": len(data["phi_deg"])}
            for name, center in (("phi_deg", job["center_deg"]), ("asn_chi1_deg", job["chi1_center_deg"])):
                for q, val in zip(("q05", "median", "q95"), quantiles(wrap(data[name], center - 180))):
                    row[f"{name}_{q}"] = val
            row["chi2_circular_mean_deg"] = circular_mean(data["asn_chi2_deg"])
            summary.append(row)
        for kind, a, b in pairs:
            x, y = usable[a["name"]], usable[b["name"]]
            for widths in BINS:
                for shift in (0.0, 0.5):
                    h1, h2 = histogram(x, widths, shift), histogram(y, widths, shift)
                    comparison.append({"kind": kind, "from_window": a["name"], "to_window": b["name"],
                                       "primary": a["name"] in primary and b["name"] in primary,
                                       "from_phi_deg": a["center_deg"], "from_chi1_deg": a["chi1_center_deg"],
                                       "to_phi_deg": b["center_deg"], "to_chi1_deg": b["chi1_center_deg"],
                                       "discard_ps": cut, "phi_bin_deg": widths[0], "chi1_bin_deg": widths[1],
                                       "bin_shift_fraction": shift, "joint_overlap": float(np.minimum(h1, h2).sum()),
                                       "phi_overlap": overlap(x["phi_deg"], y["phi_deg"], widths[0], shift * widths[0]),
                                       "chi1_overlap": overlap(x["asn_chi1_deg"], y["asn_chi1_deg"], widths[1], shift * widths[1]),
                                       "chi2_overlap": overlap(x["asn_chi2_deg"], y["asn_chi2_deg"], 15, shift * 15)})
    output = args.pilot / "analysis"
    output.mkdir(exist_ok=False)
    write_rows(output / "window_summary.csv", summary)
    write_rows(output / "joint_overlap.csv", comparison)
    plot(output, jobs, traces, comparison)
    print(f"Validated {len(jobs)} trajectories and wrote 2D pilot diagnostics to {output}")


if __name__ == "__main__":
    main()
