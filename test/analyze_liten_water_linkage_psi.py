"""Recover the glycosidic ψ torsion from paired explicit-water snapshots."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from glycopeptide_baseline.run_md import dihedral
from run_liten_nve_pilot import write_table


BASE = Path(__file__).resolve().parent / "glycopeptide_baseline"
MODELS = {"pretrained": ("Pretrained", "#176b98"),
          "qcell_finetuned": ("QCell fine-tuned", "#27815b")}


def wrap(angle):
    return (angle + 180) % 360 - 180


def read_psi(case, indices):
    settings = json.loads((case / "settings.json").read_text())
    target, chunk, stride = (settings[k] for k in ("steps", "checkpoint_steps", "frame_stride_steps"))
    frames = []
    for begin in range(0, target, chunk):
        end = min(begin + chunk, target)
        block = case / "hybrid" / f"block_{begin:05d}_{end:05d}" / "positions.npz"
        expected = [i for i in range(begin + (begin > 0), end + 1) if i % stride == 0 or i == end]
        with np.load(block, allow_pickle=False) as data:
            time = data["time_ps"]
            if not np.array_equal(time, np.array(expected) * settings["dt_ps"]):
                raise ValueError(f"Inconsistent sample times in {block}")
            coordinates = data["coordinates_nm"][:, indices, :].astype(float)
        if not np.isfinite(coordinates).all():
            raise ValueError(f"Invalid coordinates in {block}")
        # Use the same convention as run_md and verify whole-order reversal.
        psi = [dihedral(x, [0, 1, 2, 3]) for x in coordinates]
        reverse = [dihedral(x, [3, 2, 1, 0]) for x in coordinates]
        if not np.allclose(wrap(np.array(psi) - reverse), 0., atol=1.e-10):
            raise ValueError(f"Inconsistent ψ conventions in {block}")
        frames.append(np.column_stack((time, psi)))
    return np.concatenate(frames)


def analyze(run):
    plan = json.loads((run / "plan.json").read_text())
    torsions = json.loads((BASE / "replicas_20ns/analysis/summary.json").read_text())["torsions_atom_indices_zero_based"]
    indices = torsions["psi"]
    starts = plan["starts"]
    fig, axes = plt.subplots(len(starts), 1, squeeze=False, sharex=True,
                             figsize=(8, 2.15 * len(starts) + .6), layout="constrained")
    fig.suptitle("N-glycosidic ψ in explicit water")
    rows, traces = [], []
    for ax, start in zip(axes[:, 0], starts):
        series = {model: read_psi(run / start / model, indices) for model in MODELS}
        pre, tuned = series.values()
        if not np.array_equal(pre[:, 0], tuned[:, 0]) or pre[0, 1] != tuned[0, 1]:
            raise ValueError(f"Unmatched time grids or initial ψ values for {start}")
        for model, (label, color) in MODELS.items():
            t, psi = series[model].T
            last = psi[t >= t[-1] / 2]
            mean = np.rad2deg(np.angle(np.exp(1j * np.deg2rad(last)).mean()))
            q05, q95 = mean + np.quantile(wrap(last - mean), [.05, .95])
            planar = np.minimum(np.abs(psi), 180. - np.abs(psi))
            rows.append({"start": start, "checkpoint": model, "frames": len(psi),
                         "initial_psi_deg": float(psi[0]),
                         "circular_mean_last_half_psi_deg": float(mean),
                         "q05_last_half_psi_deg": float(q05), "q95_last_half_psi_deg": float(q95),
                         "mean_absolute_deviation_from_planarity_deg": float(planar.mean()),
                         "max_absolute_deviation_from_planarity_deg": float(planar.max())})
            traces.extend({"start": start, "checkpoint": model, "time_ps": float(ti), "psi_deg": float(p)}
                          for ti, p in zip(t, psi))
            ax.plot(t, psi[0] + wrap(psi - psi[0]), color=color, label=label, lw=.8, alpha=.88)
        ax.set(title=start.replace("_", " "), ylabel="Glycosidic ψ (°)")
    axes[0, 0].legend(loc="upper right", frameon=False, fontsize=8)
    axes[-1, 0].set_xlabel("Time (ps)")
    out = run / "analysis"
    out.mkdir(exist_ok=True)
    write_table(out / "psi_summary.csv", rows)
    write_table(out / "psi_trace.csv", traces)
    fig.savefig(out / "paired_psi_traces.png", dpi=200)
    plt.close(fig)
    for row in rows:
        print(row)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    analyze(parser.parse_args().run)
