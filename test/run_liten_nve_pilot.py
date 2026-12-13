"""Measure graph-cutoff sensitivity and short gas-phase NVE energy conservation."""

import argparse
import csv
import json
import multiprocessing
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from openmm import unit
from openmm.app import PDBFile
from scipy.constants import Avogadro, atomic_mass
from scipy.optimize import brentq
from scipy.spatial.distance import pdist

from analyze_glycopeptide_pair_forces import chi1_path, local_atoms
from glycopeptide_baseline.run_md import dihedral
from liten_bias_taper import taper_message_bias
from score_asn_bglcna_pilot import ATOMIC_NUMBERS, HARTREE_TO_KCAL_MOL, evaluate_model, load_inference_model


HERE = Path(__file__).resolve().parent
BASE = HERE / "glycopeptide_baseline"
SCREEN = HERE / "asn_bglcna_followup" / "parallel_conformer_screen"
CHECKPOINT = HERE.parent / "checkpoints" / "LiTEN_SPICE.model"
KINETIC_CONVERSION = atomic_mass * (1e-10 / 1e-15) ** 2 * Avogadro / 4184
GAS_CONSTANT_KCAL = 0.0019872042586
TIMESTEPS_FS = (0.5, 0.25)
SEEDS = {"unbiased_pair6_lower": 20401, "unbiased_pair6_higher": 20402, "umbrella_pair1_lower": 20403}


def read_frames(path, origin, elements):
    frames = {}
    with path.open() as fh:
        for line in fh:
            n = int(line)
            frame = f"{origin}_{fh.readline().split()[0]}"
            entries = [fh.readline().split() for _ in range(n)]
            if [entry[0] for entry in entries] != elements or frame in frames:
                raise ValueError(f"Unexpected topology or duplicate frame in {path} at {frame}")
            xyz = np.array([[float(x) for x in row[1:]] for row in entries])
            if xyz.shape != (len(elements), 3) or not np.isfinite(xyz).all():
                raise ValueError(f"Invalid coordinates in {frame}")
            frames[frame] = xyz
    return frames


class Potential:
    def __init__(self, elements, taper_width=0., device="cpu", *, checkpoint=CHECKPOINT):
        sys.path.insert(0, str(HERE.parent))
        torch.set_num_threads(2)
        self.device = torch.device(device)
        self.model = load_inference_model(checkpoint, self.device)
        if taper_width:
            taper_message_bias(self.model, taper_width)
        self.dtype = next(self.model.parameters()).dtype
        self.cutoff = float(self.model.cutoff)
        self.z = torch.tensor([ATOMIC_NUMBERS[s] for s in elements], dtype=torch.long, device=self.device)
        self.batch = torch.zeros_like(self.z)

    def position(self, xyz):
        return torch.tensor(xyz, dtype=self.dtype, device=self.device)

    def graph(self, coords):
        return torch.cdist(coords, coords) < self.cutoff

    def evaluate(self, coords, graph, with_forces=False):
        edge = graph.nonzero().T.contiguous()
        return evaluate_model(self.model, self.z, self.batch, coords, edge, with_forces)


def cutoff_scan(frames, elements, chi1, moving, taper_width=0., device="cpu"):
    model = Potential(elements, taper_width, device)
    records = []
    steps = np.deg2rad(np.linspace(-5, 5, 11))
    other = np.setdiff1d(np.arange(len(elements)), moving)
    for name, xyz in frames.items():
        tangent = chi1_path(xyz, chi1, moving)[moving]
        pivot = xyz[chi1[1]]
        axis = xyz[chi1[2]] - pivot
        axis /= np.linalg.norm(axis)
        radial = xyz[moving] - pivot
        radial -= np.outer(radial @ axis, axis)

        def rotate(theta):
            return xyz[moving] + np.sin(theta) * tangent + (np.cos(theta) - 1) * radial

        def distances(theta):
            return np.linalg.norm(rotate(theta)[:, None, :] - xyz[other], axis=2) - model.cutoff

        left = distances(steps[0])
        for t0, t1 in zip(steps, steps[1:]):
            right = distances(t1)
            for im, jo in np.argwhere(left * right < 0):
                theta = brentq(lambda t: distances(t)[im, jo], t0, t1, xtol=1e-12)
                i, j = int(moving[im]), int(other[jo])
                modified = xyz.copy()
                modified[moving] = rotate(theta)
                position = model.position(modified)
                graph = model.graph(position)
                graph[i, j] = graph[j, i] = False
                absent = model.evaluate(position, graph)
                graph[i, j] = graph[j, i] = True
                present = model.evaluate(position, graph)
                records.append({"frame": name, "chi1_shift_deg": np.rad2deg(theta), "atom_i_zero_based": i,
                                "atom_j_zero_based": j, "edge_energy_jump_kcal_mol": (present - absent) * HARTREE_TO_KCAL_MOL})
            left = right
    print(f"Cutoff scan checked {len(records)} crossings from {len(frames)} input geometries", flush=True)
    return records


def kinetic(vel, mass):
    return 0.5 * KINETIC_CONVERSION * np.sum(mass[:, None] * vel**2)


def initialize_velocities(xyz, mass, seed):
    centered = xyz - np.average(xyz, axis=0, weights=mass)
    rng = np.random.default_rng(seed)
    vel = rng.standard_normal(xyz.shape) / np.sqrt(mass[:, None])
    vel -= np.average(vel, axis=0, weights=mass)
    inertia = np.eye(3) * np.sum(mass[:, None] * centered**2) - (centered * mass[:, None]).T @ centered
    momentum = np.sum(np.cross(centered, mass[:, None] * vel), axis=0)
    vel -= np.cross(np.linalg.solve(inertia, momentum), centered)
    target = 0.5 * (3 * len(mass) - 6) * GAS_CONSTANT_KCAL * 300
    return vel * np.sqrt(target / kinetic(vel, mass))


def integrate(name, initial, mass, elements, torsions, duration, seed, taper_width=0., device="cpu",
              timesteps=TIMESTEPS_FS):
    model = Potential(elements, taper_width, device)
    initial_vel = initialize_velocities(initial, mass, seed)
    accel_scale = HARTREE_TO_KCAL_MOL / (KINETIC_CONVERSION * mass[:, None])
    chi1 = torsions["asn_chi1"]
    i, j = torsions["phi"][1:3]
    reports, summaries = [], []
    for dt in timesteps:
        count = round(duration / dt)
        if not np.isclose(dt * count, duration):
            raise ValueError("NVE duration must be divisible by each step size")
        xyz, vel = initial.copy(), initial_vel.copy()
        position = model.position(xyz)
        graph = model.graph(position)
        energy, force = model.evaluate(position, graph, True)
        acceleration = force.astype(np.float64) * accel_scale
        zero = energy * HARTREE_TO_KCAL_MOL + kinetic(vel, mass)
        cumulative = 0.
        trace = []
        progress_stride = round(250 / dt)
        for step in range(count + 1):
            jump = 0.
            changed = 0
            if step:
                vel += 0.5 * dt * acceleration
                xyz += dt * vel
                position = model.position(xyz)
                new_graph = model.graph(position)
                energy, force = model.evaluate(position, new_graph, True)
                acceleration = force.astype(np.float64) * accel_scale
                vel += 0.5 * dt * acceleration
                changed = int(torch.count_nonzero(new_graph != graph)) // 2
                if changed:
                    old_energy = model.evaluate(position, graph)
                    jump = (energy - old_energy) * HARTREE_TO_KCAL_MOL
                    cumulative += jump
                graph = new_graph
            kin = kinetic(vel, mass)
            total = energy * HARTREE_TO_KCAL_MOL + kin
            closest = float(pdist(xyz).min())
            if closest < .45 or not np.isfinite(total):
                raise RuntimeError(f"Unstable geometry in {name} at {step * dt:g} fs")
            trace.append({"frame": name, "dt_fs": dt, "time_fs": step * dt,
                          "potential_kcal_mol": energy * HARTREE_TO_KCAL_MOL, "kinetic_kcal_mol": kin,
                          "total_delta_kcal_mol": total - zero, "pairs_changed": changed,
                          "switch_energy_delta_kcal_mol": jump, "cumulative_switch_delta_kcal_mol": cumulative,
                          "delta_minus_cumulative_switch_kcal_mol": total - zero - cumulative,
                          "chi1_deg": dihedral(xyz, chi1), "glycosidic_bond_A": np.linalg.norm(xyz[i]-xyz[j]),
                          "minimum_pair_distance_A": closest})
            if 0 < step < count and step % progress_stride == 0:
                print(f"{name} at {dt:g} fs: {step * dt:g}/{duration:g} fs, "
                      f"ΔH={total - zero:+.4f} kcal/mol", flush=True)
        reports.extend(trace)
        energies = np.array([r["total_delta_kcal_mol"] for r in trace])
        corrected = np.array([r["delta_minus_cumulative_switch_kcal_mol"] for r in trace])
        times_ps = np.arange(len(trace)) * dt / 1000
        summaries.append({"frame": name, "dt_fs": dt, "duration_fs": duration, "seed": seed,
                          "total_delta_final_kcal_mol": energies[-1], "energy_span_kcal_mol": np.ptp(energies),
                          "linear_slope_kcal_mol_ps": np.polyfit(times_ps, energies, 1)[0],
                          "cumulative_switch_delta_kcal_mol": cumulative,
                          "remaining_delta_final_kcal_mol": corrected[-1], "remaining_span_kcal_mol": np.ptp(corrected),
                          "switch_steps": sum(r["pairs_changed"] > 0 for r in trace),
                          "switch_abs_sum_kcal_mol": sum(abs(r["switch_energy_delta_kcal_mol"]) for r in trace),
                          "bond_min_A": min(r["glycosidic_bond_A"] for r in trace),
                          "bond_max_A": max(r["glycosidic_bond_A"] for r in trace)})
        print(f"Finished {name} at {dt:g} fs ({count} steps)", flush=True)
    return reports, summaries


def write_table(path, rows):
    with path.open("x", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot(path, trace, scans, taper_width=0.):
    frames = list(dict.fromkeys(r["frame"] for r in trace))
    timesteps = list(dict.fromkeys(r["dt_fs"] for r in trace))
    tiles = len(frames) + bool(scans)
    cols = min(2, tiles)
    rows = (tiles + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(5.35*cols, 3.6*rows), layout="constrained", squeeze=False)
    label = f"bias tapered over {taper_width:g} Å" if taper_width else "original cutoff"
    fig.suptitle(f"Pretrained LiTEN-FF with {label}", fontweight="bold")
    colors = {0.5: "#0072b2", 0.25: "#c85012"}
    for ax, frame in zip(axes.ravel(), frames):
        for dt in timesteps:
            selected = [r for r in trace if r["frame"] == frame and r["dt_fs"] == dt]
            t = [r["time_fs"] for r in selected]
            ax.plot(t, [r["total_delta_kcal_mol"] for r in selected], lw=1, color=colors[dt], label=f"{dt:g} fs, total")
            ax.plot(t, [r["cumulative_switch_delta_kcal_mol"] for r in selected], lw=1, ls="--", color=colors[dt],
                    label=f"{dt:g} fs, graph switches")
        ax.set(title=frame.replace("_", " "), xlabel="Time (fs)", ylabel="Energy change (kcal/mol)")
        ax.legend(frameon=False, fontsize=7, ncols=2)
    if scans:
        ax = axes.ravel()[len(frames)]
        ax.hist([abs(r["edge_energy_jump_kcal_mol"]) for r in scans], bins=22, color="#0072b2")
        ax.set(title="Single-neighbor switches at 5 Å", xlabel="Absolute energy jump (kcal/mol)", ylabel="Crossings")
    for ax in axes.ravel()[tiles:]:
        ax.set_visible(False)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=BASE / "liten_nve_pilot")
    parser.add_argument("--duration-fs", type=float, default=250.)
    parser.add_argument("--taper-width-A", type=float, default=0.)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--timestep-fs", choices=TIMESTEPS_FS, type=float, action="append",
                        help="Timestep to run. Use repeatedly to select more than one.")
    parser.add_argument("--frame", choices=SEEDS, action="append", help="Initial structure to integrate.")
    parser.add_argument("--nve-only", action="store_true", help="Reuse the prior static scan and run dynamics only.")
    args = parser.parse_args()
    timesteps = tuple(dict.fromkeys(args.timestep_fs or TIMESTEPS_FS))
    seeds = {name: SEEDS[name] for name in (args.frame or SEEDS)}
    if (not np.isfinite(args.duration_fs) or args.duration_fs < max(timesteps)
            or any(not np.isclose(round(args.duration_fs / dt)*dt, args.duration_fs) for dt in timesteps)):
        parser.error("Supply a finite positive NVE duration compatible with the timesteps")
    if not np.isfinite(args.taper_width_A) or args.taper_width_A < 0:
        parser.error("The bias taper width must be finite and nonnegative")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")
    inputs = {"umbrella": SCREEN / "glycopeptide_qm_candidates.xyz",
              "unbiased": SCREEN / "unbiased_20ns" / "glycopeptide_qm_candidates.xyz"}
    topology = PDBFile(str(BASE / "system" / "solvated.pdb")).topology
    atoms = list(topology.atoms())[:77]
    elements = [a.element.symbol for a in atoms]
    mass = np.array([a.element.mass.value_in_unit(unit.dalton) for a in atoms])
    frames = {name: xyz for origin, path in inputs.items() for name, xyz in read_frames(path, origin, elements).items()}
    torsions = json.loads((BASE / "replicas_5ns" / "analysis" / "summary.json").read_text())["torsions_atom_indices_zero_based"]
    out = args.output.resolve()
    out.mkdir(exist_ok=False)
    config = {"inputs": {k: str(v) for k, v in inputs.items()}, "checkpoint": str(CHECKPOINT),
              "temperature_velocity_seed_K": 300, "duration_fs": args.duration_fs, "timesteps_fs": timesteps,
              "integrator": "velocity Verlet", "nve_frames_and_seeds": seeds,
              "cutoff_scan_chi1_range_deg": None if args.nve_only else [-5, 5],
              "device": args.device, "message_bias_taper_width_A": args.taper_width_A}
    (out / "settings.json").write_text(json.dumps(config, indent=2) + "\n")
    with ProcessPoolExecutor(max_workers=1 if args.device == "cuda" else 4,
                             mp_context=multiprocessing.get_context("spawn")) as pool:
        scan = None
        if not args.nve_only:
            moving, _ = local_atoms(topology, torsions, len(atoms))
            scan = pool.submit(cutoff_scan, frames, elements, torsions["asn_chi1"], moving, args.taper_width_A, args.device)
        runs = [pool.submit(integrate, name, frames[name], mass, elements, torsions, args.duration_fs, seed,
                            args.taper_width_A, args.device, timesteps)
                for name, seed in seeds.items()]
        scans = scan.result() if scan else []
        results = [job.result() for job in runs]
    traces, summaries = [[r for result in results for r in result[i]] for i in (0, 1)]
    if scans:
        write_table(out / "cutoff_crossings.csv", scans)
    write_table(out / "nve_trace.csv", traces)
    write_table(out / "nve_summary.csv", summaries)
    plot(out / "nve_diagnostics.png", traces, scans, args.taper_width_A)
    print(f"Wrote NVE diagnostics to {out}", flush=True)


if __name__ == "__main__":
    main()
