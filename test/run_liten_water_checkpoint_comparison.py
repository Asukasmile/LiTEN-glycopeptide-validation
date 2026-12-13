"""Run matched pretrained and QCell-fine-tuned explicit-water NVT pilots."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
from openmm import Context, Platform, VerletIntegrator, XmlSerializer, unit

from analyze_liten_water_nvt import read_run
from glycopeptide_baseline.run_md import dihedral
from run_liten_water_nvt import DT_PS, TEMPERATURE
from run_liten_water_pilot import BASE, CHECKPOINT, LENGTH, TOL, keep_water_constraints, write_table


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "glycopeptide_baseline"))
from run_umbrella import read_seed

OUTPUT = BASE / "liten_water_qcell_comparison_10ps"
GAUCHE_REPEAT_OUTPUT = BASE / "liten_water_qcell_gauche_velocity_repeats_10ps"
REFERENCE_START = "negative_phi_gauche"
REPLICAS = BASE / "replicas_20ns"
CHECKPOINTS = {"pretrained": CHECKPOINT, "qcell_finetuned": HERE / "qcell_pair_relative/best.pt"}
STARTS = {
    "negative_phi_gauche": (BASE / "liten_water_nvt_10ps_gauche_repeats/gauche_02_initial_state.xml", None),
    "negative_phi_trans": (REPLICAS / "replica_02/final_state.xml", None),
    "positive_phi": (REPLICAS / "replica_03/block_02950_03000_ps/trajectory.dcd", 9),
}
ANGLE_FIELDS = {"phi_deg": "Glycosidic φ (°)", "asn_chi1_deg": "Asn χ₁ (°)", "asn_chi2_deg": "Asn χ₂ (°)"}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare_starts(out, threads, device, repeat_gauche=False):
    starts = STARTS
    if repeat_gauche:
        original_plan = json.loads((OUTPUT / "plan.json").read_text())
        original = original_plan["starts"][REFERENCE_START]
        source = Path(original["initial_state"])
        if digest(source) != original["initial_state_sha256"]:
            raise ValueError("The original gauche water box changed")
        for name, checkpoint in CHECKPOINTS.items():
            if digest(checkpoint) != original_plan["checkpoints"][name]["sha256"]:
                raise ValueError(f"Checkpoint differs from the original paired run: {name}")
        starts = {"velocity_repeat_01": (source, None), "velocity_repeat_02": (source, None)}
    root = out / "starts"
    root.mkdir()
    system = XmlSerializer.deserialize((BASE / "system/system.xml").read_text())
    keep_water_constraints(system, 77)
    integrator = VerletIntegrator(DT_PS)
    context = Context(system, integrator, Platform.getPlatformByName("Reference"))
    torsions = json.loads((REPLICAS / "analysis/summary.json").read_text())["torsions_atom_indices_zero_based"]
    records = {}
    for i, (name, (source, frame)) in enumerate(starts.items()):
        if frame is None:
            state = XmlSerializer.deserialize(source.read_text())
            x, box = state.getPositions(), state.getPeriodicBoxVectors()
        else:
            x, box = read_seed(source, frame, system.getNumParticles())
        seed = (22931 if repeat_gauche else 22901) + 10 * i
        context.setPeriodicBoxVectors(*box)
        context.setPositions(x)
        if not repeat_gauche:
            context.applyConstraints(TOL)
        context.setVelocitiesToTemperature(TEMPERATURE * unit.kelvin, seed)
        context.applyVelocityConstraints(TOL)
        state = context.getState(getPositions=True, getVelocities=True)
        path = root / f"{name}.xml"
        path.write_text(XmlSerializer.serialize(state))
        xyz = state.getPositions(asNumpy=True).value_in_unit(LENGTH)
        if repeat_gauche and not np.array_equal(xyz, x.value_in_unit(LENGTH)):
            raise ValueError(f"Preparing {name} changed the fixed starting coordinates")
        angles = {k: float(dihedral(xyz, torsions[k])) for k in ("phi", "asn_chi1", "asn_chi2")}
        if name == "positive_phi" and angles["phi"] < 25:
            raise ValueError(f"The positive φ start unexpectedly has φ={angles['phi']:.2f}°")
        records[name] = {"source": str(source), "source_frame_zero_based": frame,
                         "source_sha256": digest(source), "initial_state": str(path),
                         "initial_state_sha256": digest(path), "torsions_deg": angles,
                         "velocity_seed": seed, "thermostat_seed": seed + 1}
        print(f"Prepared {name}: {angles}", flush=True)
    plan = {"starts": records, "checkpoints": {name: {"path": str(path), "sha256": digest(path)}
                                              for name, path in CHECKPOINTS.items()},
            "steps": 40000, "dt_ps": DT_PS, "checkpoint_steps": 1000, "frame_stride_steps": 40,
            "openmm_threads": threads, "device": device, "uid": os.geteuid(),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES") if device == "cuda" else None}
    if repeat_gauche:
        plan["reference"] = {"directory": str(OUTPUT), "start": REFERENCE_START,
                             "original_velocity_seed": original["velocity_seed"],
                             "original_thermostat_seed": original["thermostat_seed"]}
    (out / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    return plan


def launch_one(out, start, entry, label, checkpoint, plan):
    run = out / start / label
    run.parent.mkdir(exist_ok=True)
    cmd = [sys.executable, "-B", "-u", str(HERE / "run_liten_water_nvt.py"),
           "--source", entry["initial_state"], "--output", str(run), "--checkpoint", checkpoint["path"],
           "--seed", str(entry["thermostat_seed"]), "--device", plan["device"],
           "--threads", str(plan["openmm_threads"]), "--steps", str(plan["steps"]),
           "--checkpoint-steps", str(plan["checkpoint_steps"]),
           "--frame-stride-steps", str(plan["frame_stride_steps"]), "--hybrid-only"]
    if (run / "settings.json").exists():
        cmd.append("--resume")
    threads = str(plan["openmm_threads"])
    env = dict(os.environ, OPENMM_CPU_THREADS=threads, OMP_NUM_THREADS=threads,
               OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    with (out / "logs" / f"{start}_{label}.log").open("a") as log:
        process = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=env)
        print(f"Started {start}/{label}, PID {process.pid}", flush=True)
        status = process.wait()
        if status:
            raise RuntimeError(f"{start}/{label} exited with status {status}")
    print(f"Completed {start}/{label}", flush=True)


def circular_mean(values):
    return float(np.rad2deg(np.angle(np.mean(np.exp(1j * np.deg2rad(values))))))


def chi2_differences(start, data):
    by_window = []
    for lo, hi in ((5, 10), (6, 8)):
        means = {}
        for label, trace in data.items():
            time = trace["time_ps"]
            take = (time >= lo) & ((time <= hi) if hi == 10 else (time < hi))
            means[label] = circular_mean(trace["asn_chi2_deg"][take])
        delta = (means["qcell_finetuned"] - means["pretrained"] + 180) % 360 - 180
        by_window.append({"start": start, "window_start_ps": lo, "window_end_ps": hi,
                          "pretrained_chi2_deg": means["pretrained"],
                          "qcell_finetuned_chi2_deg": means["qcell_finetuned"],
                          "finetuned_minus_pretrained_chi2_deg": delta})
    return by_window


def analyze(out, plan):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    results = []
    replication = []
    reference = plan.get("reference")
    if reference:
        original = {}
        for label in plan["checkpoints"]:
            root = Path(reference["directory"]) / reference["start"] / label
            settings = json.loads((root / "settings.json").read_text())
            original[label] = read_run(root / "hybrid", settings)
        replication.extend(chi2_differences("original_negative_phi_gauche", original))
    nstarts = len(plan["starts"])
    fig, axes = plt.subplots(nstarts, len(ANGLE_FIELDS), figsize=(11, 2.4 * nstarts),
                             squeeze=False, layout="constrained")
    fig.suptitle("Paired LiTEN-FF simulations in explicit water")
    for i, (start, entry) in enumerate(plan["starts"].items()):
        all_data, all_settings = {}, {}
        for label, checkpoint in plan["checkpoints"].items():
            root = out / start / label
            settings = json.loads((root / "settings.json").read_text())
            if (settings["source_sha256"] != entry["initial_state_sha256"]
                    or settings["checkpoint_sha256"] != checkpoint["sha256"]):
                raise ValueError(f"Input checksum mismatch in {root}")
            all_settings[label] = {k: v for k, v in settings.items() if k not in {"checkpoint", "checkpoint_sha256"}}
            all_data[label] = read_run(root / "hybrid", settings)
        if reference:
            replication.extend(chi2_differences(start, all_data))
        raw, tuned = all_data.values()
        if list(all_settings.values())[0] != list(all_settings.values())[1]:
            raise ValueError(f"Unmatched simulation settings for {start}")
        shared_fields = ("temperature_K", "glycosidic_bond_A", *ANGLE_FIELDS)
        if any(raw[field][0] != tuned[field][0] for field in shared_fields):
            raise ValueError(f"Unmatched initial observables for {start}")
        for (label, data), color in zip(all_data.items(), ("#176b98", "#27815b")):
            time = data["time_ps"]
            tail = time >= time[-1] * .5
            summary = {"start": start, "checkpoint": label, "duration_ps": time[-1],
                       "mean_temperature_last_half_K": float(data["temperature_K"][tail].mean()),
                       "bond_min_A": float(data["glycosidic_bond_A"].min()),
                       "bond_max_A": float(data["glycosidic_bond_A"].max()),
                       "max_water_constraint_error_nm": float(data["water_constraint_max_error_nm"].max()),
                       "energy_minus_heat_endpoint_kj_mol": float(data["energy_minus_heat_delta_kj_mol"][-1]),
                       "phi_positive_frame_fraction_last_half": float(np.mean(data["phi_deg"][tail] > 0))}
            for j, (field, ylabel) in enumerate(ANGLE_FIELDS.items()):
                summary[f"initial_{field}"] = float(data[field][0])
                summary[f"circular_mean_last_half_{field}"] = circular_mean(data[field][tail])
                initial_value = raw[field][0]
                y = initial_value + (data[field] - initial_value + 180) % 360 - 180
                display = "Pretrained" if label == "pretrained" else "QCell fine-tuned"
                axes[i, j].plot(time, y, lw=.75, alpha=.9, color=color, label=display)
                axes[i, j].set(xlabel="Time (ps)", ylabel=ylabel)
                if j == 0:
                    axes[i, j].set_title(start.replace("_", " "))
            results.append(summary)
    axes[0, 2].legend(frameon=False, fontsize=8)
    dest = out / "analysis"
    dest.mkdir()
    write_table(dest / "summary.csv", results)
    if replication:
        write_table(dest / "chi2_velocity_replication.csv", replication)
    fig.savefig(dest / "paired_torsion_traces.png", dpi=220)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--repeat-gauche", action="store_true",
                        help="Repeat the original gauche water box with two independent velocity seeds")
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    if os.geteuid() == 0 or min(args.jobs, args.threads) < 1:
        parser.error("Run as a regular user with positive CPU settings")
    default_output = GAUCHE_REPEAT_OUTPUT if args.repeat_gauche else OUTPUT
    out = (args.output or default_output).resolve()
    out.mkdir(exist_ok=True)
    with (out / "comparison.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        file = out / "plan.json"
        plan = (
            json.loads(file.read_text()) if file.is_file()
            else prepare_starts(out, args.threads, args.device, args.repeat_gauche)
        )
        if args.repeat_gauche != ("reference" in plan):
            raise ValueError("The chosen comparison differs from the saved plan")
        if plan["device"] != args.device or plan["openmm_threads"] != args.threads:
            raise ValueError("The requested device and CPU settings differ from the saved plan")
        for checkpoint in plan["checkpoints"].values():
            if digest(Path(checkpoint["path"])) != checkpoint["sha256"]:
                raise ValueError(f"Checkpoint changed: {checkpoint['path']}")
        for entry in plan["starts"].values():
            if digest(Path(entry["initial_state"])) != entry["initial_state_sha256"]:
                raise ValueError(f"Initial state changed: {entry['initial_state']}")
        (out / "logs").mkdir(exist_ok=True)
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            running = [pool.submit(launch_one, out, start, entry, label, checkpoint, plan)
                       for start, entry in plan["starts"].items()
                       for label, checkpoint in plan["checkpoints"].items()]
            for job in as_completed(running):
                job.result()
        if not (out / "analysis/summary.csv").exists():
            analyze(out, plan)
        print(f"Paired comparison complete in {out}", flush=True)


if __name__ == "__main__":
    main()
