"""Sample a periodic φ umbrella with optional χ₁ and χ₂ biases."""

import argparse
import csv
import fcntl
import json
import math
import os
import time
from pathlib import Path
from typing import NamedTuple

import numpy as np
from mdtraj.formats import DCDTrajectoryFile
from openmm import CustomTorsionForce, LangevinMiddleIntegrator, MonteCarloBarostat, Platform, Vec3, XmlSerializer, unit
from openmm.app import DCDReporter, PDBFile, Simulation

from run_md import dihedral
from run_replica import DT_PS, ENERGY, LENGTH, STEPS_PER_PS, degrees_delta, write_json


FIELDS = ("production_ps", "phi_deg", "psi_deg", "asn_chi1_deg", "asn_chi2_deg", "bias_kj_mol",
          "potential_kj_mol", "box_volume_nm3", "C1_ND2_A")
PHI_GROUP = 30
CHI1_GROUP = 31
CHI2_GROUP = 29


class TorsionBias(NamedTuple):
    name: str
    torsion: str
    field: str
    center: float | None
    strength: float
    steering_strength: float
    group: int


def add_torsion_bias(system, name, indices, center, group):
    if any(force.getForceGroup() == group for force in system.getForces()):
        raise ValueError(f"Force group {group} is already used")
    bias = CustomTorsionForce(f"{name}_k*(1-cos(theta-{name}_center))")
    bias.addGlobalParameter(f"{name}_k", 0.0)
    bias.addGlobalParameter(f"{name}_center", math.radians(center))
    bias.addTorsion(*indices)
    bias.setForceGroup(group)
    system.addForce(bias)


def read_seed(path, frame, atoms):
    with DCDTrajectoryFile(str(path)) as handle:
        xyz, lengths, angles = handle.read()
    if not 0 <= frame < len(xyz) or xyz.shape[1:] != (atoms, 3):
        raise ValueError(f"Invalid seed frame {frame} in {path}")
    if not np.isfinite(xyz[frame]).all() or not np.allclose(angles[frame], 90.0):
        raise ValueError("The seed must have finite coordinates and an orthogonal periodic box")
    edges = lengths[frame]
    if not np.isfinite(edges).all() or np.any(edges <= 24.0):
        raise ValueError("Periodic box length must exceed twice the CHARMM cutoff")
    box = tuple(Vec3(*row) * unit.angstrom for row in np.diag(edges))
    return xyz[frame] * unit.angstrom, box


def periodic_bias(angle, center, strength):
    return strength * (1 - math.cos(math.radians(angle - center)))


def observe(simulation, torsions, biases=()):
    state = simulation.context.getState(getPositions=True, getEnergy=True, enforcePeriodicBox=True)
    xyz = state.getPositions(asNumpy=True).value_in_unit(LENGTH)
    phi, psi, chi1, chi2 = [dihedral(xyz, torsions[key]) for key in ("phi", "psi", "asn_chi1", "asn_chi2")]
    angles = {"phi_deg": phi, "asn_chi1_deg": chi1, "asn_chi2_deg": chi2}
    bias = sum(periodic_bias(angles[b.field], b.center, b.strength) for b in biases if b.center is not None)
    phi_atoms = torsions["phi"]
    values = (phi, psi, chi1, chi2, bias, state.getPotentialEnergy().value_in_unit(ENERGY),
              state.getPeriodicBoxVolume().value_in_unit(LENGTH ** 3),
              10 * math.dist(xyz[phi_atoms[1]], xyz[phi_atoms[2]]))
    if not all(math.isfinite(value) for value in values):
        raise RuntimeError(f"Non-finite data at step {simulation.currentStep}")
    return dict(zip(FIELDS[1:], values))


def save_checkpoint(simulation, path):
    temporary = path.with_suffix(".tmp")
    simulation.saveCheckpoint(str(temporary))
    temporary.replace(path)


def prepare(simulation, args, torsions, natoms, biases):
    context = simulation.context
    positions, box = read_seed(args.seed_dcd, args.seed_frame, natoms)
    context.setPeriodicBoxVectors(*box)
    context.setPositions(positions)
    context.applyConstraints(1e-6)
    original = observe(simulation, torsions)
    targets = {b.name: original[b.field] if b.center is None else b.center for b in biases}
    deltas = {b.name: degrees_delta(original[b.field], targets[b.name]) for b in biases}
    steps = max(1, math.ceil(max(abs(delta) for delta in deltas.values()) / 15))
    for b in biases:
        context.setParameter(f"{b.name}_k", b.steering_strength)
    for i in range(1, steps + 1):
        for b in biases:
            center = original[b.field] + deltas[b.name] * i / steps
            context.setParameter(f"{b.name}_center", math.radians(center))
        simulation.minimizeEnergy(tolerance=20 * ENERGY / LENGTH, maxIterations=160)
    for b in biases:
        context.setParameter(f"{b.name}_center", math.radians(targets[b.name]))
    prepared = observe(simulation, torsions, [b._replace(strength=b.steering_strength) for b in biases])
    if any(abs(degrees_delta(prepared[b.field], b.center)) > 20 for b in biases if b.center is not None):
        raise RuntimeError(f"Steering did not reach the window centers: {prepared}")
    for b in biases:
        context.setParameter(f"{b.name}_k", b.strength)
    context.setVelocitiesToTemperature(300 * unit.kelvin, args.seed + 2)
    print(f"Prepared φ={prepared['phi_deg']:.1f}°, χ₁={prepared['asn_chi1_deg']:.1f}°. "
          f"χ₂={prepared['asn_chi2_deg']:.1f}°. Equilibrating for {args.equilibration_ps} ps", flush=True)
    simulation.step(args.equilibration_ps * STEPS_PER_PS)
    start_sample = observe(simulation, torsions, biases)
    measured = {}
    for b in biases:
        energy = context.getState(getEnergy=True, groups={b.group}).getPotentialEnergy().value_in_unit(ENERGY)
        expected = periodic_bias(start_sample[b.field], targets[b.name], b.strength)
        if not math.isclose(energy, expected, rel_tol=0, abs_tol=1e-4):
            raise RuntimeError(f"Production bias for {b.name} differs from the intended umbrella potential")
        measured[f"{b.name}_force_group_energy_kj_mol"] = energy
    write_json(args.output / "preparation.json", {"original": original, "steered": prepared,
                                                   "production_start": start_sample, **measured})
    simulation.currentStep = 0
    context.setTime(0 * unit.picosecond)
    save_checkpoint(simulation, args.output / "equilibrated.chk")
    print(f"Production start φ={start_sample['phi_deg']:.1f}°, χ₁={start_sample['asn_chi1_deg']:.1f}°, "
          f"χ₂={start_sample['asn_chi2_deg']:.1f}°", flush=True)


def sample(simulation, args, torsions, completed, biases):
    carried = completed
    start = time.monotonic()
    while completed < args.production_ps:
        stop = min(completed + args.block_ps, args.production_ps)
        block = args.output / f"block_{completed:04d}_{stop:04d}_ps"
        staging = block.with_name(block.name + f".{os.getpid()}.partial")
        staging.mkdir()
        with (staging / "trace.csv").open("x", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=FIELDS)
            writer.writeheader()
            reporter = DCDReporter(str(staging / "trajectory.dcd"), 5 * STEPS_PER_PS, enforcePeriodicBox=True)
            simulation.reporters = [reporter]
            for ps in range(completed + 1, stop + 1):
                simulation.step(STEPS_PER_PS)
                row = observe(simulation, torsions, biases)
                writer.writerow({"production_ps": ps, **row})
                if ps % 10 == 0:
                    handle.flush()
                    if ps < stop:
                        print(f"Production progress {ps}/{args.production_ps} ps", flush=True)
            simulation.reporters = []
            del reporter
        save_checkpoint(simulation, staging / "checkpoint.chk")
        staging.rename(block)
        completed = stop
        rate = (completed - carried) * 86.4 / (time.monotonic() - start)
        write_json(args.output / "progress.json", {"completed_ps": completed, "target_ps": args.production_ps,
                                                    "observed_ns_day": rate, "center_deg": args.center, "last": row})
        print(f"Checkpoint {completed}/{args.production_ps} ps ({rate:.2f} ns/day)", flush=True)
    temporary = args.output / "final_state.tmp"
    simulation.saveState(str(temporary))
    temporary.replace(args.output / "final_state.xml")
    print("Production complete", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--system", type=Path, required=True)
    parser.add_argument("--torsions", type=Path, required=True)
    parser.add_argument("--seed-dcd", type=Path, required=True)
    parser.add_argument("--seed-frame", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--center", type=float, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--strength", type=float, default=80.0, help="Amplitude in kJ/mol for 1−cos(φ−φ₀)")
    parser.add_argument("--chi1-center", type=float, help="Optional periodic χ₁ umbrella center in degrees")
    parser.add_argument("--chi1-strength", type=float, default=0.0, help="Amplitude in kJ/mol for 1−cos(χ₁−χ₁₀)")
    parser.add_argument("--chi2-center", type=float, help="Optional periodic χ₂ umbrella center in degrees")
    parser.add_argument("--chi2-strength", type=float, default=0.0, help="Amplitude in kJ/mol for 1−cos(χ₂−χ₂₀)")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--equilibration-ps", type=int, default=50)
    parser.add_argument("--production-ps", type=int, default=200)
    parser.add_argument("--block-ps", type=int, default=50)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if os.geteuid() == 0:
        parser.error("Run this workflow as a regular user")
    if not (-180 <= args.center < 180 and math.isfinite(args.strength) and args.strength > 0):
        parser.error("Angle and bias strength are outside their supported range")
    for name, center, strength in (("chi1", args.chi1_center, args.chi1_strength),
                                   ("chi2", args.chi2_center, args.chi2_strength)):
        if center is None:
            if strength != 0:
                parser.error(f"--{name}-strength requires --{name}-center")
        elif not (-180 <= center < 180 and math.isfinite(strength) and strength > 0):
            parser.error(f"--{name}-center and --{name}-strength require a valid center and positive amplitude")
    if min(args.seed, args.threads, args.equilibration_ps, args.production_ps, args.block_ps) < 1:
        parser.error("Seed, thread count and durations must be positive")
    if args.production_ps % 5 or args.block_ps % 5:
        parser.error("Production and block durations must be multiples of 5 ps")

    info = json.loads((args.system / "build.json").read_text(encoding="utf-8"))
    summary = json.loads(args.torsions.read_text(encoding="utf-8"))
    torsions = summary["torsions_atom_indices_zero_based"]
    if torsions["phi"] != info["phi_atom_indices"] or torsions["psi"] != info["psi_atom_indices"]:
        raise ValueError("The torsion report does not refer to this system")
    topology = PDBFile(str(args.system / "solvated.pdb")).topology
    system = XmlSerializer.deserialize((args.system / "system.xml").read_text(encoding="utf-8"))
    if system.getNumParticles() != topology.getNumAtoms() or info["atoms"] != topology.getNumAtoms():
        raise ValueError("The topology and system particle counts differ")
    biases = [TorsionBias("phi", "phi", "phi_deg", args.center, args.strength, 1200.0, PHI_GROUP),
              TorsionBias("chi1", "asn_chi1", "asn_chi1_deg", args.chi1_center, args.chi1_strength, 600.0, CHI1_GROUP)]
    if args.chi2_center is not None:
        biases.append(TorsionBias("chi2", "asn_chi2", "asn_chi2_deg", args.chi2_center, args.chi2_strength, 600.0, CHI2_GROUP))
    for b in biases:
        add_torsion_bias(system, b.name, torsions[b.torsion], b.center or 0.0, b.group)
    temperature = 300 * unit.kelvin
    integrator = LangevinMiddleIntegrator(temperature, 1 / unit.picosecond, DT_PS * unit.picosecond)
    integrator.setRandomNumberSeed(args.seed)
    barostat = MonteCarloBarostat(1 * unit.bar, temperature, 25)
    barostat.setRandomNumberSeed(args.seed + 1)
    system.addForce(barostat)
    simulation = Simulation(topology, system, integrator, Platform.getPlatformByName("CPU"),
                            {"Threads": str(args.threads)})

    config = {key: str(value.resolve()) if isinstance(value, Path) else value
              for key, value in vars(args).items() if key != "resume"}
    if args.chi1_center is None:
        del config["chi1_center"], config["chi1_strength"]
    if args.chi2_center is None:
        del config["chi2_center"], config["chi2_strength"]
    if args.resume:
        if json.loads((args.output / "config.json").read_text(encoding="utf-8")) != config:
            raise ValueError("Resume requires the saved window parameters")
    else:
        args.output.mkdir(parents=True, exist_ok=False)
        write_json(args.output / "config.json", config)
    with (args.output / "run.lock").open("a", encoding="utf-8") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        completed = 0
        checkpoint = args.output / "equilibrated.chk"
        while completed < args.production_ps:
            stop = min(completed + args.block_ps, args.production_ps)
            latest = args.output / f"block_{completed:04d}_{stop:04d}_ps" / "checkpoint.chk"
            if not latest.is_file():
                break
            completed, checkpoint = stop, latest
        if checkpoint.is_file():
            simulation.loadCheckpoint(str(checkpoint))
            print(f"Resuming at {completed} ps", flush=True)
        else:
            prepare(simulation, args, torsions, info["atoms"], biases)
        if (simulation.currentStep != completed * STEPS_PER_PS
                or any(simulation.context.getParameter(f"{b.name}_k") != b.strength
                       or b.center is not None
                       and simulation.context.getParameter(f"{b.name}_center") != math.radians(b.center) for b in biases)):
            raise RuntimeError("Incorrect time or bias parameters at start of production")
        sample(simulation, args, torsions, completed, biases)


if __name__ == "__main__":
    main()
