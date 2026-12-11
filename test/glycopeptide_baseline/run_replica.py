"""Run a restartable, unrestrained CHARMM production replica after torsion-seed preparation."""

import argparse
import csv
import fcntl
import json
import math
import os
import time
from pathlib import Path

from openmm import CustomTorsionForce, LangevinMiddleIntegrator, MonteCarloBarostat, Platform, XmlSerializer, unit
from openmm.app import DCDReporter, PDBFile, Simulation

from run_md import dihedral


DT_PS = 0.002
STEPS_PER_PS = 500
ENERGY = unit.kilojoule_per_mole
LENGTH = unit.nanometer
FIELDS = ("production_ps", "phi_deg", "psi_deg", "C1_ND2_A", "potential_kj_mol", "box_volume_nm3")


def write_json(path, payload):
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def degrees_delta(angle, target):
    return (target - angle + 180) % 360 - 180


def measure(simulation, phi, psi):
    state = simulation.context.getState(getPositions=True, getEnergy=True, enforcePeriodicBox=True)
    xyz = state.getPositions(asNumpy=True).value_in_unit(LENGTH)
    values = (dihedral(xyz, phi), dihedral(xyz, psi), 10 * math.dist(xyz[phi[1]], xyz[phi[2]]),
              state.getPotentialEnergy().value_in_unit(ENERGY), state.getPeriodicBoxVolume().value_in_unit(LENGTH ** 3))
    if not all(math.isfinite(x) for x in values):
        raise RuntimeError(f"Non-finite observable at step {simulation.currentStep}")
    return dict(zip(FIELDS[1:], values))


def prepare(simulation, seed_state, args, phi, psi):
    context = simulation.context
    context.setPeriodicBoxVectors(*seed_state.getPeriodicBoxVectors())
    context.setPositions(seed_state.getPositions())
    context.applyConstraints(1e-6)
    starting = measure(simulation, phi, psi)
    context.setVelocitiesToTemperature(300 * unit.kelvin, args.seed + 2)
    simulation.step(args.equilibration_ps * STEPS_PER_PS)
    thermalized = measure(simulation, phi, psi)
    angles = {"phi": thermalized["phi_deg"], "psi": thermalized["psi_deg"]}
    targets = {"phi": args.phi, "psi": args.psi}
    context.setParameter("seed_bias_k", 1200.0)
    for step in range(1, 9):
        for key, angle in angles.items():
            target = angle + step / 8 * degrees_delta(angle, targets[key])
            context.setParameter(f"{key}_target", math.radians(target))
        simulation.minimizeEnergy(tolerance=20 * ENERGY / LENGTH, maxIterations=160)
    steered = measure(simulation, phi, psi)
    if max(abs(degrees_delta(steered[f"{key}_deg"], value)) for key, value in targets.items()) > 25:
        raise RuntimeError(f"Torsion steering did not reach the requested region: {steered}")
    print(f"Prepared seed: φ={steered['phi_deg']:.1f}°, ψ={steered['psi_deg']:.1f}°", flush=True)

    simulation.step(args.restrained_ps * STEPS_PER_PS)
    restraint_end = measure(simulation, phi, psi)
    context.setParameter("seed_bias_k", 0.0)
    production_start = measure(simulation, phi, psi)
    state = context.getState(getPositions=True, enforcePeriodicBox=True)
    simulation.topology.setPeriodicBoxVectors(state.getPeriodicBoxVectors())
    temporary_pdb = args.output / "production_start.pdb.tmp"
    with temporary_pdb.open("w", encoding="utf-8") as handle:
        PDBFile.writeFile(simulation.topology, state.getPositions(), handle)
    temporary_pdb.replace(args.output / "production_start.pdb")
    write_json(args.output / "preparation.json", {"start": starting, "thermalized": thermalized, "steered": steered,
                                                   "restrained_end": restraint_end, "production_start": production_start})
    simulation.currentStep = 0
    context.setTime(0 * unit.picosecond)
    checkpoint = args.output / "equilibrated.chk"
    temporary = checkpoint.with_suffix(".tmp")
    simulation.saveCheckpoint(str(temporary))
    temporary.replace(checkpoint)
    print(f"Unrestrained production start: φ={production_start['phi_deg']:.1f}°, ψ={production_start['psi_deg']:.1f}°", flush=True)


def production(simulation, args, phi, psi, completed):
    carried_ps = completed
    start = time.monotonic()
    previous = min(completed, args.production_ps)
    while completed < args.production_ps:
        stop = min(completed + args.block_ps, args.production_ps)
        name = f"block_{completed:05d}_{stop:05d}_ps"
        staging = args.output / (name + ".partial")
        attempt = 1
        while staging.exists():
            staging = args.output / f"{name}.{attempt}.partial"
            attempt += 1
        staging.mkdir()
        with (staging / "trace.csv").open("x", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=FIELDS)
            writer.writeheader()
            reporter = DCDReporter(str(staging / "trajectory.dcd"), STEPS_PER_PS * 5, enforcePeriodicBox=True)
            simulation.reporters = [reporter]
            for ps in range(completed + 1, stop + 1):
                simulation.step(STEPS_PER_PS)
                row = measure(simulation, phi, psi)
                writer.writerow({"production_ps": ps, **row})
                if ps % 10 == 0:
                    handle.flush()
                    if ps < stop:
                        print(f"Production progress {ps}/{args.production_ps} ps", flush=True)
            simulation.reporters = []
            del reporter
        simulation.saveCheckpoint(str(staging / "checkpoint.chk"))
        staging.rename(args.output / name)
        completed = stop
        elapsed = time.monotonic() - start
        throughput = (completed - carried_ps) * 86.4 / elapsed
        write_json(args.output / "progress.json", {"completed_ps": completed, "target_ps": args.production_ps,
                                                    "observed_ns_day": throughput, "last": row})
        print(f"Checkpoint {completed}/{args.production_ps} ps ({throughput:.2f} ns/day)", flush=True)
    if completed > previous or not (args.output / "final_state.xml").exists():
        simulation.saveState(str(args.output / "final_state.xml"))
    print("Production complete", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--system", type=Path, required=True)
    parser.add_argument("--seed-state", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--phi", type=float, required=True)
    parser.add_argument("--psi", type=float, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--platform", choices=("CPU", "CUDA", "OpenCL"), default="CPU")
    parser.add_argument("--device-index", default="0")
    parser.add_argument("--restrained-ps", type=int, default=20)
    parser.add_argument("--equilibration-ps", type=int, default=50)
    parser.add_argument("--production-ps", type=int, default=5000)
    parser.add_argument("--block-ps", type=int, default=100)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if os.geteuid() == 0:
        parser.error("Run this workflow as a regular user")
    if args.block_ps < 5 or args.block_ps % 5 or args.production_ps < 5 or args.production_ps % 5:
        parser.error("Production duration and block length must be positive multiples of 5 ps")
    if args.threads < 1 or args.seed < 1 or min(args.restrained_ps, args.equilibration_ps) < 1:
        parser.error("Threads, seed and equilibration durations must be positive")
    info = json.loads((args.system / "build.json").read_text(encoding="utf-8"))
    phi, psi = info["phi_atom_indices"], info["psi_atom_indices"]
    structure = PDBFile(str(args.system / "solvated.pdb"))
    system = XmlSerializer.deserialize((args.system / "system.xml").read_text(encoding="utf-8"))
    serialized_seed = XmlSerializer.deserialize(args.seed_state.read_text(encoding="utf-8"))
    if structure.topology.getNumAtoms() != system.getNumParticles():
        raise ValueError("The PDB and system XML particle counts disagree")
    for name, target, indices in (("phi", args.phi, phi), ("psi", args.psi, psi)):
        force = CustomTorsionForce(f"seed_bias_k*(1-cos(theta-{name}_target))")
        force.addGlobalParameter("seed_bias_k", 0.0)
        force.addGlobalParameter(f"{name}_target", math.radians(target))
        force.addTorsion(*indices)
        system.addForce(force)
    temperature = 300 * unit.kelvin
    integrator = LangevinMiddleIntegrator(temperature, 1 / unit.picosecond, DT_PS * unit.picosecond)
    integrator.setRandomNumberSeed(args.seed)
    barostat = MonteCarloBarostat(1 * unit.bar, temperature, 25)
    barostat.setRandomNumberSeed(args.seed + 1)
    system.addForce(barostat)
    platform = Platform.getPlatformByName(args.platform)
    if args.platform == "CPU":
        properties = {"Threads": str(args.threads)}
    else:
        properties = {"DeviceIndex": args.device_index, "Precision": "mixed"}
    simulation = Simulation(structure.topology, system, integrator, platform, properties)

    config = {key: str(value.resolve()) if isinstance(value, Path) else value
              for key, value in vars(args).items() if key != "resume"}
    config_path = args.output / "config.json"
    if args.resume:
        if json.loads(config_path.read_text(encoding="utf-8")) != config:
            raise ValueError("Resume arguments differ from the saved configuration")
    else:
        args.output.mkdir(parents=True, exist_ok=False)
        write_json(config_path, config)
    with (args.output / "run.lock").open("a", encoding="utf-8") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        completed = 0
        checkpoint = args.output / "equilibrated.chk"
        while completed < args.production_ps:
            stop = min(completed + args.block_ps, args.production_ps)
            latest = args.output / f"block_{completed:05d}_{stop:05d}_ps" / "checkpoint.chk"
            if not latest.is_file():
                break
            completed, checkpoint = stop, latest
        if checkpoint.is_file():
            simulation.loadCheckpoint(str(checkpoint))
            print(f"Resuming at {completed} production ps", flush=True)
        else:
            prepare(simulation, serialized_seed, args, phi, psi)
        if simulation.context.getParameter("seed_bias_k") != 0.0:
            raise RuntimeError("The seed restraint is still active before production")
        if simulation.currentStep != completed * STEPS_PER_PS:
            raise RuntimeError("Checkpoint step count does not match the saved production block")
        production(simulation, args, phi, psi, completed)


if __name__ == "__main__":
    main()
