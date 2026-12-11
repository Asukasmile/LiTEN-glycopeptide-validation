"""Minimize and run a short explicit-water CHARMM glycopeptide baseline in OpenMM."""

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
from openmm import LangevinMiddleIntegrator, MonteCarloBarostat, Platform, XmlSerializer, unit
from openmm.app import DCDReporter, PDBFile, Simulation


def dihedral(xyz, indices):
    a, b, c, d = xyz[indices]
    axis = c - b
    axis /= np.linalg.norm(axis)
    first, last = a - b, d - c
    first -= np.dot(first, axis) * axis
    last -= np.dot(last, axis) * axis
    return math.degrees(math.atan2(np.dot(np.cross(axis, first), last), np.dot(first, last)))


def ring_rmsd(xyz, reference):
    current = xyz - xyz.mean(axis=0)
    target = reference - reference.mean(axis=0)
    left, _, right = np.linalg.svd(current.T @ target)
    left[:, -1] *= np.sign(np.linalg.det(left @ right))
    return float(np.sqrt(np.mean(np.sum((current @ left @ right - target) ** 2, axis=1))))


def write_pdb(path, topology, positions):
    with path.open("x", encoding="utf-8") as handle:
        PDBFile.writeFile(topology, positions, handle)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--system", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--platform", choices=("CPU", "CUDA", "OpenCL"), default="CPU")
    parser.add_argument("--device-index", default="0")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--nvt-ps", type=int, default=10)
    parser.add_argument("--npt-ps", type=int, default=20)
    parser.add_argument("--production-ps", type=int, default=30)
    args = parser.parse_args()
    if min(args.threads, args.nvt_ps, args.npt_ps, args.production_ps) < 1:
        parser.error("Thread count and stage durations must be positive")

    manifest = json.loads((args.system / "build.json").read_text(encoding="utf-8"))
    structure = PDBFile(str(args.system / "solvated.pdb"))
    solute = PDBFile(str(args.system / "solute.pdb"))
    system = XmlSerializer.deserialize((args.system / "system.xml").read_text(encoding="utf-8"))
    particles = system.getNumParticles()
    if particles != structure.topology.getNumAtoms() or particles != manifest["atoms"]:
        raise ValueError("Inconsistent particle count in System, PDB and build manifest")

    temperature = 300 * unit.kelvin
    pressure = 1 * unit.bar
    dt_ps = 0.002
    integrator = LangevinMiddleIntegrator(temperature, 1 / unit.picosecond, dt_ps * unit.picosecond)
    integrator.setRandomNumberSeed(args.seed)
    barostat = MonteCarloBarostat(pressure, temperature, 0)
    barostat.setRandomNumberSeed(args.seed + 1)
    system.addForce(barostat)
    platform = Platform.getPlatformByName(args.platform)
    if args.platform == "CPU":
        properties = {"Threads": str(args.threads)}
    else:
        properties = {"DeviceIndex": args.device_index, "Precision": "mixed"}
    simulation = Simulation(structure.topology, system, integrator, platform, properties)
    simulation.context.setPositions(structure.positions)
    args.output.mkdir(parents=True, exist_ok=False)

    energy_unit = unit.kilojoule_per_mole
    before = simulation.context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(energy_unit)
    print(f"{platform.getName()}: minimizing {particles} atoms (initial E {before:.1f} kJ/mol)", flush=True)
    simulation.minimizeEnergy(tolerance=10 * unit.kilojoule_per_mole / unit.nanometer, maxIterations=1000)
    minimized = simulation.context.getState(getPositions=True, getEnergy=True, enforcePeriodicBox=True)
    after = minimized.getPotentialEnergy().value_in_unit(energy_unit)
    if not (math.isfinite(before) and math.isfinite(after) and after <= before):
        raise RuntimeError(f"Invalid minimization energies {before}, {after}")
    write_pdb(args.output / "minimized.pdb", structure.topology, minimized.getPositions())
    simulation.context.setVelocitiesToTemperature(temperature, args.seed + 2)
    print(f"Minimized E {after:.1f} kJ/mol", flush=True)

    ring = manifest["sugar_ring_atom_indices"]
    phi, psi = manifest["phi_atom_indices"], manifest["psi_atom_indices"]
    minimized_ring = minimized.getPositions(asNumpy=True).value_in_unit(unit.nanometer)[ring]
    n_dof = 3 * particles - system.getNumConstraints() - 3
    mass = sum(system.getParticleMass(i).value_in_unit(unit.dalton) for i in range(particles))
    gas_constant = unit.MOLAR_GAS_CONSTANT_R.value_in_unit(unit.kilojoule_per_mole / unit.kelvin)
    columns = ("phase", "time_ps", "potential_kj_mol", "temperature_K", "density_g_ml",
               "phi_deg", "psi_deg", "C1_ND2_A", "sugar_ring_rmsd_A")

    def measure(phase):
        state = simulation.context.getState(getPositions=True, getEnergy=True, enforcePeriodicBox=True)
        xyz = state.getPositions(asNumpy=True).value_in_unit(unit.nanometer)
        volume = state.getPeriodicBoxVolume().value_in_unit(unit.nanometer ** 3)
        temp = 2 * state.getKineticEnergy().value_in_unit(energy_unit) / (gas_constant * n_dof)
        values = (simulation.currentStep * dt_ps, state.getPotentialEnergy().value_in_unit(energy_unit),
                  temp, mass * 0.0016605390666 / volume, dihedral(xyz, phi), dihedral(xyz, psi),
                  10 * np.linalg.norm(xyz[phi[1]] - xyz[phi[2]]), 10 * ring_rmsd(xyz[ring], minimized_ring))
        if not all(math.isfinite(x) for x in values):
            raise RuntimeError(f"Non-finite MD observable in {phase} at step {simulation.currentStep}")
        return dict(zip(columns, (phase, *map(float, values))))

    production = []
    phases = [("NVT", args.nvt_ps), ("NPT", args.npt_ps), ("production", args.production_ps)]
    with (args.output / "trace.csv").open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerow(measure("minimized"))
        for phase, duration in phases:
            if phase == "NPT":
                barostat.setFrequency(25)
                simulation.context.reinitialize(preserveState=True)
            if phase == "production":
                simulation.reporters.append(DCDReporter(str(args.output / "production.dcd"), 500,
                                                        enforcePeriodicBox=True))
            print(f"Starting {phase} ({duration} ps)", flush=True)
            for _ in range(duration):
                for _ in range(5):
                    simulation.step(100)
                    row = measure(phase)
                    writer.writerow(row)
                    if phase == "production":
                        production.append(row)
                handle.flush()
            print(f"Finished {phase} at {simulation.currentStep * dt_ps:g} ps", flush=True)

    final = simulation.context.getState(getPositions=True, enforcePeriodicBox=True)
    structure.topology.setPeriodicBoxVectors(final.getPeriodicBoxVectors())
    write_pdb(args.output / "final_solvated.pdb", structure.topology, final.getPositions())
    write_pdb(args.output / "final_solute.pdb", solute.topology, final.getPositions()[:manifest["solute_atoms"]])
    simulation.saveState(str(args.output / "final_state.xml"))
    summary = {"platform": platform.getName(), "platform_properties": properties,
               "seed": args.seed, "timestep_fs": 2.0, "temperature_K": 300, "pressure_bar": 1,
               "phases_ps": dict(phases), "initial_potential_kj_mol": before, "minimized_potential_kj_mol": after,
               "production": {column: {"min": min(r[column] for r in production),
                                       "mean": float(np.mean([r[column] for r in production])),
                                       "max": max(r[column] for r in production)}
                              for column in ("temperature_K", "density_g_ml", "C1_ND2_A", "sugar_ring_rmsd_A")}}
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
