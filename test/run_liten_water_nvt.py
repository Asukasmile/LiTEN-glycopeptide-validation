"""Run restartable, matched 300 K mixed and CHARMM explicit-water trajectories."""

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch
from openmm import NonbondedForce, XmlSerializer, unit
from openmm.app import PDBFile

from glycopeptide_baseline.run_md import dihedral
from run_liten_water_pilot import (BASE, CHECKPOINT, LENGTH, SOURCE, TOL, VELOCITY,
                                   ConstrainedStepper, WetPotential, audit, coordinates, keep_water_constraints, write_table)


DT_PS = .00025
PME_TOL = 1e-6
TEMPERATURE = 300.
TAU_PS = .5
GAS_CONSTANT = .00831446261815324  # kJ mol^-1 K^-1
RNG_SEED = 21402
N_SOLUTE = 77


def kinetic(vel, mass):
    return float(.5 * np.sum(mass * vel**2))


def rescale(energy, dof, rng, dt=DT_PS):
    """Exact stochastic kinetic-energy update for global canonical velocity rescaling."""
    c = np.exp(-dt / TAU_PS)
    sigma = np.sqrt(-np.expm1(-dt / TAU_PS) * .5 * GAS_CONSTANT * TEMPERATURE)
    normal = np.sqrt(c * energy) + sigma * rng.normal()
    updated = normal**2 + sigma**2 * rng.chisquare(dof-1)
    return np.copysign(np.sqrt(updated/energy), normal), updated-energy


def hydrate(xyz, oxygens, sites, box):
    delta = xyz[oxygens, None, :] - xyz[sites][None, :, :]
    delta -= box * np.rint(delta / box)
    r = np.linalg.norm(delta, axis=2).min(axis=1)
    return float(10*r.min()), int(np.count_nonzero(r <= .35))


def run_model(root, calc, stepper, initial_x, initial_v, mass, torsions, box, oxygens, constraints, settings, hybrid):
    root.mkdir(exist_ok=True)
    steps, block, stride = (settings[k] for k in ("steps", "checkpoint_steps", "frame_stride_steps"))
    dof = 3*len(mass) - len(constraints[0]) - 3
    rng = np.random.default_rng(settings["seed"])
    completed = 0
    heat = 0.
    xyz, vel = initial_x.copy(), initial_v.copy()
    existing = sorted(p for p in root.glob("block_*_*") if ".partial" not in p.name)
    for d in existing:
        end = min(completed+block, steps)
        if completed >= steps or d.name != f"block_{completed:05d}_{end:05d}":
            raise ValueError(f"Noncontiguous restart data in {root}")
        completed = end
    if existing:
        with np.load(existing[-1]/"state.npz", allow_pickle=False) as state:
            if int(state["step"]) != completed or not np.array_equal(state["box_nm"], box):
                raise ValueError(f"Checkpoint mismatch in {root}")
            xyz, vel = state["coordinates_nm"], state["velocities_nm_ps"]
            rng.bit_generator.state = json.loads(str(state["rng_state"]))
            heat = float(state["thermostat_heat_kj_mol"])
            initial_energy = float(state["initial_energy_kj_mol"])
    energy, force, _ = calc.evaluate(xyz, hybrid)
    if not existing:
        initial_energy = energy + kinetic(vel, mass)
    stepper.reset(xyz, vel)
    a, b = torsions["phi"][1:3]
    sites = [a, b, torsions["asn_chi2"][-1], torsions["phi"][0]]
    c0, c1, lengths = constraints
    while completed < steps:
        end = min(completed+block, steps)
        dest = root/f"block_{completed:05d}_{end:05d}"
        staging = dest.with_name(f"{dest.name}.{os.getpid()}.partial")
        staging.mkdir()
        frames, times, rows = [], [], []
        for step in range(completed+(completed > 0), end+1):
            if step:
                xyz = stepper.step_half(force, drift=True)
                energy, force, _ = calc.evaluate(xyz, hybrid)
                vel = stepper.step_half(force, drift=False)
                factor, delta_heat = rescale(kinetic(vel, mass), dof, rng)
                heat += delta_heat
                vel *= factor
                stepper.context.setVelocities(vel)
            bond = np.linalg.norm(xyz[a] - xyz[b])
            if not np.isfinite(energy+heat) or not .10 < bond < .20:
                raise RuntimeError(f"Invalid energy or linkage geometry at {root.name} step {step}")
            if step % stride and step != end:
                continue
            water_error = np.max(np.abs(np.linalg.norm(xyz[c0]-xyz[c1], axis=1)-lengths))
            if water_error > 1e-5:
                raise RuntimeError(f"Invalid water constraint at {root.name} step {step}")
            ke = kinetic(vel, mass)
            near, count = hydrate(xyz, oxygens, sites, box)
            rows.append({"step": step, "time_ps": step*DT_PS, "temperature_K": 2*ke/(dof*GAS_CONSTANT),
                         "potential_kj_mol": energy, "kinetic_kj_mol": ke, "thermostat_heat_kj_mol": heat,
                         "energy_minus_heat_delta_kj_mol": energy+ke-heat-initial_energy,
                         "glycosidic_bond_A": 10*bond, "water_constraint_max_error_nm": water_error,
                         "phi_deg": dihedral(xyz, torsions["phi"]), "asn_chi1_deg": dihedral(xyz, torsions["asn_chi1"]),
                         "asn_chi2_deg": dihedral(xyz, torsions["asn_chi2"]), "nearest_water_O_A": near,
                         "water_O_count_within_3_5_A": count})
            times.append(step*DT_PS)
            frames.append(xyz.astype(np.float32))
        write_table(staging/"trace.csv", rows)
        np.savez(staging/"positions.npz", time_ps=times, coordinates_nm=frames, box_nm=box)
        np.savez(staging/"state.npz", step=end, coordinates_nm=xyz, velocities_nm_ps=vel, box_nm=box,
                 thermostat_heat_kj_mol=heat, initial_energy_kj_mol=initial_energy,
                 rng_state=json.dumps(rng.bit_generator.state))
        staging.rename(dest)
        print(f"{root.name} checkpoint {end*DT_PS:g}/{steps*DT_PS:g} ps, T={rows[-1]['temperature_K']:.1f} K", flush=True)
        completed = end


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--source", type=Path, default=SOURCE, help="Saved state of the same solvated topology")
    p.add_argument("--seed", type=int, default=RNG_SEED)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--steps", type=int, default=40000)
    p.add_argument("--checkpoint-steps", type=int, default=4000)
    p.add_argument("--frame-stride-steps", type=int, default=40)
    p.add_argument("--checkpoint", type=Path, default=CHECKPOINT,
                   help="LiTEN-FF checkpoint for solute intramolecular forces")
    p.add_argument("--hybrid-only", action="store_true",
                   help="Run the mixed solute-LiTEN-FF trajectory")
    p.add_argument("--threads", type=int, default=4, help="Threads per OpenMM CPU context")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    if os.geteuid() == 0 or min(args.steps, args.checkpoint_steps, args.frame_stride_steps, args.threads) < 1 or args.seed < 0:
        p.error("Run as a regular user with positive step counts and a nonnegative seed")
    system_path = BASE/"system"/"system.xml"
    source = args.source.resolve()
    checkpoint = args.checkpoint.resolve()
    data = source.read_bytes()
    state = XmlSerializer.deserialize(data.decode())
    system = XmlSerializer.deserialize(system_path.read_text())
    if state.getPositions(asNumpy=True).shape != (system.getNumParticles(), 3):
        raise ValueError("The input coordinates do not match the solvated topology")
    nb = next(f for f in system.getForces() if isinstance(f, NonbondedForce))
    nb.setEwaldErrorTolerance(PME_TOL)
    keep_water_constraints(system,N_SOLUTE)
    system.setDefaultPeriodicBoxVectors(*state.getPeriodicBoxVectors())
    mass = np.array([system.getParticleMass(i).value_in_unit(unit.dalton) for i in range(system.getNumParticles())])[:,None]
    c0,c1,r = zip(*(system.getConstraintParameters(i) for i in range(system.getNumConstraints())))
    constraints = np.asarray(c0), np.asarray(c1), np.array([x.value_in_unit(LENGTH) for x in r])
    top = PDBFile(str(BASE/"system"/"solvated.pdb")).topology
    atoms = list(top.atoms())
    elements = [a.element.symbol for a in atoms[:N_SOLUTE]]
    oxygens = np.array([a.index for a in atoms[N_SOLUTE:] if a.element.symbol == "O"])
    box = state.getPeriodicBoxVectors(asNumpy=True).value_in_unit(LENGTH)
    if len(oxygens) != 600 or len(r) != 1800 or not np.allclose(box, np.diag(np.diag(box))):
        raise ValueError("The pilot expects the existing orthorhombic 600-water box")
    box = np.diag(box)
    torsions = json.loads((BASE/"replicas_5ns"/"analysis"/"summary.json").read_text())["torsions_atom_indices_zero_based"]
    out = args.output
    settings = {"source": str(source), "source_sha256": hashlib.sha256(data).hexdigest(),
                "checkpoint": str(checkpoint), "system": str(system_path), "bias_taper_width_A": .2,
                "steps": args.steps, "checkpoint_steps": args.checkpoint_steps, "frame_stride_steps": args.frame_stride_steps,
                "dt_ps": DT_PS, "pme_tolerance": PME_TOL, "temperature_K": TEMPERATURE, "thermostat_tau_ps": TAU_PS,
                "thermostat": "stochastic velocity rescaling", "seed": args.seed, "ml_device": args.device}
    if args.hybrid_only or checkpoint != CHECKPOINT or args.threads != 4:
        settings.update(checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                        hybrid_only=args.hybrid_only, openmm_threads=args.threads)
    out.mkdir(exist_ok=args.resume)
    with (out/"run.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.resume:
            if json.loads((out/"settings.json").read_text()) != settings:
                raise ValueError("Restart settings differ from the saved run")
        else:
            (out/"settings.json").write_text(json.dumps(settings,indent=2)+"\n")
        calc = WetPotential(system, elements, state.getPositions(), DT_PS, args.threads, args.device,
                            checkpoint=checkpoint)
        calc.full.applyConstraints(TOL)
        x = coordinates(calc.full)
        calc.full.setVelocities(state.getVelocities())
        calc.full.applyVelocityConstraints(TOL)
        vel = calc.full.getState(getVelocities=True).getVelocities(asNumpy=True).value_in_unit(VELOCITY)
        vel -= np.average(vel,axis=0,weights=mass[:,0])
        if not (out/"audit.json").is_file():
            ref = WetPotential(system, elements, x*LENGTH, DT_PS, args.threads, "cpu", "Reference",
                               checkpoint=checkpoint)
            ref.ml.model.double()
            ref.ml.dtype = torch.float64
            dtype = torch.get_default_dtype()
            try:
                torch.set_default_dtype(torch.float64)
                report = audit(ref,x,N_SOLUTE)
            finally:
                torch.set_default_dtype(dtype)
            del ref
            (out/"audit.json").write_text(json.dumps(report,indent=2)+"\n")
        stepper = ConstrainedStepper(system, DT_PS, args.threads)
        models = ("hybrid",) if args.hybrid_only else ("hybrid", "charmm")
        for model in models:
            run_model(out/model,calc,stepper,x,vel,mass,torsions,box,oxygens,constraints,settings,model=="hybrid")
        print(f"NVT complete for {', '.join(models)}", flush=True)


if __name__ == "__main__":
    main()
