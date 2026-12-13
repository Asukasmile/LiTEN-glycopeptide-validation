"""Run a matched CHARMM and solute-LiTEN-FF explicit-water NVE pilot."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from openmm import (CMAPTorsionForce, CMMotionRemover, Context, CustomIntegrator, CustomTorsionForce,
                    HarmonicAngleForce, HarmonicBondForce, NonbondedForce,
                    PeriodicTorsionForce, Platform, Vec3, VerletIntegrator, XmlSerializer, unit)
from openmm.app import PDBFile

from glycopeptide_baseline.run_md import dihedral
from run_liten_nve_pilot import BASE, CHECKPOINT, HARTREE_TO_KCAL_MOL, Potential, write_table


LENGTH = unit.nanometer
ENERGY = unit.kilojoule_per_mole
VELOCITY = LENGTH / unit.picosecond
FORCE = ENERGY / LENGTH
KJ_PER_HARTREE = 4.184 * HARTREE_TO_KCAL_MOL
TOL = 1e-8
SOURCE = BASE / "replicas_20ns" / "replica_02" / "final_state.xml"


def region(indices, nsolute):
    inside = [i < nsolute for i in indices]
    if any(inside) != all(inside):
        raise ValueError(f"Unexpected solute–water bonded term: {indices}")
    return all(inside)


def keep_water_constraints(system, nsolute):
    for i in reversed(range(system.getNumConstraints())):
        a, b, _ = system.getConstraintParameters(i)
        if region((a, b), nsolute):
            system.removeConstraint(i)
    for i in reversed(range(system.getNumForces())):
        if isinstance(system.getForce(i), CMMotionRemover):
            system.removeForce(i)


def solute_only(system, nsolute):
    stripped = XmlSerializer.deserialize(XmlSerializer.serialize(system))
    for f in stripped.getForces():
        if isinstance(f, (HarmonicBondForce, HarmonicAngleForce, PeriodicTorsionForce)):
            if isinstance(f, HarmonicBondForce):
                count, read, write, n = f.getNumBonds, f.getBondParameters, f.setBondParameters, 2
            elif isinstance(f, HarmonicAngleForce):
                count, read, write, n = f.getNumAngles, f.getAngleParameters, f.setAngleParameters, 3
            else:
                count, read, write, n = f.getNumTorsions, f.getTorsionParameters, f.setTorsionParameters, 4
            for i in range(count()):
                *p, k = read(i)
                if not region(p[:n], nsolute):
                    write(i, *p, k*0)
        elif isinstance(f, CustomTorsionForce):
            if not all(region(f.getTorsionParameters(i)[:4], nsolute) for i in range(f.getNumTorsions())):
                raise ValueError("Unexpected solvent custom torsion")
        elif isinstance(f, CMAPTorsionForce):
            if not all(region(f.getTorsionParameters(i)[1:], nsolute) for i in range(f.getNumTorsions())):
                raise ValueError("Unexpected solvent CMAP torsion")
        elif isinstance(f, NonbondedForce):
            if (f.getNonbondedMethod() != NonbondedForce.PME or f.getUseDispersionCorrection()
                    or f.getNumParticleParameterOffsets() or f.getNumExceptionParameterOffsets()):
                raise ValueError("This decomposition expects the existing CHARMM PME settings")
            for i in range(nsolute, f.getNumParticles()):
                q, sigma, epsilon = f.getParticleParameters(i)
                f.setParticleParameters(i, q*0, sigma, epsilon*0)
            for i in range(f.getNumExceptions()):
                a, b, q, sigma, epsilon = f.getExceptionParameters(i)
                if not region((a, b), nsolute):
                    f.setExceptionParameters(i, a, b, q*0, sigma, epsilon*0)
        else:
            raise ValueError(f"Unsupported CHARMM force {type(f).__name__}")
    return stripped


def coordinates(context):
    return context.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(LENGTH)


def energy_force(context):
    state = context.getState(getEnergy=True, getForces=True)
    return state.getPotentialEnergy().value_in_unit(ENERGY), state.getForces(asNumpy=True).value_in_unit(FORCE)


class WetPotential:
    def __init__(self, system, elements, positions, dt, threads, device, mm_platform="CPU", *,
                 checkpoint=CHECKPOINT):
        self.nsolute = len(elements)
        platform = Platform.getPlatformByName(mm_platform)
        options = {"Threads": str(threads), "DeterministicForces": "true"} if mm_platform == "CPU" else {}
        self.full_integrator = VerletIntegrator(dt)
        self.full = Context(system, self.full_integrator, platform, options)
        self.full.setPositions(positions)
        self.full.getState(getEnergy=True)
        stripped = solute_only(system, self.nsolute)
        original_nb = next(f for f in system.getForces() if isinstance(f, NonbondedForce))
        stripped_nb = next(f for f in stripped.getForces() if isinstance(f, NonbondedForce))
        self.pme = tuple(original_nb.getPMEParametersInContext(self.full))
        stripped_nb.setPMEParameters(*self.pme)
        self.solute_integrator = VerletIntegrator(dt)
        self.solute = Context(stripped, self.solute_integrator, platform, options)
        self.solute.setPositions(positions)
        self.solute.getState(getEnergy=True)
        if tuple(stripped_nb.getPMEParametersInContext(self.solute)) != self.pme:
            raise ValueError("The two PME grids differ")
        self.ml = Potential(elements, .2, device, checkpoint=checkpoint)

    def evaluate(self, xyz, hybrid):
        self.full.setPositions(xyz)
        e_full, f_full = energy_force(self.full)
        if not hybrid:
            return e_full, f_full, (e_full, 0., 0.)
        self.solute.setPositions(xyz)
        e_solute, f_solute = energy_force(self.solute)
        x = xyz[:self.nsolute]
        pos = self.ml.position(10 * (x - x.mean(axis=0)))
        e_ml, f_ml = self.ml.evaluate(pos, self.ml.graph(pos), True)
        e_ml *= KJ_PER_HARTREE
        f = f_full - f_solute
        f[:self.nsolute] += 10*KJ_PER_HARTREE*(f_ml - f_ml.mean(axis=0))
        return e_full-e_solute+e_ml, f, (e_full, e_solute, e_ml)


class ConstrainedStepper:
    def __init__(self, system, dt, threads):
        mechanical = XmlSerializer.deserialize(XmlSerializer.serialize(system))
        for i in reversed(range(mechanical.getNumForces())):
            mechanical.removeForce(i)
        self.dt = dt
        integrator = CustomIntegrator(dt)
        integrator.setConstraintTolerance(TOL)
        integrator.addGlobalVariable("drift", 1.)
        integrator.addPerDofVariable("supplied_force", 0.)
        integrator.addPerDofVariable("unconstrained_x", 0.)
        integrator.addComputePerDof("v", "v+0.5*dt*supplied_force/m")
        integrator.beginIfBlock("drift = 1")
        integrator.addComputePerDof("x", "x+dt*v")
        integrator.addComputePerDof("unconstrained_x", "x")
        integrator.addConstrainPositions()
        integrator.addComputePerDof("v", "v+(x-unconstrained_x)/dt")
        integrator.endBlock()
        integrator.beginIfBlock("drift = 0")
        integrator.addConstrainVelocities()
        integrator.endBlock()
        self.integrator = integrator
        self.context = Context(mechanical, integrator, Platform.getPlatformByName("CPU"), {"Threads": str(threads)})

    def reset(self, xyz, velocity):
        self.context.setPositions(xyz)
        self.context.setVelocities(velocity)
        self.context.setTime(0.)

    def step_half(self, force, drift):
        self.integrator.setPerDofVariableByName("supplied_force", [Vec3(*vec) for vec in force])
        self.integrator.setGlobalVariableByName("drift", float(drift))
        self.integrator.step(1)
        if drift:
            return coordinates(self.context)
        # The two calls implement a single velocity Verlet step.
        self.context.setTime(self.context.getTime() - self.dt*unit.picosecond)
        return self.context.getState(getVelocities=True).getVelocities(asNumpy=True).value_in_unit(VELOCITY)


def audit(potential, xyz, first_oxygen):
    _, f_full, _ = potential.evaluate(xyz, False)
    e_hybrid, f_hybrid, (_, e_solute, _) = potential.evaluate(xyz, True)
    _, f_solute = energy_force(potential.solute)
    n = potential.nsolute
    water_solute_only_max = float(np.max(np.abs(f_solute[n:])))
    water_force_change = float(np.max(np.abs(f_full[n:] - f_hybrid[n:])))
    if max(water_solute_only_max, water_force_change) > 1e-7:
        raise ValueError("The replacement changed the force on water at fixed coordinates")
    # Check one Cartesian motion in the solute plus a whole water translation.
    errors = []
    for label, indices, axis in (("Asn_CB_x", [10], 0), ("water_translation_y", list(range(first_oxygen, first_oxygen+3)), 1)):
        direction = np.zeros_like(xyz)
        direction[indices, axis] = 1.
        h = .0001  # nm
        plus, _, p1 = potential.evaluate(xyz + h*direction, True)
        minus, _, p2 = potential.evaluate(xyz - h*direction, True)
        fd = -(plus-minus)/(2*h)
        analytical = np.sum(f_hybrid*direction)
        errors.append({"coordinate": label, "analytical_force_kj_mol_nm": analytical,
                       "finite_difference_force_kj_mol_nm": fd, "absolute_error_kj_mol_nm": abs(fd-analytical),
                       "solute_MM_energy_change_kj_mol": p1[1]-p2[1]})
        if label.startswith("water") and max(abs(p1[1]-e_solute), abs(p2[1]-e_solute)) > 1e-6:
            raise ValueError("Solute-only PME energy changed when water moved")
        if abs(fd-analytical) > .5 + .002*abs(analytical):
            raise ValueError(f"Hybrid force does not match the energy difference for {label}: {errors[-1]}")
    return {"pme_alpha_grid": potential.pme, "solute_only_max_water_force_kj_mol_nm": water_solute_only_max,
            "max_water_force_change_kj_mol_nm": water_force_change, "initial_hybrid_energy_kj_mol": e_hybrid,
            "finite_difference": errors, "platform": "OpenMM Reference and float64 LiTEN-FF"}


def simulate(potential, stepper, xyz, velocity, mass, torsions, constraints, steps, dt, hybrid, log):
    name = "hybrid" if hybrid else "charmm"
    x, v = xyz.copy(), velocity.copy()
    stepper.reset(x, v)
    e, f, components = potential.evaluate(x, hybrid)
    zero = e + .5*np.sum(mass*v*v)
    a, b = torsions["phi"][1:3]
    c0, c1, clen = constraints
    rows = []
    for step in range(steps+1):
        if step:
            x = stepper.step_half(f, drift=True)
            e, f, components = potential.evaluate(x, hybrid)
            v = stepper.step_half(f, drift=False)
        ke = .5*np.sum(mass*v*v)
        residual = np.max(np.abs(np.linalg.norm(x[c0]-x[c1], axis=1)-clen))
        bond = np.linalg.norm(x[a]-x[b])
        if not np.isfinite(e+ke) or not .10 < bond < .20 or residual > 1e-5:
            raise RuntimeError(f"{name} unstable at {step*dt*1000:g} fs: bond={bond:g} nm, constraint error={residual:g} nm")
        rows.append({"step": step, "time_fs": step*dt*1000, "total_delta_kj_mol": e+ke-zero,
                     "kinetic_kj_mol": ke, "potential_kj_mol": e, "full_charmm_kj_mol": components[0],
                     "removed_solute_charmm_kj_mol": components[1], "liten_kj_mol": components[2],
                     "water_constraint_max_error_nm": residual, "glycosidic_bond_A": 10*bond,
                         "phi_deg": dihedral(x, torsions["phi"]), "asn_chi1_deg": dihedral(x, torsions["asn_chi1"]),
                         "asn_chi2_deg": dihedral(x, torsions["asn_chi2"])})
        if step and (step % 200 == 0 or step == steps):
            print(f"{name} {step}/{steps} steps, ΔH={e+ke-zero:+.4f} kJ/mol", file=log, flush=True)
    return rows


def plot(path, results):
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.8), layout="constrained")
    fig.suptitle("Explicit-water CHARMM and solute LiTEN-FF NVE", fontweight="bold")
    for label, rows, color in zip(("CHARMM + LiTEN-FF", "CHARMM"), results, ("#c85012", "#0072b2")):
        time = [r["time_fs"] for r in rows]
        for ax, field, ylabel in zip(axes.ravel(), ("total_delta_kj_mol", "glycosidic_bond_A", "phi_deg", "asn_chi1_deg"),
                                    ("Total energy change (kJ/mol)", "Asn–GlcNAc bond (Å)", "Glycosidic φ (°)", "Asn χ₁ (°)")):
            ax.plot(time, [r[field] for r in rows], label=label, color=color, lw=.9)
            ax.set(xlabel="Time (fs)", ylabel=ylabel)
            ax.legend(frameon=False, fontsize=8)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source", type=Path, default=SOURCE, help="Serialized state for the existing solvated topology")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu", help="LiTEN-FF device")
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--dt-fs", type=float, choices=(.25, .125), default=.25)
    parser.add_argument("--pme-tolerance", type=float, help="Override the stored PME error tolerance for a control run")
    parser.add_argument("--threads", type=int, default=4, help="Threads per OpenMM CPU context")
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    if os.geteuid() == 0 or min(args.steps,args.threads) < 1:
        parser.error("Run as a regular user and specify positive steps and CPU threads")
    if args.pme_tolerance is not None and not 0 < args.pme_tolerance < 1:
        parser.error("The PME tolerance must be between zero and one")
    dt = args.dt_fs / 1000  # ps
    build = json.loads((BASE / "system" / "build.json").read_text())
    n = build["solute_atoms"]
    topology = PDBFile(str(BASE / "system" / "solvated.pdb")).topology
    atoms = list(topology.atoms())
    elements = [a.element.symbol for a in atoms[:n]]
    if [a.element.symbol for a in atoms[n:n+3]] != ["O","H","H"]:
        raise ValueError("Unexpected solvent ordering")
    system_file = BASE / "system" / "system.xml"
    system = XmlSerializer.deserialize(system_file.read_text())
    nb = next(f for f in system.getForces() if isinstance(f, NonbondedForce))
    if args.pme_tolerance is not None:
        nb.setEwaldErrorTolerance(args.pme_tolerance)
    source = args.source.resolve()
    state_bytes = source.read_bytes()
    state = XmlSerializer.deserialize(state_bytes.decode())
    if state.getPositions(asNumpy=True).shape != (system.getNumParticles(), 3):
        raise ValueError("Starting coordinates do not match the solvated topology")
    keep_water_constraints(system, n)
    system.setDefaultPeriodicBoxVectors(*state.getPeriodicBoxVectors())
    mass = np.array([system.getParticleMass(i).value_in_unit(unit.dalton) for i in range(system.getNumParticles())])[:,None]
    ap, bp, cp = zip(*(system.getConstraintParameters(i) for i in range(system.getNumConstraints())))
    constraints = (np.array(ap), np.array(bp), np.array([r.value_in_unit(LENGTH) for r in cp]))
    torsions = json.loads((BASE / "replicas_5ns" / "analysis" / "summary.json").read_text())["torsions_atom_indices_zero_based"]
    calc = WetPotential(system, elements, state.getPositions(), dt, args.threads, args.device)
    calc.full.applyConstraints(TOL)
    xyz = coordinates(calc.full)
    calc.full.setVelocities(state.getVelocities())
    calc.full.applyVelocityConstraints(TOL)
    velocity = calc.full.getState(getVelocities=True).getVelocities(asNumpy=True).value_in_unit(VELOCITY)
    settings = {"system": str(system_file), "state": str(source), "solute_atoms": n, "waters": build["waters"],
                "water_constraints": len(ap), "solute_constraints": 0, "checkpoint": str(CHECKPOINT),
                "bias_taper_width_A": .2, "mm_platform": "CPU", "ml_device": args.device,
                "pme_tolerance": nb.getEwaldErrorTolerance(),
                "dt_fs": dt*1000, "steps": args.steps, "mode": "NVE, fixed periodic box, OpenMM RATTLE",
                "source_sha256": hashlib.sha256(state_bytes).hexdigest()}
    args.output.mkdir(exist_ok=False)
    (args.output / "settings.json").write_text(json.dumps(settings, indent=2)+"\n")
    reference = WetPotential(system, elements, xyz*LENGTH, dt, args.threads, "cpu", "Reference")
    reference.ml.model.double()
    reference.ml.dtype = torch.float64
    original_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float64)
        check = audit(reference, xyz, n)
        _, f_ref, _ = reference.evaluate(xyz, True)
    finally:
        torch.set_default_dtype(original_dtype)
    del reference
    _, f_wet, _ = calc.evaluate(xyz, True)
    check["production_max_force_diff_from_reference_kj_mol_nm"] = float(np.max(np.abs(f_wet-f_ref)))
    if check["production_max_force_diff_from_reference_kj_mol_nm"] > .15:
        raise ValueError(f"Production CPU PME forces differ from the reference: {check}")
    (args.output / "audit.json").write_text(json.dumps(check, indent=2)+"\n")
    print("Validated fixed-coordinate water forces, PME grid and finite differences", flush=True)
    if args.validate_only:
        return
    stepper = ConstrainedStepper(system, dt, args.threads)
    results, summary = [], []
    for mode in (True, False):
        name = "hybrid" if mode else "charmm"
        with (args.output / f"{name}.log").open("x") as stream:
            data = simulate(calc, stepper, xyz, velocity, mass, torsions, constraints, args.steps, dt, mode, stream)
        write_table(args.output / f"{name}_trace.csv", data)
        results.append(data)
        delta = np.array([r["total_delta_kj_mol"] for r in data])
        bond = [r["glycosidic_bond_A"] for r in data]
        summary.append({"model": name, "duration_fs": args.steps*dt*1000,
                        "initial_kinetic_kj_mol": data[0]["kinetic_kj_mol"], "final_delta_kj_mol": delta[-1],
                        "energy_span_kj_mol": np.ptp(delta), "bond_min_A": min(bond), "bond_max_A": max(bond),
                        "max_water_constraint_error_nm": max(r["water_constraint_max_error_nm"] for r in data)})
        print(f"Completed {name}: {summary[-1]}", flush=True)
    write_table(args.output / "summary.csv", summary)
    plot(args.output / "water_pilot.png", results)


if __name__ == "__main__":
    main()
