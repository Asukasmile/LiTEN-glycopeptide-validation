"""Compare the two χ₂ branches sampled by the third explicit-water start."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from openmm import Context, NonbondedForce, Platform, VerletIntegrator, XmlSerializer, unit
from openmm.app import CharmmPsfFile
import torch

from analyze_glycopeptide_pair_forces import chi1_path as torsion_path, local_atoms, write_table
from calculate_glycopeptide_pair_reference import read_pair
from glycopeptide_baseline.run_md import dihedral
from run_liten_nve_pilot import Potential
from run_liten_water_pilot import keep_water_constraints, solute_only
from score_asn_bglcna_pilot import ATOMIC_NUMBERS, HARTREE_TO_KCAL_MOL, score_scan


HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[2]
BASE = WORKSPACE / "glycopeptide_baseline"
TRAJECTORY = BASE / "liten_water_nvt_20ps_gauche_repeats/gauche_03"
PAIRS = {11: (17.07, 13.89), 12: (15.73, 12.23)}
ANCHORS = ("phi", "psi", "asn_chi1", "asn_backbone_phi", "asn_backbone_psi")
GAP = "higher chi2 (CHARMM snapshot) minus lower chi2 (hybrid snapshot)"
MODELS = ("charmm_gas", "pretrained_smoothed", "pair_relative")
N_SOLUTE = 77


def snapshot(model, time_ps, config):
    step = round(time_ps / config["dt_ps"])
    chunk = config["checkpoint_steps"]
    start = ((step - 1) // chunk) * chunk
    block = TRAJECTORY / model / f"block_{start:05d}_{start + chunk:05d}"
    with np.load(block / "positions.npz", allow_pickle=False) as data:
        index, = np.flatnonzero(np.isclose(data["time_ps"], time_ps, rtol=0, atol=1e-8))
        positions = data["coordinates_nm"][index].astype(float)
    with (block / "trace.csv").open() as f:
        row, = [r for r in csv.DictReader(f) if int(r["step"]) == step]
    if not np.isfinite(positions).all() or positions.shape != (1877, 3):
        raise ValueError(f"Invalid coordinates in {block}")
    return positions, block, index, row


def charmm_gas_context():
    original = XmlSerializer.deserialize((BASE / "system/system.xml").read_text())
    keep_water_constraints(original, N_SOLUTE)
    system = solute_only(original, N_SOLUTE)
    force = next(f for f in system.getForces() if isinstance(f, NonbondedForce))
    force.setNonbondedMethod(NonbondedForce.NoCutoff)
    force.setUseSwitchingFunction(False)
    integrator = VerletIntegrator(.00025)
    context = Context(system, integrator, Platform.getPlatformByName("Reference"))
    return system, integrator, context


def charmm_energy_force(context, positions_nm):
    context.setPositions(positions_nm * unit.nanometer)
    state = context.getState(getEnergy=True, getForces=True)
    energy = state.getPotentialEnergy().value_in_unit(unit.kilocalorie_per_mole)
    forces = state.getForces(asNumpy=True).value_in_unit(unit.kilocalorie_per_mole / unit.angstrom)
    if not np.isfinite(energy) or not np.isfinite(forces).all() or np.max(np.abs(forces[N_SOLUTE:])) > 1e-9:
        raise ValueError("Invalid isolated glycopeptide energy or nonzero force on a dummy water")
    return energy, forces[:N_SOLUTE].copy()


def frame_names(pair):
    return f"pair{pair}_lower", f"pair{pair}_higher"


def torsion_indices():
    return json.loads((BASE / "replicas_20ns/analysis/summary.json").read_text())["torsions_atom_indices_zero_based"]


def prepare():
    config = json.loads((TRAJECTORY / "settings.json").read_text())
    torsions = torsion_indices()
    topology = CharmmPsfFile(str(BASE / "system/solute.psf")).topology
    elements = [atom.element.symbol for atom in topology.atoms()]
    if len(elements) != N_SOLUTE:
        raise ValueError("Unexpected solute topology")
    coordinates, packed, geometry_rows = {}, {}, []
    for pair, times in PAIRS.items():
        angle_rows = []
        for name, model, time in zip(frame_names(pair), ("hybrid", "charmm"), times):
            xyz, block, offset, trace = snapshot(model, time, config)
            coords = np.round(xyz[:N_SOLUTE] * 10, 9)
            angles = {key: dihedral(coords, torsions[key]) for key in (*ANCHORS, "asn_chi2")}
            for key in ("phi", "asn_chi1", "asn_chi2"):
                gap = (angles[key] - float(trace[key + "_deg"]) + 180) % 360 - 180
                if abs(gap) > .01:
                    raise ValueError(f"{key} differs from the trace for {name}")
            coordinates[name] = coords
            xyz[:N_SOLUTE] = coords / 10
            packed[name] = xyz
            angle_rows.append(angles)
            geometry_rows.append({"pair": pair, "frame_id": name, "trajectory_model": model,
                                  "time_ps": time, "source_positions": str((block / "positions.npz").relative_to(WORKSPACE)),
                                  "frame_index_zero_based": offset,
                                  **{f"{k}_deg": v for k, v in angles.items()}})
        lower, higher = angle_rows
        if abs(lower["asn_chi2"]) > 20 or not 70 <= higher["asn_chi2"] <= 105:
            raise ValueError(f"Pair {pair} does not span the two intended χ₂ branches")
        for angle, limit in zip(ANCHORS, (5, 8, 10, 12, 12)):
            if abs((higher[angle] - lower[angle] + 180) % 360 - 180) > limit:
                raise ValueError(f"Pair {pair} has excessive mismatch in {angle}")

    predictions = score_models(coordinates, packed, elements, config["bias_taper_width_A"])
    write_scored_inputs(HERE, PAIRS, coordinates, elements, predictions)
    write_table(HERE / "selected_frames.csv", geometry_rows)


def score_models(coordinates, packed, elements, taper_width):
    system, integrator, context = charmm_gas_context()
    charmm = {name: charmm_energy_force(context, xyz) for name, xyz in packed.items()}
    shifted = next(iter(packed.values())).copy()
    shifted[N_SOLUTE:] += np.array([.31, -.17, .28])
    check_energy, check_force = charmm_energy_force(context, shifted)
    original_energy, original_force = next(iter(charmm.values()))
    if abs(check_energy - original_energy) > 1e-8 or not np.allclose(check_force, original_force, atol=1e-9, rtol=0):
        raise ValueError("The isolated CHARMM result depends on dummy-water positions")
    del context, integrator, system

    pretrained = Potential(elements, taper_width=taper_width, device="cpu")
    pre = {}
    for name, xyz in coordinates.items():
        position = pretrained.position(xyz)
        pre[name] = pretrained.evaluate(position, pretrained.graph(position), with_forces=True)
    z = torch.tensor([ATOMIC_NUMBERS[element] for element in elements], dtype=torch.long)
    tensors = {name: torch.tensor(xyz, dtype=torch.float32) for name, xyz in coordinates.items()}
    adapted = score_scan(WORKSPACE / "qcell_pair_relative/best.pt", z, tensors, torch.device("cpu"), with_forces=True)
    return charmm, pre, adapted


def write_scored_inputs(screen, pairs, coordinates, elements, predictions):
    charmm, pre, adapted = predictions
    xyz_file = screen / "glycopeptide_qm_candidates.xyz"
    with xyz_file.open("x") as f:
        for name, positions in coordinates.items():
            f.write(f"{N_SOLUTE}\n{name} charge=0 multiplicity=1 units=angstrom\n")
            for element, (x, y, z_coord) in zip(elements, positions):
                f.write(f"{element:2s} {x:17.9f} {y:17.9f} {z_coord:17.9f}\n")
    scores = []
    for pair in pairs:
        lower, higher = frame_names(pair)
        row = {"pair": pair, "lower_frame": lower, "higher_frame": higher}
        for model, values in (("pretrained", pre), ("pair_relative", adapted)):
            row[f"{model}_lower_hartree"], row[f"{model}_higher_hartree"] = values[lower][0], values[higher][0]
            row[f"{model}_delta_higher_minus_lower_kcal_mol"] = (values[higher][0] - values[lower][0]) * HARTREE_TO_KCAL_MOL
        scores.append(row)
    write_table(screen / "glycopeptide_liten_scores.csv", scores)
    with (screen / "model_predictions.npz").open("xb") as f:
        np.savez(f, names=list(coordinates), elements=elements, xyz_sha256=hashlib.sha256(xyz_file.read_bytes()).hexdigest(),
                 charmm_gas_energies=[p[0] for p in charmm.values()],
                 charmm_gas_forces=[p[1] for p in charmm.values()],
                 pretrained_smoothed_energies=[pre[n][0] * HARTREE_TO_KCAL_MOL for n in coordinates],
                 pretrained_smoothed_forces=[pre[n][1] * HARTREE_TO_KCAL_MOL for n in coordinates],
                 pair_relative_energies=[adapted[n][0] * HARTREE_TO_KCAL_MOL for n in coordinates],
                 pair_relative_forces=[adapted[n][1] * HARTREE_TO_KCAL_MOL for n in coordinates])
    for pair in pairs:
        a, b = frame_names(pair)
        print(f"Pair {pair} higher-minus-lower χ₂ model gaps (kcal/mol): "
              f"CHARMM {charmm[b][0]-charmm[a][0]:+.3f}, "
              f"smoothed pretrained {(pre[b][0]-pre[a][0])*HARTREE_TO_KCAL_MOL:+.3f}, "
              f"QCell fine-tuned {(adapted[b][0]-adapted[a][0])*HARTREE_TO_KCAL_MOL:+.3f}", flush=True)


def analyze(pair, screen=HERE, gap_definition=GAP):
    directory = screen / f"pair{pair}_reference_def2-tzvp_forces"
    cfg = json.loads((directory / "settings.json").read_text())
    names = frame_names(pair)
    if tuple(cfg["frames"]) != names or cfg.get("delta_definition") != gap_definition:
        raise ValueError("Unexpected DFT conformer definition")
    xyz_file = screen / "glycopeptide_qm_candidates.xyz"
    frames = read_pair(xyz_file, names)
    checksum = hashlib.sha256(xyz_file.read_bytes()).hexdigest()
    topology = CharmmPsfFile(str(BASE / "system/solute.psf")).topology
    torsions = torsion_indices()
    chi2 = torsions["asn_chi2"]
    moving, _ = local_atoms(topology, dict(torsions, asn_chi1=chi2), N_SOLUTE)
    # Use the same linkage atom set used by the previously reported χ₁ comparisons.
    _, linkage = local_atoms(topology, torsions, N_SOLUTE)
    gap_rows, force_rows = [], []
    with np.load(screen / "model_predictions.npz", allow_pickle=False) as models:
        if checksum != cfg["source_sha256"] or checksum != str(models["xyz_sha256"]):
            raise ValueError("Model predictions and DFT must refer to the same coordinates")
        indices = [list(models["names"]).index(name) for name in names]
        qm_energies = [json.loads((directory / f"{n}.json").read_text())["total_hartree"] for n in names]
        ref_gap = (qm_energies[1] - qm_energies[0]) * HARTREE_TO_KCAL_MOL
        for model in MODELS:
            energies = models[f"{model}_energies"][indices]
            gap = energies[1] - energies[0]
            gap_rows.append({"pair": pair, "delta_definition": gap_definition, "model": model,
                             "dft_gap_kcal_mol": ref_gap, "model_gap_kcal_mol": gap,
                             "signed_error_kcal_mol": gap-ref_gap,
                             "absolute_error_kcal_mol": abs(gap-ref_gap),
                             "ordering_agrees": np.sign(gap) == np.sign(ref_gap)})
        for name, index in zip(names, indices):
            elements, xyz = zip(*frames[name])
            coords = np.array(xyz)
            with np.load(directory / f"{name}_forces.npz", allow_pickle=False) as data:
                qm = data["total_kcal_mol_A"]
                if (tuple(data["elements"]) != elements or tuple(models["elements"]) != elements
                        or not np.array_equal(data["coordinates_A"], coords)
                        or qm.shape != coords.shape or not np.isfinite(qm).all()
                        or not np.allclose(qm, data["pbe0_kcal_mol_A"] + data["d3bj_kcal_mol_A"], atol=1e-12)):
                    raise ValueError(f"Invalid DFT force file for {name}")
            tangent = torsion_path(coords, chi2, moving)
            qm_torque = float(np.sum(qm * tangent))
            for model in MODELS:
                prediction = models[f"{model}_forces"][index]
                err = np.abs(prediction - qm)
                torque = float(np.sum(prediction * tangent))
                force_rows.append({"pair": pair, "frame": name, "model": model,
                                   "chi2_deg": dihedral(coords, chi2),
                                   "force_component_mae_kcal_mol_A": err.mean(),
                                   "linkage_force_component_mae_kcal_mol_A": err[linkage].mean(),
                                   "dft_chi2_torque_kcal_mol_rad": qm_torque,
                                   "model_chi2_torque_kcal_mol_rad": torque,
                                   "abs_chi2_torque_error_kcal_mol_rad": abs(torque-qm_torque)})
    write_table(directory / "three_model_energy_gaps.csv", gap_rows)
    write_table(directory / "chi2_force_comparison.csv", force_rows)
    for r in gap_rows:
        print(f"Pair {pair} {r['model']}: DFT {ref_gap:+.3f}, model {r['model_gap_kcal_mol']:+.3f} kcal/mol", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analyze-pair", type=int)
    parser.add_argument("--screen", type=Path, default=HERE)
    parser.add_argument("--delta-definition", default=GAP)
    args = parser.parse_args()
    if args.analyze_pair is None:
        prepare()
    else:
        analyze(args.analyze_pair, args.screen, args.delta_definition)
