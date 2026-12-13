"""Make matched, backbone-constrained χ₂ scans for two full glycopeptide structures."""

import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from geometric.molecule import Molecule
from geometric.optimize import run_optimizer
import numpy as np
from openmm.app import CharmmPsfFile

from relax_asn_bglcna_scan import XTB, write_xyz


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "chi2_20ps_reference"))
from compare_chi2 import (ATOMIC_NUMBERS, BASE, HARTREE_TO_KCAL_MOL, N_SOLUTE, TRAJECTORY, WORKSPACE,
                          dihedral, local_atoms, score_models, snapshot, torsion_indices,
                          write_scored_inputs, write_table)


ANGLES = (0, 30, 60, 85)
SEEDS = {13: ("hybrid", 17.07), 14: ("charmm", 12.23)}
ANCHORS = ("phi", "psi", "asn_chi1")
GAP = "chi2 85 degrees minus 0 degrees on the same frozen backbone"
BACKBONE = {"CAY", "CY", "OY", "N", "CA", "C", "O", "NT", "CAT"}


def angle_error(observed, target):
    return abs((observed - target + 180) % 360 - 180)


def rotate_chi2(xyz, torsion, moving, target):
    pivot = xyz[torsion[1]]
    axis = xyz[torsion[2]] - pivot
    axis /= np.linalg.norm(axis)
    offset = xyz[moving] - pivot
    parallel = np.outer(offset @ axis, axis)
    perpendicular = offset - parallel
    rotation = np.deg2rad((target - dihedral(xyz, torsion) + 180) % 360 - 180)
    result = xyz.copy()
    result[moving] = (pivot + parallel + perpendicular * np.cos(rotation)
                      + np.cross(axis, perpendicular) * np.sin(rotation))
    if angle_error(dihedral(result, torsion), target) > 1e-6:
        raise ValueError(f"Initial rotation did not reach target χ₂={target}")
    return result


def optimize(start, frozen, targets, torsions, symbols, numbers, work):
    xyz_file = work / "start.xyz"
    with xyz_file.open("x") as handle:
        write_xyz(handle, symbols, start, "Neutral, closed-shell full glycopeptide")
    constraints = work / "constraints.txt"
    lines = ["$freeze", "xyz " + ",".join(str(i + 1) for i in frozen), "$set"]
    for angle, target in targets.items():
        atoms = " ".join(str(i + 1) for i in torsions[angle])
        lines.append(f"dihedral {atoms} {target:.10f}")
    constraints.write_text("\n".join(lines + ["$end", ""]))
    result = run_optimizer(input=str(xyz_file), constraints=str(constraints),
                           customengine=XTB(Molecule(str(xyz_file)), numbers),
                           prefix=str(work / "opt"), enforce=.1, maxiter=240)
    return np.round(result.xyzs[-1], 9), float(result.qm_energies[-1]), len(result.xyzs)


def main():
    if os.geteuid() == 0:
        raise ValueError("Use a regular account")
    topology = CharmmPsfFile(str(BASE / "system/solute.psf")).topology
    atoms = list(topology.atoms())
    elements = [atom.element.symbol for atom in atoms]
    numbers = np.array([ATOMIC_NUMBERS[element] for element in elements])
    if numbers.shape != (N_SOLUTE,):
        raise ValueError("Unexpected glycopeptide topology")
    frozen = np.array([a.index for a in atoms if a.residue.name in {"ASN", "ALA", "THR"} and a.name in BACKBONE])
    bonds = np.array([(a.index, b.index) for a, b in topology.bonds()])
    torsions = torsion_indices()
    chi2 = torsions["asn_chi2"]
    moving, _ = local_atoms(topology, dict(torsions, asn_chi1=chi2), N_SOLUTE)
    if np.intersect1d(frozen, moving).size:
        raise ValueError("χ₂ rotation moves a frozen backbone atom")
    cfg = json.loads((TRAJECTORY / "settings.json").read_text())
    coordinates, packed, rows = {}, {}, []
    with TemporaryDirectory(prefix="liten_chi2_relax_", dir="/tmp") as scratch:
        for pair, (model, time) in SEEDS.items():
            box_xyz, block, index, _ = snapshot(model, time, cfg)
            seed = box_xyz[:N_SOLUTE] * 10
            anchors = {name: dihedral(seed, torsions[name]) for name in ANCHORS}
            seed_bonds = np.linalg.norm(seed[bonds[:, 0]] - seed[bonds[:, 1]], axis=1)
            order = sorted(ANGLES, key=lambda angle: angle_error(dihedral(seed, chi2), angle))
            previous = seed
            for angle in order:
                frame_name = f"pair{pair}_{ {0:'lower',85:'higher'}.get(angle, f'chi2_{angle:03d}') }"
                work = Path(scratch) / frame_name
                work.mkdir()
                start = rotate_chi2(previous, chi2, moving, angle)
                start[frozen] = seed[frozen]
                targets = {**anchors, "asn_chi2": angle}
                xyz, energy, steps = optimize(start, frozen, targets, torsions, elements, numbers, work)
                measured = {name: dihedral(xyz, idx) for name, idx in torsions.items()}
                errors = {name: angle_error(measured[name], target) for name, target in targets.items()}
                displacement = np.linalg.norm(xyz[frozen] - seed[frozen], axis=1).max()
                bond_deviation = np.abs(np.linalg.norm(xyz[bonds[:, 0]] - xyz[bonds[:, 1]], axis=1) - seed_bonds).max()
                if not np.isfinite(energy) or not np.isfinite(xyz).all():
                    raise ValueError(f"Invalid GFN2-xTB result for {frame_name}")
                if max(errors.values()) > .10 or displacement > .002:
                    raise ValueError(f"Constraints not satisfied for {frame_name}: {errors}, backbone shift {displacement:.4g} Å")
                if bond_deviation > .35:
                    raise ValueError(f"Unexpected covalent geometry change for {frame_name}: {bond_deviation:.3f} Å")
                coordinates[frame_name] = xyz
                waterbox = box_xyz.copy()
                waterbox[:N_SOLUTE] = xyz / 10
                packed[frame_name] = waterbox
                rows.append({"pair": pair, "frame_id": frame_name, "target_chi2_deg": angle,
                             "seed_model": model, "seed_time_ps": time,
                             "seed_block": str(block.relative_to(WORKSPACE)), "seed_frame_index": index,
                             "xtb_energy_hartree": energy, "optimization_frames": steps,
                             "max_backbone_displacement_A": displacement,
                             "max_bond_change_from_seed_A": bond_deviation,
                             **{f"{k}_deg": v for k,v in measured.items()},
                             **{f"{k}_error_deg": v for k,v in errors.items()}})
                previous = xyz
                print(f"Validated {frame_name} χ₂={measured['asn_chi2']:.3f}°, "
                      f"backbone shift {displacement:.4g} Å, {steps} optimizer frames", flush=True)

    rows.sort(key=lambda row: (row["pair"], row["target_chi2_deg"]))
    coordinates = {row["frame_id"]: coordinates[row["frame_id"]] for row in rows}
    packed = {name: packed[name] for name in coordinates}
    predictions = score_models(coordinates, packed, elements, cfg["bias_taper_width_A"])
    write_scored_inputs(HERE, SEEDS, coordinates, elements, predictions)
    write_table(HERE / "relaxed_scan_geometries.csv", rows)
    (HERE / "scan_protocol.json").write_text(json.dumps({
        "method": "GFN2-xTB constrained optimization",
        "dft_reference": "PBE0-D3(BJ)/def2-TZVP, gas phase, fixed geometry",
        "delta_definition": GAP,
        "frozen_backbone_atoms_zero_based": frozen.tolist(),
        "fixed_dihedrals": list(ANCHORS),
        "targets_chi2_deg": ANGLES,
        "dft_endpoint_angles_deg": [0, 85],
    }, indent=2) + "\n")
    charmm, pretrained, fine_tuned = predictions
    preview = []
    for row in rows:
        pair, name = row["pair"], row["frame_id"]
        lower = f"pair{pair}_lower"
        e_xtb0 = next(r["xtb_energy_hartree"] for r in rows if r["frame_id"] == lower)
        preview.append({"pair": pair, "frame_id": name, "chi2_deg": row["asn_chi2_deg"],
                        "xtb_relative_kcal_mol": (row["xtb_energy_hartree"] - e_xtb0) * HARTREE_TO_KCAL_MOL,
                        "charmm_relative_kcal_mol": charmm[name][0] - charmm[lower][0],
                        "pretrained_smoothed_relative_kcal_mol": (pretrained[name][0] - pretrained[lower][0]) * HARTREE_TO_KCAL_MOL,
                        "qcell_fine_tuned_relative_kcal_mol": (fine_tuned[name][0] - fine_tuned[lower][0]) * HARTREE_TO_KCAL_MOL})
    write_table(HERE / "scan_model_preview.csv", preview)


if __name__ == "__main__":
    main()
