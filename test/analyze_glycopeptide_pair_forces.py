"""Compare QM and LiTEN-FF forces on fixed Asn–GlcNAc geometries."""

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from openmm.app import PDBFile

from glycopeptide_baseline.run_md import dihedral
from score_asn_bglcna_pilot import ATOMIC_NUMBERS, HARTREE_TO_KCAL_MOL, score_scan


HERE = Path(__file__).resolve().parent
BASE = HERE / "glycopeptide_baseline"
DEFAULT = HERE / "asn_bglcna_followup" / "parallel_conformer_screen" / "unbiased_20ns" / "pair6_reference_def2-tzvp_forces"


def local_atoms(topology, torsions, natoms):
    chi1 = torsions["asn_chi1"]
    axis_bond = frozenset(chi1[1:3])
    bonds = {frozenset((a.index, b.index)) for a, b in topology.bonds() if max(a.index, b.index) < natoms}
    bonds.remove(axis_bond)
    moving = {chi1[2]}
    while True:
        expanded = moving.union(*(b for b in bonds if b & moving))
        if expanded == moving:
            break
        moving = expanded
    if chi1[1] in moving or chi1[3] not in moving or not set(torsions["phi"][:2]).issubset(moving):
        raise ValueError("The CA–CB cut does not isolate the glycosylated side chain")
    linkage = sorted(set(chi1[1:]) | set(torsions["phi"][1:3]) | {torsions["asn_chi2"][-1]})
    return np.array(sorted(moving)), np.array(linkage)


def chi1_path(xyz, chi1, moving):
    pivot = xyz[chi1[1]]
    axis = xyz[chi1[2]] - pivot
    axis /= np.linalg.norm(axis)
    tangent = np.zeros_like(xyz)
    tangent[moving] = np.cross(axis, xyz[moving] - pivot)
    step = 1e-4
    displaced = xyz + step * tangent
    delta = (dihedral(displaced, chi1) - dihedral(xyz, chi1) + 180) % 360 - 180
    if not np.isclose(np.deg2rad(delta) / step, 1., atol=1e-5):
        raise ValueError("The path is not a positive χ₁ rotation")
    return tangent


def write_table(path, rows):
    with path.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    from calculate_glycopeptide_pair_reference import read_pair

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=DEFAULT)
    args = parser.parse_args()
    run = args.run
    cfg = json.loads((run / "settings.json").read_text())
    old = run.with_name(run.name.removesuffix("_forces"))
    previous = json.loads((old / "settings.json").read_text())
    for key in ("frames", "source_sha256", "method"):
        if cfg[key] != previous[key]:
            raise ValueError(f"The force run changed the reference {key}")
    source = Path(cfg["source_xyz"])
    if hashlib.sha256(source.read_bytes()).hexdigest() != cfg["source_sha256"]:
        raise ValueError("Input coordinates changed")
    names = cfg["frames"]
    frames = read_pair(source, names)
    topology = PDBFile(str(BASE / "system" / "solvated.pdb")).topology
    torsions = json.loads((BASE / "replicas_5ns" / "analysis" / "summary.json").read_text())["torsions_atom_indices_zero_based"]
    atoms = list(topology.atoms())[:len(frames[names[0]])]
    elements = [atom.element.symbol for atom in atoms]
    moving, linkage = local_atoms(topology, torsions, len(atoms))
    z = torch.tensor([ATOMIC_NUMBERS[element] for element in elements], dtype=torch.long)
    coords = {name: np.array([p for _, p in frame]) for name, frame in frames.items()}
    tensors = {name: torch.tensor(xyz, dtype=torch.float32) for name, xyz in coords.items()}
    checkpoints = {"pretrained": HERE.parent / "checkpoints" / "LiTEN_SPICE.model",
                   "pair_relative": HERE / "qcell_pair_relative" / "best.pt"}
    sys.path.insert(0, str(HERE.parent))
    torch.set_num_threads(2)
    scores = {name: score_scan(path, z, tensors, torch.device("cpu"), with_forces=True) for name, path in checkpoints.items()}

    results, details = [], []
    for name, xyz in coords.items():
        selection = frames[name]
        current = json.loads((run / f"{name}.json").read_text())
        prior = json.loads((old / f"{name}.json").read_text())
        if abs(current["total_hartree"] - prior["total_hartree"]) * HARTREE_TO_KCAL_MOL > 0.005:
            raise ValueError(f"The recomputed electronic energy differs for {name}")
        with np.load(run / f"{name}_forces.npz", allow_pickle=False) as ref:
            pbe0, d3, total = (ref[f"{n}_kcal_mol_A"] for n in ("pbe0", "d3bj", "total"))
            if (list(ref["elements"]) != elements or [s for s, _ in selection] != elements
                    or not np.array_equal(ref["coordinates_A"], xyz)):
                raise ValueError(f"Atom order or coordinates do not match for {name}")
        if total.shape != xyz.shape or not np.isfinite(total).all() or not np.allclose(total, pbe0 + d3, atol=1e-12):
            raise ValueError(f"Invalid force reference for {name}")
        tangent = chi1_path(xyz, torsions["asn_chi1"], moving)
        ref_torque = np.sum(total * tangent)
        forces = {model: values[name][1] * HARTREE_TO_KCAL_MOL for model, values in scores.items()}
        for model, force in forces.items():
            error = force - total
            torque = np.sum(force * tangent)
            results.append({"frame": name, "model": model, "force_component_mae_kcal_mol_A": np.abs(error).mean(),
                            "linkage_force_component_mae_kcal_mol_A": np.abs(error[linkage]).mean(),
                            "chi1_distal_force_component_mae_kcal_mol_A": np.abs(error[moving]).mean(),
                            "qm_chi1_torque_kcal_mol_rad": ref_torque,
                            "qm_d3bj_chi1_torque_kcal_mol_rad": np.sum(d3 * tangent),
                            "model_chi1_torque_kcal_mol_rad": torque,
                            "abs_chi1_torque_error_kcal_mol_rad": abs(torque - ref_torque),
                            "qm_net_force_kcal_mol_A": np.linalg.norm(total.sum(axis=0)),
                            "model_net_force_kcal_mol_A": np.linalg.norm(force.sum(axis=0))})
        for i, atom in enumerate(atoms):
            row = {"frame": name, "index_zero_based": i, "residue": atom.residue.name, "atom": atom.name,
                   "linkage_atom": i in linkage, "moves_with_chi1": i in moving}
            for label, value in {"qm": total, "qm_d3bj": d3, **forces}.items():
                row.update({f"{label}_{axis}_kcal_mol_A": component for axis, component in zip("xyz", value[i])})
            details.append(row)

    output = run / "analysis"
    output.mkdir(exist_ok=False)
    write_table(output / "force_summary.csv", results)
    write_table(output / "atom_forces.csv", details)
    print(f"Validated coordinates, forces and χ₁ rotation direction for {len(frames)} structures. Wrote {output}")


if __name__ == "__main__":
    main()
