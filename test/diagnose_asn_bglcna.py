"""Diagnose the Asn–βGlcNAc QCell validation group on its labeled geometries."""

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import h5py
import numpy as np
import torch
from rdkit import Chem
from rdkit.Chem import rdDetermineBonds, rdMolTransforms
from scipy.stats import spearmanr
from torch_geometric.loader import DataLoader

from qcell_liten_adapter import QCellLiTENDataset, read_record
from score_asn_bglcna_pilot import HARTREE_TO_KCAL_MOL


HERE = Path(__file__).resolve().parent
DEFAULT_DATA = Path.home() / "github/LiTEN/test/qcell_sugars.h5"
PHI = (34, 27, 6, 5)
PSI = (27, 6, 5, 4)
MODELS = {
    "pretrained": HERE.parent / "checkpoints/LiTEN_SPICE.model",
    "pair_control": HERE / "qcell_pair_control/best.pt",
    "pair_relative": HERE / "qcell_pair_relative/best.pt",
}


def infer_molecule(xyz):
    molecule = Chem.MolFromXYZBlock(xyz)
    if molecule is None:
        raise ValueError("Could not parse XYZ")
    rdDetermineBonds.DetermineBonds(molecule, charge=0)
    return molecule


def template_molecule():
    lines = (HERE / "asn_bglcna_pilot.xyz").read_text().splitlines()
    return infer_molecule("\n".join(lines[:int(lines[0]) + 2]) + "\n")


def match_record(record, template):
    periodic_table = Chem.GetPeriodicTable()
    atoms = [f"{periodic_table.GetElementSymbol(int(z))} {x:.12f} {y:.12f} {w:.12f}"
             for z, (x, y, w) in zip(record["z"], record["pos"])]
    xyz = "\n".join([str(len(atoms)), record["qcell_id"], *atoms]) + "\n"
    molecule = infer_molecule(xyz)
    mapping = molecule.GetSubstructMatch(template, useChirality=True)
    if len(mapping) != template.GetNumAtoms() or len(mapping) != molecule.GetNumAtoms():
        raise ValueError(f"{record['qcell_id']}: cannot map to the pilot stereochemistry")
    return molecule, mapping


def mapped_dihedral(molecule, mapping, indices):
    return rdMolTransforms.GetDihedralDeg(molecule.GetConformer(), *[mapping[i] for i in indices])


def angular_distance(angle, center):
    return np.abs((angle - center + 180) % 360 - 180)


def load_model(checkpoint, device):
    saved = torch.load(checkpoint, map_location=device, weights_only=False)
    model = saved["model"] if isinstance(saved, dict) else saved
    if not isinstance(model, torch.nn.Module):
        raise TypeError(f"Expected a complete LiTEN-FF model in {checkpoint}")
    return model.to(device).eval().requires_grad_(False)


def predict_qcell(data, keys, checkpoint, device):
    model = load_model(checkpoint, device)
    dtype = next(model.parameters()).dtype
    dataset = QCellLiTENDataset(data, keys=keys, cutoff=float(model.cutoff))
    loader = DataLoader(dataset, batch_size=4, shuffle=False, num_workers=0)
    predictions = {}
    for batch in loader:
        batch = batch.to(device)
        batch.pos = batch.pos.to(dtype).detach().requires_grad_(True)
        energy = model(z=batch.z, pos=batch.pos, batch=batch.batch, edge_index=batch.edge_index,
                       n_graph=batch.num_graphs, shift=batch.shifts.to(dtype))
        force = -torch.autograd.grad(energy.sum(), batch.pos)[0]
        if not (torch.isfinite(energy).all() and torch.isfinite(force).all()):
            raise RuntimeError(f"Non-finite prediction from {checkpoint}")
        force_mae = (force - batch.dy.to(dtype)).abs().detach().cpu().numpy()
        bounds = batch.ptr.tolist()
        for i, key in enumerate(batch.qcell_id):
            predictions[key] = (energy[i].item(), float(force_mae[bounds[i]:bounds[i + 1]].mean()))
    if set(predictions) != set(keys):
        raise RuntimeError(f"Incomplete predictions from {checkpoint}")
    return predictions


def summarize(rows):
    ref = np.array([row["qcell_relative_kcal_mol"] for row in rows])
    phi = np.array([row["phi_deg"] for row in rows])
    psi = np.array([row["psi_deg"] for row in rows])
    subsets = {"all": np.ones(len(rows), dtype=bool)}
    for threshold in (1, 3, 5, 10):
        subsets[f"within_{threshold}_kcal_of_qcell_minimum"] = ref <= threshold
    for angle in (-120, -90, -60):
        window = angular_distance(phi, angle) < 15
        subsets[f"phi_{angle}_within_15_deg"] = window
        subsets[f"phi_{angle}_within_15_deg_abs_psi_le_20"] = window & (angular_distance(psi, 0) <= 20)
    output = {"qcell_minimum_record": rows[int(ref.argmin())]["record_id"], "subsets": {}}
    for label, keep in subsets.items():
        count = int(keep.sum())
        result = {"conformations": count}
        output["subsets"][label] = result
        if not count:
            continue
        result["psi_range_deg"] = [float(psi[keep].min()), float(psi[keep].max())]
        for model in MODELS:
            predicted = np.array([row[f"{model}_relative_kcal_mol"] for row in rows])[keep]
            centered = np.array([row[f"{model}_centered_error_kcal_mol"] for row in rows])[keep]
            error = predicted - ref[keep]
            rho = spearmanr(ref[keep], predicted).statistic if count > 1 else math.nan
            result[model] = {
                "group_centered_energy_mae_kcal_mol": float(np.abs(centered).mean()),
                "qcell_minimum_anchored_energy_mae_kcal_mol": float(np.abs(error).mean()),
                "qcell_minimum_anchored_mean_signed_error_kcal_mol": float(error.mean()),
                "spearman_rho": float(rho) if math.isfinite(rho) else None,
                "qcell_energy_above_subset_min_of_model_pick_kcal_mol":
                    float(ref[keep][predicted.argmin()] - ref[keep].min()),
                "force_component_mae_kcal_mol_A": float(np.mean([
                    row[f"{model}_force_mae_kcal_mol_A"] for row, include in zip(rows, keep) if include
                ])),
            }
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output", type=Path, default=HERE / "asn_bglcna_followup")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    sys.path.insert(0, str(HERE.parent))
    template = template_molecule()
    smiles = Chem.MolToSmiles(Chem.RemoveHs(template))
    split = json.loads((HERE / "qcell_split.json").read_text())
    group = {key for key, identity in split["molecule_id_by_record"].items() if identity == smiles}
    if not group or not group.issubset(split["val"]):
        raise ValueError("The target molecular group is not entirely in the validation split")
    for run in ("qcell_pair_control", "qcell_pair_relative"):
        training_split = json.loads((HERE / run / "split.json").read_text())
        if training_split != split:
            raise ValueError(f"{run} used a different data split")
    keys = sorted(group)
    args.output.mkdir(parents=True, exist_ok=True)
    csv_path = args.output / "qcell_diagnostic.csv"
    summary_path = args.output / "qcell_diagnostic_summary.json"
    if csv_path.exists() or summary_path.exists():
        parser.error("Diagnostic output already exists")

    rows = []
    with h5py.File(args.data, "r") as handle:
        for key in keys:
            record = read_record(handle[key])
            molecule, mapping = match_record(record, template)
            rows.append({"record_id": key, "phi_deg": mapped_dihedral(molecule, mapping, PHI),
                         "psi_deg": mapped_dihedral(molecule, mapping, PSI),
                         "qcell_hartree": record["y"]})
    ref = np.array([row["qcell_hartree"] for row in rows])
    minimum = ref.argmin()
    for row, relative in zip(rows, (ref - ref[minimum]) * HARTREE_TO_KCAL_MOL):
        row["qcell_relative_kcal_mol"] = float(relative)

    for name, checkpoint in MODELS.items():
        print(f"Scoring {len(keys)} structures with {name}", flush=True)
        predictions = predict_qcell(args.data, keys, checkpoint, device)
        energy = np.array([predictions[key][0] for key in keys])
        offset = (energy - ref).mean()
        for i, row in enumerate(rows):
            row[f"{name}_hartree"] = energy[i]
            row[f"{name}_relative_kcal_mol"] = (energy[i] - energy[minimum]) * HARTREE_TO_KCAL_MOL
            row[f"{name}_centered_error_kcal_mol"] = (energy[i] - ref[i] - offset) * HARTREE_TO_KCAL_MOL
            row[f"{name}_force_mae_kcal_mol_A"] = predictions[keys[i]][1] * HARTREE_TO_KCAL_MOL

    summary = summarize(rows)
    summary.update({"molecule_smiles": smiles, "split": "val", "data": str(args.data),
                    "phi_pilot_atoms_1based": [i + 1 for i in PHI],
                    "psi_pilot_atoms_1based": [i + 1 for i in PSI]})
    with csv_path.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with summary_path.open("x", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, allow_nan=False)
        handle.write("\n")
    print(f"Saved {csv_path} and {summary_path}", flush=True)


if __name__ == "__main__":
    main()
