"""Select new low-gap glycopeptide pairs from the unrestrained CHARMM replicas."""

import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import sys

from mdtraj.formats import DCDTrajectoryFile
import numpy as np
from openmm.app import PDBFile
import torch

from glycopeptide_baseline.run_md import dihedral
from score_asn_bglcna_pilot import ATOMIC_NUMBERS, HARTREE_TO_KCAL_MOL, score_scan


HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[2]
BASE = WORKSPACE / "glycopeptide_baseline"
REPLICAS = BASE / "replicas_20ns"
OLD = HERE.parent / "unbiased_20ns"
MATCH = {"phi": 5, "psi": 8, "asn_chi2": 10, "asn_backbone_phi": 12, "asn_backbone_psi": 12}
ANGLES = ("phi", "psi", "asn_chi1", "asn_chi2", "asn_backbone_phi", "asn_backbone_psi")
CHECKPOINTS = {
    "pretrained": WORKSPACE.parent / "checkpoints/LiTEN_SPICE.model",
    "pair_relative": WORKSPACE / "qcell_pair_relative/best.pt",
}
SEPARATION_PS = 500
NEIGHBORS = 4


def read_table(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def write_table(path, rows):
    with path.open("x", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def too_close(a, b):
    return a["replica"] == b["replica"] and abs(a["time_ps"] - b["time_ps"]) < SEPARATION_PS


def circular_gap(a, b):
    return np.abs((a - b + 180) % 360 - 180)


def candidates():
    old = [{"replica": row["source_replica"], "time_ps": int(row["production_ps"])}
           for row in read_table(OLD / "glycopeptide_qm_candidates.csv")]
    trans, gauche = [], []
    for row in read_table(REPLICAS / "analysis/dcd_observables.csv"):
        frame = {"replica": row["replica"], "time_ps": int(float(row["time_ps"])),
                 **{angle: float(row[angle]) for angle in ANGLES}}
        if frame["time_ps"] < 10000 or not -75 <= frame["phi"] <= -45:
            continue
        if any(too_close(frame, previous) for previous in old):
            continue
        chi1 = frame["asn_chi1"]
        if abs(chi1) >= 150:
            trans.append(frame)
        elif -90 <= chi1 <= -35:
            gauche.append(frame)
    times = [np.array([f["time_ps"] for f in branch]) for branch in (trans, gauche)]
    origins = [np.array([f["replica"] for f in branch]) for branch in (trans, gauche)]
    angles = [np.array([[f[k] for k in MATCH] for f in branch]) for branch in (trans, gauche)]
    gaps = circular_gap(angles[0][:, None, :], angles[1][None, :, :])
    limits = np.array(list(MATCH.values()))
    distance = np.sum((gaps / limits) ** 2, axis=2)
    eligible = np.all(gaps <= limits, axis=2)
    eligible &= ((origins[0][:, None] != origins[1][None, :])
                 | (np.abs(times[0][:, None] - times[1][None, :]) >= SEPARATION_PS))
    distance[~eligible] = np.inf
    pairs = {(i, int(j)) for i, row in enumerate(distance) for j in np.argsort(row)[:NEIGHBORS]
             if np.isfinite(row[j])}
    pairs.update((int(i), j) for j, column in enumerate(distance.T) for i in np.argsort(column)[:NEIGHBORS]
                 if np.isfinite(column[i]))
    return trans, gauche, sorted(pairs), gaps, distance


def source(frame):
    time = frame["time_ps"]
    start = (time - 1) // 50 * 50
    path = REPLICAS / frame["replica"] / f"block_{start:05d}_{start + 50:05d}_ps/trajectory.dcd"
    return path, (time - start) // 5 - 1


def coordinates(frames):
    indices = json.loads((REPLICAS / "analysis/summary.json").read_text())["torsions_atom_indices_zero_based"]
    by_file = defaultdict(list)
    for frame_id, frame in frames.items():
        path, index = source(frame)
        by_file[path].append((frame_id, index))
    observed = {}
    for path, wanted in by_file.items():
        with DCDTrajectoryFile(str(path)) as handle:
            xyz, _, _ = handle.read(atom_indices=np.arange(77))
        for name, index in wanted:
            frame = xyz[index]
            if frame.shape != (77, 3) or not np.isfinite(frame).all():
                raise ValueError(f"Invalid coordinates in {path} frame {index}")
            for angle in ANGLES:
                if circular_gap(dihedral(frame, indices[angle]), frames[name][angle]) > .05:
                    raise ValueError(f"Mismatch in {angle} for {path} frame {index}")
            observed[name] = frame
    return observed


def select_pairs(trans, gauche, pairs, distance, scores):
    names = tuple(scores)
    minima = {name: min(scores[name].values()) for name in names}
    priority = defaultdict(list)
    for i, j in pairs:
        a, b = ("trans", i), ("gauche", j)
        values = [(scores[k][b] - scores[k][a]) * HARTREE_TO_KCAL_MOL for k in names]
        absolute = [abs(v) for v in values]
        relative_level = max((scores[k][f] - minima[k]) * HARTREE_TO_KCAL_MOL
                             for k in names for f in (a, b))
        if values[0] * values[1] > 0 and max(absolute) <= 3:
            kind = "both_models_small_gap_same_order"
        elif values[0] * values[1] < 0 and min(absolute) <= 3 and min(absolute) >= .5:
            kind = "opposite_order"
        else:
            continue
        priority[kind].append((relative_level, distance[i, j], i, j, values))
    chosen = []
    used = []
    for kind in ("both_models_small_gap_same_order", "opposite_order"):
        records = priority[kind]
        if kind == "opposite_order":
            records.sort(key=lambda row: (row[0], -abs(row[-1][0] - row[-1][1]), row[1]))
        else:
            records.sort()
        n_selected = 0
        for level, _, i, j, values in records:
            pair = (trans[i], gauche[j])
            if any(too_close(a, b) for a in pair for b in used):
                continue
            chosen.append((kind, i, j, level, values))
            used.extend(pair)
            n_selected += 1
            if n_selected == 2:
                break
    if len(chosen) < 3:
        raise ValueError(f"Only {len(chosen)} eligible pairs found")
    return chosen, {kind: len(rows) for kind, rows in priority.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    sys.path.insert(0, str(WORKSPACE.parent))
    torch.set_num_threads(2)
    trans, gauche, pairs, gaps, distance = candidates()
    frames = {("trans", i): trans[i] for i, _ in pairs}
    frames.update({("gauche", j): gauche[j] for _, j in pairs})
    print(f"Scoring {len(frames)} unique frames from {len(pairs)} torsion-matched candidate pairs", flush=True)
    xyz = coordinates(frames)
    atoms = list(PDBFile(str(BASE / "system/solute.pdb")).topology.atoms())
    elements = [atom.element.symbol for atom in atoms]
    assert len(elements) == 77
    z = torch.tensor([ATOMIC_NUMBERS[el] for el in elements], dtype=torch.long)
    tensors = {name: torch.tensor(pos, dtype=torch.float32) for name, pos in xyz.items()}
    scores = {}
    for name, checkpoint in CHECKPOINTS.items():
        scores[name] = score_scan(checkpoint, z, tensors, torch.device(args.device))
        print(f"Scored {name}", flush=True)
    chosen, groups = select_pairs(trans, gauche, pairs, distance, scores)
    geometry_rows, score_rows, selection_rows = [], [], []
    paths = {"xyz": HERE / "glycopeptide_qm_candidates.xyz",
             "scores": HERE / "glycopeptide_liten_scores.csv",
             "frames": HERE / "glycopeptide_qm_candidates.csv",
             "selection": HERE / "selected_pairs.csv",
             "manifest": HERE / "selection.json"}
    if any(path.exists() for path in paths.values()):
        raise FileExistsError("Selection outputs already exist")
    with paths["xyz"].open("x") as handle:
        for pair_id, (kind, i, j, level, values) in enumerate(chosen, start=7):
            frame_ids = tuple(f"pair{pair_id}_{branch}" for branch in ("lower", "higher"))
            score_row = {"pair": pair_id, "lower_frame": frame_ids[0], "higher_frame": frame_ids[1]}
            selection_rows.append({"pair": pair_id, "selection_group": kind,
                                   "pretrained_delta_kcal_mol": values[0],
                                   "pair_relative_delta_kcal_mol": values[1],
                                   "max_model_relative_energy_in_pool_kcal_mol": level,
                                   **{f"{k}_gap_deg": d for k, d in zip(MATCH, gaps[i, j])}})
            for name, (branch, index), frame in zip(frame_ids, (("trans", i), ("gauche", j)), (trans[i], gauche[j])):
                path, offset = source(frame)
                handle.write(f"77\n{name} charge=0 multiplicity=1 units=angstrom "
                             f"replica={frame['replica']} production_ps={frame['time_ps']}\n")
                for element, (x, y, z_coord) in zip(elements, xyz[branch, index]):
                    handle.write(f"{element:2s} {x:15.9f} {y:15.9f} {z_coord:15.9f}\n")
                geometry_rows.append({"frame_id": name, "pair": pair_id, "chi1_state": branch,
                                      "dcd_path": str(path.relative_to(WORKSPACE)),
                                      "dcd_frame_zero_based": offset, **frame})
            for model, value in zip(CHECKPOINTS, values):
                score_row[f"{model}_lower_hartree"] = scores[model]["trans", i]
                score_row[f"{model}_higher_hartree"] = scores[model]["gauche", j]
                score_row[f"{model}_delta_higher_minus_lower_kcal_mol"] = value
            score_rows.append(score_row)
    write_table(paths["frames"], geometry_rows)
    write_table(paths["scores"], score_rows)
    write_table(paths["selection"], selection_rows)
    manifest = {"matched_angle_tolerances_deg": MATCH, "phi_region_deg": [-75, -45],
                "source_time_lower_bound_ps": 10000, "minimum_same_replica_separation_ps": SEPARATION_PS,
                "nearest_neighbors_per_rotamer": NEIGHBORS, "candidate_pairs": len(pairs),
                "unique_frames_scored": len(frames), "score_selected_candidate_counts": groups,
                "delta_definition": "gauche_minus minus trans",
                "prior_unbiased_frames_excluded": str(OLD / "glycopeptide_qm_candidates.csv"),
                "models": {name: str(path) for name, path in CHECKPOINTS.items()},
                "selection_note": "Selected using model predictions, so this is an enriched diagnostic set.",
                "coordinates_sha256": hashlib.sha256(paths["xyz"].read_bytes()).hexdigest()}
    paths["manifest"].write_text(json.dumps(manifest, indent=2) + "\n")
    for row in selection_rows:
        print(f"pair{row['pair']} {row['selection_group']}: "
              f"{row['pretrained_delta_kcal_mol']:+.3f}, {row['pair_relative_delta_kcal_mol']:+.3f} kcal/mol")


if __name__ == "__main__":
    main()
