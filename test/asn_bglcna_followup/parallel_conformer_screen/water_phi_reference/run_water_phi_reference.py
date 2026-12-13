"""Compare fixed glycopeptide snapshots spanning the negative glycosidic φ basin."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys

from mdtraj.formats import DCDTrajectoryFile
import numpy as np
from openmm.app import PDBFile
import torch

HERE = Path(__file__).resolve().parent
SCREEN = HERE.parent
WORKSPACE = HERE.parents[2]
sys.path[:0] = [str(WORKSPACE), str(SCREEN / "phi_chi2_scan")]

from run_scan import BASIS, coordinates_checksum, dft, read_pair
from glycopeptide_baseline.run_md import dihedral
from score_asn_bglcna_pilot import ATOMIC_NUMBERS, HARTREE_TO_KCAL_MOL, score_scan

BASE = WORKSPACE / "glycopeptide_baseline"
CHARMM = BASE / "replicas_20ns"
FIRST = BASE / "liten_water_qcell_comparison_10ps"
REPEAT = BASE / "liten_water_qcell_gauche_velocity_repeats_10ps"
CHECKPOINTS = {"pretrained": WORKSPACE.parent / "checkpoints/LiTEN_SPICE.model",
               "qcell_finetuned": WORKSPACE / "qcell_pair_relative/best.pt"}
ANGLES = ("phi", "psi", "asn_chi1", "asn_chi2", "asn_backbone_phi", "asn_backbone_psi")
LIMITS = np.array([10., 12., 15., 15., 15.])
N_SOLUTE = 77
NEAR = (-90., -75.)
TARGETS = ((FIRST / "negative_phi_gauche", -120., (-128., -114.)),
           (REPEAT / "velocity_repeat_01", -120., (-128., -114.)),
           (REPEAT / "velocity_repeat_02", -140., (-146., -133.)))


def read_table(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def write_table(path, rows):
    pending = path.with_suffix(".tmp")
    with pending.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    pending.replace(path)


def water_frames(case, torsions):
    frames = []
    for model in CHECKPOINTS:
        for block in sorted((case / model / "hybrid").glob("block_*/positions.npz")):
            with np.load(block, allow_pickle=False) as samples:
                times = samples["time_ps"]
                if times[-1] < 5.:
                    continue
                for i in np.flatnonzero(times >= 5.):
                    xyz = samples["coordinates_nm"][i, :N_SOLUTE].astype(float) * 10
                    values = np.array([dihedral(xyz, torsions[name]) for name in ANGLES])
                    if not (np.isfinite(xyz).all() and np.isfinite(values).all()):
                        raise ValueError(f"Invalid snapshot {block} frame {i}")
                    frames.append({"path": block, "frame_index": int(i), "time_ps": float(times[i]),
                                   "origin": model, "angles": values, "xyz": xyz})
    return frames


def charmm_frames(torsions):
    frames = []
    for row in read_table(CHARMM / "analysis/dcd_observables.csv"):
        phi = float(row["phi"])
        if not (NEAR[0] <= phi <= NEAR[1] or -130 <= phi <= -115):
            continue
        time = int(float(row["time_ps"]))
        start = (time - 1) // 50 * 50
        path = CHARMM / row["replica"] / f"block_{start:05d}_{start + 50:05d}_ps/trajectory.dcd"
        frames.append({"path": path, "frame_index": (time - start) // 5 - 1, "time_ps": float(time),
                       "origin": row["replica"], "angles": np.array([float(row[a]) for a in ANGLES])})
    return frames


def xyz_for(frame, torsions):
    if "xyz" not in frame:
        with DCDTrajectoryFile(str(frame["path"])) as handle:
            xyz, _, _ = handle.read(atom_indices=np.arange(N_SOLUTE))
        coords = xyz[frame["frame_index"]].astype(float)
        actual = np.array([dihedral(coords, torsions[k]) for k in ANGLES])
        if np.max(np.abs((actual - frame["angles"] + 180) % 360 - 180)) > .05:
            raise ValueError(f"Angles disagree with DCD for {frame['path']}")
        frame["xyz"] = coords
    return frame["xyz"]


def backbone_rmsd(a, b, indices):
    x, y = a[indices].copy(), b[indices].copy()
    x -= x.mean(axis=0)
    y -= y.mean(axis=0)
    u, _, v = np.linalg.svd(x.T @ y)
    u[:, -1] *= np.linalg.det(u @ v)
    return float(np.sqrt(np.mean(np.sum((x @ u @ v - y)**2, axis=1))))


def choose(frames, band, target, torsions, backbone, holdout, starting_backbone=None, require_cross_model=True, near_pool=None):
    near = [f for f in (frames if near_pool is None else near_pool)
            if NEAR[0] <= f["angles"][0] <= NEAR[1]]
    far = [f for f in frames if band[0] <= f["angles"][0] <= band[1]]
    choices = []
    for b in far:
        if holdout and backbone_rmsd(xyz_for(b, torsions), starting_backbone, backbone) < .65:
            continue
        for a in near:
            if holdout:
                eligible_source = a["origin"] == b["origin"] and abs(a["time_ps"] - b["time_ps"]) >= 100.
            else:
                eligible_source = (a["origin"] != b["origin"] or
                                   (not require_cross_model and abs(a["time_ps"] - b["time_ps"]) >= .5))
            if not eligible_source:
                continue
            gap = np.abs((b["angles"][1:] - a["angles"][1:] + 180) % 360 - 180)
            if np.all(gap <= LIMITS):
                score = float(np.sum((gap / LIMITS)**2) + .25 * ((b["angles"][0] - target) / 8.)**2)
                choices.append((score, a, b, gap))
    print(f"target {target:g}°, holdout={holdout}: {len(near)} near, {len(far)} far, "
          f"{len(choices)} angle-matched pairs", flush=True)
    ranked = []
    for value, a, b, gap in sorted(choices, key=lambda x: x[0])[:250]:
        x, y = xyz_for(a, torsions), xyz_for(b, torsions)
        rmsd = backbone_rmsd(x, y, backbone)
        if rmsd > (.95 if holdout else .70):
            continue
        c1, nd2 = torsions["phi"][1:3]
        bond_change = abs(np.linalg.norm(x[c1] - x[nd2]) - np.linalg.norm(y[c1] - y[nd2]))
        if bond_change > .07:
            continue
        ranked.append((value + (rmsd / .5)**2 + (bond_change / .05)**2, a, b, gap, rmsd, bond_change))
    if not ranked:
        raise ValueError(f"No eligible geometric pair near {target:g}°, holdout={holdout}")
    return min(ranked, key=lambda row: row[0])[1:]


def prepare(run):
    torsions = json.loads((CHARMM / "analysis/summary.json").read_text())["torsions_atom_indices_zero_based"]
    pdb = PDBFile(str(BASE / "system/solute.pdb"))
    atoms = list(pdb.topology.atoms())
    if len(atoms) != N_SOLUTE:
        raise ValueError("Unexpected solute topology")
    elements = [a.element.symbol for a in atoms]
    backbone = np.array([a.index for a in atoms if a.residue.name in {"ASN", "ALA", "THR"}
                         and a.name in {"CAY", "CY", "OY", "N", "CA", "C", "O", "NT", "CAT"}])
    banks = [water_frames(case, torsions) for case, _, _ in TARGETS]
    pairs = []
    for i, ((_, angle, band), frames) in enumerate(zip(TARGETS, banks)):
        used = {(f["path"], f["frame_index"]) for pair in pairs for f in pair[:2]}
        near_pool = ([f for bank in banks for f in bank if (f["path"], f["frame_index"]) not in used]
                     if i == 2 else None)
        pairs.append(choose(frames, band, angle, torsions, backbone, holdout=False,
                            require_cross_model=i != 0, near_pool=near_pool))
    pairs.append(choose(charmm_frames(torsions), (-130, -115), -120., torsions, backbone,
                        holdout=True, starting_backbone=pairs[0][0]["xyz"]))
    geometry_rows, pair_rows, coords = [], [], {}
    for i, (near, far, gap, rmsd, bond_change) in enumerate(pairs, 1):
        names = [f"pair{i}_near", f"pair{i}_negative"]
        pair_rows.append({"pair": i, "group": "independent_CHARMM_backbone" if i == 4 else TARGETS[i-1][0].name,
                          "near_frame": names[0], "negative_frame": names[1],
                          "near_phi_deg": float(near["angles"][0]), "negative_phi_deg": float(far["angles"][0]),
                          "backbone_rmsd_A": rmsd, "C1_ND2_length_difference_A": bond_change,
                          **{f"matched_{k}_difference_deg": float(v) for k, v in zip(ANGLES[1:], gap)}})
        for label, frame in zip(names, (near, far)):
            coords[label] = np.round(xyz_for(frame, torsions), 9)
            geometry_rows.append({"frame": label, "origin": frame["origin"],
                                  "source_path": str(frame["path"].relative_to(WORKSPACE)),
                                  "frame_index_zero_based": frame["frame_index"], "source_time_ps": frame["time_ps"],
                                  **{f"{k}_deg": float(v) for k,v in zip(ANGLES, frame["angles"])}})
        print(f"Selected pair{i}: φ {near['angles'][0]:.1f}° to {far['angles'][0]:.1f}°, "
              f"backbone RMSD {rmsd:.3f} Å", flush=True)
    sys.path.insert(0, str(WORKSPACE.parent))
    torch.set_num_threads(2)
    z = torch.tensor([ATOMIC_NUMBERS[symbol] for symbol in elements], dtype=torch.long)
    tensors = {name: torch.tensor(value, dtype=torch.float32) for name, value in coords.items()}
    scores = {label: score_scan(ckpt, z, tensors, torch.device("cpu")) for label, ckpt in CHECKPOINTS.items()}
    for row in pair_rows:
        for label, energies in scores.items():
            row[f"{label}_gap_kcal_mol"] = (energies[row["negative_frame"]] - energies[row["near_frame"]]) * HARTREE_TO_KCAL_MOL
    with (run / "structures.xyz").open("x") as handle:
        for name, xyz in coords.items():
            handle.write(f"{N_SOLUTE}\n{name} charge=0 multiplicity=1 units=angstrom\n")
            for symbol, (x, y, zc) in zip(elements, xyz):
                handle.write(f"{symbol:2s} {x:15.9f} {y:15.9f} {zc:15.9f}\n")
    write_table(run / "selected_frames.csv", geometry_rows)
    write_table(run / "selected_pairs.csv", pair_rows)
    manifest = {"method": "PBE0-D3(BJ)/def2-TZVP, gas phase, fixed trajectory geometries",
                "selection": "Geometry only, recorded without using LiTEN-FF predictions or DFT energies",
                "difference": "more negative φ minus reference φ, for each pair",
                "water_model_selection_window_ps": [5., 10.], "reference_phi_range_deg": NEAR,
                "coangle_matching_limits_deg": dict(zip(ANGLES[1:], LIMITS.tolist())),
                "backbone_pair_rmsd_limit_A": {"LiTEN_frame_pairs": .70, "independent_CHARMM_pair": .95},
                "water_frame_sources": "pair 1 uses time-separated snapshots from one run; pairs 2 and 3 span the two models; pair 3 can use a near-angle snapshot from another repeat",
                "input_sha256": hashlib.sha256((run / "structures.xyz").read_bytes()).hexdigest(),
                "checkpoint_sha256": {k: hashlib.sha256(p.read_bytes()).hexdigest() for k, p in CHECKPOINTS.items()}}
    (run / "protocol.json").write_text(json.dumps(manifest, indent=2) + "\n")


def compare(run, jobs, threads, memory):
    pairs = read_table(run / "selected_pairs.csv")
    protocol = json.loads((run / "protocol.json").read_text())
    path = run / "structures.xyz"
    if hashlib.sha256(path.read_bytes()).hexdigest() != protocol["input_sha256"]:
        raise ValueError("The selected DFT geometries have changed")
    frames = read_pair(path, [row[key] for row in pairs for key in ("near_frame", "negative_frame")])
    dft(run, frames, jobs, threads, memory)
    result = []
    for row in pairs:
        energies = []
        for key in ("near_frame", "negative_frame"):
            name = row[key]
            d = json.loads((run / "dft" / f"{name}.json").read_text())
            if d["basis"] != BASIS or d["coordinates_sha256"] != coordinates_checksum(frames[name]):
                raise ValueError(f"DFT input mismatch for {name}")
            energies.append(d["total_hartree"])
        reference = (energies[1] - energies[0]) * HARTREE_TO_KCAL_MOL
        for model in CHECKPOINTS:
            prediction = float(row[f"{model}_gap_kcal_mol"])
            result.append({"pair": row["pair"], "group": row["group"], "near_phi_deg": row["near_phi_deg"],
                           "negative_phi_deg": row["negative_phi_deg"], "model": model,
                           "dft_gap_kcal_mol": reference, "model_gap_kcal_mol": prediction,
                           "signed_error_kcal_mol": prediction - reference,
                           "absolute_error_kcal_mol": abs(prediction - reference),
                           "agrees_with_dft_order": bool(np.sign(reference) == np.sign(prediction))})
    write_table(run / "comparison.csv", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "dft"))
    parser.add_argument("--run", type=Path, default=HERE / "round1")
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--memory-mb", type=int, default=21000)
    args = parser.parse_args()
    if os.geteuid() == 0 or min(args.jobs, args.threads, args.memory_mb) < 1:
        parser.error("Run under a regular account with positive resource limits")
    if args.stage == "prepare":
        args.run.mkdir(exist_ok=True)
        if any(args.run.iterdir()):
            parser.error(f"The preparation directory is not empty: {args.run}")
        prepare(args.run)
    else:
        compare(args.run, args.jobs, args.threads, args.memory_mb)
