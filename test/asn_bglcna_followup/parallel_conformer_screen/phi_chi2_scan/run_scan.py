"""Compare two matched glycopeptide φ scans at fixed Asn χ₂."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import redirect_stdout
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

HERE = Path(__file__).resolve().parent
SCREEN = HERE.parent
WORKSPACE = HERE.parents[2]
OLD_SCAN = SCREEN / "chi2_backbone_scan"
OLD_DFT = OLD_SCAN / "pair13_reference_def2-tzvp_forces"
sys.path[:0] = [str(WORKSPACE), str(OLD_SCAN), str(SCREEN / "chi2_20ps_reference")]

from calculate_asn_bglcna_reference import HARTREE_TO_KCAL_MOL, single_point
from calculate_glycopeptide_pair_reference import BASES, read_pair
from compare_chi2 import (ATOMIC_NUMBERS, BASE, N_SOLUTE, TRAJECTORY, dihedral,
                          local_atoms, score_models, snapshot, torsion_indices, write_table)
from geometric.molecule import Molecule
from openmm.app import CharmmPsfFile
from prepare_scan import angle_error, optimize, rotate_chi2 as rotate_dihedral
from relax_asn_bglcna_scan import write_xyz

BRANCHES = {0: "pair13_lower", 85: "pair13_higher"}
SCAN_POINTS = ((-95, -105), (-55, -30, 0, 30, 60))
TARGETS = (-105, -55, 0, 60)
BASIS = "def2-tzvp"
MODELS = {"dft": "DFT", "charmm": "CHARMM", "pretrained": "LiTEN-FF pretrained",
          "finetuned": "LiTEN-FF QCell fine-tuned"}


def load_anchors():
    source = OLD_SCAN / "glycopeptide_qm_candidates.xyz"
    settings = json.loads((OLD_DFT / "settings.json").read_text())
    if (settings["source_sha256"] != hashlib.sha256(source.read_bytes()).hexdigest()
            or tuple(settings["frames"]) != tuple(BRANCHES.values())
            or settings["basis"] != BASIS):
        raise ValueError("Cannot verify the previous pair 13 reference")
    frames = read_pair(source, tuple(BRANCHES.values()))
    energies = {}
    for branch, name in BRANCHES.items():
        dft = json.loads((OLD_DFT / f"{name}.json").read_text())
        if dft["frame"] != name or not np.isfinite(dft["total_hartree"]):
            raise ValueError(f"Invalid DFT anchor: {name}")
        energies[branch] = dft["total_hartree"]
    return frames, energies, settings


def recovered_geometry(cache, chi2, angle):
    path = cache / f"chi2_{chi2}_phi_{angle}.xyz"
    result = Molecule(str(path))
    energy = float(result.comms[-1].split()[-1])
    return np.round(result.xyzs[-1], 9), energy, len(result.xyzs)


def prepare(run, cache=None):
    run.mkdir(exist_ok=False)
    frames, old_energies, old_settings = load_anchors()
    frozen = np.array(json.loads((OLD_SCAN / "scan_protocol.json").read_text())[
        "frozen_backbone_atoms_zero_based"])
    topology = CharmmPsfFile(str(BASE / "system/solute.psf")).topology
    elements = [atom.element.symbol for atom in topology.atoms()]
    if len(elements) != N_SOLUTE or any(list(zip(*f))[0] != tuple(elements) for f in frames.values()):
        raise ValueError("Unexpected solute atom order")
    numbers = np.array([ATOMIC_NUMBERS[element] for element in elements])
    bonds = np.array([(a.index, b.index) for a, b in topology.bonds()])
    torsions = torsion_indices()
    phi = torsions["phi"][::-1]
    moving, _ = local_atoms(topology, dict(torsions, asn_chi1=phi), N_SOLUTE)
    if np.intersect1d(frozen, moving).size:
        raise ValueError("φ rotation would move the fixed backbone")
    config = json.loads((TRAJECTORY / "settings.json").read_text())
    waterbox, _, _, _ = snapshot("hybrid", 17.07, config)
    anchors = {branch: np.array([p for _, p in frames[name]]) for branch, name in BRANCHES.items()}
    fixed = ("psi", "asn_chi1")
    lower, higher = anchors.values()
    if (np.max(np.abs(lower[frozen] - higher[frozen])) > .002
            or any(angle_error(dihedral(lower, torsions[k]), dihedral(higher, torsions[k])) > .10
                   for k in ("phi", *fixed))):
        raise ValueError("χ₂ anchors do not have a matched backbone and φ/ψ/χ₁")
    rows, coords, packed = [], {}, {}
    with TemporaryDirectory(prefix="liten_phi_relax_", dir="/tmp") as scratch:
        for chi2, anchor in anchors.items():
            phi_anchor = dihedral(anchor, torsions["phi"])
            controls = {k: dihedral(anchor, torsions[k]) for k in fixed}
            controls["asn_chi2"] = chi2
            bond_lengths = np.linalg.norm(anchor[bonds[:, 0]] - anchor[bonds[:, 1]], axis=1)
            saved = [(phi_anchor, anchor, None, 0, old_energies[chi2])]
            paths = SCAN_POINTS
            if cache is not None and chi2 == 85:
                paths = (SCAN_POINTS[0], (-55, -30, -20, -10, 0, 10, 20, 30, 40, 50, 60))
            for direction in paths:
                previous = anchor
                for angle in direction:
                    work = Path(scratch) / f"chi2_{chi2}_phi_{angle}"
                    work.mkdir()
                    if cache is not None and (cache / f"{work.name}.xyz").is_file():
                        xyz, energy, steps = recovered_geometry(cache, chi2, angle)
                    else:
                        start = rotate_dihedral(previous, phi, moving, angle)
                        xyz, energy, steps = optimize(start, frozen, {**controls, "phi": angle},
                                                      torsions, elements, numbers, work)
                    if not np.isfinite(energy):
                        raise ValueError(f"Invalid xTB energy at χ₂={chi2}, φ={angle}")
                    previous = xyz
                    if angle in TARGETS:
                        saved.append((angle, xyz, energy, steps, None))
            for target, xyz, energy, steps, reused in sorted(saved, key=lambda frame: frame[0]):
                name = f"chi2_{chi2:03d}_phi_{round(target):+04d}"
                angles = {key: dihedral(xyz, indices) for key, indices in torsions.items()}
                errors = {key: angle_error(angles[key], value)
                          for key, value in {**controls, "phi": target}.items()}
                displacement = np.linalg.norm(xyz[frozen] - anchor[frozen], axis=1).max()
                bond_change = np.abs(np.linalg.norm(xyz[bonds[:, 0]] - xyz[bonds[:, 1]], axis=1)
                                     - bond_lengths).max()
                if (not np.isfinite(xyz).all() or max(errors.values()) > .10
                        or displacement > .002 or bond_change > .35):
                    raise ValueError(f"Invalid {name}: {errors}, backbone {displacement:.4f} Å, "
                                     f"bond change {bond_change:.4f} Å")
                coords[name] = xyz
                box = waterbox.copy()
                box[:N_SOLUTE] = xyz / 10
                packed[name] = box
                rows.append({"frame": name, "chi2_target_deg": chi2, "phi_target_deg": target,
                             **{f"{k}_deg": v for k, v in angles.items()},
                             "max_constraint_error_deg": max(errors.values()),
                             "max_frozen_displacement_A": displacement,
                             "max_bond_change_A": bond_change, "xtb_hartree": energy,
                             "optimization_frames": steps, "reused_dft_hartree": reused})
                print(f"Validated {name}: constraint error {max(errors.values()):.5f}°, "
                      f"backbone shift {displacement:.5f} Å", flush=True)

    charmm, pre, finetuned = score_models(coords, packed, elements, config["bias_taper_width_A"])
    for row in rows:
        name = row["frame"]
        row.update(charmm_kcal_mol=charmm[name][0],
                   pretrained_kcal_mol=pre[name][0] * HARTREE_TO_KCAL_MOL,
                   finetuned_kcal_mol=finetuned[name][0] * HARTREE_TO_KCAL_MOL)
    with (run / "structures.xyz").open("x") as handle:
        for name, xyz in coords.items():
            write_xyz(handle, elements, xyz, f"{name} charge=0 multiplicity=1 units=angstrom")
    write_table(run / "model_scores.csv", rows)
    protocol = {"solute": "Ac-Asn(βGlcNAc)-Ala-Thr-NHMe", "anchor_frames": BRANCHES,
                "anchor_reference": str(OLD_DFT.relative_to(WORKSPACE)),
                "anchor_reference_sha256": old_settings["source_sha256"],
                "geometry": "GFN2-xTB relaxed φ scan continuing from matched pair 13 anchors",
                "fixed_dihedrals": ["psi", "asn_chi1", "asn_chi2"],
                "frozen_backbone_atoms_zero_based": frozen.tolist(),
                "reference_method": old_settings["method"],
                "pretrained_taper_width_A": config["bias_taper_width_A"],
                "dft_target_phi_deg_excluding_anchors": TARGETS}
    (run / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")


def coordinates_checksum(atoms):
    return hashlib.sha256(json.dumps(atoms, separators=(",", ":")).encode()).hexdigest()


def evaluate(frame, atoms, run, threads, memory_mb):
    from pyscf.lib import param

    output = run / "dft" / f"{frame}.json"
    checksum = coordinates_checksum(atoms)
    if output.exists():
        previous = json.loads(output.read_text())
        if previous["coordinates_sha256"] != checksum or previous["basis"] != BASIS:
            raise ValueError(f"Existing DFT point uses different inputs: {frame}")
        return frame, previous["total_hartree"]
    with TemporaryDirectory(prefix="liten_phi_dft_", dir="/tmp") as scratch:
        param.TMPDIR = scratch
        with (output.with_suffix(".log")).open("a", buffering=1) as log, redirect_stdout(log):
            pbe0, d3 = single_point(frame, atoms, BASES[BASIS], threads, memory_mb)
    result = {"frame": frame, "basis": BASIS, "pbe0_hartree": pbe0, "d3bj_hartree": d3,
              "total_hartree": pbe0 + d3, "threads": threads, "memory_mb": memory_mb,
              "coordinates_sha256": checksum}
    pending = output.with_suffix(".tmp")
    pending.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    pending.replace(output)
    return frame, result["total_hartree"]


def dft(run, frames, jobs, threads, memory_mb):
    (run / "dft").mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=jobs, mp_context=multiprocessing.get_context("spawn")) as pool:
        futures = {pool.submit(evaluate, name, atoms, run, threads, memory_mb): name
                   for name, atoms in frames.items()}
        failed = []
        for future in as_completed(futures):
            try:
                name, energy = future.result()
                print(f"DFT complete {name}: {energy:.8f} Hartree", flush=True)
            except Exception as exc:
                failed.append(f"{futures[future]}: {exc}")
        if failed:
            raise RuntimeError("; ".join(failed))



def correction_features(phi, chi2, phi_anchor, model):
    phase = np.deg2rad(np.asarray(phi, dtype=float))
    reference = np.deg2rad(phi_anchor)
    phi_terms = np.column_stack((np.cos(phase) - np.cos(reference),
                                 np.sin(phase) - np.sin(reference)))
    chi2_fraction = (1 - np.cos(np.deg2rad(np.asarray(chi2, dtype=float)))) / (1 - np.cos(np.deg2rad(85)))
    if model == "charmm":
        return phi_terms[:, :0]
    if model == "phi_only":
        return phi_terms
    if model == "phi_plus_chi2":
        return np.column_stack((phi_terms, chi2_fraction))
    return np.column_stack((phi_terms, chi2_fraction, phi_terms * chi2_fraction[:, None]))


def diagnose_corrections(run, rows, phi_anchor):
    """Compare small periodic fits with matched φ points withheld together."""
    import csv

    target = np.array([r["dft_minus_charmm_relative_kcal_mol"] for r in rows])
    phi = np.array([float(r["phi_deg"]) for r in rows])
    chi2 = np.array([float(r["asn_chi2_deg"]) for r in rows])
    phi_group = np.array([round(float(r["phi_target_deg"])) for r in rows])
    groups = np.unique(phi_group)
    validation_names = ("pair14_lower", "pair14_higher")
    validation = read_pair(OLD_SCAN / "glycopeptide_qm_candidates.xyz", validation_names)
    indices = torsion_indices()
    validation_angles = np.array([
        [dihedral(np.array([point for _, point in validation[name]]), indices[key])
         for key in ("phi", "asn_chi2")] for name in validation_names])
    record = OLD_SCAN / "pair14_reference_def2-tzvp_forces" / "three_model_energy_gaps.csv"
    with record.open() as handle:
        pair14, = (row for row in csv.DictReader(handle) if row["model"] == "charmm_gas")
    pair14_dft = float(pair14["dft_gap_kcal_mol"])
    pair14_charmm = float(pair14["model_gap_kcal_mol"])
    metrics, predictions = [], []
    for model in ("charmm", "phi_only", "phi_plus_chi2", "phi_chi2_coupled"):
        features = correction_features(phi, chi2, phi_anchor, model)
        estimate = np.empty_like(target)
        for group in groups:
            test = phi_group == group
            coefficients, *_ = np.linalg.lstsq(features[~test], target[~test], rcond=None)
            estimate[test] = features[test] @ coefficients
        errors = estimate - target
        paired_errors = np.array([np.diff(errors[phi_group == group])[0] for group in groups])
        coefficients, *_ = np.linalg.lstsq(features, target, rcond=None)
        validation_features = correction_features(*validation_angles.T, phi_anchor, model)
        validation_gap = pair14_charmm + np.diff(validation_features @ coefficients)[0]
        metrics.append({"model": model, "coefficients": json.dumps(coefficients.tolist()),
                        "held_phi_pairs_count": len(groups),
                        "held_phi_points_mae_kcal_mol": np.abs(errors).mean(),
                        "held_chi2_gaps_mae_kcal_mol": np.abs(paired_errors).mean(),
                        "held_chi2_gaps_negative_phi_mae_kcal_mol": np.abs(paired_errors[groups < 0]).mean(),
                        "pair14_dft_gap_kcal_mol": pair14_dft, "pair14_model_gap_kcal_mol": validation_gap,
                        "pair14_absolute_error_kcal_mol": abs(validation_gap - pair14_dft)})
        for row, residual, prediction in zip(rows, target, estimate):
            predictions.append({"model": model, "frame": row["frame"],
                                "phi_target_deg": row["phi_target_deg"],
                                "chi2_target_deg": row["chi2_target_deg"],
                                "dft_minus_charmm_kcal_mol": residual,
                                "held_out_prediction_kcal_mol": prediction})
    write_table(run / "correction_diagnostics.csv", metrics)
    write_table(run / "correction_cross_validation.csv", predictions)


def summarize(run, rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    frames = read_pair(run / "structures.xyz", [row["frame"] for row in rows])
    for row in rows:
        for model in MODELS.keys() - {"dft"}:
            key = f"{model}_kcal_mol"
            row[key] = float(row[key])
        reused = row["reused_dft_hartree"]
        record = run / "dft" / f"{row['frame']}.json"
        if reused:
            energy = float(reused)
        else:
            reference = json.loads(record.read_text())
            if (reference["coordinates_sha256"] != coordinates_checksum(frames[row["frame"]])
                    or reference["basis"] != BASIS):
                raise ValueError(f"DFT geometry does not match the model geometry: {row['frame']}")
            energy = reference["total_hartree"]
        row["dft_kcal_mol"] = HARTREE_TO_KCAL_MOL * energy
    combined_anchor = next(r for r in rows if int(r["chi2_target_deg"]) == 0 and r["reused_dft_hartree"])
    for branch in BRANCHES:
        group = [row for row in rows if int(row["chi2_target_deg"]) == branch]
        anchor = next(row for row in group if row["reused_dft_hartree"])
        for row in group:
            for model in MODELS:
                key = f"{model}_kcal_mol"
                row[f"{model}_relative_kcal_mol"] = row[key] - combined_anchor[key]
                row[f"{model}_within_branch_kcal_mol"] = row[key] - anchor[key]
            row["dft_minus_charmm_relative_kcal_mol"] = (
                row["dft_relative_kcal_mol"] - row["charmm_relative_kcal_mol"])
    write_table(run / "energy_profiles.csv", rows)
    coupling = []
    lower_branch, higher_branch = ([r for r in rows if int(r["chi2_target_deg"]) == branch]
                                   for branch in BRANCHES)
    for lower, higher in zip(lower_branch, higher_branch, strict=True):
        if not np.isclose(float(lower["phi_target_deg"]), float(higher["phi_target_deg"]), atol=.001):
            raise ValueError("Cannot compare different φ targets")
        result = {"phi_deg": float(lower["phi_target_deg"])}
        for model in MODELS:
            result[f"{model}_chi2_gap_kcal_mol"] = (
                higher[f"{model}_relative_kcal_mol"] - lower[f"{model}_relative_kcal_mol"])
        result["dft_minus_charmm_chi2_gap_kcal_mol"] = (
            result["dft_chi2_gap_kcal_mol"] - result["charmm_chi2_gap_kcal_mol"])
        coupling.append(result)
    write_table(run / "chi2_coupling.csv", coupling)
    diagnose_corrections(run, rows, float(combined_anchor["phi_deg"]))
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4), sharey=True, layout="constrained")
    for branch, ax in zip(BRANCHES, axes):
        group = [row for row in rows if int(row["chi2_target_deg"]) == branch]
        for (model, label), color in zip(MODELS.items(), ("#232834", "#b24629", "#246c91", "#187b65")):
            ax.plot([float(row["phi_deg"]) for row in group],
                    [row[f"{model}_relative_kcal_mol"] for row in group],
                    "o-" if model == "dft" else "o--", lw=1.7, ms=4, label=label, color=color)
        ax.set_title(f"Asn χ₂ = {branch}°")
        ax.set_xlabel("N-glycosidic φ (°)")
        ax.grid(axis="y", alpha=.23)
    axes[0].set_ylabel("Relative energy (kcal/mol)")
    axes[1].legend(fontsize=8, frameon=False)
    fig.supxlabel("Gas phase, frozen backbone. Each model uses the same χ₂ = 0° anchor geometry.",
                  fontsize=9)
    fig.savefig(run / "phi_energy_profiles.png", dpi=280)
    fig.savefig(run / "phi_energy_profiles.pdf")
    plt.close(fig)


def main():
    import csv
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "dft-ready", "dft", "summarize"))
    parser.add_argument("--run", type=Path, default=HERE / "round1")
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--threads", type=int, default=10)
    parser.add_argument("--memory-mb", type=int, default=35000)
    parser.add_argument("--recover", type=Path)
    parser.add_argument("--frames", nargs="+")
    args = parser.parse_args()
    if os.geteuid() == 0 or min(args.jobs, args.threads, args.memory_mb) < 1:
        parser.error("Use a regular account and positive compute limits")
    if args.stage == "prepare":
        prepare(args.run, args.recover)
        return
    if args.stage == "dft-ready":
        if args.recover is None:
            parser.error("Provide converged trajectory files with --recover")
        anchors, _, _ = load_anchors()
        torsions = torsion_indices()
        frames = {}
        frozen = json.loads((OLD_SCAN / "scan_protocol.json").read_text())["frozen_backbone_atoms_zero_based"]
        for chi2, reference in BRANCHES.items():
            symbols, anchor = zip(*anchors[reference])
            anchor = np.asarray(anchor)
            for angle in TARGETS:
                file = args.recover / f"chi2_{chi2}_phi_{angle}.xyz"
                if not file.is_file():
                    continue
                xyz, _, _ = recovered_geometry(args.recover, chi2, angle)
                targets = {"phi": angle, "asn_chi2": chi2,
                           **{k: dihedral(anchor, torsions[k]) for k in ("psi", "asn_chi1")}}
                if (not np.isfinite(xyz).all() or
                        np.linalg.norm(xyz[frozen] - anchor[frozen], axis=1).max() > .002 or
                        any(angle_error(dihedral(xyz, torsions[k]), v) > .10 for k, v in targets.items())):
                    raise ValueError(f"Invalid recovered structure {file}")
                frames[f"chi2_{chi2:03d}_phi_{angle:+04d}"] = list(zip(symbols, map(tuple, xyz)))
        dft(args.run, frames, args.jobs, args.threads, args.memory_mb)
        return
    with (args.run / "model_scores.csv").open() as file:
        rows = list(csv.DictReader(file))
    if args.stage == "dft":
        names = args.frames or [row["frame"] for row in rows if not row["reused_dft_hartree"]]
        frames = read_pair(args.run / "structures.xyz", names)
        dft(args.run, frames, args.jobs, args.threads, args.memory_mb)
    else:
        summarize(args.run, rows)


if __name__ == "__main__":
    main()
