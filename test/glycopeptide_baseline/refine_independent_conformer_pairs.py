"""Refine the frozen CHARMM-derived Dataset B using only trajectory geometry."""

import argparse
import hashlib
import json
from pathlib import Path
import tempfile

import mdtraj as md
import numpy as np
from openmm import unit
from openmm.app import PDBFile
import pandas as pd
from scipy.spatial import cKDTree

from build_independent_conformer_test_sets import OUT
from extended_replica_geometry import N_SOLUTE, SYSTEM, atom_labels, geometry, rmsd_to_centered
from extended_replica_statistics import wrap
from independent_conformer_inputs import BACKBONE, CHART_LABELS, LINK, WORKSPACE, load_inputs, source_for
from independent_conformer_selection import (
    MIN_DUPLICATE_A, TARGETS, centered_coordinates, pairwise_rmsd,
)
from run_md import dihedral


EXTRA = ("thr_chi1", "sugar_hydroxymethyl", "sugar_acetamide")
AMIDE = "linkage_amide_CB_CG_ND2_C1"
FOCUS = {"B_phi_01", "B_phi_02", "B_chi1_02", "B_chi1_03", "B_chi2_01", "B_chi2_03"}
LIMITS = {
    "strict": (20., 15., 15., .50),
    "backbone_RMSD_0.60": (20., 15., 15., .60),
    "local_angles_25": (25., 15., 15., .60),
    "local_30_link_18_backbone_18": (30., 18., 18., .65),
}
CRITERIA = ("local_torsion_max_deg", "non_target_link_max_deg",
            "backbone_torsion_RMS_difference_deg", "backbone_RMSD_A")
RING_LIMITS = (.12, 15., .12)  # Amplitude (Å), polar angle (°), fitted ring RMSD (Å).


def local_features(g, frame, xyz):
    asn, ala, thr, sugar = [{a.name: a.index for a in r.atoms} for r in g.top.residues]
    rings = list(g.ring)
    torsions = {
        AMIDE: [asn["CB"], asn["CG"], asn["ND2"], sugar["C1"]],
        "omega_Ac_Asn": [asn[k] for k in ("CAY", "CY", "N", "CA")],
        "omega_Asn_Ala": [asn["CA"], asn["C"], ala["N"], ala["CA"]],
        "omega_Ala_Thr": [ala["CA"], ala["C"], thr["N"], thr["CA"]],
        "omega_Thr_NHMe": [thr[k] for k in ("CA", "C", "NT", "CAT")],
        "thr_hydroxyl": [thr[k] for k in ("CA", "CB", "OG1", "HG1")],
        **{f"sugar_hydroxyl_{n}": [sugar[k] for k in (neighbor, f"C{n}", f"O{n}", f"HO{n}")]
           for n, neighbor in ((3, "C2"), (4, "C3"), (6, "C5"))},
        **{f"ring_torsion_{i + 1}": [rings[(i + j) % 6] for j in range(4)] for i in range(6)},
    }
    bonds = {
        "C1_ND2_A": (sugar["C1"], asn["ND2"]),
        "CG_ND2_A": (asn["CG"], asn["ND2"]),
    }
    angles = {
        "CG_ND2_C1_deg": (asn["CG"], asn["ND2"], sugar["C1"]),
        "CB_CG_ND2_deg": (asn["CB"], asn["CG"], asn["ND2"]),
        "ND2_C1_O5_deg": (asn["ND2"], sugar["C1"], sugar["O5"]),
    }
    traj = md.Trajectory(xyz / 10., g.top)
    frame[list(torsions)] = np.rad2deg(md.compute_dihedrals(traj, list(torsions.values()), periodic=False))
    frame[list(bonds)] = 10. * md.compute_distances(traj, list(bonds.values()), periodic=False)
    frame[list(angles)] = np.rad2deg(md.compute_angles(traj, list(angles.values()), periodic=False))
    return {**g.torsions, **torsions}, {**bonds, **angles}


def hydrogen_bonds(xyz, g):
    d, h, a = g.hbond_triplets.T
    contacts, group = np.unique(np.column_stack([d, a]), axis=0, return_inverse=True)
    labels = atom_labels(g.top)
    names = [f"{labels[i]} -> {labels[j]}" for i, j in contacts]
    active = np.empty((len(xyz), len(names)), dtype=bool)
    for start in range(0, len(xyz), 1000):
        block = xyz[start:start + 1000]
        dh, ah = block[:, d] - block[:, h], block[:, a] - block[:, h]
        cos = (dh * ah).sum(axis=2) / (np.linalg.norm(dh, axis=2) * np.linalg.norm(ah, axis=2))
        valid = (cos <= np.cos(np.deg2rad(150.))) & (np.linalg.norm(block[:, d] - block[:, a], axis=2) <= 3.5)
        links = active[start:start + len(block)]
        for i in range(len(names)):
            links[:, i] = valid[:, group == i].any(axis=1)
    return names, active


def angular_gap(values, left, right):
    return np.abs(wrap(values[right] - values[left]))


class PairSearch:
    def __init__(self, frame, xyz, g, geometry_keys, active):
        self.frame = frame
        self.xyz = xyz
        self.heavy = centered_coordinates(xyz, g.heavy)
        self.backbone = centered_coordinates(xyz, g.backbone)
        self.ring = centered_coordinates(xyz, g.ring)
        self.angle = {key: frame[key].to_numpy() for key in (*LINK, *BACKBONE, *EXTRA, AMIDE)}
        self.backbone_angles = frame[list(BACKBONE)].to_numpy()
        self.omegas = frame[frame.columns[frame.columns.str.startswith("omega_")]].to_numpy()
        self.hydroxyls = frame[frame.columns[frame.columns.str.contains("_hydroxyl(?:_|$)", regex=True)]].to_numpy()
        self.geometry = {key: frame[key].to_numpy() for key in geometry_keys}
        self.replica = frame.replica.to_numpy()
        self.time = frame.time_ps.to_numpy()
        self.state = frame.state_code.to_numpy()
        self.eligible = ~frame.excluded_prior.to_numpy()
        self.q, self.theta = (frame[k].to_numpy() for k in ("ring_Q_A", "ring_theta_deg"))
        self.chair = np.select((self.theta <= 45., self.theta >= 135.), (1, -1), default=0)
        self.active = active

    def metrics(self, left, right, target):
        link = tuple(key for key in LINK if key != target) + (AMIDE,)
        links = np.column_stack([angular_gap(self.angle[k], left, right) for k in link])
        local = np.column_stack([angular_gap(self.angle[k], left, right) for k in EXTRA])
        bb = angular_gap(self.backbone_angles, left, right)
        bb_rms = np.sqrt(np.mean(bb**2, axis=1))
        bb_fit = pairwise_rmsd(self.backbone[left], self.backbone[right])
        ring_fit = pairwise_rmsd(self.ring[left], self.ring[right])
        heavy_fit = pairwise_rmsd(self.heavy[left], self.heavy[right])
        q_gap, theta_gap = np.abs(self.q[left] - self.q[right]), np.abs(self.theta[left] - self.theta[right])
        ring_match = ((self.chair[left] != 0) & (self.chair[left] == self.chair[right])
                      & (q_gap <= RING_LIMITS[0]) & (theta_gap <= RING_LIMITS[1]) & (ring_fit <= RING_LIMITS[2]))
        omega_gap = angular_gap(self.omegas, left, right)
        hydroxyl_gap = angular_gap(self.hydroxyls, left, right)
        hydroxyl_rms = np.sqrt(np.mean(hydroxyl_gap**2, axis=1))
        hydroxyl_max = hydroxyl_gap.max(axis=1)
        hbond_a, hbond_b = self.active[left].sum(axis=1), self.active[right].sum(axis=1)
        hb_gap = np.logical_xor(self.active[left], self.active[right]).sum(axis=1)
        local_geometry = {k: np.abs(v[left] - v[right]) for k, v in self.geometry.items()}
        score = (np.mean((links / 15.)**2, axis=1) + np.mean((local / 20.)**2, axis=1)
                 + (bb_rms / 15.)**2 + (bb_fit / .50)**2
                 + .15 * ((q_gap / .12)**2 + (theta_gap / 15.)**2 + (ring_fit / .12)**2)
                 + .12 * np.mean((omega_gap / 20.)**2, axis=1)
                 + .55 * (hydroxyl_rms / 50.)**2 + .55 * (hydroxyl_max / 80.)**2
                 + .06 * sum((v / (.07 if k.endswith("_A") else 10.))**2 for k, v in local_geometry.items())
                 + .45 * hb_gap)
        result = pd.DataFrame({
            "left": left, "right": right, "target_change_abs_deg": angular_gap(self.angle[target], left, right),
            "local_torsion_max_deg": local.max(axis=1), "non_target_link_max_deg": links.max(axis=1),
            "backbone_torsion_RMS_difference_deg": bb_rms, "backbone_torsion_max_difference_deg": bb.max(axis=1),
            "backbone_RMSD_A": bb_fit, "heavy_RMSD_A": heavy_fit, "ring_RMSD_A": ring_fit,
            "ring_Q_abs_difference_A": q_gap, "ring_theta_abs_difference_deg": theta_gap,
            "same_chair_and_ring_match": ring_match, "hbond_identity_changes": hb_gap,
            "hbond_count_A": hbond_a, "hbond_count_B": hbond_b,
            "hydroxyl_torsion_RMS_difference_deg": hydroxyl_rms,
            "hydroxyl_torsion_max_difference_deg": hydroxyl_max,
            "peptide_omega_max_difference_deg": omega_gap.max(axis=1), "geometry_score": score,
            **{f"{k}_abs_difference": v for k, v in local_geometry.items()},
        })
        eligible = (ring_match & (heavy_fit >= MIN_DUPLICATE_A) & (bb.max(axis=1) <= 50.)
                    & (links[:, link.index("linkage_psi")] <= 18.)
                    & ((self.replica[left] != self.replica[right])
                       | (np.abs(self.time[left] - self.time[right]) >= 750)))
        tier = np.full(len(result), len(LIMITS))
        values = result[list(CRITERIA)].to_numpy()
        for rank in reversed(range(len(LIMITS))):
            tier[eligible & (values <= tuple(LIMITS.values())[rank]).all(axis=1)] = rank
        result["tier_rank"] = tier
        return result

    def candidates(self, name):
        mask, target = TARGETS[name]
        controls = [k for k in LINK if k != target] + [AMIDE, *EXTRA]
        thresholds = [18.] * 4 + [30.] * 3
        chord = 2. * np.sin(np.deg2rad(thresholds) / 2.)
        angles = np.deg2rad(np.column_stack([self.angle[k] for k in controls]))
        # A box in sine/cosine space contains every pair satisfying the angular bounds.
        tree_features = (np.stack([np.sin(angles), np.cos(angles)], axis=2)
                         / chord[None, :, None]).reshape(len(angles), -1)
        kept = []
        checked = 0
        for state in range(8):
            if state & mask:
                continue
            low = np.flatnonzero(self.eligible & (self.state == state) & (self.chair != 0))
            high = np.flatnonzero(self.eligible & (self.state == (state | mask)) & (self.chair != 0))
            tree = cKDTree(tree_features[high])
            for start in range(0, len(low), 256):
                query = low[start:start + 256]
                neighbors = tree.query_ball_point(tree_features[query], 1. + 1e-10, p=np.inf, workers=2)
                lengths = np.fromiter(map(len, neighbors), dtype=int, count=len(query))
                if not lengths.any():
                    continue
                left, right = np.repeat(query, lengths), high[np.concatenate(neighbors).astype(int)]
                gaps = np.column_stack([angular_gap(self.angle[k], left, right) for k in controls])
                bb = angular_gap(self.backbone_angles, left, right)
                possible = ((gaps <= thresholds).all(axis=1) & (self.chair[left] == self.chair[right])
                            & (np.abs(self.q[left] - self.q[right]) <= RING_LIMITS[0])
                            & (np.abs(self.theta[left] - self.theta[right]) <= RING_LIMITS[1])
                            & (np.mean(bb**2, axis=1) <= 18.**2) & (bb.max(axis=1) <= 50.)
                            & ((self.replica[left] != self.replica[right])
                               | (np.abs(self.time[left] - self.time[right]) >= 750)))
                left, right = left[possible], right[possible]
                checked += len(left)
                if len(left):
                    result = self.metrics(left, right, target)
                    kept.append(result.loc[result.tier_rank < len(LIMITS)])
        result = pd.concat(kept, ignore_index=True) if kept else pd.DataFrame()
        print(f"{name}: {checked:,} geometry comparisons; {len(result):,} pass a tier", flush=True)
        return result


def pick(search, old, frozen):
    catalog = []
    chosen = {}
    saved = set(frozen)
    episode = search.frame.phi_episode.to_numpy()
    for name in TARGETS:
        pool = search.candidates(name)
        endpoint_ids = set()
        a_frames = {idx for idx, label in frozen.items() if label.startswith("A")}
        if len(pool):
            pool["reused_A_endpoints"] = pool.left.isin(a_frames).astype(int) + pool.right.isin(a_frames).astype(int)
            pool["cross_replica"] = search.replica[pool.left] != search.replica[pool.right]
        for row in old.loc[old.target == name].itertuples():
            if pool.empty:
                continue
            slotted = pool.copy()
            original_left, original_right = row.left, row.right
            slotted["same_state_context"] = search.state[slotted.left] == search.state[original_left]
            slotted["same_phi_sign"] = (search.state[slotted.left] & 4) == (search.state[original_left] & 4)
            slotted["same_positive_phi_episode"] = (name != "phi") | (
                (search.replica[slotted.right] == search.replica[original_right])
                & (episode[slotted.right] == episode[original_right]))
            slotted["hydroxyl_band"] = np.searchsorted((60., 90.), slotted.hydroxyl_torsion_max_difference_deg)
            slotted["large_hydroxyl_change"] = slotted.hydroxyl_band == 2
            positive_chi1 = name == "chi1" and bool(search.state[original_left] & 4)
            for rank, tier in enumerate(LIMITS):
                level = slotted.loc[slotted.tier_rank == rank]
                same_context = level.loc[level.same_state_context & level.same_positive_phi_episode]
                catalog.append(dict(pair_id=row.pair_id, tier=tier, any_context=len(level),
                                    original_state_context=int(level.same_state_context.sum()),
                                    original_state_and_phi_episode=len(same_context),
                                    original_context_hydroxyl_le_60_and_same_hbonds=int(
                                        ((same_context.hydroxyl_band == 0) & (same_context.hbond_identity_changes == 0)).sum()),
                                    lowest_hydroxyl_max_difference_deg_in_original_context=
                                    same_context.hydroxyl_torsion_max_difference_deg.min(),
                                    same_phi_sign_hydroxyl_le_90=int((level.same_phi_sign & ~level.large_hydroxyl_change).sum())))
            # Keep the rare positive-phi chi1 probe, but prefer a different chi2 context or
            # documented tier before accepting a large unwanted hydroxyl reorientation.
            priority = ["tier_rank", "same_state_context", "same_positive_phi_episode"]
            ascending = [True, False, False]
            if positive_chi1:
                priority = ["same_phi_sign", "large_hydroxyl_change", "tier_rank", "same_state_context"]
                ascending = [False, True, True, False]
            ordered = slotted.sort_values(
                [*priority, "hydroxyl_band", "hbond_identity_changes", "geometry_score",
                 "reused_A_endpoints", "cross_replica", "left", "right"],
                ascending=[*ascending, True, True, True, False, False, True, True])
            for option in ordered.itertuples(index=False):
                endpoints = (option.left, option.right)
                if endpoint_ids.intersection(endpoints):
                    continue
                if any(
                    search.replica[i] == search.replica[j] and abs(search.time[i] - search.time[j]) < 200
                    for i in endpoints for j in endpoint_ids
                ):
                    continue
                reference = sorted(saved)
                if any(rmsd_to_centered(search.heavy[reference], search.heavy[i]).min() < MIN_DUPLICATE_A
                       for i in endpoints if i not in saved):
                    continue
                chosen[row.pair_id] = option._asdict()
                endpoint_ids.update(endpoints)
                saved.update(endpoints)
                break
    return chosen, catalog


def snapshot(directory):
    paths = [directory / "dataset_A.csv", directory / "dataset_B_pairs.csv",
             directory / "unique_conformers.csv", *sorted((directory / "conformers").glob("*"))]
    return {str(p.relative_to(directory)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths if p.is_file()}


def read_frozen_frames(base):
    local = base / "frame_state_assignments.csv"
    if local.is_file():
        return pd.read_csv(local)
    fragments = sorted((base / "frame_state_assignments").glob("*.csv.gz"))
    if not fragments:
        raise FileNotFoundError(f"No frozen frame assignments in {base}")
    return pd.concat((pd.read_csv(path) for path in fragments), ignore_index=True)


def load_frozen(base, g):
    frame, xyz = load_inputs(g)
    frozen = read_frozen_frames(base)
    key = ["replica", "time_ps", "frame_id", "state_code"]
    if not frame[key].equals(frozen[key]):
        raise ValueError("The raw trajectory and frozen test set frame identifiers disagree")
    for name in ("cluster", "phi_episode", "visit_id", "separated_visit", "excluded_prior", "prior_min_heavy_RMSD_A"):
        frame[name] = frozen[name]
    index = {(r, t): i for i, (r, t) in enumerate(zip(frame.replica, frame.time_ps))}
    old = pd.read_csv(base / "dataset_B_pairs.csv")
    for col, end in (("left", "A"), ("right", "B")):
        old[col] = [index[k] for k in zip(old[f"replica_{end}"], old[f"time_{end}_ps"])]
    manifest = pd.read_csv(base / "unique_conformers.csv")
    ids = {index[(r.replica, r.time_ps)]: r.conformer_id for r in manifest.itertuples()}
    if len(ids) != len(manifest) or sum(label.startswith("A") for label in ids.values()) != 24 or len(old) != 9:
        raise ValueError("Unexpected size of the frozen A/B benchmark")
    return frame, xyz, old, ids


def write_structures(out, search, ids, original):
    top = PDBFile(str(SYSTEM / "solute.pdb")).topology
    elements = [atom.element.symbol for atom in top.atoms()]
    (out / "new_conformers").mkdir()
    paths = {}
    for i, label in ids.items():
        is_new = i not in original
        prefix = "new_conformers/" if is_new else "../conformers/"
        pdb, xyz = (f"{prefix}{label}.{suffix}" for suffix in ("pdb", "xyz"))
        paths[i] = (pdb, xyz)
        if not is_new:
            continue
        coords = search.xyz[i].astype(float)
        with (out / pdb).open("x") as handle:
            PDBFile.writeFile(top, coords * unit.angstrom, handle, keepIds=True)
        row = search.frame.loc[i]
        with (out / xyz).open("x") as handle:
            handle.write(f"{N_SOLUTE}\n{label} charge=0 multiplicity=1 units=angstrom "
                         f"{row.replica} frame={row.frame_id} time_ps={row.time_ps} unoptimized\n")
            for symbol, p in zip(elements, coords):
                handle.write(f"{symbol:2s} {p[0]:.9f} {p[1]:.9f} {p[2]:.9f}\n")
        written = np.loadtxt(out / xyz, skiprows=2, usecols=(1, 2, 3))
        pdb_coords = PDBFile(str(out / pdb)).getPositions(asNumpy=True).value_in_unit(unit.angstrom)
        if not np.allclose(written, coords, atol=1e-8, rtol=0) or not np.allclose(pdb_coords, coords, atol=.00051, rtol=0):
            raise ValueError(f"Coordinate export differs from the raw trajectory for {label}")
    return paths


def export(out, search, old, chosen, frozen, torsions, local, hbond_names):
    ids = dict(frozen)
    used = {i for option in chosen.values() for i in (option["left"], option["right"])}
    ids.update({i: f"BR{n:02d}" for n, i in enumerate(sorted(used - ids.keys()), 1)})
    paths = write_structures(out, search, {i: ids[i] for i in used}, frozen)
    angles, contacts, pairs, comparisons, conformers = [], [], [], [], []
    for prior in old.itertuples():
        target = prior.target_dihedral
        original = search.metrics(np.array([prior.left]), np.array([prior.right]), target).iloc[0].to_dict()
        current = chosen.get(prior.pair_id)
        comp = {"pair_id": prior.pair_id, "target": prior.target, "priority_review": prior.pair_id in FOCUS}
        detailed = [("original", original)] + ([("refined", current)] if current else [])
        for version, metrics in detailed:
            a, b = int(metrics["left"]), int(metrics["right"])
            row_a, row_b = search.frame.loc[a], search.frame.loc[b]
            rank = int(metrics["tier_rank"])
            tier = tuple(LIMITS)[rank] if rank < len(LIMITS) else "outside_refinement_limits"
            summary = {k: v for k, v in metrics.items() if k not in
                       {"left", "right", "tier_rank", "same_positive_phi_episode", "same_state_context",
                        "same_phi_sign", "hydroxyl_band", "large_hydroxyl_change"}}
            summary.update(pair_id=prior.pair_id, target=prior.target, target_dihedral=target,
                           conformer_A=ids[a], conformer_B=ids[b], matching_tier=tier,
                           state_A=CHART_LABELS[row_a.state_code], state_B=CHART_LABELS[row_b.state_code],
                           replica_A=row_a.replica, replica_B=row_b.replica, time_A_ps=row_a.time_ps,
                           time_B_ps=row_b.time_ps, target_A_deg=row_a[target], target_B_deg=row_b[target],
                           frame_A_zero_based=row_a.frame_id, frame_B_zero_based=row_b.frame_id,
                           phi_episode_A=row_a.phi_episode, phi_episode_B=row_b.phi_episode,
                           chair_A=int(search.chair[a]), chair_B=int(search.chair[b]),
                           reused_A_endpoints=sum(ids[i].startswith("A") for i in (a, b)))
            comp.update({f"{version}_{k}": v for k, v in summary.items() if k not in {"pair_id", "target", "target_dihedral"}})
            for name in torsions:
                a_angle, b_angle = row_a[name], row_b[name]
                diff = float(wrap(b_angle - a_angle))
                summary[f"{name}_abs_difference_deg"] = abs(diff)
                angles.append(dict(pair_id=prior.pair_id, version=version, dihedral=name, is_target=name == target,
                                   angle_A_deg=a_angle, angle_B_deg=b_angle, signed_B_minus_A_deg=diff,
                                   abs_difference_deg=abs(diff)))
                if name in EXTRA:
                    comp[f"{version}_{name}_difference_deg"] = abs(diff)
            for k, name in enumerate(hbond_names):
                if search.active[a, k] or search.active[b, k]:
                    contacts.append(dict(pair_id=prior.pair_id, version=version, donor_acceptor=name,
                                         present_A=search.active[a, k], present_B=search.active[b, k]))
            if version == "refined":
                exceeded = [k for k, v in zip(CRITERIA, LIMITS["strict"]) if summary[k] > v]
                if exceeded and prior.target == "chi1" and metrics["same_phi_sign"] and search.state[a] & 4:
                    reason = "Preserve the positive-phi probe while prioritizing a maximum hydroxyl rotation <= 90 deg"
                else:
                    reason = "No strict pair remained under the state and structure diversity priorities"
                summary["relaxation_reason"] = (reason + "; strict exceedances: " + "; ".join(exceeded)) if exceeded else ""
                summary["residual_confounding"] = "; ".join(
                    note for condition, note in (
                        (summary["hydroxyl_torsion_max_difference_deg"] > 90., "hydroxyl rotation exceeds 90 deg"),
                        (summary["hbond_identity_changes"] > 0, "intramolecular hydrogen-bond identities differ"),
                    ) if condition)
                summary["same_original_state_context"] = bool(metrics["same_state_context"])
                summary["same_original_positive_phi_episode"] = bool(metrics["same_positive_phi_episode"]) if prior.target == "phi" else None
                pairs.append(summary)
        comp["selection_status"] = ("kept" if current and (prior.left, prior.right) ==
                                   (current["left"], current["right"]) else "replaced" if current else "unmatched")
        comparisons.append(comp)
    for i in sorted(used, key=ids.get):
        row = search.frame.loc[i]
        path, slot = source_for(row.replica, int(row.time_ps))
        for name, indices in torsions.items():
            if abs(wrap(dihedral(search.xyz[i].astype(float), indices) - row[name])) > .05:
                raise ValueError(f"Coordinates and angular labels disagree for {ids[i]} {name}")
        conformers.append(dict(conformer_id=ids[i], coordinate_is_new=i not in frozen,
                               replica=row.replica, frame_id_zero_based=row.frame_id, time_ps=row.time_ps,
                               cluster_id=f"S{row.state_code}_C{row.cluster}", state_code=row.state_code,
                               visit_id=row.visit_id, separated_visit_group=row.separated_visit,
                               phi_episode=row.phi_episode, source_dcd=str(path.relative_to(WORKSPACE)),
                               source_block_frame_zero_based=slot, pdb_file=paths[i][0], xyz_file=paths[i][1],
                               prior_min_heavy_RMSD_A=row.prior_min_heavy_RMSD_A,
                               matched_pairs=";".join(slot for slot, pair in chosen.items()
                                                      if i in (pair["left"], pair["right"])),
                               **{k: row[k] for k in (*torsions, *local, "ring_Q_A", "ring_theta_deg", "ring_phase_deg")}))
    objects = {"dataset_B_refined_pairs": pairs, "before_after": comparisons, "torsion_differences": angles,
               "intramolecular_hbonds": contacts, "refined_conformer_manifest": conformers}
    for name, rows in objects.items():
        pd.DataFrame(rows).to_csv(out / f"{name}.csv", index=False)
    return pd.DataFrame(pairs), pd.DataFrame(comparisons), len(used - frozen.keys())


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, default=OUT / "matched_B_refinement")
    args = cli.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Use a new output directory: {args.output}")
    before = snapshot(OUT)
    g = geometry()
    frame, xyz, old, ids = load_frozen(OUT, g)
    torsions, local = local_features(g, frame, xyz)
    hbond_names, active = hydrogen_bonds(xyz, g)
    search = PairSearch(frame, xyz, g, local, active)
    chosen, catalog = pick(search, old, ids)
    stage = Path(tempfile.mkdtemp(prefix=f".{args.output.name}-", dir=args.output.parent))
    pairs, comp, n_new = export(stage, search, old, chosen, ids, torsions, local, hbond_names)
    pd.DataFrame(catalog).to_csv(stage / "eligible_pair_counts.csv", index=False)
    labels = atom_labels(g.top)
    definitions = {key: [labels[i] for i in values] for key, values in {**torsions, **local}.items()}
    metadata = dict(angle_and_local_geometry_atoms=definitions, frozen_input_sha256=before, tier_metrics=CRITERIA,
                    tier_thresholds=LIMITS, ring_limits=dict(Q_A=RING_LIMITS[0], theta_deg=RING_LIMITS[1],
                                                            ring_RMSD_A=RING_LIMITS[2]),
                    frames=len(frame), nonexcluded_core_frames=int(((frame.state_code >= 0) & ~frame.excluded_prior).sum()),
                    original_pairs=len(old), refined_pairs=len(pairs), new_xyz_pdb=n_new,
                    strict_pairs=int((pairs.matching_tier == "strict").sum()) if len(pairs) else 0,
                    untouched_dataset_A_and_original_B=snapshot(OUT) == before)
    if not metadata["untouched_dataset_A_and_original_B"]:
        raise RuntimeError("The original benchmark changed during refinement")
    (stage / "refinement_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    stage.rename(args.output)
    print(f"{len(pairs)} matched pairs, {n_new} new geometries; output {args.output}", flush=True)


if __name__ == "__main__":
    main()
