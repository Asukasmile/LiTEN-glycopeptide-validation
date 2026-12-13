"""Load and validate CHARMM blocks, then calculate periodic structural observables."""

import csv
import json
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import mdtraj as md
from mdtraj.formats import DCDTrajectoryFile
import numpy as np
from openmm.app import CharmmPsfFile, PDBFile

from analyze_replicas import angle_delta, residue_indices

ROOT = Path(__file__).resolve().parent
SYSTEM = ROOT / "system"
REPLICAS = ("replica_01", "replica_02", "replica_03")
STRIDE_PS = 5
BLOCK_PS = 50
N_SOLUTE = 77


@dataclass
class Geometry:
    top: md.Topology
    torsions: dict
    ring: list
    oxygen: np.ndarray
    sites: dict
    unpack_order: list
    bonds: np.ndarray
    heavy: np.ndarray
    backbone: np.ndarray
    glycan: np.ndarray
    asn_side: np.ndarray
    hbond_triplets: np.ndarray


def atom_labels(top):
    return [f"{a.residue.name}{a.residue.index + 1}_{a.name}" for a in top.atoms]


def geometry():
    info = json.loads((SYSTEM / "build.json").read_text())
    top = CharmmPsfFile(str(SYSTEM / "solute.psf")).topology
    atoms = list(top.atoms())
    if len(atoms) != N_SOLUTE:
        raise ValueError("Incorrect solute PSF for the trajectory")
    residues = [{a.name: a.index for a in r.atoms()} for r in top.residues()]
    asn, ala, thr, sugar = residues
    torsions = {"linkage_phi": info["phi_atom_indices"], "linkage_psi": info["psi_atom_indices"],
                **residue_indices(top)}
    torsions.update({
        "ala_backbone_phi": [asn["C"], ala["N"], ala["CA"], ala["C"]],
        "ala_backbone_psi": [ala["N"], ala["CA"], ala["C"], thr["N"]],
        "thr_backbone_phi": [ala["C"], thr["N"], thr["CA"], thr["C"]],
        "thr_backbone_psi": [thr[k] for k in ("N", "CA", "C", "NT")],
        "thr_chi1": [thr[k] for k in ("N", "CA", "CB", "OG1")],
        "sugar_hydroxymethyl": [sugar[k] for k in ("O5", "C5", "C6", "O6")],
        "sugar_acetamide": [sugar[k] for k in ("C1", "C2", "N", "C")],
    })
    graph = [set() for _ in atoms]
    for a, b in top.bonds():
        graph[a.index].add(b.index)
        graph[b.index].add(a.index)
    queue, done, order = deque([0]), {0}, []
    while queue:
        i = queue.popleft()
        for j in sorted(graph[i] - done):
            queue.append(j)
            done.add(j)
            order.append((i, j))
    if len(done) != N_SOLUTE:
        raise ValueError("Solute topology is not one bonded molecule")
    symbols = [a.element.symbol for a in atoms]
    # All solute nitrogens in this topology are amide nitrogens.
    acceptors = {i for i, s in enumerate(symbols) if s == "O"}
    triplets = []
    for donor, sym in enumerate(symbols):
        if sym not in {"O", "N"}:
            continue
        close = {donor} | graph[donor] | set().union(*(graph[j] for j in graph[donor]))
        triplets.extend((donor, h, a) for h in sorted(graph[donor]) if symbols[h] == "H"
                        for a in sorted(acceptors - close))
    boxed = list(PDBFile(str(SYSTEM / "solvated.pdb")).topology.atoms())
    terminal_aliases = {46: "HM1", 47: "HM2", 48: "HM3"}
    if [(a.name, a.element.symbol) for a in boxed[:N_SOLUTE]] != [
            (terminal_aliases.get(a.index, a.name), a.element.symbol) for a in atoms]:
        raise ValueError("PSF and solvated PDB disagree on solute atom order")
    oxygen = np.array([a.index for a in boxed[N_SOLUTE:] if a.element.symbol == "O"])
    if len(oxygen) != info["waters"]:
        raise ValueError("Water-oxygen count does not match the system metadata")
    heavy = np.array([i for i, s in enumerate(symbols) if s != "H"])
    backbone_names = {"N", "CA", "C", "O", "CAY", "CY", "OY", "NT", "CAT"}
    backbone = np.array([a.index for a in atoms if a.residue.index < 3 and a.name in backbone_names])
    glycan = np.array([a.index for a in atoms if a.residue.index == 3 and a.index in heavy])
    asn_side = np.array([asn[k] for k in ("CB", "CG", "OD1", "ND2")])
    sites = {"asn_OD1": asn["OD1"], "asn_ND2": asn["ND2"],
             **{f"sugar_{k}": sugar[k] for k in ("O5", "O3", "O4", "O6")}}
    bonds = np.array([(a.index, b.index) for a, b in top.bonds()])
    return Geometry(md.Topology.from_openmm(top), torsions, info["sugar_ring_atom_indices"],
                    oxygen, sites, order, bonds, heavy, backbone, glycan, asn_side, np.array(triplets))


def make_whole(xyz, edges, order):
    output = xyz.copy()
    for i, j in order:
        delta = xyz[:, j] - xyz[:, i]
        delta -= edges * np.rint(delta / edges)
        output[:, j] = output[:, i] + delta
    return output


def ring_puckering(ring):
    r = ring - ring.mean(axis=1, keepdims=True)
    a = 2 * np.pi * np.arange(6) / 6
    sine = np.einsum("a,fad->fd", np.sin(a), r)
    cosine = np.einsum("a,fad->fd", np.cos(a), r)
    normal = np.cross(sine, cosine)
    z = np.einsum("fad,fd->fa", r, normal / np.linalg.norm(normal, axis=1)[:, None])
    qx = (z @ np.cos(2 * a)) / np.sqrt(3.)
    qy = -(z @ np.sin(2 * a)) / np.sqrt(3.)
    q3 = (z @ (-1.)**np.arange(6)) / np.sqrt(6.)
    return np.sqrt(qx*qx + qy*qy + q3*q3), np.degrees(np.arctan2(np.hypot(qx, qy), q3)), np.degrees(np.arctan2(qy, qx))


def hydration_and_hbonds(boxed, whole, edges, g):
    delta = boxed[:, g.oxygen, None, :] - whole[:, None, list(g.sites.values()), :]
    delta -= edges[:, None, None, :] * np.rint(delta / edges[:, None, None, :])
    distances = np.linalg.norm(delta, axis=-1)
    near = distances <= 3.5
    results = {f"water_O_within_3_5_A_{site}": near[:, :, i].sum(axis=1) for i, site in enumerate(g.sites)}
    results.update({f"nearest_water_O_A_{site}": distances[:, :, i].min(axis=1) for i, site in enumerate(g.sites)})
    results["waters_near_both_ND2_and_O5"] = (near[:, :, 1] & near[:, :, 2]).sum(axis=1)
    d, h, a = g.hbond_triplets.T
    dh, ah = whole[:, d] - whole[:, h], whole[:, a] - whole[:, h]
    cosine = np.sum(dh * ah, axis=-1) / (np.linalg.norm(dh, axis=-1) * np.linalg.norm(ah, axis=-1))
    occupancy = (cosine <= np.cos(np.deg2rad(150))) & (np.linalg.norm(whole[:, d] - whole[:, a], axis=-1) <= 3.5)
    groups = {}
    for i, (donor, _, acceptor) in enumerate(g.hbond_triplets):
        groups.setdefault((donor, acceptor), []).append(i)
    pairs = list(groups)
    links = np.column_stack([occupancy[:, groups[p]].any(axis=1) for p in pairs])
    results["intramolecular_hbond_count"] = links.sum(axis=1)
    return results, pairs, links


def read_replica(directory, end_ps, g, start_ps=0):
    complete_coords, complete_table, hbond_blocks = [], [], []
    pairs = None
    for start in range(start_ps, end_ps, BLOCK_PS):
        stop = start + BLOCK_PS
        block = directory / f"block_{start:05d}_{stop:05d}_ps"
        with (block / "trace.csv").open(newline="") as f:
            trace = list(csv.DictReader(f))
        if [int(row["production_ps"]) for row in trace] != list(range(start + 1, stop + 1)):
            raise ValueError(f"Discontinuous time axis: {block}")
        checks = ("phi_deg", "psi_deg", "C1_ND2_A", "potential_kj_mol", "box_volume_nm3")
        values = {k: np.array([float(row[k]) for row in trace]) for k in checks}
        if not all(np.isfinite(s).all() for s in values.values()) or (values["box_volume_nm3"] <= 0).any():
            raise ValueError(f"Invalid recorded observables: {block}")
        with DCDTrajectoryFile(str(block / "trajectory.dcd")) as f:
            boxed, edges, angles = f.read()
        if (boxed.shape != (BLOCK_PS // STRIDE_PS, N_SOLUTE + 3 * len(g.oxygen), 3)
                or not np.isfinite(boxed).all() or not np.isfinite(edges).all()
                or (edges <= 0).any() or not np.allclose(angles, 90., atol=.001)):
            raise ValueError(f"Invalid trajectory or nonorthogonal box: {block}")
        whole = make_whole(boxed[:, :N_SOLUTE], edges, g.unpack_order)
        trj = md.Trajectory(whole / 10., g.top)
        angles = np.rad2deg(md.compute_dihedrals(trj, list(g.torsions.values()), periodic=False))
        columns = {k: angles[:, i].astype(float) for i, k in enumerate(g.torsions)}
        stride_rows = slice(STRIDE_PS - 1, None, STRIDE_PS)
        for key in ("phi", "psi"):
            if np.max(np.abs(angle_delta(columns[f"linkage_{key}"], values[f"{key}_deg"][stride_rows]))) > .05:
                raise ValueError(f"Trace/trajectory mismatch for {key} in {block}")
        i, j = g.torsions["linkage_phi"][1:3]
        bond = np.linalg.norm(whole[:, i] - whole[:, j], axis=1)
        if (np.max(np.abs(bond - values["C1_ND2_A"][stride_rows])) > .002
                or not np.allclose(np.prod(edges / 10., axis=1), values["box_volume_nm3"][stride_rows], atol=.0002)):
            raise ValueError(f"Bond or box did not match the trace in {block}")
        q, theta, phase = ring_puckering(whole[:, g.ring])
        local, pairs, occupancy = hydration_and_hbonds(boxed, whole, edges, g)
        complete_table.append({"time_ps": np.arange(start + STRIDE_PS, stop + 1, STRIDE_PS),
                               **columns, "ring_Q_A": q, "ring_theta_deg": theta, "ring_phase_deg": phase,
                               "C1_ND2_A": bond, "potential_kj_mol": values["potential_kj_mol"][stride_rows],
                               "box_volume_nm3": values["box_volume_nm3"][stride_rows], **local})
        complete_coords.append(whole)
        hbond_blocks.append(occupancy)
    data = {key: np.concatenate([table[key] for table in complete_table]) for key in complete_table[0]}
    return np.concatenate(complete_coords), data, pairs, np.concatenate(hbond_blocks)


def align(xyz, ref, indices):
    centers = xyz[:, indices].mean(axis=1, keepdims=True)
    center = ref[indices].mean(axis=0)
    x = xyz - centers
    u, _, vh = np.linalg.svd(np.einsum("fai,aj->fij", x[:, indices], ref[indices] - center))
    u[:, :, -1] *= np.linalg.det(u @ vh)[:, None]
    return x @ (u @ vh) + center


def rmsd(xyz, ref, indices):
    return np.sqrt(np.mean(np.sum((xyz[:, indices] - ref[indices])**2, axis=2), axis=1))


def rmsd_to_centered(x, y):
    """Exact optimum heavy-atom RMSD for translated-to-zero coordinate arrays."""
    covariance = np.einsum("fai,aj->fij", x, y)
    s = np.linalg.svd(covariance, compute_uv=False)
    sign = np.where(np.linalg.det(covariance) >= 0, 1, -1)
    overlap = s[:, 0] + s[:, 1] + sign * s[:, 2]
    return np.sqrt(np.maximum(0., (np.sum(x*x, axis=(1, 2)) + np.sum(y*y) - 2*overlap) / len(y)))
