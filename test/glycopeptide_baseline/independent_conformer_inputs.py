"""Trajectories, state cores, visits and prior-diagnostic exclusions."""

import csv
import json
from pathlib import Path

from mdtraj.formats import DCDTrajectoryFile
import numpy as np
import pandas as pd

from extended_replica_geometry import (
    BLOCK_PS, N_SOLUTE, REPLICAS, ROOT, STRIDE_PS, make_whole, rmsd_to_centered,
)
from extended_replica_statistics import BURN_PS, wrap

ARCHIVE = ROOT / "replicas_100ns"
INPUT = ARCHIVE / "analysis" / "100ns"
SCREEN = ROOT.parent / "asn_bglcna_followup" / "parallel_conformer_screen"
WORKSPACE = ROOT.parent
LINK = ("linkage_phi", "linkage_psi", "asn_chi1", "asn_chi2")
BACKBONE = tuple(f"{r}_backbone_{a}" for r in ("asn", "ala", "thr") for a in ("phi", "psi"))
KEYS = ("phi_sign", "chi1_rotamer", "chi2_sign")
STATES = tuple((p, a, b) for p in ("neg", "pos") for a in ("g-", "trans") for b in ("neg", "pos"))
CHART_LABELS = tuple(f"φ{p} / {a} / χ₂{b}" for p, a, b in STATES)
CORE_GAP_PS = 100
SUSTAINED_PS = 50
SEPARATED_PS = 1000
PRIOR_DUPLICATE_A = .20


def table(path, frame):
    pd.DataFrame(frame).to_csv(path, index=False)


def state_codes(phi, chi1, chi2, chi2_cut=25.):
    x, y, z = wrap(phi), wrap(chi1), wrap(chi2)
    g = (y >= -90.) & (y <= -30.)
    t = np.abs(y) >= 150.
    result = (x >= 25.).astype(int) * 4 + t.astype(int) * 2 + (z >= chi2_cut).astype(int)
    result[~((np.abs(x) >= 25.) & (g | t) & (np.abs(z) >= chi2_cut))] = -1
    return result


def source_for(replica, time_ps):
    block = (time_ps - 1) // BLOCK_PS * BLOCK_PS
    path = ARCHIVE / replica / f"block_{block:05d}_{block + BLOCK_PS:05d}_ps" / "trajectory.dcd"
    return path, (time_ps - block) // STRIDE_PS - 1


def load_inputs(g):
    keys = ["replica", "time_ps", *g.torsions, "ring_Q_A", "ring_theta_deg", "ring_phase_deg", "C1_ND2_A"]
    meta = json.loads((INPUT / "analysis_metadata.json").read_text())
    if meta["validated_frames"] != 60000 or meta["ns_per_replica"] != 100:
        raise ValueError("This benchmark requires the validated three 100 ns trajectories")
    frame = pd.read_csv(INPUT / "frame_observables.csv", usecols=keys)
    frame = frame.loc[frame.time_ps > BURN_PS, keys].reset_index(drop=True)
    coords = np.empty((len(frame), N_SOLUTE, 3), np.float32)
    for name in REPLICAS:
        indices = frame.index[frame.replica == name].to_numpy()
        times = frame.loc[indices, "time_ps"].to_numpy()
        if not np.array_equal(times, np.arange(BURN_PS + STRIDE_PS, 100001, STRIDE_PS)):
            raise ValueError(f"Discontinuous saved time grid for {name}")
        for i in range(0, len(indices), BLOCK_PS // STRIDE_PS):
            keep = indices[i:i+BLOCK_PS//STRIDE_PS]
            source, j = source_for(name, int(times[i]))
            with DCDTrajectoryFile(str(source)) as handle:
                x, boxes, angles = handle.read(atom_indices=np.arange(N_SOLUTE))
            if (j != 0 or x.shape != (10, N_SOLUTE, 3) or not np.isfinite(x).all()
                    or not np.allclose(angles, 90.) or (boxes <= 0.).any()):
                raise ValueError(f"Invalid coordinates, shape or box in {source}")
            coords[keep] = make_whole(x, boxes, g.unpack_order)
        print(f"Read {len(indices)} whole solute frames for {name}", flush=True)
    frame["state_code"] = state_codes(*(frame[k].to_numpy() for k in ("linkage_phi","asn_chi1","asn_chi2")))
    frame["frame_id"] = frame.time_ps // STRIDE_PS - 1
    if not np.isfinite(frame.drop(columns="replica").to_numpy()).all():
        raise ValueError("Invalid input geometry")
    return frame, coords


def phi_epochs(phi):
    core = np.where(phi <= -25., 0, np.where(phi >= 25., 1, -1))
    saved = np.flatnonzero(core >= 0)
    starts = saved[np.r_[True, np.diff(core[saved]) != 0]]
    return np.searchsorted(starts, np.arange(len(phi)), side="right"), starts, core[starts]


def visits(frame):
    rows, phi_rows = [], []
    next_id = 0
    frame["visit_id"], frame["separated_visit"], frame["phi_episode"] = -1, -1, -1
    for replica, subset in frame.groupby("replica",sort=False):
        ids = subset.index.to_numpy()
        c = subset.state_code.to_numpy()
        t = subset.time_ps.to_numpy()
        epochs, first, signs = phi_epochs(subset.linkage_phi.to_numpy())
        frame.loc[ids,"phi_episode"] = epochs
        for i,(start,stop,sign) in enumerate(zip(first,np.r_[first[1:],len(t)],signs),1):
            phi_rows.append(dict(replica=replica,phi_episode=i,phi_sign=("negative","positive")[sign],
                                 first_core_ps=int(t[start]),last_interval_ps=int(t[stop-1]),
                                 span_ps=int(t[stop-1]-t[start]+STRIDE_PS),
                                 left_censored=bool(i==1),right_censored=bool(i==len(first))))
        cores = np.flatnonzero(c>=0)
        if not len(cores):
            continue
        breaks = (np.diff(c[cores])!=0)|(np.diff(cores)*STRIDE_PS > CORE_GAP_PS + STRIDE_PS)
        visits_by_core = np.split(cores,np.flatnonzero(breaks)+1)
        last_by_state, groups = {}, {}
        for indices in visits_by_core:
            start, stop = indices[[0,-1]]
            code = int(c[start])
            core_ps = len(indices)*STRIDE_PS
            sustained = core_ps >= SUSTAINED_PS
            next_id += 1
            group = -1
            new_group = False
            if sustained:
                last = last_by_state.get(code)
                new_group = last is None or t[start] - last - STRIDE_PS >= SEPARATED_PS
                if new_group:
                    groups[code] = next_id
                group = groups[code]
                last_by_state[code] = t[stop]
            frame.loc[ids[indices],"visit_id"] = next_id
            frame.loc[ids[indices],"separated_visit"] = group
            rows.append(dict(replica=replica,state_code=code,visit_id=next_id,separated_visit=group,
                             starts_separated_visit=new_group,phi_episode=int(epochs[start]),first_ps=t[start],
                             last_ps=t[stop],core_frames=len(indices),core_time_ps=core_ps,
                             span_time_ps=t[stop]-t[start]+STRIDE_PS,sustained=sustained,
                             left_censored=bool(start == cores[0]),right_censored=bool(stop == cores[-1])))
    return pd.DataFrame(rows), pd.DataFrame(phi_rows)


def state_statistics(frame, residence):
    rows = []
    for code, spec in enumerate(STATES):
        for replica in (*REPLICAS, "pooled"):
            keep = np.ones(len(frame),bool) if replica=="pooled" else frame.replica==replica
            selected = frame[keep & (frame.state_code==code)]
            v = residence[(residence.state_code==code)&((residence.replica==replica)|(replica=="pooled"))]
            strict = v[v.sustained]
            isolated = v[v.starts_separated_visit]
            stat = dict(state_code=code,state_label=CHART_LABELS[code],replica=replica,
                        **dict(zip(KEYS,spec)),total_saved_frames=int(np.sum(keep)),
                        state_frames=len(selected),saved_frame_fraction=len(selected)/np.sum(keep),
                        core_time_ps=len(selected)*STRIDE_PS,raw_visits=len(v),
                        sustained_visits=len(strict),time_separated_visits=len(isolated),
                        distinct_phi_episodes=int(strict[["replica","phi_episode"]].drop_duplicates().shape[0]),
                        sustained_span_median_ps=float(strict.span_time_ps.median()) if len(strict) else None,
                        sustained_span_max_ps=int(strict.span_time_ps.max()) if len(strict) else None,
                        sustained_core_time_median_ps=float(strict.core_time_ps.median()) if len(strict) else None,
                        sustained_core_time_max_ps=int(strict.core_time_ps.max()) if len(strict) else None)
            rows.append(stat)
    return pd.DataFrame(rows)


def read_xyz(path, elements):
    with path.open() as handle:
        for line in handle:
            n = int(line)
            label = next(handle).strip()
            atoms = [next(handle).split() for _ in range(n)]
            if n != N_SOLUTE:
                continue
            if [row[0] for row in atoms] != elements:
                raise ValueError(f"Prior geometry has unexpected atom order in {path}")
            yield label.split()[0], np.array([row[1:] for row in atoms],dtype=float)


def exclude_old(frame, centered, g):
    elements = [a.element.symbol for a in g.top.atoms]
    old_files = sorted(set(SCREEN.rglob("glycopeptide_qm_candidates.xyz")) | set(SCREEN.rglob("structures.xyz")))
    catalog = []
    distance = np.full(len(frame),np.inf)
    used = set()
    for path in old_files:
        for label, xyz in read_xyz(path,elements):
            signature = xyz.round(6).tobytes()
            if signature in used:
                continue
            used.add(signature)
            x = xyz[g.heavy]
            x -= x.mean(axis=0)
            np.minimum(distance,rmsd_to_centered(centered,x),out=distance)
            catalog.append(dict(kind="previous_geometry",frame=label,path=str(path.relative_to(WORKSPACE))))
    diagnostics = sorted(set(SCREEN.rglob("comparison.csv")) | set(SCREEN.rglob("three_model_energy_gaps.csv")))
    catalog.extend(dict(kind="prior_diagnostic_result",frame="",path=str(path.relative_to(WORKSPACE))) for path in diagnostics)
    exact = set()
    metadata = sorted(set(SCREEN.rglob("glycopeptide_qm_candidates.csv")) | set(SCREEN.rglob("selected_frames.csv")))
    archives = {(ROOT / name).resolve() for name in ("replicas_20ns","replicas_100ns")}
    for path in metadata:
        with path.open(newline="") as file:
            for row in csv.DictReader(file):
                source = row.get("dcd_path") or row.get("source_path")
                index = row.get("dcd_frame_zero_based") or row.get("frame_index_zero_based")
                if not source or index is None:
                    continue
                real = (WORKSPACE/source).resolve()
                if not any(parent in real.parents for parent in archives):
                    continue
                block = real.parent.name.split("_")
                t = int(block[1])+(int(index)+1)*STRIDE_PS
                exact.add((real.parent.parent.name,t))
    provenance = np.array([(r,int(t)) in exact for r,t in zip(frame.replica,frame.time_ps)])
    frame["prior_min_heavy_RMSD_A"] = distance
    frame["prior_exact_frame"] = provenance
    frame["excluded_prior"] = provenance | (distance < PRIOR_DUPLICATE_A)
    return catalog
