"""Evaluate final loss ablation and the archived radius-graph rule."""

import argparse
import inspect
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import torch
from torch_cluster import radius_graph

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "finetuning_degradation"))
import infer as prior
import summarize as metrics


DOMAINS = ("glyco", "qcell", "spice", "spice_supplement", "spice_peptide")


def qcell_records():
    """Cache the exact validation labels once for the checkpoint sweep."""
    cache = ROOT / "validation_cache.npz"
    split = prior.TEST / "qcell_pair_control/split.json"
    data = prior.QCELL.stat()
    identity = f"{prior.sha(split)}:{data.st_size}:{data.st_mtime_ns}"
    if cache.is_file():
        with np.load(cache,allow_pickle=False) as raw:
            if raw["identity"].item() != identity:
                raise ValueError("QCell validation inputs changed after the cache was built")
            bounds=raw["bounds"]
            z,x,f=(raw[key] for key in ("z","pos","force"))
            return [(record,group,z[a:b],x[a:b],e,f[a:b])
                    for record,group,a,b,e in zip(raw["names"],raw["groups"],bounds[:-1],bounds[1:],raw["energy"])]
    rows=list(prior.qcell_inputs())
    temp=cache.with_suffix(".pending")
    with temp.open("wb") as handle:
        np.savez(handle,identity=identity,names=[r[0] for r in rows],groups=[r[1] for r in rows],
                 bounds=np.cumsum([0,*[len(r[2]) for r in rows]]),z=np.concatenate([r[2] for r in rows]),
                 pos=np.concatenate([r[3] for r in rows]),energy=[r[4] for r in rows],force=np.concatenate([r[5] for r in rows]))
    temp.replace(cache)
    return rows


def inputs(domain):
    if domain == "glyco":
        return list(prior.glyco_inputs())
    if domain == "qcell":
        return qcell_records()
    manifest=pd.read_csv(prior.OUT/f"{domain}_selection.csv")
    with np.load(prior.OUT/f"{domain}_selection.npz",allow_pickle=False) as raw:
        z,pos,force=(raw[key] for key in ("z","pos","force"))
    return [(r.record_id,r.molecule,z[r.offset:r.offset+r.n_atoms],pos[r.offset:r.offset+r.n_atoms],
             r.reference_energy_kcal_mol,force[r.offset:r.offset+r.n_atoms]) for r in manifest.itertuples(index=False)]


def prediction(model, records, graph, device, with_force=True, audit=False):
    size = [len(z) for _, _, z, _, _, _ in records]
    ptr = np.cumsum([0, *size])
    dtype = next(model.parameters()).dtype
    z = torch.as_tensor(np.concatenate([r[2] for r in records]), device=device, dtype=torch.long)
    pos = torch.as_tensor(np.concatenate([r[3] for r in records]), device=device, dtype=dtype)
    batch = torch.repeat_interleave(torch.arange(len(records), device=device), torch.tensor(size, device=device))
    if graph == "B":
        edge = radius_graph(pos, r=model.connect.cutoff, batch=batch, loop=model.connect.loop,
                            max_num_neighbors=model.connect.max_neighbors)
    else:
        edge = torch.cat([prior.edges(pos[a:b], model.cutoff) + a for a, b in zip(ptr[:-1], ptr[1:])], dim=1)
    pos.requires_grad_(with_force)
    with torch.set_grad_enabled(with_force):
        energy = model(z=z, pos=pos, batch=batch, edge_index=edge, n_graph=len(records), shift=None).reshape(-1)
        force = -torch.autograd.grad(energy.sum(), pos)[0] if with_force else None
    if not audit:
        return energy, force
    return (energy.detach().cpu().double().numpy() * prior.UNIT,
            np.split(force.detach().cpu().double().numpy() * prior.UNIT, ptr[1:-1]), edge.cpu().numpy())


def predict_domain(run, model, records, domain, graph, device, batch):
    prefix = ROOT / "predictions" / f"{run}_{domain}_{graph}"
    energy_path = prefix.with_suffix(".energy.csv")
    force_path = prefix.with_suffix(".force.csv")
    edge_path = prefix.with_suffix(".edges.csv")
    if not run.startswith("graph_") and energy_path.is_file() and force_path.is_file():
        existing = pd.read_csv(energy_path)
        atom_rows = pd.read_csv(force_path,usecols=["record_id","index"])
        if (existing.record_id.tolist()==[r[0] for r in records] and
            len(atom_rows)==sum(len(r[2]) for r in records) and
            (domain!="glyco" or edge_path.is_file())):
            return "reused_existing"
    energies, forces, adjacency = [], [], []
    for start in range(0, len(records), batch):
        group = records[start:start + batch]
        energy, force, edges = prediction(model, group, graph, device, audit=True)
        offset = 0
        for e, f, (name, identity, z, _, ref_e, ref_f) in zip(energy, force, group):
            energies.append(dict(record_id=name, group=identity, predicted_energy=e, reference_energy=ref_e))
            for i, values in enumerate(f):
                row = dict(record_id=name, group=identity, index=i, z=int(z[i]), **dict(zip(prior.FORCES, values)))
                if ref_f is not None:
                    row.update(zip(metrics.REF, ref_f[i]))
                forces.append(row)
            if domain == "glyco":
                atom_edges = edges[:, (edges[0] >= offset) & (edges[0] < offset + len(z))] - offset
                adjacency.extend(dict(record_id=name, source=int(a), target=int(b)) for a, b in atom_edges.T)
            offset += len(z)
    prior.save_csv(energies, energy_path)
    prior.save_csv(forces, force_path)
    if adjacency:
        prior.save_csv(adjacency, edge_path)
    return str(device)


def stress_test(model, records, run, device, repeats=15):
    perf, sensitivity = [], []
    rng = np.random.default_rng(20261214)
    rotation, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(rotation) < 0:
        rotation[:, 0] *= -1
    perf_batch = records[:8]
    for graph in ("A", "B"):
        rng = np.random.default_rng(20261215)
        for forces in (False, True):
            for _ in range(4):
                prediction(model, perf_batch, graph, device, forces)
            times, peaks, total_peaks = [], [], []
            for _ in range(repeats):
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                    baseline = torch.cuda.memory_allocated(device)
                    torch.cuda.reset_peak_memory_stats(device)
                start = time.perf_counter()
                prediction(model, perf_batch, graph, device, forces)
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                    peak = torch.cuda.max_memory_allocated(device)
                    total_peaks.append(peak)
                    peaks.append(peak - baseline)
                times.append((time.perf_counter() - start) * 1000)
            perf.append(dict(run=run, graph=graph, forces=forces, batch=len(perf_batch),
                             device=torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
                             n_repeats=repeats, median_ms=np.median(times), p90_ms=np.quantile(times, .9),
                             peak_total_allocated_bytes=max(total_peaks) if total_peaks else None,
                             peak_allocated_delta_bytes=max(peaks) if peaks else None))
        for rec in records:
            name, identity, z, x, e_ref, f_ref = rec
            e, f, edges = prediction(model, [rec], graph, device, audit=True)
            original_edges = set(map(tuple, edges.T))
            permutation = rng.permutation(len(z))
            inverse = np.argsort(permutation)
            delta = rng.normal(size=x.shape)
            delta *= .001 / np.sqrt(np.mean(delta ** 2))
            for trial, new_z, new_x in (("rotation", z, x @ rotation),
                                        ("permutation", z[permutation], x[permutation]),
                                        ("perturbation", z, x + delta), ("repeat", z, x)):
                ne, nf, new_edges = prediction(model, [(name, identity, new_z, new_x, e_ref, f_ref)],
                                               graph, device, audit=True)
                ff = nf[0]
                if trial == "rotation":
                    ff = ff @ rotation.T
                elif trial == "permutation":
                    ff = ff[inverse]
                    new_edges = permutation[new_edges]
                change = float(ne[0] - e[0])
                sensitivity.append(dict(run=run, graph=graph, record_id=name, trial=trial,
                                        changed_edges=len(original_edges.symmetric_difference(map(tuple, new_edges.T))),
                                        energy_change=change, force_component_mae=float(np.mean(abs(ff-f[0]))),
                                        linear_energy_residual=change+float(np.sum(f[0]*delta)) if trial=="perturbation" else None))
    prior.save_csv(perf, ROOT / "predictions" / f"{run}_performance.csv")
    prior.save_csv(sensitivity, ROOT / "predictions" / f"{run}_sensitivity.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--domains", nargs="+", choices=DOMAINS, default=DOMAINS)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--graph-study", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    device = torch.device(args.device)
    checkpoint = args.checkpoint or prior.CHECKPOINTS[args.run.removeprefix("graph_")]
    status = ROOT / "predictions" / f"{args.run}_status.json"
    if status.is_file():
        old = json.loads(status.read_text())
        if old["sha256"] != prior.sha(checkpoint) or old["domains"] != args.domains:
            raise ValueError(f"Results already exist for {args.run} with different inputs")
        return
    model, epoch = prior.load_checkpoint(checkpoint)
    model.to(device)
    (ROOT / "predictions").mkdir(exist_ok=True)
    names = ("A", "B") if args.graph_study else ("A",)
    if args.graph_study and list(inspect.signature(model.connect.forward).parameters) != ["positions", "edge_indices", "shift"]:
        raise RuntimeError("The checkpoint graph call changed")
    devices={}
    for domain in args.domains:
        records = inputs(domain)
        for graph in names:
            devices[f"{domain}_{graph}"]=predict_domain(args.run,model,records,domain,graph,device,1 if domain=="glyco" else 8)
            print(args.run, domain, graph, len(records), flush=True)
    if args.graph_study:
        stress_test(model, inputs("glyco"), args.run, device)
    prior.save_json(dict(run=args.run, epoch=epoch, checkpoint=checkpoint.name, sha256=prior.sha(checkpoint),
                         graph_cap=int(model.connect.max_neighbors), graph_loop=bool(model.connect.loop),
                         cutoff_A=float(model.cutoff), device=str(device), evaluation_devices=devices, domains=args.domains,
                         torch_version=str(torch.__version__)), status)


if __name__ == "__main__":
    main()
