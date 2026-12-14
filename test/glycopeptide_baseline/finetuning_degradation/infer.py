"""Read-only checkpoint evaluation for the frozen glycopeptide and domain sets."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import h5py
import numpy as np
import pandas as pd
import torch

BASE = Path(__file__).resolve().parents[1]
TEST = BASE.parent
sys.path[:0] = [str(BASE), str(TEST), str(TEST.parent)]
from analyze_dft_benchmark import torsion_gradient
from predict_dft_benchmark import settings
from qcell_liten_adapter import read_record
from run_dft_benchmark import OUTPUT as BENCHMARK, sha, verified_manifest, xyz_read
from score_asn_bglcna_pilot import ATOMIC_NUMBERS, HARTREE_TO_KCAL_MOL, load_inference_model


OUT = BENCHMARK.parent / "finetuning_degradation"
QCELL = TEST.parent.parent / "LiTEN/test/qcell_sugars.h5"
CHECKPOINTS = {
    "pretrained": TEST.parent / "checkpoints/LiTEN_SPICE.model",
    "ef_best": TEST / "qcell_pair_control/best.pt",
    "ef_last": TEST / "qcell_pair_control/last.pt",
    "efd_best": TEST / "qcell_pair_relative/best.pt",
    "efd_last": TEST / "qcell_pair_relative/last.pt",
}
FORCES = ["fx", "fy", "fz"]
UNIT = HARTREE_TO_KCAL_MOL


def save_csv(frame, path):
    pending = path.with_suffix(".pending")
    pd.DataFrame(frame).to_csv(pending, index=False)
    pending.replace(path)


def save_json(value, path):
    pending = path.with_suffix(".pending")
    pending.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    pending.replace(path)


def load_checkpoint(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(checkpoint, dict):
        return checkpoint["model"].eval().requires_grad_(False), int(checkpoint["epoch"])
    return checkpoint.eval().requires_grad_(False), 0


def parameters():
    origin = load_inference_model(CHECKPOINTS["pretrained"], torch.device("cpu"))
    base_settings = settings(origin)
    ref = origin.state_dict()
    metadata, rows = {}, []
    for run, file in CHECKPOINTS.items():
        model, epoch = load_checkpoint(file)
        if settings(model) != base_settings or list(model.state_dict()) != list(ref):
            raise ValueError(f"Checkpoint has incompatible architecture or cutoff: {run}")
        state = model.state_dict()
        state_sha = hashlib.sha256()
        for name, old in ref.items():
            new = state[name]
            if old.shape != new.shape or old.dtype != new.dtype:
                raise ValueError(f"Wrong tensor schema for {name} in {run}")
            state_sha.update(name.encode())
            state_sha.update(new.contiguous().numpy().tobytes())
        for name, new in model.named_parameters():
            old = ref[name].double()
            change = new.double() - old
            fields = name.split(".")
            layer = ".".join(fields[:2]) if fields[0] == "Interaction" else fields[0]
            rows.append(dict(run=run, epoch=epoch, tensor=name, layer=layer, n_values=old.numel(),
                             reference_norm_sq=float((old**2).sum()), delta_norm_sq=float((change**2).sum()),
                             max_abs_delta=float(change.abs().max()), changed=int(torch.count_nonzero(change))))
        metadata[run] = dict(epoch=epoch, file=str(file.relative_to(TEST.parent)), sha256=sha(file),
                             tensor_sha256=state_sha.hexdigest())
    frame = pd.DataFrame(rows)
    layer = frame.groupby(["run","epoch","layer"], as_index=False).agg(
        parameters=("n_values","sum"), reference_norm_sq=("reference_norm_sq","sum"),
        delta_norm_sq=("delta_norm_sq","sum"), max_abs_delta=("max_abs_delta","max"), changed=("changed","sum"))
    layer["relative_l2"] = np.sqrt(layer.delta_norm_sq / layer.reference_norm_sq.where(layer.reference_norm_sq > 0))
    layer["rms_delta"] = np.sqrt(layer.delta_norm_sq / layer.parameters)
    save_csv(frame, OUT / "parameter_drift_tensors.csv")
    save_csv(layer, OUT / "parameter_drift_layers.csv")
    save_json({"settings": base_settings, "torch_version": str(torch.__version__), "models": metadata},
              OUT / "checkpoints.json")


def edges(x, cutoff):
    return (torch.cdist(x, x) < cutoff).nonzero().T.contiguous()


def model_call(model, geometries, forces=True, fixed_graph=None):
    dtype = next(model.parameters()).dtype
    zs, xs, graph, pointers = [], [], [], [0]
    for z, x in geometries:
        zs.append(torch.tensor(z, dtype=torch.long))
        pos = torch.tensor(x, dtype=dtype)
        xs.append(pos)
        graph.append(edges(pos, model.cutoff) + pointers[-1])
        pointers.append(pointers[-1] + len(z))
    edge = torch.cat(graph, dim=1) if fixed_graph is None else fixed_graph
    shifts = torch.zeros((edge.shape[1], 3), dtype=dtype)
    group = torch.repeat_interleave(torch.arange(len(zs)), torch.tensor(np.diff(pointers)))
    pos = torch.cat(xs).requires_grad_(forces)
    with torch.set_grad_enabled(forces):
        y = model(z=torch.cat(zs), pos=pos, batch=group, edge_index=edge,
                  n_graph=len(zs), shift=shifts).reshape(len(zs))
        f = -torch.autograd.grad(y.sum(), pos)[0] if forces else None
    if not torch.isfinite(y).all() or (forces and not torch.isfinite(f).all()):
        raise ValueError("Non-finite model prediction")
    return y.detach().double().numpy() * UNIT, (None if f is None else
        np.split(f.detach().double().numpy() * UNIT, pointers[1:-1]))


def glyco_inputs():
    frame = verified_manifest(BENCHMARK)
    order = pd.read_csv(BENCHMARK / "atom_order.csv").sort_values("index_zero_based")
    for name, row in frame.iterrows():
        labels, pos = xyz_read(BENCHMARK / row.xyz_file)
        if labels != order.element.tolist():
            raise ValueError(f"Atom identity mismatch: {name}")
        yield name, row.dataset, np.array([ATOMIC_NUMBERS[s] for s in labels]), pos, None, None


def qcell_inputs():
    split = json.loads((TEST / "qcell_pair_control/split.json").read_text())
    if split != json.loads((TEST / "qcell_pair_relative/split.json").read_text()):
        raise ValueError("The two fine-tuning runs used different splits")
    with h5py.File(QCELL, "r") as h5:
        for name in split["val"]:
            rec = read_record(h5[name])
            yield name, split["molecule_id_by_record"][name], rec["z"], rec["pos"], rec["y"] * UNIT, rec["dy"] * UNIT


def spice_inputs(domain):
    manifest = pd.read_csv(OUT / f"{domain}_selection.csv")
    packed = np.load(OUT / f"{domain}_selection.npz", allow_pickle=False)
    for row in manifest.itertuples(index=False):
        start, end = int(row.offset), int(row.offset + row.n_atoms)
        yield row.record_id, row.molecule, packed["z"][start:end], packed["pos"][start:end], (
            row.reference_energy_kcal_mol), packed["force"][start:end]


def finite_difference(model, inputs, run):
    rows = []
    order = pd.read_csv(BENCHMARK / "atom_order.csv")
    atom_names = order.residue_name + ":" + order.atom_name
    atoms = [int(order.loc[atom_names == a, "index_zero_based"].iloc[0])
             for a in ("ASN:CG", "ASN:ND2", "BGLCNA:C1")]
    dtype = next(model.parameters()).dtype
    for name, _, z, x, _, _ in inputs:
        if name not in {"A02","A14","BR05","BR17"}:
            continue
        _, f = model_call(model, [(z,x)])
        graph = edges(torch.tensor(x,dtype=dtype), model.cutoff)
        for atom in atoms:
            for axis in range(3):
                for h in (.001,.0025,.005):
                    xp, xm = x.copy(), x.copy()
                    xp[atom,axis] += h
                    xm[atom,axis] -= h
                    same = all(torch.equal(edges(torch.tensor(p,dtype=dtype),model.cutoff),graph) for p in (xp,xm))
                    ep, _ = model_call(model, [(z,xp)], False)
                    em, _ = model_call(model, [(z,xm)], False)
                    num = float(-(ep[0]-em[0])/(2*h))
                    exact = float(f[0][atom,axis])
                    rows.append(dict(run=run,conformer_id=name,atom_index=atom,atom=atom_names.iloc[atom],
                                     axis="xyz"[axis],step_A=h,graph_unchanged=same,autograd_force=exact,
                                     numerical_force=num,signed_error=num-exact,abs_error=abs(num-exact)))
    return rows


def infer(run, domain, batch_n):
    metadata = json.loads((OUT/"checkpoints.json").read_text())
    item = metadata["models"][run]
    model, epoch = load_checkpoint(CHECKPOINTS[run])
    if epoch != item["epoch"] or sha(CHECKPOINTS[run]) != item["sha256"] or settings(model) != metadata["settings"]:
        raise ValueError(f"Checkpoint identity changed for {run}")
    prefix = OUT / f"{domain}_{run}"
    status = prefix.with_suffix(".json")
    if status.is_file():
        old = json.loads(status.read_text())
        if old["checkpoint_sha256"] != item["sha256"] or any(sha(OUT/file) != v for file,v in old["files"].items()):
            raise ValueError(f"Existing result for {domain}/{run} has different inputs or checksums")
        print(f"Verified existing {domain}/{run}", flush=True)
        return
    inputs = list({"glyco":glyco_inputs,"qcell":qcell_inputs}.get(domain,lambda:spice_inputs(domain))())
    energy, force = [], []
    for start in range(0,len(inputs),batch_n):
        batch = inputs[start:start+batch_n]
        e, f = model_call(model, [(r[2],r[3]) for r in batch])
        for val, fp, (name, group, z, _, ref_e, ref_f) in zip(e,f,batch):
            energy.append(dict(run=run, epoch=epoch, record_id=name, group=group, n_atoms=len(z),
                               predicted_energy=val, reference_energy=ref_e))
            for i,(atom, v) in enumerate(zip(z,fp)):
                row=dict(run=run,epoch=epoch,record_id=name,group=group,index=i,z=atom)
                row.update(zip(FORCES,v))
                if ref_f is not None:
                    row.update(zip(("ref_"+c for c in FORCES),ref_f[i]))
                force.append(row)
        if start%max(batch_n,128//batch_n*batch_n)==0:
            print(f"{domain}/{run}: {min(start+batch_n,len(inputs))}/{len(inputs)}", flush=True)
    files = {}
    names = [("_energies.csv",energy),("_forces.csv",force)]
    if domain == "glyco" and run in ("pretrained","ef_best","efd_best"):
        names.append(("_finite_difference.csv", finite_difference(model,inputs,run)))
    for suffix,table in names:
        path=prefix.parent/(prefix.name+suffix)
        save_csv(table,path)
        files[path.name]=sha(path)
    save_json(dict(run=run,domain=domain,n_conformers=len(inputs),epoch=epoch,checkpoint_sha256=item["sha256"],
                   files=files,batch_size=batch_n),status)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("domain",choices=("inventory","glyco","qcell","spice","spice_peptide","spice_supplement"))
    p.add_argument("--run",choices=tuple(CHECKPOINTS))
    p.add_argument("--threads",type=int,default=1)
    p.add_argument("--batch",type=int,default=8)
    args=p.parse_args()
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    if args.domain=="inventory":
        parameters()
    else:
        if not args.run:
            p.error("--run is required for inference")
        infer(args.run,args.domain,1 if args.domain=="glyco" else args.batch)


if __name__=="__main__":
    main()
