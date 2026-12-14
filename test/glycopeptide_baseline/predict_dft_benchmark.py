"""Predict the frozen benchmark with the two native LiTEN-FF checkpoints."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from run_dft_benchmark import CHECKPOINTS, OUTPUT, put_json, put_table, sha, verified_manifest, xyz_read
from score_asn_bglcna_pilot import (
    ATOMIC_NUMBERS, HARTREE_TO_KCAL_MOL, evaluate_model, load_inference_model,
)


def settings(model):
    cutoffs = {name: float(part.cutoff) for name, part in model.named_modules()
               if type(part).__name__ == "CosineCutoff"}
    return dict(cutoff_A=float(model.cutoff), dtype=str(next(model.parameters()).dtype),
                model=str(type(model).__name__), internal_cosine_cutoffs_A=cutoffs,
                checkpoint_neighbor_cap=int(model.connect.max_neighbors),
                checkpoint_self_edges=bool(model.connect.loop),
                applied_neighbor_cap=None, self_edges=True, edge_rule="all ordered pairs with distance < cutoff",
                extra_cutoff_taper=False, periodic=False, device="cpu")


def predict(out, threads):
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)
    frame = verified_manifest(out)
    config = json.loads((out / "benchmark_config.json").read_text())
    if any(sha(path) != config["models"][k]["sha256"] for k, path in CHECKPOINTS.items()):
        raise ValueError("A checkpoint differs from the frozen protocol")
    device = torch.device("cpu")
    models = {k: load_inference_model(path, device) for k, path in CHECKPOINTS.items()}
    protocol = settings(models["pretrained"])
    if protocol != settings(models["qcell_finetuned"]):
        raise ValueError("The models do not share identical native inference settings")
    dtype = next(models["pretrained"].parameters()).dtype
    energy_rows, force_rows = [], []
    for name, row in frame.iterrows():
        symbols, xyz = xyz_read(out / row.xyz_file)
        z = torch.tensor([ATOMIC_NUMBERS[s] for s in symbols], dtype=torch.long)
        pos = torch.tensor(xyz, dtype=dtype)
        batch = torch.zeros(len(z), dtype=torch.long)
        # Use the same dense, nonperiodic edge construction as the QCell pilot.
        edges = (torch.cdist(pos, pos) < protocol["cutoff_A"]).nonzero().T.contiguous()
        for method, model in models.items():
            energy, force = evaluate_model(model, z, batch, pos, edges, with_forces=True)
            energy_rows.append(dict(conformer_id=name, method=method, xyz_sha256=row.xyz_sha256,
                                    energy_hartree=energy, energy_kcal_mol=energy * HARTREE_TO_KCAL_MOL,
                                    directed_edges=edges.shape[1]))
            force_rows.extend(dict(conformer_id=name, method=method, index_zero_based=i, element=s,
                                   fx_kcal_mol_A=x, fy_kcal_mol_A=y, fz_kcal_mol_A=z_value)
                              for i, (s, (x, y, z_value)) in enumerate(zip(symbols, force * HARTREE_TO_KCAL_MOL)))
    if len(energy_rows) != 84 or len(force_rows) != 84 * 77 or not np.isfinite(
            [row["energy_kcal_mol"] for row in energy_rows]).all():
        raise ValueError("Incomplete or nonfinite benchmark predictions")
    put_table(out / "model_predictions.csv", energy_rows)
    put_table(out / "model_forces.csv", force_rows)
    put_json(out / "model_inference_config.json",
             dict(**protocol, threads=threads, deterministic_pytorch=True, torch_version=str(torch.__version__),
                  energies_sha256=sha(out / "model_predictions.csv"), forces_sha256=sha(out / "model_forces.csv")))
    print(f"Completed both checkpoints on {len(frame)} frozen conformers", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    predict(args.output, args.threads)


if __name__ == "__main__":
    main()
