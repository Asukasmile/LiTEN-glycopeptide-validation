import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import h5py
import torch
from torch_geometric.loader import DataLoader

repo = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(repo))

from model.LiTEN_FF import LiTEN
from qcell_liten_adapter import QCellLiTENDataset


parser = argparse.ArgumentParser()
parser.add_argument("--output", required=True)
parser.add_argument("--relative-weight", type=float, default=1.0)
parser.add_argument("--force-weight", type=float, default=10.0)
parser.add_argument("--energy-weight", type=float, default=1.0)
parser.add_argument("--save-every-epoch", action="store_true")
parser.add_argument("--save-steps", type=int, nargs="*", default=[])
parser.add_argument("--epochs", type=int, default=5)
parser.add_argument("--lr", type=float, default=1e-5)
parser.add_argument("--split", default="qcell_run_01/split.json")
parser.add_argument(
    "--data",
    default=str(Path.home() / "github/LiTEN/test/qcell_sugars.h5"),
)
parser.add_argument("--smoke", action="store_true")
args = parser.parse_args()

if (
    args.epochs < 1 or args.lr <= 0
    or min(args.relative_weight, args.force_weight, args.energy_weight) < 0
    or any(step < 1 for step in args.save_steps)
):
    raise ValueError("请检查训练参数")

random.seed(2026)
torch.manual_seed(2026)
torch.cuda.manual_seed_all(2026)

if not torch.cuda.is_available():
    raise RuntimeError("CUDA 不可用")

device = torch.device("cuda")
factor = 627.509474

with open(args.split, encoding="utf-8") as f:
    split = json.load(f)

identity = split["molecule_id_by_record"]

# 检查数据划分
for name in ["train", "val", "test"]:
    assert split[name], f"{name} 为空"
    assert len(split[name]) == len(set(split[name]))

for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
    assert set(split[a]).isdisjoint(split[b])
    assert {identity[k] for k in split[a]}.isdisjoint(
        {identity[k] for k in split[b]}
    )


class PairSampler:
    """每批两个构象，来自同一个结构组；每轮重新配对。"""

    def __init__(self, record_keys):
        self.groups = defaultdict(list)
        self.epoch = 0

        for index, key in enumerate(record_keys):
            self.groups[identity[key]].append(index)

        for indices in self.groups.values():
            if len(indices) < 2 or len(indices) % 2:
                raise ValueError("当前配对器要求每组构象数为正偶数")

        self.n_pairs = len(record_keys) // 2

    def __len__(self):
        return self.n_pairs

    def __iter__(self):
        rng = random.Random(2026 + self.epoch)
        self.epoch += 1
        pairs = []

        for indices in self.groups.values():
            indices = indices.copy()
            rng.shuffle(indices)
            pairs.extend(
                [indices[i], indices[i + 1]]
                for i in range(0, len(indices), 2)
            )

        rng.shuffle(pairs)
        yield from pairs


output = Path(args.output)
output.mkdir(parents=True, exist_ok=False)

with open(output / "split.json", "w", encoding="utf-8") as f:
    json.dump(split, f, ensure_ascii=False, indent=2)

with open(output / "config.json", "w", encoding="utf-8") as f:
    json.dump(vars(args), f, indent=2)

with h5py.File(args.data, "r") as src:
    with h5py.File(output / "reference_metadata.h5", "w") as dst:
        src.copy("metadata", dst)

model = torch.load(
    repo / "checkpoints/LiTEN_SPICE.model",
    map_location=device,
    weights_only=False,
)
assert isinstance(model, torch.nn.Module)
model.requires_grad_(True)
dtype = next(model.parameters()).dtype

datasets = {
    name: QCellLiTENDataset(
        args.data,
        keys=split[name],
        cutoff=float(model.cutoff),
    )
    for name in ["train", "val"]
}

for name, dataset in datasets.items():
    assert dataset.keys == split[name], "筛选后记录与划分不一致"

loaders = {
    "train": DataLoader(
        datasets["train"],
        batch_sampler=PairSampler(datasets["train"].keys),
        num_workers=0,
    ),
    "val": DataLoader(
        datasets["val"],
        batch_size=2,
        shuffle=False,
        num_workers=0,
    ),
}

optimizer = torch.optim.AdamW(
    model.parameters(), lr=args.lr, weight_decay=1e-8
)


def save_checkpoint(state, name):
    path = output / name
    pending = path.with_suffix(".pending")
    torch.save(state, pending)
    pending.replace(path)


def run_epoch(loader, training, max_batches=None, *, epoch=None):
    model.train(training)
    errors_by_group = defaultdict(list)
    force_sum = 0.0
    force_count = 0
    n_records = 0

    for step, batch in enumerate(loader, 1):
        if max_batches is not None and step > max_batches:
            break

        batch = batch.to(device)
        batch.pos = batch.pos.to(dtype).detach().requires_grad_(True)
        batch.shifts = batch.shifts.to(dtype)
        target_energy = batch.y.to(dtype).reshape(-1)
        target_force = batch.dy.to(dtype)

        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.enable_grad():
            energy = model(
                z=batch.z,
                pos=batch.pos,
                batch=batch.batch,
                edge_index=batch.edge_index,
                n_graph=batch.num_graphs,
                shift=batch.shifts,
            )

            forces = -torch.autograd.grad(
                energy.sum(),
                batch.pos,
                create_graph=training,
                retain_graph=training,
            )[0]

            assert energy.shape == target_energy.shape
            assert forces.shape == target_force.shape
            if not (
                torch.isfinite(energy).all()
                and torch.isfinite(forces).all()
            ):
                raise RuntimeError("预测出现 NaN 或 Inf")

            energy_error = energy - target_energy
            force_error = (forces - target_force).abs()

            if training:
                assert batch.num_graphs == 2
                ids = batch.qcell_id
                assert identity[ids[0]] == identity[ids[1]]

                atom_counts = (
                    batch.ptr[1:] - batch.ptr[:-1]
                ).to(dtype)

                loss_energy = (
                    energy_error.abs() / atom_counts
                ).mean()
                loss_force = force_error.mean()

                # 两个构象的模型能差与 QCell 能差之间的误差
                loss_relative = (
                    (energy[1] - energy[0])
                    - (target_energy[1] - target_energy[0])
                ).abs()

                loss = (
                    args.energy_weight * loss_energy
                    + args.force_weight * loss_force
                    + args.relative_weight * loss_relative
                )

                if not torch.isfinite(loss).item():
                    raise RuntimeError("损失出现 NaN 或 Inf")

                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    max_norm=1.0,
                    error_if_nonfinite=True,
                )
                optimizer.step()
                global_step = (epoch - 1) * len(loader) + step
                if global_step in args.save_steps:
                    save_checkpoint({
                        "model": model, "optimizer": optimizer.state_dict(),
                        "epoch": epoch, "global_step": global_step,
                        "energy_weight": args.energy_weight,
                    }, f"step_{global_step:06d}.pt")

        for key, error in zip(
            batch.qcell_id,
            energy_error.detach().cpu().tolist(),
        ):
            errors_by_group[identity[key]].append(error)

        force_sum += force_error.detach().sum().item()
        force_count += target_force.numel()
        n_records += batch.num_graphs

        if training and (step == 1 or step % 100 == 0):
            print(
                f"batch={step} loss={loss.item():.6g} "
                f"pair_error={loss_relative.item() * factor:.4f} kcal/mol",
                flush=True,
            )

    centered_sum = 0.0
    for errors in errors_by_group.values():
        mean_error = sum(errors) / len(errors)
        centered_sum += sum(abs(e - mean_error) for e in errors)

    centered_mae = centered_sum / n_records
    force_mae = force_sum / force_count

    return {
        "centered_energy_mae_kcal_mol": centered_mae * factor,
        "force_component_mae_kcal_mol_A": force_mae * factor,
        # 两个实验使用同一个模型选择标准，不随 relative-weight 改变
        "selection_score": centered_mae + 10.0 * force_mae,
        "conformations_evaluated": n_records,
    }


epochs = 1 if args.smoke else args.epochs
best_score = float("inf")

for epoch in range(1, epochs + 1):
    train_metrics = run_epoch(
        loaders["train"], True, 5 if args.smoke else None, epoch=epoch
    )
    val_metrics = run_epoch(
        loaders["val"], False, 2 if args.smoke else None
    )

    row = {
        "epoch": epoch,
        "train": train_metrics,
        "val": val_metrics,
    }
    print(json.dumps(row, ensure_ascii=False), flush=True)

    with open(output / "metrics.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")

    state = {
        "model": model,
        "optimizer": optimizer.state_dict(),
        "epoch": epoch,
        "validation": val_metrics,
        "energy_reference": "QCell formation_energy",
        "units": {
            "energy": "Hartree",
            "positions": "Angstrom",
            "forces": "Hartree/Angstrom",
        },
        "relative_weight": args.relative_weight,
        "force_weight": args.force_weight,
        "energy_weight": args.energy_weight,
        "global_step": epoch * len(loaders["train"]),
        "smoke_test_only": args.smoke,
        "chemical_identity_audit": split.get(
            "metadata", {}
        ).get("chemical_identity_audit", "unknown"),
    }

    save_checkpoint(state, "last.pt")
    if args.save_every_epoch:
        save_checkpoint(state, f"epoch_{epoch:02d}.pt")

    if val_metrics["selection_score"] < best_score:
        best_score = val_metrics["selection_score"]
        save_checkpoint(state, "best.pt")

print("完成：", output.resolve())
