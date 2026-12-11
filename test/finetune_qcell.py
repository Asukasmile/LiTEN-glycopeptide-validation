import argparse
import json
import random
import sys
from pathlib import Path

import h5py
import torch
from torch_geometric.loader import DataLoader

repo = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(repo))

from model.LiTEN_FF import LiTEN
from qcell_liten_adapter import QCellLiTENDataset


parser = argparse.ArgumentParser()
parser.add_argument(
    "--data",
    default=str(Path.home() / "github/LiTEN/test/qcell_sugars.h5"),
)
parser.add_argument("--split", default="qcell_split.json")
parser.add_argument("--output", required=True)
parser.add_argument("--epochs", type=int, default=50)
parser.add_argument("--batch-size", type=int, default=2)
parser.add_argument("--lr", type=float, default=1e-5)
parser.add_argument("--force-weight", type=float, default=100.0)
parser.add_argument("--smoke", action="store_true")
args = parser.parse_args()

if args.epochs < 1 or args.batch_size < 1 or args.lr <= 0:
    raise ValueError("epochs、batch-size 和 lr 必须为正")

random.seed(2026)
torch.manual_seed(2026)
torch.cuda.manual_seed_all(2026)

if not torch.cuda.is_available():
    raise RuntimeError("当前环境无法使用 CUDA")

device = torch.device("cuda")
output = Path(args.output)

with open(args.split, encoding="utf-8") as f:
    split = json.load(f)

# 检查构象编号和结构组均没有跨集合重叠
record_sets = {}
molecule_sets = {}
identity = split["molecule_id_by_record"]

for name in ["train", "val", "test"]:
    records = split[name]
    assert records, f"{name} 集为空"
    assert len(records) == len(set(records)), f"{name} 有重复编号"
    record_sets[name] = set(records)
    molecule_sets[name] = {identity[key] for key in records}

for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
    assert record_sets[a].isdisjoint(record_sets[b])
    assert molecule_sets[a].isdisjoint(molecule_sets[b])

# 新建输出目录，避免覆盖之前的训练
output.mkdir(parents=True, exist_ok=False)

with open(output / "split.json", "w", encoding="utf-8") as f:
    json.dump(split, f, ensure_ascii=False, indent=2)

with open(output / "config.json", "w", encoding="utf-8") as f:
    json.dump(vars(args), f, indent=2)

# 保存 QCell 原子参考等元数据，供后续推理使用
with h5py.File(args.data, "r") as src:
    with h5py.File(output / "reference_metadata.h5", "w") as dst:
        src.copy("metadata", dst)

checkpoint = repo / "checkpoints/LiTEN_SPICE.model"
model = torch.load(
    checkpoint, map_location=device, weights_only=False
)
if not isinstance(model, torch.nn.Module):
    raise TypeError("预训练文件不是预期的完整模型")

model.requires_grad_(True)
dtype = next(model.parameters()).dtype

loaders = {}
for name in ["train", "val"]:
    dataset = QCellLiTENDataset(
        args.data,
        keys=split[name],
        cutoff=float(model.cutoff),
    )
    loaders[name] = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=(name == "train"),
        num_workers=0,
    )

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=args.lr,
    weight_decay=1e-8,
)

HARTREE_TO_KCAL = 627.509474


def run_epoch(loader, training, max_batches=None):
    model.train(training)

    energy_sum = 0.0
    energy_per_atom_sum = 0.0
    force_sum = 0.0
    n_molecules = 0
    n_force_components = 0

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

        # 验证时也需要坐标梯度来计算力，不能使用 torch.no_grad()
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

            atom_counts = (batch.ptr[1:] - batch.ptr[:-1]).to(dtype)
            energy_error = (energy - target_energy).abs()
            force_error = (forces - target_force).abs()

            # 能量误差按每个分子的原子数归一化
            loss_energy = (energy_error / atom_counts).mean()
            loss_force = force_error.mean()
            loss = loss_energy + args.force_weight * loss_force

            if not torch.isfinite(loss).item():
                raise RuntimeError(f"第 {step} 批次出现非有限损失")

            if training:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    max_norm=1.0,
                    error_if_nonfinite=True,
                )
                optimizer.step()

        energy_sum += energy_error.detach().sum().item()
        energy_per_atom_sum += (
            energy_error.detach() / atom_counts
        ).sum().item()
        force_sum += force_error.detach().sum().item()
        n_molecules += batch.num_graphs
        n_force_components += target_force.numel()

        if training and (step == 1 or step % 100 == 0):
            print(
                f"  batch={step} loss={loss.item():.6g}",
                flush=True,
            )

    energy_mae = energy_sum / n_molecules
    energy_per_atom_mae = energy_per_atom_sum / n_molecules
    force_mae = force_sum / n_force_components

    return {
        "score": energy_per_atom_mae + args.force_weight * force_mae,
        "energy_mae_kcal_mol": energy_mae * HARTREE_TO_KCAL,
        "force_component_mae_kcal_mol_A": force_mae * HARTREE_TO_KCAL,
        "molecules_evaluated": n_molecules,
    }


epochs = 1 if args.smoke else args.epochs
best_score = float("inf")

print("模式：", "少量批次试跑" if args.smoke else "完整训练")
print("能量目标：QCell formation_energy")
print("独立测试集保留，本程序不读取其标签", flush=True)

if not args.smoke:
    baseline = run_epoch(loaders["val"], training=False)
    print("微调前验证成绩：", baseline, flush=True)

    with open(output / "baseline_val.json", "w") as f:
        json.dump(baseline, f, indent=2)

for epoch in range(1, epochs + 1):
    train_metrics = run_epoch(
        loaders["train"],
        training=True,
        max_batches=5 if args.smoke else None,
    )
    val_metrics = run_epoch(
        loaders["val"],
        training=False,
        max_batches=2 if args.smoke else None,
    )

    row = {
        "epoch": epoch,
        "train": train_metrics,
        "val": val_metrics,
    }
    print(json.dumps(row, ensure_ascii=False), flush=True)

    with open(output / "metrics.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")

    if val_metrics["score"] < best_score:
        best_score = val_metrics["score"]

        torch.save(
            {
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
                "smoke_test_only": args.smoke,
                "chemical_identity_audit": split.get(
                    "metadata", {}
                ).get("chemical_identity_audit", "unknown"),
            },
            output / "best.pt",
        )

print("完成，结果目录：", output.resolve())
