from pathlib import Path
import sys

import h5py
import torch
from torch_geometric.loader import DataLoader

repo = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(repo))

from model.LiTEN_FF import LiTEN
from qcell_liten_adapter import (
    QCellLiTENDataset, text_field, scalar
)

# 使用你之前运行过的数据路径
data_path = (
    Path.home() / "github/LiTEN/test/qcell_sugars.h5"
)
checkpoint = repo / "checkpoints/LiTEN_SPICE.model"

device = torch.device("cuda")

# 选两条中性糖–肽构象，仅用于检查流程
keys = []
with h5py.File(data_path, "r") as f:
    for key in sorted(f.keys()):
        if not key.startswith("mol_"):
            continue

        group = f[key]
        if (
            text_field(group, "source") == "glycosidic_linkages"
            and abs(scalar(group, "charge")) < 1e-6
        ):
            keys.append(key)

        if len(keys) == 2:
            break

assert len(keys) == 2, "没有找到两条中性糖–肽构象"

model = torch.load(
    checkpoint, map_location=device, weights_only=False
)
model.train()
model.requires_grad_(True)
dtype = next(model.parameters()).dtype

dataset = QCellLiTENDataset(
    data_path, keys=keys, cutoff=float(model.cutoff)
)
loader = DataLoader(dataset, batch_size=2, shuffle=False)
batch = next(iter(loader)).to(device)

batch.pos = batch.pos.to(dtype)
batch.y = batch.y.to(dtype)
batch.dy = batch.dy.to(dtype)
batch.shifts = batch.shifts.to(dtype)

# 前向计算
energy = model(
    z=batch.z,
    pos=batch.pos,
    batch=batch.batch,
    edge_index=batch.edge_index,
    n_graph=batch.num_graphs,
    shift=batch.shifts,
)

# create_graph=True，使力的损失能够反向传播
forces = -torch.autograd.grad(
    energy.sum(), batch.pos, create_graph=True
)[0]

target_energy = batch.y.reshape(-1)

assert energy.shape == target_energy.shape
assert forces.shape == batch.dy.shape
assert torch.isfinite(energy).all()
assert torch.isfinite(forces).all()

# 这里只检查反向传播，权重不是正式训练的超参数
energy_loss = (energy - target_energy).square().mean()
force_loss = (forces - batch.dy).square().mean()
loss = energy_loss + force_loss

assert torch.isfinite(loss), "损失出现 NaN 或 Inf"

model.zero_grad(set_to_none=True)
loss.backward()

grads = [
    p.grad for p in model.parameters()
    if p.grad is not None
]
assert grads, "模型参数没有收到梯度"
assert all(torch.isfinite(g).all().item() for g in grads), (
    "参数梯度出现 NaN 或 Inf"
)

print("构象编号：", keys)
print("批次分子数：", batch.num_graphs)
print("批次总原子数：", batch.z.numel())
print("能量输出形状：", tuple(energy.shape))
print("力输出形状：", tuple(forces.shape))
print("能量 MSE（Hartree²）：", energy_loss.item())
print("力 MSE（Hartree²/Å²）：", force_loss.item())
print("检查通过：真实数据批处理和训练反向传播成功")

pred = energy.detach().cpu()
ref = target_energy.detach().cpu()

print("模型能量（Hartree）：", pred.tolist())
print("QCell 形成能（Hartree）：", ref.tolist())
print("逐构象能量差（Hartree）：", (pred - ref).tolist())

hartree_to_kcal = 627.509474

print(
    "模型：第二条相对第一条的能差（kcal/mol）：",
    (pred[1] - pred[0]).item() * hartree_to_kcal,
)
print(
    "QCell：第二条相对第一条的能差（kcal/mol）：",
    (ref[1] - ref[0]).item() * hartree_to_kcal,
)

import pickle
from qcell_liten_adapter import EV_PER_HARTREE

# 作者仓库中的 SPICE 原子参考表，单位为 Hartree
with open(repo / "util/spice_energy.pkl", "rb") as f:
    atom_refs = pickle.load(f)

print("\n=== 对齐到 SPICE 原子参考后的能量 ===")

with h5py.File(data_path, "r") as f:
    for i, key in enumerate(keys):
        group = f[key]
        atomic_numbers = group["atomic_numbers"][()]

        # QCell 总能量：eV → Hartree
        total_energy = (
            scalar(group, "total_energy") / EV_PER_HARTREE
        )

        # 与官方计算器默认方式一致：采用各元素的中性原子参考
        atomic_baseline = sum(
            float(atom_refs[int(z)][0])
            for z in atomic_numbers
        )

        aligned_target = total_energy - atomic_baseline
        prediction = energy.detach()[i].item()

        print("记录：", key)
        print("模型输出（Hartree）：", prediction)
        print("对齐后的标签（Hartree）：", aligned_target)
        print(
            "对齐后的差值（Hartree）：",
            prediction - aligned_target,
        )
