import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch_geometric.loader import DataLoader

repo = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(repo))

from model.LiTEN_FF import LiTEN
from qcell_liten_adapter import QCellLiTENDataset

device = torch.device("cuda")
data_path = Path.home() / "github/LiTEN/test/qcell_sugars.h5"
# run_dir = Path("qcell_run_01")
run_dir = (
    Path(sys.argv[1])
    if len(sys.argv) > 1
    else Path("qcell_run_01")
)
hartree_to_kcal = 627.509474

# 使用训练时保存的划分，避免误用其他版本
with open(run_dir / "split.json", encoding="utf-8") as f:
    split = json.load(f)

#val_keys = split["val"]
val_keys = split["test"]
identity = split["molecule_id_by_record"]

molecules = sorted({identity[key] for key in val_keys})
group_names = {
    smiles: f"test_group_{i:02d}"
    #smiles: f"val_group_{i:02d}"
    for i, smiles in enumerate(molecules, 1)
}

checkpoints = {
    "pretrained": repo / "checkpoints/LiTEN_SPICE.model",
    "fine_tuned": run_dir / "best.pt",
}

report = {
    "split":"test",
    #"split": "val",
    "group_smiles": {
        group_names[s]: s for s in molecules
    },
    "chemical_identity_audit": split.get(
        "metadata", {}
    ).get("chemical_identity_audit", "unknown"),
}

for model_name, checkpoint in checkpoints.items():
    saved = torch.load(
        checkpoint, map_location=device, weights_only=False
    )

    if isinstance(saved, dict):
        model = saved["model"]
        print("保存的最佳 epoch：", saved.get("epoch"))
        report["best_epoch"] = saved.get("epoch")
    else:
        model = saved

    model.eval()
    model.requires_grad_(False)
    dtype = next(model.parameters()).dtype

    dataset = QCellLiTENDataset(
        data_path,
        keys=val_keys,
        cutoff=float(model.cutoff),
    )
    loader = DataLoader(
        dataset, batch_size=4, shuffle=False, num_workers=0
    )

    records = {}

    for step, batch in enumerate(loader, 1):
        batch = batch.to(device)
        batch.pos = batch.pos.to(dtype).detach().requires_grad_(True)
        batch.shifts = batch.shifts.to(dtype)

        # 计算力仍然需要坐标梯度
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
                energy.sum(), batch.pos
            )[0]

        if not (
            torch.isfinite(energy).all()
            and torch.isfinite(forces).all()
        ):
            raise RuntimeError("预测出现 NaN 或 Inf")

        predicted = energy.detach().cpu().numpy()
        reference = batch.y.reshape(-1).detach().cpu().numpy()
        force_errors = (
            forces.detach() - batch.dy.to(dtype)
        ).abs().cpu().numpy()
        boundaries = batch.ptr.cpu().tolist()

        for i, key in enumerate(batch.qcell_id):
            assert key not in records, "出现重复构象"
            start, end = boundaries[i:i + 2]
            records[key] = {
                "pred_energy": float(predicted[i]),
                "ref_energy": float(reference[i]),
                "energy_error": float(predicted[i]) - float(reference[i]),
                "force_error_sum": float(force_errors[start:end].sum()),
                "force_components": int(force_errors[start:end].size),
            }

        if step % 100 == 0:
            print(f"{model_name}: 已评估 {step * 4} 条", flush=True)

    assert set(records) == set(val_keys), "验证记录不完整"

    group_metrics = []
    total_centered_error = 0.0
    total_force_error = 0.0
    total_force_components = 0

    print(f"\n=== {model_name} ===")

    for smiles in molecules:
        keys = [k for k in val_keys if identity[k] == smiles]
        pred_min = min(keys, key=lambda k: records[k]["pred_energy"])
        ref_min = min(keys, key=lambda k: records[k]["ref_energy"])

        gap = (
            records[pred_min]["ref_energy"] - records[ref_min]["ref_energy"]
        ) * hartree_to_kcal

        print(
            f"{group_names[smiles]} | 模型选中 {pred_min} | "
            f"QCell 最低 {ref_min} | 高出 {gap:.3f} kcal/mol"
        )
        errors = np.array([
            records[k]["energy_error"] for k in keys
        ])

        # 去掉这一分子内共同的能量偏移，只评价能量面形状
        offset = errors.mean()
        centered_errors = np.abs(errors - offset)

        force_sum = sum(
            records[k]["force_error_sum"] for k in keys
        )
        force_count = sum(
            records[k]["force_components"] for k in keys
        )

        metrics = {
            "group": group_names[smiles],
            "conformations": len(keys),
            "energy_offset_kcal_mol": float(offset * hartree_to_kcal),
            "centered_energy_mae_kcal_mol": float(
                centered_errors.mean() * hartree_to_kcal
            ),
            "force_component_mae_kcal_mol_A": (
                force_sum / force_count * hartree_to_kcal
            ),
        }
        group_metrics.append(metrics)

        total_centered_error += centered_errors.sum()
        total_force_error += force_sum
        total_force_components += force_count

        print(
            f"{metrics['group']}: "
            f"n={len(keys)}, "
            f"构象能差MAE={metrics['centered_energy_mae_kcal_mol']:.4f}, "
            f"力分量MAE={metrics['force_component_mae_kcal_mol_A']:.4f}"
        )

    summary = {
        "centered_energy_mae_kcal_mol": float(
            total_centered_error / len(val_keys) * hartree_to_kcal
        ),
        "force_component_mae_kcal_mol_A": (
            total_force_error / total_force_components * hartree_to_kcal
        ),
    }

    print("汇总：", summary, flush=True)
    report[model_name] = {
        "groups": group_metrics,
        "summary": summary,
    }

    del model, saved
    torch.cuda.empty_cache()

#output = run_dir / "val_group_metrics.json"
output = run_dir / "test_low_energy_metrics.json"
with open(output, "w", encoding="utf-8") as f:
    json.dump(report, f, ensure_ascii=False, indent=2)

print("\n结果已保存：", output)
