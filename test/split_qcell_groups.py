import json
import random
from pathlib import Path

input_path = Path("qcell_molecule_groups.json")
output_path = Path("qcell_split.json")
seed = 2026

with input_path.open(encoding="utf-8") as f:
    groups = json.load(f)

# 检查记录是否被重复分组
all_records = [
    record
    for records in groups.values()
    for record in records
]

assert all(groups.values()), "存在空结构组"
assert len(all_records) == len(set(all_records)), (
    "同一构象编号出现在多个组中"
)

molecules = sorted(groups)
assert len(molecules) >= 3, "结构组数量不足"

random.Random(seed).shuffle(molecules)

n_train = round(len(molecules) * 0.8)
n_val = round(len(molecules) * 0.1)

partitions = {
    "train": molecules[:n_train],
    "val": molecules[n_train:n_train + n_val],
    "test": molecules[n_train + n_val:],
}

assert all(partitions.values()), "存在空数据集"

split = {
    name: sorted(
        record
        for molecule in molecule_list
        for record in groups[molecule]
    )
    for name, molecule_list in partitions.items()
}

# 检查集合之间没有重复构象
assert set(split["train"]).isdisjoint(split["val"])
assert set(split["train"]).isdisjoint(split["test"])
assert set(split["val"]).isdisjoint(split["test"])

split["metadata"] = {
    "seed": seed,
    "method": "grouped_by_coordinate_inferred_isomeric_smiles",
    "chemical_identity_audit": "pending",
    "group_counts": {
        name: len(items)
        for name, items in partitions.items()
    },
}

# 保存分子标识，方便后续追踪和核查
split["molecule_id_by_record"] = {
    record: molecule
    for molecule, records in groups.items()
    for record in records
}

# 已存在时停止，避免覆盖固定划分
with output_path.open("x", encoding="utf-8") as f:
    json.dump(split, f, indent=2, ensure_ascii=False)

for name in ["train", "val", "test"]:
    print(
        f"{name}: "
        f"{len(partitions[name])} 个结构组，"
        f"{len(split[name])} 条构象"
    )

print("已保存：", output_path)
