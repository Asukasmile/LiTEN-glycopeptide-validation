import csv
import json
from pathlib import Path
from collections import defaultdict, Counter

import h5py
from rdkit import Chem
from rdkit.Chem import rdDetermineBonds

from qcell_liten_adapter import text_field, scalar

data_path = (
    Path.home() / "github/LiTEN/test/qcell_sugars.h5"
)

groups = defaultdict(list)
failures = []
selected = 0
periodic_table = Chem.GetPeriodicTable()

with h5py.File(data_path, "r") as f:
    for key in sorted(f.keys()):
        if not key.startswith("mol_"):
            continue

        group = f[key]

        if text_field(group, "source") != "glycosidic_linkages":
            continue
        if abs(scalar(group, "charge")) >= 1e-6:
            continue

        selected += 1

        try:
            z = group["atomic_numbers"][()]
            pos = group["positions"][()]

            lines = [
                f"{periodic_table.GetElementSymbol(int(number))} "
                f"{xyz[0]:.12f} {xyz[1]:.12f} {xyz[2]:.12f}"
                for number, xyz in zip(z, pos)
            ]
            xyz_block = (
                f"{len(z)}\n{key}\n" + "\n".join(lines) + "\n"
            )

            molecule = Chem.MolFromXYZBlock(xyz_block)
            if molecule is None:
                raise ValueError("无法读取 XYZ")

            rdDetermineBonds.DetermineBonds(
                molecule,
                charge=0,
                embedChiral=True,
            )

            if len(Chem.GetMolFrags(molecule)) != 1:
                raise ValueError("识别出了多个不相连的片段")

            if any(
                atom.GetNumRadicalElectrons() > 0
                for atom in molecule.GetAtoms()
            ):
                raise ValueError("识别出了自由基，需要核查")

            molecule = Chem.RemoveHs(molecule)

            centers = Chem.FindMolChiralCenters(
                molecule, includeUnassigned=True
            )
            if any(label == "?" for _, label in centers):
                raise ValueError("存在未确定的手性中心")

            smiles = Chem.MolToSmiles(
                molecule,
                canonical=True,
                isomericSmiles=True,
            )

            groups[smiles].append(key)

        except Exception as error:
            failures.append([key, str(error)])

        if selected % 500 == 0:
            print(f"已处理 {selected} 条", flush=True)

with open("qcell_molecule_groups.json", "w", encoding="utf-8") as f:
    json.dump(dict(groups), f, indent=2)

with open(
    "qcell_grouping_failures.csv",
    "w",
    newline="",
    encoding="utf-8",
) as f:
    writer = csv.writer(f)
    writer.writerow(["record_id", "error"])
    writer.writerows(failures)

print("\n=== 分组结果 ===")
print("待识别构象数：", selected)
print("成功识别构象数：", sum(map(len, groups.values())))
print("识别失败构象数：", len(failures))
print("识别得到的结构组数：", len(groups))
print("每组构象数量分布：", dict(
    sorted(Counter(map(len, groups.values())).items())
))
print("分组文件：qcell_molecule_groups.json")
print("失败记录：qcell_grouping_failures.csv")
