from pathlib import Path
import h5py

data_path = (
    Path.home() / "github/LiTEN/test/qcell_sugars.h5"
)

with h5py.File(data_path, "r") as f:
    print("=== 文件属性 ===")
    for key, value in f.attrs.items():
        print(key, ":", str(value)[:300])

    if "metadata" in f:
        print("\n=== metadata 字段 ===")
        print(list(f["metadata"].keys()))

    for name in ["mol_059157", "mol_059158"]:
        group = f[name]

        print(f"\n=== {name} 的字段 ===")
        print(list(group.keys()))

        print("属性：")
        for key, value in group.attrs.items():
            print(key, ":", str(value)[:300])

        for key in [
            "molecule_id", "mol_id", "compound_id",
            "smiles", "inchi", "name",
        ]:
            if key in group:
                print(key, ":", group[key][()])
