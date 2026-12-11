import json
from pathlib import Path
from collections import defaultdict

import h5py
import numpy as np

from qcell_liten_adapter import EV_PER_HARTREE

run_dir = Path("qcell_run_01")
data_path = Path.home() / "github/LiTEN/test/qcell_sugars.h5"

with open(run_dir / "split.json", encoding="utf-8") as f:
    split = json.load(f)

identity = split["molecule_id_by_record"]
stats = defaultdict(lambda: [0.0, 0])

with h5py.File(data_path, "r") as f:
    for key in split["val"]:
        forces = np.asarray(
            f[key]["total_forces"][()], dtype=np.float64
        ) / EV_PER_HARTREE

        # 预测为零时，绝对误差就是参考力的绝对值
        stats[identity[key]][0] += np.abs(forces).sum()
        stats[identity[key]][1] += forces.size

factor = 627.509474

for i, smiles in enumerate(sorted(stats), 1):
    error_sum, count = stats[smiles]
    print(
        f"val_group_{i:02d}: "
        f"零力预测MAE={error_sum / count * factor:.6f}"
    )

error_sum = sum(v[0] for v in stats.values())
count = sum(v[1] for v in stats.values())

print(
    "汇总零力预测MAE（kcal/mol/Å）：",
    error_sum / count * factor,
)
