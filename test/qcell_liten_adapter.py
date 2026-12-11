"""Read official QCell HDF5 records for the public LiTEN-FF interface.

Labels: QCell formation_energy in Hartree; forces in Hartree/Angstrom.
Positions remain in Angstrom. This defines a QCell-reference fine-tuning
target; the original SPICE atomic reference table must NOT subsequently
be used to reconstruct QCell total energies.

No torch dependency is needed for the --inspect command. __getitem__
requires the working LiTEN-FF torch/torch_geometric environment.
"""

import argparse
import json
import re
from pathlib import Path

import h5py
import numpy as np

EV_PER_HARTREE = 27.211386245988


def text_field(group, key):
    if key not in group:
        return ""
    value = np.asarray(group[key][()]).reshape(-1)
    if value.size != 1:
        raise ValueError(f"{group.name}/{key}: expected one text value")
    value = value[0]
    return value.decode("utf-8") if isinstance(value, bytes) else str(value)


def scalar(group, key):
    values = np.asarray(group[key][()], dtype=np.float64).reshape(-1)
    if values.size != 1 or not np.isfinite(values[0]):
        raise ValueError(f"{group.name}/{key}: expected one finite scalar")
    return float(values[0])


def read_record(group):
    """Return validated NumPy data, before any float32 tensor conversion."""
    z = np.asarray(group["atomic_numbers"][()])
    if z.ndim != 1 or not np.all(np.isfinite(z)):
        raise ValueError(f"{group.name}: invalid atomic_numbers")
    if not np.all(z == np.floor(z)) or not np.all((z >= 1) & (z <= 118)):
        raise ValueError(f"{group.name}: invalid atomic numbers")
    z = z.astype(np.int64)
    pos = np.asarray(group["positions"][()], dtype=np.float64)
    forces = np.asarray(group["total_forces"][()], dtype=np.float64)
    if len(z) == 0 or pos.shape != (len(z), 3) or forces.shape != pos.shape:
        raise ValueError(f"{group.name}: coordinate/force shape mismatch")
    if not np.all(np.isfinite(pos)) or not np.all(np.isfinite(forces)):
        raise ValueError(f"{group.name}: nonfinite coordinates or forces")
    return {
        "z": z,
        "pos": pos,
        "y": scalar(group, "formation_energy") / EV_PER_HARTREE,
        # QCell stores forces, whereas the official SPICE reader reads gradients.
        # Thus no minus sign, and no Bohr-to-Angstrom factor is applied here.
        "dy": forces / EV_PER_HARTREE,
        "charge": scalar(group, "charge"),
        "source": text_field(group, "source"),
        "qcell_id": group.name.rsplit("/", 1)[-1],
    }


class QCellLiTENDataset:
    """Map-style dataset for torch_geometric.loader.DataLoader.

    Default: neutral records only. All sugar records are included unless
    explicit group keys are supplied. No inference of molecular identity
    from atom counts or formulae, and no automatic train/test split.
    """

    def __init__(self, path, keys=None, neutral_only=True, cutoff=5.0):
        self.path = str(Path(path).resolve(strict=True))
        self.cutoff = float(cutoff)
        if not np.isfinite(self.cutoff) or self.cutoff <= 0:
            raise ValueError("cutoff must be positive and finite")
        with h5py.File(self.path, "r") as handle:
            candidates = sorted(k for k in handle if re.fullmatch(r"mol_\d+", k))
            if keys is not None:
                requested = list(keys)
                unknown = set(requested) - set(candidates)
                if unknown:
                    raise ValueError(f"Unknown groups: {sorted(unknown)[:5]}")
                candidates = requested
            self.keys = [k for k in candidates
                         if not neutral_only or abs(scalar(handle[k], "charge")) < 1e-6]
        if not self.keys:
            raise ValueError("No structures match the requested selection")

    def __len__(self):
        return len(self.keys)

    def numpy_record(self, index):
        # Open per call: safe with multiple DataLoader workers. For large runs,
        # profile this and consider a worker-local cached handle.
        with h5py.File(self.path, "r") as handle:
            return read_record(handle[self.keys[index]])

    def __getitem__(self, index):
        import torch
        from torch_geometric.data import Data

        record = self.numpy_record(index)
        pos = torch.tensor(record["pos"], dtype=torch.float32)
        # Small, nonperiodic QCell fragments: complete directed cutoff graph,
        # including self edges, with no max-neighbour truncation.
        distance = torch.cdist(pos, pos)
        edge_index = (distance < self.cutoff).nonzero().T.contiguous()
        return Data(
            z=torch.tensor(record["z"], dtype=torch.long),
            pos=pos,
            y=torch.tensor([record["y"]], dtype=torch.float32),
            dy=torch.tensor(record["dy"], dtype=torch.float32),
            edge_index=edge_index,
            shifts=torch.zeros((edge_index.shape[1], 3), dtype=torch.float32),
            charge=torch.tensor([record["charge"]], dtype=torch.float32),
            source=record["source"],
            qcell_id=record["qcell_id"],
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--inspect", type=int, default=3, metavar="N")
    parser.add_argument("--include-charged", action="store_true")
    args = parser.parse_args()
    if args.inspect < 0:
        parser.error("--inspect must be nonnegative")
    data = QCellLiTENDataset(args.input, neutral_only=not args.include_charged)
    report = {"file": data.path, "selected_records": len(data),
              "units": {"pos": "Angstrom", "y": "Hartree", "dy": "Hartree/Angstrom"},
              "energy_reference": "QCell formation_energy", "examples": []}
    for i in range(min(args.inspect, len(data))):
        r = data.numpy_record(i)
        report["examples"].append({
            "id": r["qcell_id"], "source": r["source"], "natoms": len(r["z"]),
            "charge": r["charge"], "y": r["y"],
            "force_max_abs": float(np.abs(r["dy"]).max()),
        })
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
