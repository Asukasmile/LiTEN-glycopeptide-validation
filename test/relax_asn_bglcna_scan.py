"""Prepare a multi-start, GFN2-xTB relaxed scan for DFT single points."""

import argparse
import csv
import math
import tempfile
from pathlib import Path

import h5py
import numpy as np
from geometric.engine import Engine
from geometric.errors import GeomOptNotConvergedError
from geometric.molecule import Molecule
from geometric.optimize import run_optimizer
from pyscf.lib.parameters import BOHR
from rdkit import Chem
from rdkit.Chem import rdMolTransforms
from xtb.interface import Calculator, Param
from xtb.libxtb import VERBOSITY_MUTED

from diagnose_asn_bglcna import (DEFAULT_DATA, HERE, PHI, PSI, angular_distance,
                                mapped_dihedral, match_record, template_molecule)
from qcell_liten_adapter import read_record


ANGLES = (-120, -105, -90, -75, -60)


class XTB(Engine):
    def __init__(self, molecule, numbers):
        super().__init__(molecule)
        self.calculator = Calculator(Param.GFN2xTB, numbers, molecule.xyzs[0] / BOHR,
                                     charge=0.0, uhf=0)
        self.calculator.set_verbosity(VERBOSITY_MUTED)
        self.result = None

    def calc_new(self, coords, dirname):
        self.calculator.update(np.asarray(coords).reshape(-1, 3))
        self.result = self.calculator.singlepoint(self.result)
        return {"energy": self.result.get_energy(), "gradient": self.result.get_gradient().ravel()}


def select_seeds(rows):
    near_planar = [row for row in rows if angular_distance(float(row["psi_deg"]), 0) <= 20]
    seeds = []
    for angle in (ANGLES[0], -90, ANGLES[-1]):
        candidates = [row for row in near_planar if angular_distance(float(row["phi_deg"]), angle) < 15]
        if not candidates:
            raise ValueError(f"No near-planar seed within 15 degrees of {angle}")
        seeds.append(min(candidates, key=lambda row: float(row["qcell_relative_kcal_mol"])))
    return seeds


def write_xyz(handle, symbols, xyz, comment):
    handle.write(f"{len(symbols)}\n{comment}\n")
    for symbol, (x, y, z) in zip(symbols, xyz):
        handle.write(f"{symbol:2s} {x: .12f} {y: .12f} {z: .12f}\n")


def optimize(seed, angle, xyz, symbols, numbers, template, workdir):
    molecule = Chem.Mol(template)
    for i, coords in enumerate(xyz):
        molecule.GetConformer().SetAtomPosition(i, coords.tolist())
    rdMolTransforms.SetDihedralDeg(molecule.GetConformer(), *PHI, float(angle))
    start = workdir / "start.xyz"
    with start.open("w", encoding="utf-8") as handle:
        write_xyz(handle, symbols, molecule.GetConformer().GetPositions(), seed)
    constraint = workdir / "constraint.txt"
    indices = " ".join(str(i + 1) for i in PHI)
    constraint.write_text(f"$set\ndihedral {indices} {angle}\n$end\n", encoding="utf-8")
    engine = XTB(Molecule(str(start)), numbers)
    result = run_optimizer(input=str(start), constraints=str(constraint), customengine=engine,
                           prefix=str(workdir / "opt"), enforce=0.1, maxiter=200)
    final_xyz = np.array(result.xyzs[-1])
    energy = float(result.qm_energies[-1])
    check, mapping = match_record({"z": numbers, "pos": final_xyz, "qcell_id": seed}, template)
    phi = mapped_dihedral(check, mapping, PHI)
    psi = mapped_dihedral(check, mapping, PSI)
    if not math.isfinite(energy) or angular_distance(phi, angle) > 0.05:
        raise ValueError(f"Optimization returned E={energy} and φ={phi:.4f} for target {angle}")
    return {"angle_deg": angle, "seed_record": seed, "phi_deg": phi, "psi_deg": psi,
            "xtb_total_hartree": energy, "optimization_frames": len(result.xyzs), "status": "converged"}, final_xyz


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output", type=Path, default=HERE / "asn_bglcna_followup")
    args = parser.parse_args()
    xyz_path = args.output / "relaxed_scan.xyz"
    candidates_path = args.output / "relaxed_scan_candidates.csv"
    if xyz_path.exists() or candidates_path.exists():
        parser.error("Scan output already exists")
    with (args.output / "qcell_diagnostic.csv").open(newline="", encoding="utf-8") as handle:
        seeds = select_seeds(list(csv.DictReader(handle)))

    template = template_molecule()
    symbols = [atom.GetSymbol() for atom in template.GetAtoms()]
    numbers = np.array([atom.GetAtomicNum() for atom in template.GetAtoms()])
    seed_xyz = {}
    with h5py.File(args.data, "r") as handle:
        for seed in seeds:
            key = seed["record_id"]
            record = read_record(handle[key])
            _, mapping = match_record(record, template)
            seed_xyz[key] = record["pos"][list(mapping)]
            print(f"Seed {key}: QCell ΔE={seed['qcell_relative_kcal_mol']}, "
                  f"phi={seed['phi_deg']}, psi={seed['psi_deg']}", flush=True)

    best = {}
    candidates = []
    with tempfile.TemporaryDirectory(prefix="asn-bglcna-xtb-") as scratch:
        for angle in ANGLES:
            for key, coords in seed_xyz.items():
                workdir = Path(scratch) / f"{angle}_{key}"
                workdir.mkdir()
                try:
                    candidate, xyz = optimize(key, angle, coords, symbols, numbers, template, workdir)
                except (GeomOptNotConvergedError, ValueError) as error:
                    candidates.append({"angle_deg": angle, "seed_record": key, "status": str(error), "selected": False})
                    print(f"Candidate failed: {angle} {key}: {error}", flush=True)
                    continue
                candidate["selected"] = False
                candidates.append(candidate)
                if angle not in best or candidate["xtb_total_hartree"] < best[angle][0]["xtb_total_hartree"]:
                    best[angle] = candidate, xyz
    for candidate, _ in best.values():
        candidate["selected"] = True
    with candidates_path.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["angle_deg", "seed_record", "phi_deg", "psi_deg",
                                                   "xtb_total_hartree", "optimization_frames", "status", "selected"])
        writer.writeheader()
        writer.writerows(candidates)
    if set(best) != set(ANGLES):
        raise RuntimeError(f"No converged candidates at angles {sorted(set(ANGLES) - set(best))}")
    with xyz_path.open("x", encoding="utf-8") as handle:
        for angle, (candidate, xyz) in sorted(best.items()):
            comment = (f"angle_deg={angle} psi_deg={candidate['psi_deg']:.8f} "
                       f"seed_record={candidate['seed_record']} method=GFN2-xTB scan=relaxed")
            write_xyz(handle, symbols, xyz, comment)
    print(f"Saved {xyz_path} and {candidates_path}", flush=True)


if __name__ == "__main__":
    main()
