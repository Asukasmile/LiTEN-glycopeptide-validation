"""Freeze, compute and resume the 42-structure glycopeptide benchmark."""

import argparse
import fcntl
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np
import pandas as pd


BASE = Path(__file__).resolve().parent
TEST = BASE.parent
REPO = TEST.parent
sys.path[:0] = [str(TEST), str(REPO)]
SOURCE = BASE / "replicas_100ns" / "independent_liten_test_sets"
OUTPUT = SOURCE.parent / "dft_benchmark"
CHECKPOINTS = {
    "pretrained": REPO / "checkpoints" / "LiTEN_SPICE.model",
    "qcell_finetuned": TEST / "qcell_pair_relative" / "best.pt",
}
BASIS = "def2-tzvp"
PILOTS = ("A01", "BR15")
N_ATOMS = 77


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else hashlib.sha256(handle.read()).hexdigest()


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def put_json(path, data):
    pending = path.with_suffix(".pending")
    pending.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    pending.replace(path)


def put_table(path, table):
    pending = path.with_suffix(".pending")
    pd.DataFrame(table).to_csv(pending, index=False)
    pending.replace(path)


def xyz_read(path):
    lines = path.read_text().splitlines()
    tags = dict(i.split("=", 1) for i in lines[1].split() if "=" in i)
    if int(lines[0]) != N_ATOMS or len(lines) != N_ATOMS + 2 or any(
            tags.get(k) != v for k, v in {"units": "angstrom", "charge": "0", "multiplicity": "1"}.items()):
        raise ValueError(f"Bad XYZ size, unit, charge or spin in {path}")
    atoms = [line.split() for line in lines[2:]]
    coords = np.array([a[1:] for a in atoms], dtype=float)
    if coords.shape != (N_ATOMS, 3) or not np.isfinite(coords).all():
        raise ValueError(f"Invalid coordinates in {path}")
    return [a[0] for a in atoms], coords


def prepare(out):
    from openmm import unit
    from openmm.app import CharmmPsfFile, PDBFile
    from scipy.spatial.distance import cdist

    if out.exists():
        verified_manifest(out)
        return
    refined = SOURCE / "matched_B_refinement"
    lists = [SOURCE / "dataset_A.csv", refined / "refined_conformer_manifest.csv"]
    pair_source = refined / "dataset_B_refined_pairs.csv"
    pairs = pd.read_csv(pair_source)
    frozen_a, frozen_b = [pd.read_csv(path) for path in lists]
    if (len(frozen_a), len(frozen_b), len(pairs)) != (24, 18, 9) or not frozen_a.groupby("state_code").size().eq(3).all():
        raise ValueError("Expected the frozen 24/18 structure sets and nine matched pairs")
    if pairs.matching_tier.eq("strict").sum() != 8 or pairs.hbond_identity_changes.eq(0).sum() != 7:
        raise ValueError("The refined B sensitivity sets do not match the published benchmark")
    endpoints = set(pairs.conformer_A) | set(pairs.conformer_B)
    if endpoints != set(frozen_b.conformer_id) or endpoints.intersection(frozen_a.conformer_id):
        raise ValueError("Dataset B should contain 18 distinct endpoints outside Dataset A")

    topology_file = BASE / "system" / "solute.pdb"
    psf_file = BASE / "system" / "solute.psf"
    top = CharmmPsfFile(str(psf_file)).topology
    atoms = list(top.atoms())
    elements = [atom.element.symbol for atom in atoms]
    if len(elements) != N_ATOMS:
        raise ValueError("Unexpected solute topology")
    bonds = np.array([(a.index, b.index) for a, b in top.bonds()])
    adjacency = np.zeros((N_ATOMS, N_ATOMS), dtype=bool)
    adjacency[bonds[:, 0], bonds[:, 1]] = True
    adjacency |= adjacency.T.copy()
    seen = np.zeros(N_ATOMS, dtype=bool)
    seen[0] = True
    for _ in range(N_ATOMS):
        neighbors = seen | adjacency[seen].any(axis=0)
        if np.array_equal(seen, neighbors):
            break
        seen = neighbors
    if not seen.all():
        raise ValueError("The CHARMM solute is not one bonded molecule")
    short_range = adjacency | ((adjacency.astype(int) @ adjacency) > 0)
    both_heavy = (np.array(elements) != "H")[:, None] & (np.array(elements) != "H")[None, :]
    far = np.triu(~short_range, 1)
    stage = Path(tempfile.mkdtemp(prefix=f".{out.name}-", dir=out.parent))
    (stage / "coordinates").mkdir()
    records = []
    coords_seen = set()
    frames_seen = set()
    for label, frame, path in (("A", frozen_a, SOURCE), ("B", frozen_b, refined)):
        for row in frame.to_dict("records"):
            name = row["conformer_id"]
            xyz, pdb = path / row["xyz_file"], path / row["pdb_file"]
            symbols, positions = xyz_read(xyz)
            loaded = PDBFile(str(pdb))
            pdb_xyz = loaded.getPositions(asNumpy=True).value_in_unit(unit.angstrom)
            if symbols != elements or [a.element.symbol for a in loaded.topology.atoms()] != elements:
                raise ValueError(f"Element/atom order mismatch for {name}")
            if np.max(np.abs(positions - pdb_xyz)) > .00051:
                raise ValueError(f"XYZ and PDB coordinates disagree for {name}")
            d = cdist(positions, positions)
            bond_values = d[bonds[:, 0], bonds[:, 1]]
            contact = float(d[far].min())
            heavy_contact = float(d[far & both_heavy].min())
            if bond_values.min() < .75 or bond_values.max() > 1.90 or contact < 1.00 or heavy_contact < 1.65:
                raise ValueError(f"Anomalous distance in {name}: bond {bond_values.min():.3f}–"
                                 f"{bond_values.max():.3f}, nonbonded {contact:.3f}, heavy {heavy_contact:.3f} Å")
            geometry_sha = hashlib.sha256(positions.astype("<f8").tobytes()).hexdigest()
            source = (row["replica"], int(row["frame_id_zero_based"]))
            if source in frames_seen or geometry_sha in coords_seen:
                raise ValueError(f"Duplicate frozen conformer {name}")
            frames_seen.add(source)
            coords_seen.add(geometry_sha)
            frozen = stage / "coordinates" / f"{name}.xyz"
            frozen.write_bytes(xyz.read_bytes())
            records.append({**row, "dataset": label, "phi_region": "positive" if row["state_code"] & 4 else "negative",
                            "source_xyz": str(xyz.relative_to(TEST)), "source_pdb": str(pdb.relative_to(TEST)),
                            "xyz_file": str(frozen.relative_to(stage)), "pdb_file": str(pdb.relative_to(TEST)),
                            "xyz_sha256": sha(frozen), "pdb_sha256": sha(pdb), "geometry_sha256": geometry_sha,
                            "min_bond_A": float(bond_values.min()), "max_bond_A": float(bond_values.max()),
                            "min_nonbonded_A": contact, "min_nonbonded_heavy_A": heavy_contact})
    put_table(stage / "benchmark_manifest.csv", records)
    (stage / "benchmark_pairs.csv").write_bytes(pair_source.read_bytes())
    (stage / "atom_order.csv").write_text(pd.DataFrame([
        dict(index_zero_based=a.index, element=a.element.symbol, atom_name=a.name, residue_name=a.residue.name,
             residue_index=a.residue.index) for a in atoms]).to_csv(index=False))
    config = dict(
        frozen_at_utc=now(), manifest_sha256=sha(stage / "benchmark_manifest.csv"),
        pairs_sha256=sha(stage / "benchmark_pairs.csv"), atom_order_sha256=sha(stage / "atom_order.csv"),
        source_sha256={str(p.relative_to(TEST)): sha(p) for p in [*lists, pair_source, topology_file, psf_file]},
        molecule=dict(name="Ac-Asn(βGlcNAc)-Ala-Thr-NHMe", atoms=N_ATOMS, charge=0, multiplicity=1,
                      coordinate_unit="angstrom", environment="gas phase", optimization=False),
        dft=dict(method="PBE0-D3(BJ)/def2-TZVP", density_fitting=True, auxiliary_basis="PySCF's default J/K fit",
                 grid_level=3, scf_conv_tol_hartree=1.e-9, atm=False, analytical_forces=True,
                 grid_response=True, auxbasis_response=True, force_unit="kcal/mol/angstrom",
                 recovery=["default SCF", "120 SCF cycles", "damped and level-shifted SCF, "
                           "then reconverge without damping/shift"], pilots=list(PILOTS)),
        models={k: dict(checkpoint=str(p.relative_to(REPO)), sha256=sha(p)) for k, p in CHECKPOINTS.items()},
        energy_unit="kcal/mol", torsional_torque_unit="kcal/mol/rad")
    put_json(stage / "benchmark_config.json", config)
    stage.rename(out)
    print(f"Froze {len(records)} conformers at {out}", flush=True)


def verified_manifest(out):
    config = json.loads((out / "benchmark_config.json").read_text())
    for file, key in (("benchmark_manifest.csv", "manifest_sha256"), ("benchmark_pairs.csv", "pairs_sha256"),
                      ("atom_order.csv", "atom_order_sha256")):
        if sha(out / file) != config[key]:
            raise ValueError(f"Frozen benchmark file changed: {file}")
    frame = pd.read_csv(out / "benchmark_manifest.csv").set_index("conformer_id", verify_integrity=True)
    if len(frame) != 42 or any(sha(out / row.xyz_file) != row.xyz_sha256 for row in frame.itertuples()):
        raise ValueError("Frozen geometries changed")
    return frame


def completed(out, name, row):
    d = out / "dft" / name
    path, data = d / "result.json", d / "forces.npz"
    if not path.exists():
        return False
    record = json.loads(path.read_text())
    if not data.exists() or record["xyz_sha256"] != row.xyz_sha256 or record["force_file_sha256"] != sha(data):
        raise ValueError(f"Invalid stored reference for {name}")
    return True


def worker(out, name, threads, memory, attempt, retry):
    from calculate_asn_bglcna_reference import single_point
    from calculate_asn_bglcna_reference import HARTREE_TO_KCAL_MOL
    from dftd3 import __version__ as d3_version
    from pyscf import __version__ as pyscf_version
    from threadpoolctl import threadpool_limits

    row = verified_manifest(out).loc[name]
    atom_file = out / row.xyz_file
    symbols, coords = xyz_read(atom_file)
    d = out / "dft" / name
    start, start_utc = time.monotonic(), now()
    status = d / f"attempt_{attempt}.json"
    record = dict(conformer_id=name, attempt=attempt, scf_retry=retry, stage="scf", started_utc=start_utc,
                  threads=threads, pyscf_memory_MiB=memory, pyscf_version=pyscf_version,
                  dftd3_version=d3_version, xyz_sha256=row.xyz_sha256, pid=os.getpid())
    put_json(status, record)

    def scf_done(ks):
        aux = ks.with_df.auxmol
        record.update(stage="analytic_gradient", scf_converged=True, scf_cycles=int(ks.cycles),
                      scf_wall_s=time.monotonic() - start, auxiliary_basis=aux.basis, nao=int(ks.mol.nao),
                      auxiliary_nao=int(aux.nao), scf_energy_hartree=float(ks.e_tot))
        put_json(status, record)

    try:
        with threadpool_limits(limits=1, user_api="blas"):
            pbe0, d3, force, d3_force = single_point(
                name, list(zip(symbols, coords.tolist())), BASIS, threads, memory, True,
                scf_retry=retry, scf_observer=scf_done)
        total = force + d3_force
        if not np.isfinite(total).all() or not (np.linalg.norm(d3_force) > 0 and d3 < 0):
            raise ValueError("Invalid dispersion-corrected forces")
        with (d / "forces.pending").open("wb") as handle:
            np.savez(handle, pbe0=force, d3bj=d3_force, total=total, coordinates_A=coords, elements=symbols)
        (d / "forces.pending").replace(d / "forces.npz")
        record.update(stage="complete", finished_utc=now(), wall_s=time.monotonic() - start,
                      pbe0_hartree=pbe0, d3bj_hartree=d3, total_hartree=pbe0+d3,
                      energy_kcal_mol=(pbe0+d3)*HARTREE_TO_KCAL_MOL,
                      net_force_norm_kcal_mol_A=float(np.linalg.norm(total.sum(axis=0))),
                      d3_force_norm_kcal_mol_A=float(np.linalg.norm(d3_force)),
                      force_file_sha256=sha(d / "forces.npz"))
        put_json(d / "result.json", record)
    except Exception as exc:
        record.update(stage="failed", error=f"{type(exc).__name__}: {exc}", finished_utc=now(),
                      wall_s=time.monotonic() - start)
        raise
    finally:
        put_json(status, record)


def snapshot_status(out, frame, active=()):
    records = []
    for name, row in frame.iterrows():
        d = out / "dft" / name
        seen = sorted(d.glob("attempt_*.json"))
        ok = completed(out, name, row)
        detail = json.loads((d / "result.json").read_text()) if ok else (
            json.loads(seen[-1].read_text()) if seen else {})
        phase = ("complete" if ok else detail.get("stage", "starting") if name in active
                 else "failed" if len(seen) >= 3 else "queued")
        detail.update(conformer_id=name, dataset=row.dataset, status=phase, attempts=len(seen))
        records.append(detail)
    put_table(out / "computational_status.csv", records)


def mem_available_mib():
    return int(next(line.split()[1] for line in Path("/proc/meminfo").read_text().splitlines()
                    if line.startswith("MemAvailable:"))) // 1024


def queue(out, frame, names, threads, memory, workers):
    processes = {}
    failures = set()
    while True:
        for name, process in list(processes.items()):
            if process.poll() is not None:
                del processes[name]
                d = out / "dft" / name
                logs = sorted(d.glob("attempt_*.log"))
                attempt_status = logs[-1].with_suffix(".json")
                info = json.loads(attempt_status.read_text()) if attempt_status.exists() else {}
                if process.returncode and info.get("stage") != "failed":
                    info.update(stage="failed", error=f"Worker exited {process.returncode}", finished_utc=now())
                    put_json(attempt_status, info)
                print(f"{now()} {name} exit={process.returncode}", flush=True)
        pending = [n for n in names if n not in processes and not completed(out, n, frame.loc[n])]
        while pending and len(processes) < workers:
            name = pending.pop(0)
            d = out / "dft" / name
            d.mkdir(parents=True, exist_ok=True)
            past = sorted(d.glob("attempt_*.log"))
            details = [json.loads(path.read_text()) for path in d.glob("attempt_*.json")]
            failed = [detail for detail in details if detail.get("stage") == "failed"]
            if len(failed) >= 3:
                failures.add(name)
                continue
            # Allow for active workers to approach their requested memory budget.
            if mem_available_mib() < 42_000 + (len(processes) + 1) * memory:
                break
            attempt = len(past) + 1
            retry = min(sum("SCF failed to converge" in detail.get("error", "") for detail in failed), 2)
            env = dict(os.environ, OMP_NUM_THREADS=str(threads), OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
            with (d / f"attempt_{attempt}.log").open("x") as log:
                processes[name] = subprocess.Popen(
                    ["nice", "-n", "5", sys.executable, "-B", "-u", str(Path(__file__).resolve()),
                     "--output", str(out), "worker", name, "--threads", str(threads),
                     "--memory-mib", str(memory), "--attempt", str(attempt), "--scf-retry", str(retry)],
                    env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
            print(f"{now()} started {name} attempt {attempt} pid={processes[name].pid}", flush=True)
        snapshot_status(out, frame, processes)
        if not processes and all(n in failures or completed(out, n, frame.loc[n]) for n in names):
            return failures
        time.sleep(15)


def run(out, args):
    frame = verified_manifest(out)
    if os.geteuid() == 0:
        raise RuntimeError("DFT must run from the existing regular account")
    if min(args.workers, args.threads, args.memory_mib) < 1 or args.workers * args.threads > len(os.sched_getaffinity(0)):
        raise ValueError("Invalid DFT resource budget")
    with (out / "queue.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for name in frame.index:
            attempts = sorted((out / "dft" / name).glob("attempt_*.json"))
            if attempts and not completed(out, name, frame.loc[name]):
                last = json.loads(attempts[-1].read_text())
                if last.get("stage") in {"scf", "analytic_gradient"} and Path(f"/proc/{last['pid']}").exists():
                    raise RuntimeError(f"An existing DFT worker is still running for {name}")
        budget = dict(started_utc=now(), pid=os.getpid(), threads_per_job=args.threads,
                      max_workers=args.workers, pyscf_memory_MiB_per_job=args.memory_mib)
        put_json(out / "queue_config.json", budget)
        if queue(out, frame, PILOTS, args.threads, args.memory_mib, min(2, args.workers)):
            raise RuntimeError("Pilot DFT failed; inspect computational_status.csv")
        for name in PILOTS:
            path = out / "dft" / name / "result.json"
            data = json.loads(path.read_text())
            if not data["scf_converged"] or data["net_force_norm_kcal_mol_A"] > .2:
                raise ValueError(f"Pilot {name} failed SCF or force consistency checks")
        print(f"{now()} both fixed-geometry DFT pilots validated", flush=True)
        put_json(out / "pilot_validation.json", dict(validated_at_utc=now(), conformers=list(PILOTS),
                                                   checks="SCF, finite analytic PBE0 plus D3 forces, net force"))
        if args.pilot_only:
            return
        failures = queue(out, frame, tuple(frame.index), args.threads, args.memory_mib, args.workers)
        subprocess.run([sys.executable, "-B", str(BASE / "analyze_dft_benchmark.py"), "--output", str(out)],
                       check=True, stdin=subprocess.DEVNULL)
        if failures:
            raise RuntimeError(f"DFT failures after retries: {sorted(failures)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    sub = parser.add_subparsers(dest="task", required=True)
    sub.add_parser("prepare")
    batch = sub.add_parser("run")
    batch.add_argument("--workers", type=int, default=4)
    batch.add_argument("--pilot-only", action="store_true")
    one = sub.add_parser("worker")
    one.add_argument("name")
    one.add_argument("--attempt", type=int, required=True)
    one.add_argument("--scf-retry", type=int, choices=(0, 1, 2), required=True)
    for cmd in (batch, one):
        cmd.add_argument("--threads", type=int, default=12)
        cmd.add_argument("--memory-mib", type=int, default=45_000)
    args = parser.parse_args()
    out = args.output.resolve()
    if args.task == "prepare":
        prepare(out)
    elif args.task == "run":
        run(out, args)
    else:
        with tempfile.TemporaryDirectory(prefix=f"liten-dft-{args.name}-", dir="/tmp") as scratch:
            os.environ.update(PYSCF_TMPDIR=scratch, TMPDIR=scratch)
            worker(out, args.name, args.threads, args.memory_mib, args.attempt, args.scf_retry)


if __name__ == "__main__":
    main()
