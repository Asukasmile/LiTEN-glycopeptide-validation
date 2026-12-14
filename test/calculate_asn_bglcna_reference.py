"""Calculate PBE0-D3(BJ) single-point energies on a neutral, closed-shell scan."""

import argparse
import csv
import math
import multiprocessing
import shlex
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from dftd3.interface import DispersionModel, RationalDampingParam
import numpy as np
from pyscf import dft, gto, lib


HARTREE_TO_KCAL_MOL = 627.509474


def read_frames(path):
    frames = {}
    expected_symbols = None
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            count = int(line)
            tags = dict(token.split("=", 1) for token in shlex.split(handle.readline())
                        if "=" in token)
            angle = int(tags["angle_deg"])
            if count < 1 or angle in frames:
                raise ValueError(f"Invalid frame at {angle} degrees")

            atoms = []
            for _ in range(count):
                symbol, x, y, z = handle.readline().split()
                coords = (float(x), float(y), float(z))
                if not all(math.isfinite(value) for value in coords):
                    raise ValueError(f"Non-finite coordinates at {angle} degrees")
                atoms.append((symbol, coords))

            symbols = [symbol for symbol, _ in atoms]
            if expected_symbols is None:
                expected_symbols = symbols
            if symbols != expected_symbols:
                raise ValueError(f"Atom order or composition differs at {angle} degrees")
            frames[angle] = atoms
    return frames


def pbe0_scf(label, atoms, basis, threads, memory_mb, *, scf_retry=0):
    lib.num_threads(threads)
    print(f"Calculating {label}", flush=True)
    mol = gto.M(atom=atoms, unit="Angstrom", charge=0, spin=0, basis=basis,
                max_memory=memory_mb, verbose=3)
    ks = dft.RKS(mol, xc="pbe0").density_fit()
    ks.conv_tol = 1e-9
    ks.grids.level = 3
    if scf_retry:
        ks.max_cycle = 120
    if scf_retry >= 2:
        ks.damp = .25
        ks.level_shift = .25
    pbe0 = ks.kernel()
    if ks.converged and scf_retry >= 2:
        ks.damp = 0.
        ks.level_shift = 0.
        pbe0 = ks.kernel(dm0=ks.make_rdm1())
    if not ks.converged or not math.isfinite(pbe0):
        raise RuntimeError(f"PBE0 SCF failed to converge for {label}")
    return ks


def dispersion_correction(mol, with_gradient=False):
    dispersion = DispersionModel(mol.atom_charges(), mol.atom_coords())
    damping = RationalDampingParam(method="pbe0", atm=False)
    return dispersion.get_dispersion(damping, grad=with_gradient)


def single_point(label, atoms, basis, threads, memory_mb, with_forces=False, *, scf_retry=0, scf_observer=None):
    ks = pbe0_scf(label, atoms, basis, threads, memory_mb, scf_retry=scf_retry)
    if scf_observer is not None:
        scf_observer(ks)
    pbe0 = float(ks.e_tot)
    dispersion = dispersion_correction(ks.mol, with_gradient=with_forces)
    d3 = float(dispersion["energy"])
    if not math.isfinite(d3):
        raise RuntimeError(f"Non-finite D3(BJ) correction for {label}")
    print(f"{label}: PBE0={pbe0:.12f}, D3(BJ)={d3:.12f} Hartree", flush=True)
    if with_forces:
        # The gradient driver builds derivative integrals independently of the SCF cache.
        ks.with_df._cderi = None
        grad = ks.nuc_grad_method()
        grad.grid_response = True
        grad.auxbasis_response = True
        print(f"Calculating analytic nuclear gradients for {label}", flush=True)
        scale = -HARTREE_TO_KCAL_MOL / lib.param.BOHR
        pbe0_force = scale * grad.kernel()
        d3_force = scale * dispersion["gradient"]
        if any(force.shape != (ks.mol.natm, 3) or not np.isfinite(force).all() for force in (pbe0_force, d3_force)):
            raise RuntimeError(f"Invalid nuclear gradient for {label}")
        return pbe0, d3, pbe0_force, d3_force
    return pbe0, d3


def main():
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--xyz", type=Path, default=here / "asn_bglcna_pilot.xyz")
    parser.add_argument("--output", type=Path, default=here / "asn_bglcna_reference_energies.csv")
    parser.add_argument("--reference-angle", type=int, default=-90)
    parser.add_argument("--basis", choices=("def2-svp", "def2-tzvp"), default="def2-svp")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--memory-mb", type=int, default=4000)
    parser.add_argument("--jobs", type=int, default=1, help="Maximum simultaneous single points")
    args = parser.parse_args()
    if args.threads < 1 or args.memory_mb < 1 or args.jobs < 1:
        parser.error("--threads, --memory-mb and --jobs must be positive")
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")

    frames = read_frames(args.xyz)
    if len(frames) < 2 or args.reference_angle not in frames:
        parser.error("The XYZ must contain the reference angle and at least one other frame")

    method = f"PBE0-D3(BJ)/{args.basis} (density fitting; pairwise D3)"
    settings = (args.basis, args.threads, args.memory_mb)
    frames = dict(sorted(frames.items()))
    if args.jobs == 1:
        energies = {angle: single_point(f"{angle} degrees", atoms, *settings) for angle, atoms in frames.items()}
    else:
        with ProcessPoolExecutor(max_workers=min(args.jobs, len(frames)),
                                 mp_context=multiprocessing.get_context("spawn")) as pool:
            jobs = {angle: pool.submit(single_point, f"{angle} degrees", atoms, *settings) for angle, atoms in frames.items()}
            energies = {angle: job.result() for angle, job in jobs.items()}

    reference = sum(energies[args.reference_angle])
    with args.output.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["angle_deg", "relative_kcal_mol", "total_hartree", "pbe0_hartree",
                         "d3bj_hartree", "reference_angle_deg", "method"])
        for angle, (pbe0, d3) in energies.items():
            total = pbe0 + d3
            writer.writerow([angle, (total - reference) * HARTREE_TO_KCAL_MOL, total,
                             pbe0, d3, args.reference_angle, method])
    print(f"Saved {args.output.resolve()}", flush=True)


if __name__ == "__main__":
    main()
