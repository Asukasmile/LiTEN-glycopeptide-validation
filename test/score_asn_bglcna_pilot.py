"""Evaluate a rigid torsion scan with two LiTEN-FF checkpoints."""

import argparse
import csv
import math
import shlex
import sys
from pathlib import Path

import torch


HARTREE_TO_KCAL_MOL = 627.509474
ATOMIC_NUMBERS = {"H": 1, "C": 6, "N": 7, "O": 8}


def read_scan(path):
    frames = {}
    expected_elements = None
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            count = int(line)
            tags = dict(token.split("=", 1) for token in shlex.split(handle.readline())
                        if "=" in token)
            angle = int(tags["angle_deg"])
            if angle in frames or count < 1:
                raise ValueError(f"Invalid frame at {angle} degrees")
            elements, coordinates = [], []
            for _ in range(count):
                symbol, x, y, z = handle.readline().split()
                elements.append(ATOMIC_NUMBERS[symbol])
                coordinates.append([float(x), float(y), float(z)])
            if expected_elements is None:
                expected_elements = elements
            if elements != expected_elements:
                raise ValueError(f"Atom order or composition differs at {angle} degrees")
            coords = torch.tensor(coordinates, dtype=torch.float32)
            if not torch.isfinite(coords).all().item():
                raise ValueError(f"Non-finite coordinates at {angle} degrees")
            frames[angle] = coords
    if -90 not in frames or len(frames) < 2:
        raise ValueError("The XYZ must contain the -90-degree reference and other frames")
    return torch.tensor(expected_elements, dtype=torch.long), frames


def load_inference_model(checkpoint, device):
    # The official file and the user's best.pt store complete model objects.
    saved = torch.load(checkpoint, map_location=device, weights_only=False)
    model = saved["model"] if isinstance(saved, dict) else saved
    if not isinstance(model, torch.nn.Module):
        raise TypeError(f"Expected a complete LiTEN-FF model in {checkpoint}")
    return model.to(device).eval().requires_grad_(False)


def evaluate_model(model, z, batch, position, edges, with_forces):
    shifts = torch.zeros((edges.shape[1], 3), dtype=position.dtype, device=position.device)
    position = position.detach().requires_grad_(with_forces)
    with torch.set_grad_enabled(with_forces):
        output = model(z=z, pos=position, batch=batch, edge_index=edges, n_graph=1, shift=shifts)
        if with_forces:
            force = -torch.autograd.grad(output.sum(), position)[0]
            if not torch.isfinite(force).all():
                raise ValueError("Non-finite LiTEN-FF force")
    energy = output.item()
    if not math.isfinite(energy):
        raise ValueError("Non-finite LiTEN-FF energy")
    return (energy, force.detach().cpu().numpy()) if with_forces else energy


def score_scan(checkpoint, atomic_numbers, frames, device, with_forces=False):
    model = load_inference_model(checkpoint, device)
    dtype = next(model.parameters()).dtype
    z = atomic_numbers.to(device)
    batch = torch.zeros(z.numel(), dtype=torch.long, device=device)
    cutoff = float(model.cutoff)
    if cutoff <= 0 or not math.isfinite(cutoff):
        raise ValueError(f"Invalid model cutoff in {checkpoint}")
    predictions = {}
    for angle, coords in frames.items():
        # Reproduce the nonperiodic graph used by the QCell adapter.
        edge_index = (torch.cdist(coords, coords) < cutoff).nonzero().T.contiguous().to(device)
        position = coords.to(device=device, dtype=dtype)
        predictions[angle] = evaluate_model(model, z, batch, position, edge_index, with_forces)
    return predictions


def main():
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=here.parent)
    parser.add_argument("--xyz", type=Path, default=here / "asn_bglcna_pilot.xyz")
    parser.add_argument("--finetuned", type=Path,
                        default=here / "qcell_pair_relative" / "best.pt")
    parser.add_argument("--output", type=Path, default=here / "asn_bglcna_pilot_energies.csv")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    sys.path.insert(0, str(args.repo.resolve()))
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in the current environment")
    device = torch.device(args.device)
    z, frames = read_scan(args.xyz)

    original = score_scan(args.repo / "checkpoints" / "LiTEN_SPICE.model", z, frames, device)
    adapted = score_scan(args.finetuned, z, frames, device)

    print("Relative energies (kcal/mol; each model uses its own -90 deg reference)")
    print(f"{'Angle (deg)':>12} {'Original':>14} {'Fine-tuned':>14}")
    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["angle_deg", "original_relative_kcal_mol", "finetuned_relative_kcal_mol",
                         "original_raw_hartree", "finetuned_raw_hartree"])
        for angle in sorted(frames):
            original_delta = (original[angle] - original[-90]) * HARTREE_TO_KCAL_MOL
            adapted_delta = (adapted[angle] - adapted[-90]) * HARTREE_TO_KCAL_MOL
            writer.writerow([angle, original_delta, adapted_delta, original[angle], adapted[angle]])
            print(f"{angle:12d} {original_delta:14.4f} {adapted_delta:14.4f}")
    print(f"Saved {args.output.resolve()}")


if __name__ == "__main__":
    main()
