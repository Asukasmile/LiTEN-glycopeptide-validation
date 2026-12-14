"""Collect frozen benchmark results and compare energies, forces and torques."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation
from scipy.stats import pearsonr, spearmanr

from run_dft_benchmark import BASE, OUTPUT, TEST, completed, now, put_json, put_table, sha, verified_manifest, xyz_read
from run_md import dihedral
from score_asn_bglcna_pilot import HARTREE_TO_KCAL_MOL


METHODS = ("pretrained", "qcell_finetuned")
AXES = {"phi": "linkage_phi", "chi1": "asn_chi1", "chi2": "asn_chi2"}
F = ["fx_kcal_mol_A", "fy_kcal_mol_A", "fz_kcal_mol_A"]
STATE_NAMES = [f"φ{phi} / {chi1} / χ₂{chi2}" for phi in ("−", "+")
               for chi1 in ("g−", "trans") for chi2 in ("−", "+")]
HIST = TEST / "asn_bglcna_followup" / "parallel_conformer_screen"


def wrap_radians(value):
    return (value + np.pi) % (2 * np.pi) - np.pi


def torsion_definitions(out):
    from openmm.app import CharmmPsfFile

    top = CharmmPsfFile(str(BASE / "system/solute.psf")).topology
    graph = {a.index: set() for a in top.atoms()}
    for a, b in top.bonds():
        graph[a.index].add(b.index)
        graph[b.index].add(a.index)
    build = json.loads((BASE / "system/build.json").read_text())
    asn = {a.name: a.index for a in next(top.residues()).atoms()}
    indices = dict(phi=build["phi_atom_indices"], chi1=[asn[k] for k in ("N", "CA", "CB", "CG")],
                   chi2=[asn[k] for k in ("CA", "CB", "CG", "OD1")])
    labels = pd.read_csv(out / "atom_order.csv").sort_values("index_zero_based")
    names = (labels.residue_name + "_" + labels.atom_name).tolist()
    definitions = {}
    for target, atoms in indices.items():
        first, b, c, fourth = atoms
        rotating, queue = {c}, [c]
        while queue:
            i = queue.pop()
            for j in graph[i] - rotating:
                if (i, j) != (c, b):
                    rotating.add(j)
                    queue.append(j)
        if first in rotating or b in rotating or fourth not in rotating:
            raise ValueError(f"Cutting the central {target} bond failed to separate the torsion")
        subset = sorted(rotating)
        definitions[target] = dict(dihedral_indices_zero_based=atoms, dihedral_atoms=[names[i] for i in atoms],
                                   rotation_axis_indices_zero_based=[b, c], rotating_indices_zero_based=subset,
                                   rotating_atoms=[names[i] for i in subset])
    return definitions


def torsion_displacement(xyz, definition, angle):
    _, b, c, _ = definition["dihedral_indices_zero_based"]
    rotate = definition["rotating_indices_zero_based"]
    axis = xyz[c] - xyz[b]
    axis /= np.linalg.norm(axis)
    displaced = xyz.copy()
    displaced[rotate] = Rotation.from_rotvec(angle * axis).apply(xyz[rotate] - xyz[b]) + xyz[b]
    return displaced, axis


def torsion_gradient(xyz, definition):
    h = 1.e-5
    plus, axis = torsion_displacement(xyz, definition, h)
    minus, _ = torsion_displacement(xyz, definition, -h)
    atoms = definition["dihedral_indices_zero_based"]
    slope = wrap_radians(np.deg2rad(dihedral(plus, atoms) - dihedral(minus, atoms))) / (2 * h)
    if not np.isclose(abs(slope), 1., atol=1.e-7):
        raise ValueError(f"Rotation changes a different angle: {slope}")
    rotate = definition["rotating_indices_zero_based"]
    b = atoms[1]
    derivative = np.zeros_like(xyz)
    derivative[rotate] = np.cross(axis, xyz[rotate] - xyz[b]) / np.sign(slope)
    if not np.allclose(derivative, (plus-minus) / (2*h*slope), atol=2.e-8):
        raise ValueError("Analytic torsion displacement disagrees with finite differences")
    return derivative


def validate_torque(out):
    from dftd3.interface import DispersionModel, RationalDampingParam
    from pyscf.lib import param
    from score_asn_bglcna_pilot import ATOMIC_NUMBERS

    manifest = verified_manifest(out)
    definitions = torsion_definitions(out)
    rows = []
    for name in ("A01", "BR15"):
        elements, xyz = xyz_read(out / manifest.loc[name, "xyz_file"])
        numbers = np.array([ATOMIC_NUMBERS[z] for z in elements])
        damping = RationalDampingParam(method="pbe0", atm=False)

        def dispersion(x, gradient=False):
            return DispersionModel(numbers, x / param.BOHR).get_dispersion(damping, grad=gradient)

        force = -dispersion(xyz, True)["gradient"] * HARTREE_TO_KCAL_MOL / param.BOHR
        for target, definition in definitions.items():
            displacement = torsion_gradient(xyz, definition)
            h = 1.e-5
            plus, _ = torsion_displacement(xyz, definition, h)
            minus, _ = torsion_displacement(xyz, definition, -h)
            atoms = definition["dihedral_indices_zero_based"]
            angle = wrap_radians(np.deg2rad(dihedral(plus, atoms) - dihedral(minus, atoms)))
            numerical = -float(dispersion(plus)["energy"] - dispersion(minus)["energy"]) * HARTREE_TO_KCAL_MOL / angle
            analytical = float(np.sum(force * displacement))
            if abs(analytical - numerical) > 1.e-5:
                raise ValueError(f"D3(BJ) energy/force torque validation failed for {name} {target}")
            rows.append(dict(conformer_id=name, target=target, step_rad=h, analytic_kcal_mol_rad=analytical,
                             finite_difference_kcal_mol_rad=numerical,
                             residual_kcal_mol_rad=analytical-numerical))
    put_table(out / "torsion_fd_validation.csv", rows)
    put_json(out / "torsion_definitions.json", dict(convention="tau = -dE/dtheta = sum(F dot dx/dtheta)",
                                                   angle="signed trajectory dihedral; fixed central bond",
                                                   targets=definitions))


def collect(out, frame):
    energies, force_rows = [], []
    order = pd.read_csv(out / "atom_order.csv").sort_values("index_zero_based")
    expected = order.element.tolist()
    for name, row in frame.iterrows():
        if not completed(out, name, row):
            continue
        path = out / "dft" / name
        energy = json.loads((path / "result.json").read_text())
        symbols, xyz = xyz_read(out / row.xyz_file)
        with np.load(path / "forces.npz", allow_pickle=False) as arrays:
            if (arrays["elements"].tolist() != expected or symbols != expected
                    or not np.array_equal(xyz, arrays["coordinates_A"])):
                raise ValueError(f"DFT input identities disagree with frozen frame {name}")
            arrays = {k: arrays[k].copy() for k in ("total", "pbe0", "d3bj")}
        if not np.allclose(arrays["total"], arrays["pbe0"] + arrays["d3bj"], atol=1.e-10, rtol=0):
            raise ValueError(f"Invalid D3(BJ) force sum for {name}")
        energies.append(energy)
        force_rows.extend(dict(conformer_id=name, index_zero_based=i, element=s,
                               **{col: val for label, values in arrays.items()
                                  for col, val in zip(F if label == "total" else [f"{label}_{c}" for c in F], values[i])})
                          for i, s in enumerate(symbols))
    if not energies:
        e = pd.DataFrame(columns=["conformer_id", "energy_kcal_mol"])
        f = pd.DataFrame(columns=["conformer_id", "index_zero_based", "element", *F])
        put_table(out / "dft_energies.csv", e)
        put_table(out / "dft_forces.csv", f)
        return e, f
    e, f = pd.DataFrame(energies), pd.DataFrame(force_rows)
    put_table(out / "dft_energies.csv", e)
    put_table(out / "dft_forces.csv", f)
    return e, f


def score_energy(reference, predictions):
    delta = predictions - reference
    paired = len(delta) >= 2 and np.ptp(reference) > 0 and np.ptp(predictions) > 0
    return dict(n_conformers=len(delta), relative_energy_mae_kcal_mol=np.mean(abs(delta)),
                relative_energy_rmse_kcal_mol=np.sqrt(np.mean(delta**2)),
                pearson_r=float(pearsonr(reference, predictions).statistic) if paired else None,
                spearman_rho=float(spearmanr(reference, predictions).statistic) if paired else None,
                max_absolute_error_kcal_mol=np.max(abs(delta)),
                centered_energy_mae_kcal_mol=np.mean(abs(delta - delta.mean())))


def score_force(a, b):
    difference = b - a
    na, nb = np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1)
    ok = (na > 1.e-8) & (nb > 1.e-8)
    cosine = np.clip(np.sum(a[ok]*b[ok], axis=1)/(na[ok]*nb[ok]), -1., 1.)
    return dict(n_atom_samples=len(a), n_nonzero_vector_pairs=int(ok.sum()),
                force_component_mae_kcal_mol_A=np.mean(abs(difference)),
                force_component_rmse_kcal_mol_A=np.sqrt(np.mean(difference**2)),
                per_atom_force_vector_mae_kcal_mol_A=np.linalg.norm(difference, axis=1).mean(),
                direction_cosine_mean=np.mean(cosine) if ok.any() else None)


def load_predictions(out, frame):
    settings = json.loads((out / "model_inference_config.json").read_text())
    for filename, key in (("model_predictions.csv", "energies_sha256"), ("model_forces.csv", "forces_sha256")):
        if sha(out / filename) != settings[key]:
            raise ValueError(f"Model output audit failed: {filename}")
    me, mf = (pd.read_csv(out / f) for f in ("model_predictions.csv", "model_forces.csv"))
    if len(me) != 84 or len(mf) != 84*77 or me.duplicated(["method", "conformer_id"]).any():
        raise ValueError("Wrong cardinality in model predictions")
    manifest_sha = me.conformer_id.map(frame.xyz_sha256)
    if not me.xyz_sha256.eq(manifest_sha).all():
        raise ValueError("Model geometry checksums disagree with the manifest")
    return me, mf


def evaluate_A(out, frame, e, f, me, mf, definitions):
    a = frame.loc[frame.dataset.eq("A")].copy()
    if not set(a.index).issubset(e.conformer_id):
        return None
    e_ref = e.set_index("conformer_id").loc[a.index, "energy_kcal_mol"]
    reference = e_ref.idxmin()
    a["dft_relative_kcal_mol"] = e_ref - e_ref[reference]
    labels = pd.read_csv(out / "atom_order.csv").set_index("index_zero_based")
    linkage = set().union(*(d["dihedral_indices_zero_based"] for d in definitions.values()))
    groups = {"all": labels.index, "glycan": labels.index[labels.residue_index.eq(3)],
              "peptide": labels.index[labels.residue_index.lt(3)], "linkage": sorted(linkage)}
    put_table(out / "force_regions.csv", [
        dict(region=g, index_zero_based=i, **labels.loc[i].to_dict()) for g, indices in groups.items() for i in indices])
    reference_forces = f.set_index(["conformer_id", "index_zero_based"], verify_integrity=True)
    scoped = [("overall", "all", a.index)] + [
        ("joint_state", STATE_NAMES[int(state)], ids.index) for state, ids in a.groupby("state_code")] + [
        ("phi_region", region, ids.index) for region, ids in a.groupby("phi_region")]
    energy_rows, force_rows, per_atom = [], [], []
    for method in METHODS:
        p = me.loc[me.method.eq(method)].set_index("conformer_id").loc[a.index, "energy_kcal_mol"]
        a[f"{method}_relative_kcal_mol"] = p - p[reference]
        a[f"{method}_signed_error_kcal_mol"] = (p-p[reference]) - a.dft_relative_kcal_mol
        model_forces = mf.loc[mf.method.eq(method)].set_index(["conformer_id", "index_zero_based"], verify_integrity=True)
        for scope, name, conformers in scoped:
            x, y = a.loc[conformers, ["dft_relative_kcal_mol", f"{method}_relative_kcal_mol"]].to_numpy().T
            energy_rows.append(dict(method=method, scope=scope, group=name, reference_conformer=reference,
                                    **score_energy(x, y)))
            for region, index in groups.items():
                keys = pd.MultiIndex.from_product([conformers, index], names=reference_forces.index.names)
                q, model = reference_forces.loc[keys], model_forces.loc[keys]
                if not q.element.eq(model.element).all():
                    raise ValueError("Force comparison atom orders differ")
                x, y = q[F].to_numpy(), model[F].to_numpy()
                force_rows.append(dict(method=method, scope=scope, group=name, region=region,
                                       n_conformers=len(conformers), **score_force(x, y)))
                if scope == "overall" and region == "all":
                    detail = q[["element"]].reset_index()
                    detail["method"] = method
                    detail["dataset"] = "A"
                    detail["ring_or_peptide"] = np.where(detail.index_zero_based.isin(groups["glycan"]), "glycan", "peptide")
                    detail["linkage_atom"] = detail.index_zero_based.isin(groups["linkage"])
                    detail[[f"dft_{c}" for c in F]] = x
                    detail[[f"model_{c}" for c in F]] = y
                    detail["vector_error_kcal_mol_A"] = np.linalg.norm(y-x, axis=1)
                    norms = np.linalg.norm(x, axis=1) * np.linalg.norm(y, axis=1)
                    detail["direction_cosine"] = np.clip(np.divide(np.sum(x*y, axis=1), norms,
                                                          where=norms > 1.e-16, out=np.full(len(x), np.nan)), -1, 1)
                    per_atom.append(detail)
    a["joint_state"] = a.state_code.map(dict(enumerate(STATE_NAMES)))
    et, ft = pd.DataFrame(energy_rows), pd.DataFrame(force_rows)
    put_table(out / "energy_metrics.csv", et)
    put_table(out / "force_metrics.csv", ft)
    keyed = ["method", "scope", "group", "n_conformers"]
    put_table(out / "state_resolved_metrics.csv", et.loc[et.scope.ne("overall")].merge(
        ft.loc[ft.scope.ne("overall")], on=keyed, validate="one_to_many"))
    put_table(out / "individual_conformer_energy_errors.csv", a.reset_index())
    put_table(out / "individual_atomic_force_errors.csv", pd.concat(per_atom, ignore_index=True))
    return et, ft, reference


def evaluate_B(out, frame, e, f, me, mf, definitions):
    pairs = pd.read_csv(out / "benchmark_pairs.csv")
    have = set(e.conformer_id)
    ref = e.set_index("conformer_id").energy_kcal_mol
    estimate = me.set_index(["method", "conformer_id"]).energy_kcal_mol
    references = f.set_index(["conformer_id", "index_zero_based"])
    predictions = mf.set_index(["method", "conformer_id", "index_zero_based"], verify_integrity=True).sort_index()
    rows, torque = [], []
    for pair in pairs.to_dict("records"):
        a, b = pair["conformer_A"], pair["conformer_B"]
        target = pair["target"]
        strict = pair["matching_tier"] == "strict"
        same_hbond = pair["hbond_identity_changes"] == 0
        available = a in have and b in have
        gaps = dict(dft=ref[b]-ref[a] if available else None,
                    **{m: estimate[m, b]-estimate[m, a] for m in METHODS})
        record = dict(**pair, dft_pair_complete=available, strict=strict, same_hbond=same_hbond)
        for m, gap in gaps.items():
            record[f"{m}_gap_kcal_mol"] = gap
            if m != "dft":
                record[f"{m}_signed_error_kcal_mol"] = gap-gaps["dft"] if available else None
                record[f"{m}_absolute_error_kcal_mol"] = abs(gap-gaps["dft"]) if available else None
                record[f"{m}_ordering_correct"] = (np.sign(gap) == np.sign(gaps["dft"])
                                                     if available and abs(gaps["dft"]) > 1.e-6 else None)
        record["fine_tuning_improvement_kcal_mol"] = (record["pretrained_absolute_error_kcal_mol"]
                                                      - record["qcell_finetuned_absolute_error_kcal_mol"]) if available else None
        rows.append(record)
        for endpoint, name in (("A", a), ("B", b)):
            symbols, xyz = xyz_read(out / frame.loc[name, "xyz_file"])
            gradient = torsion_gradient(xyz, definitions[target])
            q = references.loc[name].sort_index() if name in have else None
            for m in METHODS:
                estimate_forces = predictions.loc[(m, name)].sort_index()
                if estimate_forces.element.tolist() != symbols or (q is not None and q.element.tolist() != symbols):
                    raise ValueError("Torque comparison atom orders differ")
                value = float(np.sum(estimate_forces[F].to_numpy() * gradient))
                dft = float(np.sum(q[F].to_numpy()*gradient)) if q is not None else None
                torque.append(dict(pair_id=pair["pair_id"], target=target, endpoint=endpoint, conformer_id=name,
                                   strict=strict, same_hbond=same_hbond, pair_complete=available, method=m,
                                   dft_torque_kcal_mol_rad=dft, model_torque_kcal_mol_rad=value,
                                   signed_error_kcal_mol_rad=value-dft if dft is not None else None))
    pair_table, torque_table = pd.DataFrame(rows), pd.DataFrame(torque)
    put_table(out / "pair_energy_gaps.csv", pair_table)
    put_table(out / "torsional_torques.csv", torque_table)
    pair_metrics, torque_metrics = [], []
    for subset, mask in (("all_9", pairs.index.notna()), ("strict_8", pair_table.strict),
                         ("same_hbond_7", pair_table.same_hbond)):
        selected = pair_table.loc[mask]
        for target in ("all", *AXES):
            group = selected if target == "all" else selected.loc[selected.target.eq(target)]
            if group.empty:
                continue
            eligible = group.loc[group.dft_pair_complete]
            for m in METHODS:
                error = eligible[f"{m}_signed_error_kcal_mol"].to_numpy(dtype=float)
                ordering = eligible[f"{m}_ordering_correct"].dropna()
                pair_metrics.append(dict(subset=subset, target=target, method=m, n_pairs_expected=len(group),
                                         n_pairs_completed=len(eligible), n_ordering_evaluated=len(ordering),
                                         n_ordering_correct=int(ordering.sum()), ordering_accuracy=ordering.mean() if len(ordering) else None,
                                         gap_mae_kcal_mol=np.mean(abs(error)) if len(error) else None,
                                         gap_rmse_kcal_mol=np.sqrt(np.mean(error**2)) if len(error) else None))
                atoms = torque_table.loc[torque_table.pair_id.isin(eligible.pair_id) & torque_table.method.eq(m)]
                err = atoms.signed_error_kcal_mol_rad.to_numpy(dtype=float)
                torque_metrics.append(dict(subset=subset, target=target, method=m, n_pairs_expected=len(group),
                                           n_pairs_completed=len(eligible), n_endpoints=len(atoms),
                                           torque_mae_kcal_mol_rad=np.mean(abs(err)) if len(err) else None,
                                           torque_rmse_kcal_mol_rad=np.sqrt(np.mean(err**2)) if len(err) else None))
    pm, tm = pd.DataFrame(pair_metrics), pd.DataFrame(torque_metrics)
    put_table(out / "pair_energy_gap_metrics.csv", pm)
    put_table(out / "torsional_torque_metrics.csv", tm)
    return pair_table, pm, tm


def history(out):
    qcell = json.loads((TEST / "qcell_pair_relative" / "test_group_metrics.json").read_text())
    bank = {
        "phi_negative_basin": [HIST / "water_phi_reference/round1/comparison.csv"],
        "chi1_initial_and_low_energy": [
            *(HIST / f"pair{n}_reference_def2-tzvp/comparison.csv" for n in (1, 2, 3)),
            HIST / "unbiased_20ns/pair6_reference_def2-tzvp_forces/comparison.csv",
            HIST / "low_energy_transfer_round2/comparison.csv",
        ],
        "chi2_water_snapshots": [
            HIST / f"chi2_20ps_reference/pair{n}_reference_def2-tzvp_forces/comparison.csv" for n in (11, 12)
        ],
        "chi2_controlled_backbone": [
            HIST / f"chi2_backbone_scan/pair{n}_reference_def2-tzvp_forces/comparison.csv" for n in (13, 14)
        ],
    }
    records = []
    for group, paths in bank.items():
        for path in paths:
            table = pd.read_csv(path).rename(columns={"dft_gap_kcal_mol": "reference_kcal_mol",
                                                      "model_gap_kcal_mol": "model_kcal_mol"})
            table["model"] = table.model.replace({"pair_relative": "qcell_finetuned"})
            table = table.loc[table.model.isin(METHODS)].copy()
            table["history_group"] = group
            table["source"] = str(path.relative_to(TEST))
            table["ordering_correct"] = np.sign(table.reference_kcal_mol) == np.sign(table.model_kcal_mol)
            records.append(table)
    details = pd.concat(records, ignore_index=True)
    summary = details.groupby(["history_group", "model"], as_index=False).agg(
        n_pairs=("pair", "size"), gap_mae_kcal_mol=("absolute_error_kcal_mol", "mean"),
        n_ordering_correct=("ordering_correct", "sum"))
    put_table(out / "historical_pair_metrics.csv", details)
    put_table(out / "historical_pair_summary.csv", summary)
    return qcell, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--validate-torque", action="store_true")
    args = parser.parse_args()
    out = args.output.resolve()
    if args.validate_torque:
        validate_torque(out)
    frame = verified_manifest(out)
    e, f = collect(out, frame)
    if not (out / "model_inference_config.json").exists():
        print("DFT collection updated; model prediction files are pending", flush=True)
        return
    me, mf = load_predictions(out, frame)
    definitions = torsion_definitions(out)
    a = evaluate_A(out, frame, e, f, me, mf, definitions)
    b = evaluate_B(out, frame, e, f, me, mf, definitions)
    from plot_dft_benchmark import finalize
    qcell, historical = history(out)
    finalize(out, frame, e, a, b, qcell, historical)
    finished = len(e) == len(frame)
    available_figures = sorted(p.name for p in (out / "figures").glob("*") if p.is_file())
    if finished and (a is None or not b[0].dft_pair_complete.all() or len(available_figures) != 30):
        raise ValueError("The complete benchmark is missing one or more analysis outputs")
    put_json(out / "analysis_status.json", dict(
        updated_utc=now(), full_benchmark_complete=finished, dft_conformers_complete=len(e),
        dft_conformers_expected=len(frame), dft_pairs_complete=int(b[0].dft_pair_complete.sum()),
        model_conformers_per_checkpoint=len(frame), figures=available_figures))
    print(f"{now()} analysis updated: DFT {len(e)}/{len(frame)} conformers, "
          f"{int(b[0].dft_pair_complete.sum())}/9 complete pairs, {len(available_figures)} figure files", flush=True)


if __name__ == "__main__":
    main()
