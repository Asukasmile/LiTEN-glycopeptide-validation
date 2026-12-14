"""Summarize frozen-reference predictions without choosing models on those references."""

import json

import numpy as np
import pandas as pd

from evaluate import ROOT, prior, metrics


PREDICTIONS = ROOT / "predictions"
HISTORICAL = ("pretrained", "ef_best", "ef_last", "efd_best")


def csv(path):
    return pd.read_csv(path)


def analysis():
    refs = prior.BENCHMARK
    atom, _, _ = metrics.topology()
    energies = csv(refs / "dft_energies.csv").rename(columns={
        "conformer_id":"record_id", "energy_kcal_mol":"reference_energy"})
    forces = csv(refs / "dft_forces.csv").rename(columns={
        "conformer_id":"record_id", "index_zero_based":"index",
        **{f"{c}_kcal_mol_A":f"ref_{c}" for c in prior.FORCES}})
    manifest = csv(refs / "benchmark_manifest.csv").rename(columns={"conformer_id":"record_id"})
    pairs = csv(refs / "pair_energy_gaps.csv")
    definitions = json.loads((refs / "torsion_definitions.json").read_text())["targets"]
    xyz = {r[0]: r[3] for r in prior.glyco_inputs()}
    torque = csv(refs / "torsional_torques.csv").query("method=='pretrained'").set_index(["pair_id","endpoint"])
    derivatives = {(r.pair_id,end): prior.torsion_gradient(xyz[name],definitions[r.target])
                   for r in pairs.itertuples() for end,name in (("A",r.conformer_A),("B",r.conformer_B))}
    summary, force_bins, force_regions, graph_stats, graph_changes, pair_rows = [], [], [], [], [], []
    statuses = {p.name.removesuffix("_status.json"):json.loads(p.read_text())
                for p in sorted(PREDICTIONS.glob("*_status.json"))}
    old_index = json.loads((prior.OUT / "checkpoints.json").read_text())["models"]
    for run in (*HISTORICAL, *statuses):
        current = statuses.get(run)
        if current:
            epoch = current["epoch"]
            checkpoint = current["checkpoint"]
        else:
            epoch = old_index[run]["epoch"]
            checkpoint = old_index[run]["file"]
        row_info = dict(run=run,epoch=epoch,checkpoint=checkpoint)
        for graph in ("A","B") if run.startswith("graph_") else ("A",):
            blocks = {}
            for domain in current["domains"] if current else ("glyco","qcell","spice","spice_supplement","spice_peptide"):
                if current:
                    prefix = PREDICTIONS / f"{run}_{domain}_{graph}"
                    e = csv(prefix.with_suffix(".energy.csv"))
                    f = csv(prefix.with_suffix(".force.csv"))
                else:
                    e = csv(prior.OUT / f"{domain}_{run}_energies.csv")
                    f = csv(prior.OUT / f"{domain}_{run}_forces.csv")
                if domain != "glyco":
                    blocks[domain] = (e,f)
                    continue
                e = (e.drop(columns="reference_energy").merge(energies[["record_id","reference_energy"]],
                     on="record_id",validate="one_to_one").merge(manifest[["record_id","dataset"]],on="record_id"))
                f = (f.merge(forces[["record_id","index",*metrics.REF]],on=["record_id","index"],validate="one_to_one")
                       .merge(atom,on="index",validate="many_to_one")
                       .merge(manifest[["record_id","dataset"]],on="record_id"))
                ea=e.set_index("record_id").predicted_energy
                fa=f.set_index(["record_id","index"]).sort_index()
                rows=[]
                for pair in pairs.itertuples():
                    error=ea[pair.conformer_B]-ea[pair.conformer_A]-pair.dft_gap_kcal_mol
                    for end,name in (("A",pair.conformer_A),("B",pair.conformer_B)):
                        value=float((fa.loc[name,prior.FORCES].to_numpy()*derivatives[pair.pair_id,end]).sum())
                        target=torque.loc[(pair.pair_id,end),"dft_torque_kcal_mol_rad"]
                        rows.append(dict(**row_info,graph=graph,pair=pair.pair_id,target=pair.target,endpoint=end,
                                         gap_error=error,torque_error=value-target,predicted_torque=value,reference_torque=target))
                pair_rows.extend(rows)
                pe=pd.DataFrame(rows)
                for dataset in ("A","all"):
                    local_f=f if dataset=="all" else f.query("dataset=='A'")
                    local_e=e if dataset=="all" else e.query("dataset=='A'")
                    label=f"glyco_{dataset}"
                    summary.append(dict(**row_info,graph=graph,domain=label,
                                        **energy_force(local_e,local_f,"A"),
                                        gap_mae=pe.gap_error.abs().mean(),torque_mae=pe.torque_error.abs().mean()))
                    force_bins.extend(dict(**row_info,graph=graph,domain=label,**r) for r in metrics.force_bins(local_f))
                    for feature in ("element","region","linkage","residue_name","local_environment","atom"):
                        for tag, sub in local_f.groupby(feature):
                            force_regions.append(dict(**row_info,graph=graph,domain=label,feature=feature,category=tag,
                                                      **metrics.force_metrics(sub)))
            if set(("spice","spice_supplement","spice_peptide")).issubset(blocks):
                blocks["spice_combined"]=tuple(pd.concat([blocks[s][i] for s in ("spice","spice_supplement","spice_peptide")],
                                                          ignore_index=True) for i in range(2))
            for domain,(e,f) in blocks.items():
                summary.append(dict(**row_info,graph=graph,domain=domain,**energy_force(e,f,domain)))
                force_bins.extend(dict(**row_info,graph=graph,domain=domain,**r) for r in metrics.force_bins(f))
        if run.startswith("graph_"):
            edge = {g:csv(PREDICTIONS/f"{run}_glyco_{g}.edges.csv") for g in ("A","B")}
            for name in xyz:
                by_graph = {g: set(map(tuple, df.loc[df.record_id==name,["source","target"]].to_numpy()))
                            for g,df in edge.items()}
                removed, extra = by_graph["A"]-by_graph["B"], by_graph["B"]-by_graph["A"]
                n_atoms=len(xyz[name])
                def degree(edges,axis):
                    return np.bincount(np.fromiter((e[axis] for e in edges),dtype=np.int64),minlength=n_atoms)
                target_a,target_b=degree(by_graph["A"],1),degree(by_graph["B"],1)
                source_a,source_b=degree(by_graph["A"],0),degree(by_graph["B"],0)
                omitted,additional=degree(removed,1),degree(extra,1)
                for i in range(n_atoms):
                    graph_stats.append(dict(run=run,record_id=name,index=i,
                        degree_A_target=target_a[i],degree_B_target=target_b[i],
                        degree_A_aggregated=source_a[i],degree_B_aggregated=source_b[i],
                        omitted_target=omitted[i],extra_target=additional[i],
                        self_edge_A=(i,i) in by_graph["A"],self_edge_B=(i,i) in by_graph["B"],
                        local_environment=atom.loc[i,"local_environment"],atom=atom.loc[i,"atom"]))
            e = {g:csv(PREDICTIONS/f"{run}_glyco_{g}.energy.csv").set_index("record_id") for g in ("A","B")}
            f = {g:csv(PREDICTIONS/f"{run}_glyco_{g}.force.csv").set_index(["record_id","index"]) for g in ("A","B")}
            for name in xyz:
                graph_changes.append(dict(run=run,record_id=name,
                    energy_B_minus_A=e["B"].loc[name,"predicted_energy"]-e["A"].loc[name,"predicted_energy"],
                    force_B_vs_A_mae=float(abs(f["B"].loc[name,prior.FORCES]-f["A"].loc[name,prior.FORCES]).to_numpy().mean())))
    for filename, rows in (("epoch_metrics",summary),("force_bin_metrics",force_bins),("region_metrics",force_regions),
                           ("neighbor_graph_metrics",graph_stats),("neighbor_graph_changes",graph_changes),
                           ("pair_and_torque_metrics",pair_rows)):
        if rows:
            prior.save_csv(rows,ROOT/f"{filename}.csv")
    for suffix in ("performance","sensitivity"):
        parts=[csv(p) for p in sorted(PREDICTIONS.glob(f"graph_*_{suffix}.csv"))]
        if parts:
            prior.save_csv(pd.concat(parts,ignore_index=True),ROOT/f"neighbor_{suffix}.csv")
    prior.save_json(dict(available_checkpoints=old_index,evaluations=statuses,
                         selection_policy="QCell validation centered E MAE + 10 × F MAE"),ROOT/"checkpoint_manifest.json")
    scores=pd.DataFrame(summary)
    history_path=ROOT/"training/metrics.jsonl"
    if history_path.is_file():
        history=pd.read_json(history_path,lines=True)
        picked=int(history.loc[history.val.map(lambda v:v["selection_score"]).idxmin(),"epoch"])
        included=(*HISTORICAL,f"fdelta_epoch_{picked:02d}","fdelta_epoch_05")
        prior.save_csv(scores[scores.run.isin(included)|scores.run.str.startswith("graph_")],ROOT/"model_comparison.csv")
        prior.save_json(dict(selected_epoch=picked,selection_source="QCell validation only",completed_epochs=len(history)),
                        ROOT/"selection.json")


def energy_force(e,f,domain):
    return {**{f"energy_{k}":v for k,v in metrics.energy_metrics(e,domain).items()},
            **{f"force_{k}":v for k,v in metrics.force_metrics(f).items()}}


if __name__ == "__main__":
    analysis()
