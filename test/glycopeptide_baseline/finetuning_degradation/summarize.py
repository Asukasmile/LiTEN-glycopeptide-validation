"""Compare checkpoint errors using the same frozen references and force conventions."""

import itertools
import json

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr, rankdata

from audit_data import summary
from infer import BASE, BENCHMARK, OUT, TEST, FORCES, glyco_inputs, save_csv, sha, torsion_gradient


PRIMARY = ("pretrained","ef_best","efd_best")
RUNS = ("pretrained","ef_best","ef_last","efd_best")
REF = ["ref_"+c for c in FORCES]
FORCE_QUANTILES = [0,.50,.90,.95,.99,1]
FORCE_BIN_NAMES = ("P0–P50","P50–P90","P90–P95","P95–P99","P99–P100")


def completed(domain, run):
    p=OUT/f"{domain}_{run}.json"
    if not p.is_file():
        return False
    report=json.loads(p.read_text())
    if any(sha(OUT/name)!=h for name,h in report["files"].items()):
        raise ValueError(f"Invalid checkpoint prediction checksum for {domain}/{run}")
    return True


def measures(error):
    v=np.asarray(error)
    return dict(mae=float(np.abs(v).mean()),rmse=float(np.sqrt(np.mean(v*v))),max_abs=float(np.abs(v).max()))


def rms_force(x):
    return np.sqrt(np.mean(np.square(x)))


def force_metrics(frame):
    x,y=(frame[k].to_numpy() for k in (REF,FORCES))
    xn,yn=np.linalg.norm(x,axis=1),np.linalg.norm(y,axis=1)
    good=(xn>1e-8)&(yn>1e-8)
    dot=(x*y).sum()
    return dict(n_atoms=len(x),**measures(y-x),regression_slope=float(dot/np.square(x).sum()),
                regression_slope_with_intercept=float(((x-x.mean())*(y-y.mean())).sum()/np.square(x-x.mean()).sum()),
                force_rms_reference=float(rms_force(x)),force_rms_prediction=float(rms_force(y)),
                vector_mae=float(np.linalg.norm(y-x,axis=1).mean()),
                mean_magnitude_ratio=float(np.sum(yn)/np.sum(xn)),
                mean_cosine=float(np.mean(np.clip(np.sum(x[good]*y[good],axis=1)/(xn[good]*yn[good]),-1,1))))


def force_bins(frame):
    magnitude=np.linalg.norm(frame[REF],axis=1)
    bounds=np.quantile(magnitude,FORCE_QUANTILES)
    groups=np.searchsorted(bounds[1:-1],magnitude,side="right")
    for i,name in enumerate(FORCE_BIN_NAMES):
        rows=frame.loc[groups==i]
        if not rows.empty:
            yield dict(bin=name,lower=bounds[i],upper=bounds[i+1],**force_metrics(rows))


def energy_metrics(frame, split):
    r=frame.reference_energy.to_numpy()
    y=frame.predicted_energy.to_numpy()
    if split=="A":
        i=int(np.argmin(r))
        dr,dy=r-r[i],y-y[i]
        delta=dy-dr
        return dict(n=len(r),reference_id=frame.iloc[i].record_id,**measures(delta),
                    pearson=float(pearsonr(r,y).statistic),spearman=float(spearmanr(r,y).statistic),
                    centered_mae=float(np.mean(abs(delta-delta.mean()))),
                    centered_rmse=float(np.sqrt(np.mean((delta-delta.mean())**2))))
    z=frame.assign(error=y-r)
    error=z.error-z.groupby("group").error.transform("mean")
    weights=z.groupby("group",sort=False).size()
    repeated=weights[weights>1]
    informative=error[z.group.isin(repeated.index)]
    return dict(n=len(r),n_molecules=len(weights),centered_mae=float(np.mean(abs(error))),
                centered_rmse=float(np.sqrt(np.mean(error**2))),
                n_multiconformer_records=int(repeated.sum()),n_multiconformer_molecules=len(repeated),
                centered_mae_multiconformer=float(abs(informative).mean()),
                group_mean_centered_mae=float(abs(error).groupby(z.group).mean().mean()),
                median_energy_offset=float(z.groupby("group").error.mean().median()))


def topology():
    lines=(BASE/"system/solute.psf").read_text().splitlines()
    def section(label,width):
        start=next(i for i,line in enumerate(lines) if label in line)
        n=int(lines[start].split()[0])
        values=[]
        for row in lines[start+1:]:
            if len(values)==width*n:
                break
            values.extend(int(k)-1 for k in row.split())
        return np.array(values).reshape(n,width)

    labels=pd.read_csv(BENCHMARK/"atom_order.csv").rename(columns={"index_zero_based":"index"})
    labels["atom"]=labels.residue_name+":"+labels.atom_name
    labels["region"]=np.where(labels.residue_index>=3,"glycan","peptide")
    link=pd.read_csv(BENCHMARK/"force_regions.csv")
    link_ids=set(link.loc[link.region=="linkage","index_zero_based"])
    labels["linkage"]=np.where(labels["index"].isin(link_ids),"linkage","other")
    adj=[[] for i in range(len(labels))]
    bonds=section("!NBOND",2)
    for a,b in bonds:
        adj[a].append(b); adj[b].append(a)
    labels["local_environment"]=[
        z+"-"+",".join(sorted(labels.loc[i,"element"] for i in ns)) for z,ns in zip(labels.element,adj)]
    return labels,bonds,section("!NTHETA",3)


def geometry(xyz,bonds,angles):
    all_ids=list(xyz)
    x=np.stack([xyz[key] for key in all_ids])
    r=np.linalg.norm(x[:,bonds[:,0]]-x[:,bonds[:,1]],axis=-1)
    a,b,c=angles.T
    u,v=x[:,a]-x[:,b],x[:,c]-x[:,b]
    ang=np.degrees(np.arccos(np.clip((u*v).sum(2)/(np.linalg.norm(u,axis=-1)*np.linalg.norm(v,axis=-1)),-1,1)))
    r=r-np.median(r,axis=0)
    ang=ang-np.median(ang,axis=0)
    rows=[]
    for i,key in enumerate(all_ids):
        for j in range(x.shape[1]):
            these_bonds=(bonds==j).any(axis=1)
            these_angles=b==j
            rows.append(dict(record_id=key,index=j,bond_deviation=float(rms_force(r[i,these_bonds])),
                             angle_deviation=float(rms_force(ang[i,these_angles])) if these_angles.any() else None))
    return pd.DataFrame(rows)


def geometry_metrics(forces, geom):
    frame=forces.merge(geom,on=["record_id","index"],validate="many_to_one")
    frame["err_vector"]=np.linalg.norm(frame[FORCES]-frame[REF].to_numpy(),axis=1)
    frame["ref_norm"]=np.linalg.norm(frame[REF],axis=1)
    rows=[]
    for run,z in frame.groupby("run"):
        for group,r in [("all_heavy",z[z.element!="H"]),
                        *[(name,z[z.atom==name]) for name in ("ASN:CG","ASN:ND2")]]:
            for what in ("bond_deviation","angle_deviation"):
                a=r.dropna(subset=[what])
                x,y,v=(a[k].to_numpy() for k in (what,"err_vector","ref_norm"))
                if len(x)<3:
                    continue
                ranks=np.stack([rankdata(q) for q in (x,y,v)])
                xy,xv,yv=np.corrcoef(ranks)[[0,0,1],[1,2,2]]
                p=(xy-xv*yv)/np.sqrt((1-xv*xv)*(1-yv*yv))
                low,high=np.quantile(x,[.25,.75])
                rows.append(dict(run=run,group=group,metric=what,n=len(x),spearman=float(xy),
                                 partial_rank_controlling_force_norm=float(p),q1_vector_mae=float(y[x<=low].mean()),
                                 q4_vector_mae=float(y[x>=high].mean())))
    return pd.DataFrame(rows)


def metrics_job():
    labels,bonds,angles=topology()
    xyz={row[0]:row[3] for row in glyco_inputs()}
    settings=json.loads((OUT/"checkpoints.json").read_text())["settings"]
    radius,cap=settings["cutoff_A"],settings["checkpoint_neighbor_cap"]
    graph_rows=[]
    for name,pos in xyz.items():
        degree=(np.linalg.norm(pos[:,None]-pos[None,:],axis=-1)<radius).sum(axis=1)
        graph_rows.append(dict(record_id=name,n_atoms=len(pos),directed_edges=int(degree.sum()),
                               max_neighbors_with_self=int(degree.max()),
                               atoms_above_checkpoint_fallback_cap=int((degree>cap).sum())))
    save_csv(graph_rows,OUT/"glyco_neighbor_graph_audit.csv")
    er=pd.read_csv(BENCHMARK/"dft_energies.csv").rename(columns={"conformer_id":"record_id","energy_kcal_mol":"reference_energy"})
    fr=pd.read_csv(BENCHMARK/"dft_forces.csv").rename(columns={"conformer_id":"record_id","index_zero_based":"index",
        **{f"{c}_kcal_mol_A":"ref_"+c for c in FORCES}})
    manifest=pd.read_csv(BENCHMARK/"benchmark_manifest.csv").rename(columns={"conformer_id":"record_id"})
    e_list,f_list=[],[]
    for run in RUNS:
        if not completed("glyco",run):
            continue
        e=pd.read_csv(OUT/f"glyco_{run}_energies.csv").drop(columns=["reference_energy"])
        e=e.merge(er[["record_id","reference_energy"]],on="record_id",validate="one_to_one")
        f=pd.read_csv(OUT/f"glyco_{run}_forces.csv").merge(
            fr[["record_id","index","element",*REF]],on=["record_id","index"],validate="one_to_one")
        f=f.merge(labels,on=["index","element"],validate="many_to_one")
        e_list.append(e.merge(manifest[["record_id","dataset","phi_region","replica"]],on="record_id",validate="one_to_one"))
        f_list.append(f.merge(manifest[["record_id","dataset","phi_region","replica"]],on="record_id",validate="many_to_one"))
    e=pd.concat(e_list,ignore_index=True)
    f=pd.concat(f_list,ignore_index=True)
    save_csv(e,OUT/"glyco_energy_comparison.csv")
    save_csv(f,OUT/"glyco_force_comparison.csv")
    outputs={k:[] for k in ["summary","bins","region","gap","torque","calibration","domain","domain_bins"]}
    fit=pd.read_csv(BENCHMARK/"pair_energy_gaps.csv")
    torque_ref=pd.read_csv(BENCHMARK/"torsional_torques.csv").query("method=='pretrained'")
    torque_ref=torque_ref.set_index(["pair_id","endpoint"]).dft_torque_kcal_mol_rad
    defs=json.loads((BENCHMARK/"torsion_definitions.json").read_text())["targets"]
    for run,frun in f.groupby("run",sort=False):
        erun=e.loc[e.run==run]
        epoch=int(erun.epoch.iloc[0])
        meta=dict(run=run,epoch=epoch)
        for data in ("A","B","all"):
            en=erun if data=="all" else erun.loc[erun.dataset==data]
            ff=frun if data=="all" else frun.loc[frun.dataset==data]
            if data=="A":
                outputs["summary"].append(dict(**meta,dataset=data,**{
                    f"energy_{k}":v for k,v in energy_metrics(en,"A").items()},
                    **{f"force_{k}":v for k,v in force_metrics(ff).items()}))
            outputs["bins"].extend(dict(**meta,dataset=data,**row) for row in force_bins(ff))
            for key in ("element","residue_name","region","linkage","local_environment","atom","phi_region"):
                for name,rows in ff.groupby(key):
                    outputs["region"].append(dict(**meta,dataset=data,group_type=key,group=name,**force_metrics(rows)))
        a=frun.loc[frun.dataset=="A"]
        tx,ty=a[REF].to_numpy(),a[FORCES].to_numpy()
        factor=float((tx*ty).sum()/np.square(ty).sum())
        held=frun[frun.dataset=="B"]
        x,y=held[REF].to_numpy(),held[FORCES].to_numpy()
        outputs["calibration"].append(dict(**meta,train_scope="A",evaluation_scope="B",factor=factor,
                                            original_mae=measures(y-x)["mae"],scaled_mae=measures(factor*y-x)["mae"]))
        exp=erun.set_index("record_id")
        ff=frun.set_index(["record_id","index"]).sort_index()
        for pair in fit.itertuples():
            delta=float(exp.loc[pair.conformer_B,"predicted_energy"]-exp.loc[pair.conformer_A,"predicted_energy"])
            ref=float(pair.dft_gap_kcal_mol)
            common=dict(**meta,pair_id=pair.pair_id,target=pair.target,strict=pair.strict,same_hbond=pair.same_hbond)
            outputs["gap"].append(dict(**common,predicted=delta,reference=ref,error=delta-ref,
                                       order_correct=int(np.sign(delta)==np.sign(ref))))
            for endpoint,name in (("A",pair.conformer_A),("B",pair.conformer_B)):
                deriv=torsion_gradient(xyz[name],defs[pair.target])
                value=float((ff.loc[name,FORCES].to_numpy()*deriv).sum())
                target=float(torque_ref.loc[pair.pair_id,endpoint])
                # Also cross-check the archived DFT projection convention.
                if abs(target-float((ff.loc[name,REF].to_numpy()*deriv).sum()))>1e-7:
                    raise ValueError("Stored DFT torque disagrees with reprojection")
                outputs["torque"].append(dict(**common,endpoint=endpoint,record_id=name,predicted=value,
                                              reference=target,error=value-target,scaled_error=factor*value-target))

    fd=pd.concat([pd.read_csv(OUT/f"glyco_{r}_finite_difference.csv") for r in PRIMARY],ignore_index=True)
    if not fd.graph_unchanged.all():
        raise ValueError("Finite-difference perturbation crosses the graph cutoff")
    save_csv(fd,OUT/"force_finite_difference.csv")
    save_csv(fd.groupby(["run","step_A"],as_index=False).agg(n=("abs_error","size"),
             mae=("abs_error","mean"),max_abs=("abs_error","max")),OUT/"force_finite_difference_summary.csv")
    geo=geometry_metrics(f,geometry(xyz,bonds,angles))
    save_csv(geo,OUT/"geometry_force_associations.csv")
    for name in ("gap","torque"):
        table=pd.DataFrame(outputs[name])
        aggregates=[]
        for subset,data in [("all",table),("strict",table[table.strict]),("same_hbond",table[table.same_hbond])]:
            for run,rows in data.groupby("run"):
                for target,x in [("all",rows),*list(rows.groupby("target"))]:
                    line=dict(run=run,subset=subset,target=target,n=len(x),**measures(x.error))
                    if name=="gap":
                        line["ordering_correct"]=int(x.order_correct.sum())
                    else:
                        line["scaled_mae"]=measures(x.scaled_error)["mae"]
                    aggregates.append(line)
        save_csv(aggregates,OUT/f"{name}_metrics.csv")
    spice_sources=tuple(source for source in ("spice","spice_peptide","spice_supplement")
                        if (OUT/f"{source}_selection.json").is_file())
    for domain in ("qcell",*spice_sources,"spice_combined"):
        for run in RUNS:
            sources=spice_sources if domain=="spice_combined" else (domain,)
            if domain=="spice_combined" and len(sources)<2:
                continue
            if not all(completed(s,run) for s in sources):
                continue
            de=pd.concat([pd.read_csv(OUT/f"{s}_{run}_energies.csv") for s in sources],ignore_index=True)
            df=pd.concat([pd.read_csv(OUT/f"{s}_{run}_forces.csv") for s in sources],ignore_index=True)
            if len(de)!=de.record_id.nunique():
                raise ValueError("Reference subsets contain duplicate record IDs")
            outputs["domain"].append(dict(domain=domain,group="all",run=run,epoch=int(de.epoch.iloc[0]),
                       **{f"energy_{k}":v for k,v in energy_metrics(de,domain).items()},
                       **{f"force_{k}":v for k,v in force_metrics(df).items()}))
            outputs["domain_bins"].extend(dict(domain=domain,run=run,epoch=int(de.epoch.iloc[0]),**row)
                                          for row in force_bins(df))
            if domain.startswith("spice"):
                index=pd.concat([pd.read_csv(OUT/f"{s}_selection.csv")[["record_id","amide_count","source"]]
                                 for s in sources],ignore_index=True)
                index["chemistry"]=np.where(index.amide_count>0,"amide","non_amide")
                cases=[(key,value,index.loc[index[key]==value,"record_id"]) for key in ("source","chemistry")
                       for value in index[key].unique()]
                for _,group,ids in cases:
                    subset_e=de[de.record_id.isin(ids)]
                    outputs["domain"].append(dict(domain=domain,group=group,run=run,epoch=int(de.epoch.iloc[0]),
                               **{f"energy_{k}":v for k,v in energy_metrics(subset_e,domain).items()},
                               **{f"force_{k}":v for k,v in force_metrics(df[df.record_id.isin(ids)]).items()}))
    force_dist=[]
    base_f=fr[REF].to_numpy()
    for name,x in [("atom_vector_magnitude",np.linalg.norm(base_f,axis=1)),("absolute_force_component",abs(base_f).ravel())]:
        force_dist.append(summary("Frozen_glycopeptide_DFT",name,x))
    ref_q=OUT/"qcell_reference_force_distribution.csv"
    if ref_q.is_file():
        force_dist.extend(pd.read_csv(ref_q).to_dict("records"))
    source_forces=[]
    for name,source in (("SPICE_curated","spice"),("SPICE_dipeptide","spice_peptide"),
                        ("SPICE2_supplement","spice_supplement")):
        if (OUT/f"{source}_selection.npz").is_file():
            with np.load(OUT/f"{source}_selection.npz") as tmp:
                y=tmp["force"]
            source_forces.append(y)
            force_dist.extend([summary(name,"atom_vector_magnitude",np.linalg.norm(y,axis=1)),
                               summary(name,"absolute_force_component",abs(y).ravel())])
    if source_forces:
        y=np.concatenate(source_forces)
        force_dist.extend([summary("SPICE_retention","atom_vector_magnitude",np.linalg.norm(y,axis=1)),
                           summary("SPICE_retention","absolute_force_component",abs(y).ravel())])
    save_csv(force_dist,OUT/"reference_force_distributions.csv")
    for key in ("summary","bins","region","gap","torque","calibration","domain","domain_bins"):
        if outputs[key]:
            save_csv(outputs[key],OUT/f"comparison_{key}.csv")
    logs=[]
    for name,rel in (("ef","qcell_pair_control"),("efd","qcell_pair_relative")):
        for line in (TEST/rel/"metrics.jsonl").read_text().splitlines():
            v=json.loads(line)
            logs.extend(dict(method=name,epoch=v["epoch"],subset=key,**v[key]) for key in ("train","val"))
    save_csv(logs,OUT/"qcell_epoch_history.csv")


if __name__=="__main__":
    metrics_job()
