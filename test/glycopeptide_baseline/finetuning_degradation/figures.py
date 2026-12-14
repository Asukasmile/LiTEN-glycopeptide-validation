"""Publication-ready figures for the frozen checkpoint degradation audit."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from infer import OUT
from summarize import PRIMARY


COLORS={"pretrained":"#285b84","ef_best":"#c65c36","ef_last":"#e69f55","efd_best":"#137d71"}
LABELS={"pretrained":"Pretrained","ef_best":"E+F best (4)","ef_last":"E+F last (5)","efd_best":"E+F+ΔE best (5)"}
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"axes.spines.top":False,
                     "axes.spines.right":False,"axes.labelcolor":"#263642","grid.alpha":.24,
                     "axes.axisbelow":True,"svg.fonttype":"none","pdf.fonttype":42})


def table(name):
    return pd.read_csv(OUT/f"{name}.csv")


def save(fig,name):
    directory=OUT/"figures"
    directory.mkdir(exist_ok=True)
    for extension in ("png","svg","pdf"):
        fig.savefig(directory/f"{name}.{extension}",dpi=300,bbox_inches="tight",facecolor="white")
    plt.close(fig)


def bars(ax,frame,key,order,metric,unit,runs=PRIMARY):
    wide=frame.pivot(index=key,columns="run",values=metric).reindex(order)
    positions=np.arange(len(order))
    width=.78/len(runs)
    for i,run in enumerate(runs):
        if run in wide:
            offset=(i-(len(runs)-1)/2)*width
            ax.bar(positions+offset,wide[run],width*.92,label=LABELS[run],color=COLORS[run])
    ax.set_xticks(positions,order)
    ax.set_ylabel(unit)
    ax.grid(axis="y")


def distribution_fig():
    df=table("reference_force_distributions")
    fig, axes=plt.subplots(1,2,figsize=(9.4,3.6),layout="constrained")
    names={
        "Frozen_glycopeptide_DFT":"Glycopeptide DFT",
        "QCell_train":"QCell train","QCell_val":"QCell validation","QCell_test":"QCell test",
        "SPICE_curated":"SPICE 1","SPICE2_supplement":"SPICE 2",
        "SPICE_dipeptide":"SPICE dipeptides","SPICE_retention":"SPICE combined"}
    colors=["#243b53","#9d3e57","#ad7561","#836159","#47805e","#7352a2","#528696","#233f30"]
    for scope,ax in zip(("atom_vector_magnitude","absolute_force_component"),axes):
        frame=df.loc[df.metric==scope].set_index("dataset")
        for (key,name),color in zip(names.items(),colors):
            if key in frame.index:
                x=[50,90,95,99]
                ax.plot(x,frame.loc[key,["p50","p90","p95","p99"]].to_numpy(dtype=float),
                        label=name,color=color,marker="o",ms=4)
        ax.set(xticks=[50,90,95,99],xlabel="Reference-force percentile",
               ylabel="Force (kcal/mol/Å)",title="Atom vector magnitude" if scope.startswith("atom") else "Absolute Cartesian component")
        ax.grid()
    axes[0].legend(frameon=False,ncols=2,fontsize=8)
    save(fig,"01_reference_force_distributions")


def force_figs():
    bins=table("comparison_bins").query("dataset=='A'")
    bins_order=bins["bin"].drop_duplicates().tolist()
    fig,axes=plt.subplots(1,3,figsize=(12.5,3.7),layout="constrained")
    for ax,mat,unit in zip(axes,("mae","regression_slope","mean_cosine"),("Force MAE (kcal/mol/Å)","Force regression slope","Mean direction cosine")):
        bars(ax,bins,"bin",bins_order,mat,unit)
        ax.tick_params(axis="x",rotation=30)
        ax.set_xlabel("DFT atom-force magnitude bin")
    axes[0].legend(frameon=False,fontsize=8)
    axes[1].axhline(1,color="#586773",lw=.9,ls="--")
    save(fig,"02_force_magnitude_bins")

    detail=table("comparison_region").query("dataset=='all'")
    fig,axes=plt.subplots(1,3,figsize=(11.4,3.45),layout="constrained")
    bars(axes[0],detail.query("group_type=='element'"),"group",["C","H","N","O"],"mae","Element force MAE (kcal/mol/Å)")
    focus=pd.concat([detail.query("group_type=='region'"),detail.query("group_type=='linkage' and group=='linkage'")])
    bars(axes[1],focus,"group",["glycan","peptide","linkage"],"mae","Region force MAE (kcal/mol/Å)")
    bars(axes[2],detail.query("group_type=='atom'"),"group",["ASN:CG","ASN:ND2","BGLCNA:C1"],"mae","Atom force MAE (kcal/mol/Å)")
    axes[2].tick_params(axis="x",rotation=22)
    axes[0].legend(frameon=False,fontsize=8)
    save(fig,"03_element_region_and_linkage_atoms")

    geom=table("geometry_force_associations").query("group=='all_heavy'")
    order=["bond_deviation","angle_deviation"]
    fig,axes=plt.subplots(1,2,figsize=(8.9,3.7),layout="constrained")
    bars(axes[0],geom,"metric",order,"spearman","Geometry–error Spearman ρ")
    bars(axes[1],geom,"metric",order,"partial_rank_controlling_force_norm","Partial rank correlation")
    for ax in axes:
        ax.set_xticks([0,1],["Bond-length deviation","Bond-angle deviation"])
        ax.axhline(0,color="#586773",lw=.7)
    axes[0].legend(frameon=False,fontsize=8)
    save(fig,"04_local_deformation")


def ablation_fig():
    stats=table("comparison_summary")
    fig,axes=plt.subplots(1,4,figsize=(12,3.6),layout="constrained")
    for ax,df,key,title,unit in (
        (axes[0],stats,"energy_centered_mae","Centered energy MAE","kcal/mol"),
        (axes[1],stats,"force_mae","Cartesian force MAE","kcal/mol/Å"),
        (axes[2],table("gap_metrics").query("subset=='all' and target=='all'"),"mae","Energy-gap MAE","kcal/mol"),
        (axes[3],table("torque_metrics").query("subset=='all' and target=='all'"),"mae","Torsional torque MAE","kcal/mol/rad"),
    ):
        df=df.assign(group="Glycopeptide")
        bars(ax,df,"group",["Glycopeptide"],key,unit,tuple(LABELS))
        ax.set(title=title,xticks=[])
        ax.margins(y=.17)
        for container in ax.containers:
            ax.bar_label(container,fmt="%.2f",padding=3,fontsize=8)
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="outside upper center",ncols=4,frameon=False,fontsize=9)
    save(fig,"05_frozen_glycopeptide_ablation")


def epoch_fig():
    hist=table("qcell_epoch_history").query("subset=='val'")
    domain=table("comparison_domain")
    q=domain.query("domain=='qcell' and group=='all'")
    gly=table("comparison_summary")
    fig,axes=plt.subplots(2,3,figsize=(11.2,6.3),layout="constrained")
    for method,color,label in [("ef",COLORS["ef_best"],"E+F"),("efd",COLORS["efd_best"],"E+F+ΔE")]:
        h=hist.loc[hist.method==method]
        for i,key in enumerate(("centered_energy_mae_kcal_mol","force_component_mae_kcal_mol_A")):
            axes[0,i].plot(h.epoch,h[key],color=color,marker="o",ms=4,label=label)
        models=q[q.run.isin(("ef_best","ef_last") if method=="ef" else ("efd_best",))]
        axes[0,2].scatter(models.epoch,models.force_regression_slope,label=label,color=color,s=36)
        x=gly[gly.run.isin(("ef_best","ef_last") if method=="ef" else ("efd_best",))]
        for i,key in enumerate(("energy_centered_mae","force_mae","force_regression_slope")):
            axes[1,i].scatter(x.epoch,x[key],label=label,color=color,s=36)
    init=q.query("run=='pretrained'").iloc[0]
    g0=gly.query("run=='pretrained'").iloc[0]
    for ax,val,t in zip(axes.ravel(),[init.energy_centered_mae,init.force_mae,init.force_regression_slope,
        g0.energy_centered_mae,g0.force_mae,g0.force_regression_slope],
        ["QCell validation | Centered energy MAE","QCell validation | Force MAE","QCell validation | Force slope",
         "Glycopeptide A | Centered energy MAE","Glycopeptide A | Force MAE","Glycopeptide A | Force slope"]):
        ax.scatter([0],[val],label="Pretrained",color=COLORS["pretrained"],s=37)
        ax.set(xlabel="Epoch",xticks=range(6),title=t)
        ax.grid(axis="y")
    for row in axes:
        for i,y in enumerate(("kcal/mol","kcal/mol/Å","Unitless slope")):
            row[i].set_ylabel(y)
    axes[0,0].legend(frameon=False,fontsize=8)
    fig.suptitle("Archived validation history and surviving checkpoint evaluations")
    save(fig,"06_epoch_validation")


def retention_fig():
    x=table("comparison_domain")
    x=x[x.domain.str.startswith("spice") & x.group.eq("all")].copy()
    if x.empty:
        return
    x["sample"]=x.domain.map({"spice":"SPICE 1","spice_peptide":"Dipeptides",
                              "spice_supplement":"SPICE 2","spice_combined":"Combined"})
    order=x["sample"].drop_duplicates().tolist()
    fig,axes=plt.subplots(1,3,figsize=(11.3,3.5),layout="constrained")
    for ax,key,label in zip(axes,("energy_centered_mae","force_mae","force_regression_slope"),
                            ("Centered energy MAE (kcal/mol)","Force MAE (kcal/mol/Å)","Force regression slope")):
        bars(ax,x,"sample",order,key,label,tuple(LABELS))
    axes[0].legend(frameon=False,fontsize=8)
    axes[2].axhline(1,color="#586773",ls="--",lw=.9)
    fig.suptitle("SPICE retention benchmark | Pretraining overlap unknown")
    save(fig,"07_spice_retention")


if __name__=="__main__":
    distribution_fig()
    force_figs()
    ablation_fig()
    epoch_fig()
    retention_fig()
