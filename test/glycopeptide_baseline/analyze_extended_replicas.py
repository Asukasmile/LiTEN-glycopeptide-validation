"""Analyze common production milestones and export a model-independent conformer library."""

import argparse
import json
import re
from pathlib import Path
import subprocess
import tempfile
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from openmm import unit
from openmm.app import PDBFile
import numpy as np
import pandas as pd

from analyze_replicas import COLORS
from extended_replica_geometry import (BLOCK_PS, N_SOLUTE, REPLICAS, ROOT, STRIDE_PS, SYSTEM,
    align, atom_labels, geometry, read_replica, rmsd)
from extended_replica_statistics import (BINS, BURN_PS, CORE, JOINT, MILESTONES,
    eligible, fit_clusters, representatives, robust_changes, sampling_tables, uncertainty, wrap)

DEST = ROOT / "replicas_100ns"
ORIGINAL = ROOT / "replicas_20ns"
LABELS = {"linkage_phi": "N-glycosidic φ", "linkage_psi": "N-glycosidic ψ",
          "asn_chi1": "Asn χ₁", "asn_chi2": "Asn χ₂", "thr_chi1": "Thr χ₁",
          "sugar_hydroxymethyl": "GlcNAc hydroxymethyl", "sugar_acetamide": "GlcNAc N-acetyl"}
for residue in ("asn", "ala", "thr"):
    for angle, letter in (("phi", "φ"), ("psi", "ψ")):
        LABELS[f"{residue}_backbone_{angle}"] = f"{residue.title()} backbone {letter}"


def save(fig, out, name):
    fig.savefig(out / f"{name}.png", dpi=300)
    fig.savefig(out / f"{name}.pdf")
    plt.close(fig)


def table(out, name, rows, columns=None):
    pd.DataFrame(rows, columns=columns).to_csv(out / f"{name}.csv", index=False)


def dihedral_figures(out, data, angle_names, end, stats):
    fig, axes = plt.subplots(5, 3, figsize=(12., 11.), layout="constrained")
    den, panels = plt.subplots(5, 3, figsize=(12., 11.), layout="constrained")
    density = pd.DataFrame(stats["dihedral_probabilities"])
    for k, ax, hist in zip(angle_names, axes.flat, panels.flat):
        for i, (r, color) in enumerate(zip(REPLICAS, COLORS)):
            keep = data["replica"] == r
            t, values = data["time_ps"][keep]/1000, data[k][keep]
            take = slice(None, None, max(1, len(t)//1700))
            ax.scatter(t[take], values[take], color=color, alpha=.27, s=3, linewidths=0, label=f"Replica {i+1}")
            d = density.loc[(density.angle == k) & (density.cutoff_ns == end) & (density.replica == r)]
            hist.stairs(d.probability, BINS, color=color, lw=1.5)
        ax.set(title=LABELS[k], xlabel="Production time (ns)", ylabel="Angle (°)", ylim=(-183, 183), xlim=(0,end))
        hist.set(title=LABELS[k], xlabel="Angle (°)", ylabel="Probability per bin", xlim=(-180,180))
        ax.axvspan(0, BURN_PS/1000, color=".8", alpha=.3)
    for a, b in zip(axes.flat[len(angle_names):], panels.flat[len(angle_names):]):
        a.set_visible(False)
        b.set_visible(False)
    axes.flat[0].legend(frameon=False, ncols=3, fontsize=7, markerscale=2.5)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    panels.flat[0].legend(handles, labels, frameon=False, ncols=3, fontsize=7, markerscale=2.5)
    fig.suptitle("Dihedral time series")
    den.suptitle("Dihedral probability distributions")
    save(fig, out, "dihedral_time_series")
    save(den, out, "dihedral_probability_distributions")


def joint_figure(out, data, end):
    fig, axes = plt.subplots(2, 2, figsize=(9., 7.), layout="constrained")
    keep = eligible(data, end)
    for ax, (x, y) in zip(axes.flat, JOINT):
        a = np.histogram2d(wrap(data[x][keep]), wrap(data[y][keep]), bins=(BINS, BINS))[0]
        p = a / a.sum()
        image = ax.pcolormesh(BINS, BINS, np.ma.masked_equal(p.T, 0), cmap="viridis")
        ax.set(xlabel=f"{LABELS[x]} (°)", ylabel=f"{LABELS[y]} (°)", aspect="equal")
        ax.set_xticks([-180,-90,0,90,180])
        ax.set_yticks([-180,-90,0,90,180])
        fig.colorbar(image, ax=ax, label="Probability per bin")
    fig.suptitle("Pooled conformational probability")
    save(fig, out, "two_dimensional_conformational_probability")


def convergence_figure(out, stats, end):
    fig, axes = plt.subplots(2, 2, figsize=(10., 7.), layout="constrained")
    blocks = pd.DataFrame(stats["convergence_blocks"])
    ess = pd.DataFrame(stats["sampling_efficiency"])
    js = pd.DataFrame(stats["replica_distances"])
    for i,(r,color) in enumerate(zip(REPLICAS,COLORS)):
        for ax, (key, state, ylabel) in zip(axes[0], (("linkage_phi","positive","Positive φ core fraction"),
                                                      ("asn_chi1","trans","Asn χ₁ trans core fraction"))):
            t = blocks[(blocks.cutoff_ns == end)&(blocks.replica == r)&(blocks.angle == key)&(blocks.state == state)]
            ax.plot((t.start_ns + t.stop_ns)/2, t.fraction, "o-", label=f"Replica {i+1}", color=color, ms=4)
            ax.set(xlabel="5 ns block midpoint (ns)", ylabel=ylabel, ylim=(-.03,1.03))
    for key, color in zip(CORE, (*COLORS,"#8157a3")):
        d = js[js.observable == key].groupby("cutoff_ns").jensen_shannon_distance.max()
        n = ess[ess.angle == key].groupby("cutoff_ns").effective_size.min()
        axes[1,0].plot(d.index, d, "o-", label=LABELS[key], color=color, ms=4)
        axes[1,1].plot(n.index, n, "o-", label=LABELS[key], color=color, ms=4)
    axes[1,0].set(xlabel="Cumulative duration per replica (ns)", ylabel="Largest replica-pair JS distance", ylim=(0,1))
    axes[1,1].set(xlabel="Cumulative duration per replica (ns)", ylabel="Smallest replica ESS estimate", yscale="log")
    axes[0,0].legend(frameon=False, fontsize=8)
    axes[1,0].legend(frameon=False, fontsize=8)
    ticks = sorted(set(js.cutoff_ns))
    for ax in axes[1]:
        ax.set_xticks(ticks)
    fig.suptitle("Sampling and replica agreement")
    save(fig, out, "sampling_convergence")


def cluster_tables(cluster, data, cutoffs):
    pops, transitions, discovery = [], [], []
    for method in ("dihedral", "rmsd"):
        labels, medoids = cluster[method]
        for k in range(len(medoids)):
            times = data["time_ps"][(labels == k) & (data["time_ps"] > BURN_PS)]
            discovery.append(dict(method=method, cluster=k+1, first_time_ps=int(times.min()) if len(times) else None,
                observed_replicas=len(np.unique(data["replica"][(labels==k)&(data["time_ps"]>BURN_PS)]))))
        for cut in cutoffs:
            valid = eligible(data, cut)
            for r in (*REPLICAS, "pooled"):
                keep = valid & (data["replica"]==r) if r != "pooled" else valid
                limited = labels[keep]
                for k in range(len(medoids)):
                    indicator = limited == k
                    neff, width, low, high = uncertainty(indicator) if r != "pooled" else (None,)*4
                    pops.append(dict(method=method, cutoff_ns=cut, replica=r, cluster=k+1, frames=int(indicator.sum()),
                        population=indicator.mean(), effective_size=neff, block_ps=width, interval_lo=low, interval_hi=high))
                if r != "pooled":
                    for t,a,b in robust_changes(data["time_ps"][keep], limited, dwell_frames=5):
                        transitions.append(dict(method=method, cutoff_ns=cut, replica=r, time_ps=t,
                                                cluster_from=a+1, cluster_to=b+1))
    return pops, transitions, discovery


def cluster_figures(out, data, cluster, pops, valid, end):
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 4.3), layout="constrained")
    population, panels = plt.subplots(2, 1, figsize=(10., 6.5), layout="constrained")
    d = pd.DataFrame(pops)
    keep = np.flatnonzero(valid)
    keep = keep[np.linspace(0,len(keep)-1,min(len(keep),7000),dtype=int)]
    cmap = plt.get_cmap("tab20")
    for ax, hist, key in zip(axes,panels,("dihedral","rmsd")):
        ids, medoids = cluster[key]
        pos = cluster["pc"]
        ax.scatter(pos[keep,0],pos[keep,1],color=cmap(ids[keep]%20),s=4,alpha=.40,linewidths=0,rasterized=True)
        ax.scatter(pos[medoids,0],pos[medoids,1],c="black",s=10)
        for i,idx in enumerate(medoids):
            ax.text(*pos[idx],str(i+1),fontsize=7)
        a,b = 100 * cluster["pca_variance"]
        ax.set(xlabel=f"PC1 ({a:.1f}%)", ylabel=f"PC2 ({b:.1f}%)",
               title="Periodic dihedral clusters" if key=="dihedral" else "Heavy-atom RMSD clusters")
        for j,(r,color) in enumerate(zip(REPLICAS,COLORS)):
            df = d[(d.method==key)&(d.replica==r)&(d.cutoff_ns==end)]
            hist.bar(df.cluster + .26*(j-1),df.population,width=.25,color=color,label=f"Replica {j+1}")
        hist.set(xlabel="Cluster",ylabel="Observed fraction",title=ax.get_title())
        hist.set_xticks(range(1,len(medoids)+1))
        if len(medoids)>18:
            hist.tick_params(axis="x",labelsize=6)
    panels[0].legend(frameon=False,fontsize=8)
    fig.suptitle("PCA of periodic torsion features")
    population.suptitle("Cluster populations by replica")
    save(fig,out,"pca_conformational_clustering")
    save(population,out,"cluster_populations_replicas")



def plot_conformer_overlays(out, g, groups, reference):
    fig, axes = plt.subplots(1, 2, figsize=(9., 4.6), subplot_kw={"projection":"3d"}, layout="constrained")
    heavy_edges = [(a,b) for a,b in g.bonds if a in g.heavy and b in g.heavy]
    aligned = {key: align(np.stack([coords for _,coords in frames]), reference, g.backbone)
               for key,frames in groups.items()}
    cloud = np.concatenate([xyz[:,g.heavy] for xyz in aligned.values()])
    low, high = cloud.min(axis=(0,1)), cloud.max(axis=(0,1))
    limits = np.c_[low-.45, high+.45]
    for ax, (key, frames) in zip(axes, groups.items()):
        for (cluster_id,_),coordinates in zip(frames,aligned[key]):
            color = plt.get_cmap("tab10")((cluster_id-1)%10)
            for a,b in heavy_edges:
                ax.plot(*coordinates[[a,b]].T,color=color,lw=1.45,alpha=.73)
            ax.plot([],[],[],color=color,label=f"Cluster {cluster_id}")
        ax.set(xlim=limits[0],ylim=limits[1],zlim=limits[2],
               title=f"{key.upper() if key == 'rmsd' else 'Dihedral'} medoids")
        ax.set_box_aspect(limits[:,1]-limits[:,0])
        ax.view_init(elev=22,azim=-58)
        ax.set_axis_off()
        ax.legend(loc="lower center",bbox_to_anchor=(.5,-.065),ncols=3,frameon=False,fontsize=8)
    fig.suptitle("Representative conformers aligned on the peptide backbone")
    save(fig,out,"representative_structure_overlays")


def export_structures(out, xyz, g, data, selected, cluster, archive):
    atom_top = PDBFile(str(SYSTEM / "solute.pdb")).topology
    symbols = [a.element.symbol for a in atom_top.atoms()]
    folder = out / "representatives"
    folder.mkdir()
    rows = []
    for i, (index, reasons) in enumerate(selected.items(),1):
        t, replica = int(data["time_ps"][index]), data["replica"][index]
        start = (t-1)//BLOCK_PS*BLOCK_PS
        block = archive / replica / f"block_{start:05d}_{start+BLOCK_PS:05d}_ps/trajectory.dcd"
        name = f"conformer_{i:02d}"
        coords = xyz[index]
        with (folder / f"{name}.pdb").open("x") as f:
            PDBFile.writeFile(atom_top, coords*unit.angstrom, f, keepIds=True)
        with (folder / f"{name}.xyz").open("x") as f:
            f.write(f"{N_SOLUTE}\n{replica} {t} ps from unoptimized CHARMM trajectory\n")
            for e, p in zip(symbols, coords):
                f.write(f"{e:2s} {p[0]:.8f} {p[1]:.8f} {p[2]:.8f}\n")
        rows.append(dict(conformer=name, replica=replica, time_ps=t, original_frame_zero_based=t//STRIDE_PS-1,
            block_frame_zero_based=(t-start)//STRIDE_PS-1, original_trajectory=str(block.resolve().relative_to(ROOT)),
            dihedral_cluster=int(cluster["dihedral"][0][index]+1), rmsd_cluster=int(cluster["rmsd"][0][index]+1),
            selection_reason="; ".join(reasons), **{key: float(data[key][index]) for key in g.torsions},
            ring_Q_A=data["ring_Q_A"][index], ring_theta_deg=data["ring_theta_deg"][index]))
    table(out, "representative_conformers", rows)

    groups = {key:[(j,xyz[i]) for j,i in enumerate(cluster[key][1][:5],1)] for key in ("dihedral","rmsd")}
    plot_conformer_overlays(out,g,groups,xyz[next(iter(selected))])
    return rows


def structural_outputs(out, data, xyz, g, occupancy, pairs, cutoffs, end):
    labels = atom_labels(g.top)
    ref = xyz[0]
    aligned = align(xyz,ref,g.backbone)
    data["solute_heavy_RMSD_A"] = rmsd(align(xyz,ref,g.heavy),ref,g.heavy)
    data["backbone_aligned_glycan_RMSD_A"] = rmsd(aligned,ref,g.glycan)
    data["backbone_aligned_Asn_sidechain_RMSD_A"] = rmsd(aligned,ref,g.asn_side)
    rmsf_rows, bonds, structural = [], [], []
    for cut in cutoffs:
        for r in REPLICAS:
            keep = eligible(data,cut)&(data["replica"]==r)
            centered = aligned[keep] - aligned[keep].mean(axis=0)
            rmsf = np.sqrt(np.mean(np.sum(centered**2,axis=2),axis=0))
            for i,value in enumerate(rmsf):
                rmsf_rows.append(dict(cutoff_ns=cut,replica=r,atom=labels[i],RMSF_A=value,
                                      in_heavy_atom_set=i in g.heavy))
            for (a,b),counts in zip(pairs,occupancy[keep].T):
                bonds.append(dict(cutoff_ns=cut,replica=r,donor=labels[a],acceptor=labels[b],occupancy=counts.mean()))
            for k,vals in data.items():
                if k in {"replica","time_ps"} or k in g.torsions or k == "ring_phase_deg":
                    continue
                vals = vals[keep]
                structural.append(dict(cutoff_ns=cut,replica=r,observable=k,mean=vals.mean(),
                    q05=np.quantile(vals,.05),median=np.median(vals),q95=np.quantile(vals,.95),min=vals.min(),max=vals.max()))
    table(out,"rmsf_by_atom",rmsf_rows)
    table(out,"intramolecular_hbond_occupancy",bonds)
    table(out,"structural_observables_by_replica",structural)
    fig, axes = plt.subplots(2,2,figsize=(11.,7.),layout="constrained")
    rmsf = pd.DataFrame(rmsf_rows)
    for j,(r,color) in enumerate(zip(REPLICAS,COLORS)):
        keep = data["replica"]==r
        stride = slice(None,None,max(1,keep.sum()//2000))
        time_ns = data["time_ps"][keep][stride]/1000
        a = rmsf[(rmsf.cutoff_ns==end)&(rmsf.replica==r)&rmsf.in_heavy_atom_set]
        axes[0,0].plot(time_ns,data["solute_heavy_RMSD_A"][keep][stride],color=color,lw=.5,alpha=.75,label=f"Replica {j+1}")
        axes[0,1].plot(time_ns,data["backbone_aligned_glycan_RMSD_A"][keep][stride],color=color,lw=.5,alpha=.75)
        axes[1,0].plot(range(len(a)),a.RMSF_A,color=color,lw=1.1)
        axes[1,1].plot(time_ns,data["backbone_aligned_Asn_sidechain_RMSD_A"][keep][stride],color=color,lw=.5,alpha=.75)
    for ax,label in zip(axes.flat,("Solute heavy-atom RMSD (Å)","Backbone-aligned glycan RMSD (Å)",
                                  "Backbone-aligned heavy-atom RMSF (Å)","Backbone-aligned Asn side-chain RMSD (Å)")):
        ax.set(ylabel=label,xlabel="Heavy-atom index" if ax is axes[1,0] else "Production time (ns)")
    axes[0,0].legend(frameon=False)
    save(fig,out,"rmsd_and_rmsf")


def report(out, end, stats, cluster, selected, pops, discovery, data):
    probs, js, ess = (pd.DataFrame(stats[k]) for k in ("state_populations","replica_distances","sampling_efficiency"))
    cov = pd.DataFrame(stats["joint_coverage"])
    events = stats["transition_events"]
    phi_events = [sum(row["cutoff_ns"]==end and row["replica"]==rep and row["angle"]=="linkage_phi"
                      for row in events) for rep in REPLICAS]
    p = pd.DataFrame(pops)
    latest = p[(p.cutoff_ns==end)&(p.replica=="pooled")]
    minneff = ess[(ess.cutoff_ns==end)&ess.angle.isin(CORE)].groupby("angle").effective_size.min()
    slow_ending = minneff.dropna().sort_values()
    j = js[js.observable.isin(CORE)].groupby("cutoff_ns").jensen_shannon_distance.agg(["mean","max"])
    upper = f"Validated production through **{end} ns per replica**, for **{3*end} ns total**."
    if end < 100:
        upper += " Comparisons involving 100 ns are pending additional production."
    loc = f"analysis/{end:03d}ns"
    lines = ["# CHARMM conformational analysis", "", upper, "",
             "CHARMM supplies candidate conformations for LiTEN-FF transfer validation. The three replicas have equal weight. The first 0.5 ns of each production trajectory was excluded from ensemble summaries; stored coordinates are 5 ps apart.", "",
             "## Coverage and slow coordinates", "",
             "| Joint angles | Occupied 15° bins at 20 ns | Occupied bins at latest cutoff | Latest bins with at least five frames |",
             "|---|---:|---:|---:|"]
    for a,b in JOINT:
        r = cov[(cov.angle_x==a)&(cov.angle_y==b)&(cov.replica=="pooled")].set_index("cutoff_ns")
        lines.append(f"| {LABELS[a]} / {LABELS[b]} | {int(r.loc[20,'occupied_bins'])} | {int(r.loc[end,'occupied_bins'])} | {int(r.loc[end,'bins_with_5_or_more_frames'])} |")
    late = sum(row["first_time_ps"] is not None and row["first_time_ps"]>20000 for row in discovery)
    lines += ["", f"With cluster labels fixed from the latest common ensemble, {late} cluster labels across the two classifications were first observed after 20 ns. The counts describe resolution-dependent empirical coverage.",
              "", f"Observed negative-to-positive or positive-to-negative φ core exchanges by replica: **{phi_events}**. The core boundaries are −25° and +25°.",
              "", "| Replica | Positive φ core fraction | Asn χ₁ trans core fraction | Asn χ₂ trans core fraction |",
              "|---|---:|---:|---:|"]
    for r in REPLICAS:
        selected_p = probs[(probs.cutoff_ns==end)&(probs.replica==r)]
        fractions = [selected_p[(selected_p.angle==a)&(selected_p.state==s)].fraction.iloc[0]
                     for a,s in (("linkage_phi","positive"),("asn_chi1","trans"),("asn_chi2","trans"))]
        lines.append(f"| {r} | " + " | ".join(f"{100*v:.1f}%" for v in fractions) + " |")
    if len(slow_ending):
        lines += ["", "Smallest per-replica circular ESS estimates among the linkage angles: " +
                  ", ".join(f"{LABELS[key]} ≈ {v:.0f}" for key,v in slow_ending.items()) +
                  ". These are local correlation estimates. Constant or unvisited states yield undefined state-specific uncertainty."]
    lines += ["", "## Replica agreement", "",
              "| ns per replica | Mean pairwise JS distance across four linkage angles | Largest distance |",
              "|---:|---:|---:|"]
    for ns,row in j.iterrows():
        lines.append(f"| {ns} | {row['mean']:.3f} | {row['max']:.3f} |")
    ranges=[]
    for a,s in (("linkage_phi","positive"),("asn_chi1","trans"),("asn_chi2","trans")):
        v=probs[(probs.cutoff_ns==end)&(probs.angle==a)&(probs.state==s)].fraction
        ranges.append(float(v.max()-v.min()))
    lines += ["",f"Latest across-replica spans for positive φ, Asn χ₁ trans and Asn χ₂ trans are **{100*ranges[0]:.1f}**, **{100*ranges[1]:.1f}** and **{100*ranges[2]:.1f}** percentage points, respectively. Review the 5 ns blocks, block-bootstrap intervals and transition counts together. Histograms and landscapes are empirical occupancies.", "",
              "## Structural classes and DFT input library", "",
              f"Periodic K-means selected **K = {cluster['selected']['k']}** (silhouette {cluster['selected']['silhouette']:.3f}, alternating-block adjusted Rand score {cluster['selected']['alternating_two_ns_ARI']:.3f}). RMSD average linkage selected **{cluster['rmsd_selected']['threshold_A']:.2f} Å**, then assigned all frames to the nearest heavy-atom medoid. Its 95th-percentile assignment distance is **{cluster['rmsd_selected']['nearest_medoid_q95_A']:.2f} Å**.", ""]
    for method in ("dihedral","rmsd"):
        largest=latest[latest.method==method].sort_values("population",ascending=False).head(4)
        lines.append(f"- {method} largest states: " + ", ".join(f"cluster {int(row.cluster)} ({row.population*100:.1f}%)" for row in largest.itertuples()) + ".")
    highest = sorted(cluster["loading"],key=lambda r:-r["weighted_two_PC_loading"])[:4]
    lines += ["", "Largest contributions to the first two circular PCs: " + ", ".join(LABELS[r["angle"]] for r in highest) + ".",
              "", f"The library contains **{len(selected)} whole, unoptimized conformers**. Start with the entries labeled major-cluster medoid in [the manifest]({loc}/representative_conformers.csv), then sample the lower-population and geometrically diverse entries. Selection used CHARMM trajectory geometry and cluster occupancy.",
              "", "## Sampling decision", ""]
    if end < 100:
        lines.append("Complete the checkpoint extensions and compare common milestones before deciding whether any additional sampling is needed.")
    if min(phi_events) == 0 or max(ranges) > .25:
        lines.append("The current replica disagreement and lack of repeated φ exchange across all replicas limit an equilibrium interpretation. If the same behavior persists at 100 ns, targeted enhanced sampling of the slow linkage coordinates is a candidate follow-up.")
    else:
        lines.append("Assess whether populations and independent block estimates stabilize at later milestones or across independent starts before assigning a thermodynamic interpretation.")
    lines += ["", "## Files and definitions", "",
             f"- [Figures, tables and structures]({loc}/)",
             f"- [Run and analysis metadata]({loc}/analysis_metadata.json)",
             "- Angle probabilities use periodic bins. Φ core crossings skip intermediate frames. Rotamer cores sit within 30° of −60°, +60° or 180°. Cluster transitions require a 25 ps observed dwell.",
             "- Atomic RMSF is calculated after backbone alignment. Hydrogen bonds require donor–acceptor distance ≤3.5 Å and D–H···A angle ≥150°. The hydration observables count water oxygens by minimum-image distance under periodic boundary conditions.",
             "- Methods references for [ring puckering](https://pubs.acs.org/jacsat/article/97/6/1354/547621/General-definition-of-ring-puckering-coordinates) and [correlated trajectory statistics](https://pmc.ncbi.nlm.nih.gov/articles/PMC6286151/).", ""]
    (out / "report.md").write_text("\n".join(lines))



def enrich(directory, end):
    marker = directory / "extended_diagnostics.json"
    if marker.is_file():
        return
    frame = pd.read_csv(directory/"frame_observables.csv")
    manifest = pd.read_csv(directory/"representative_conformers.csv")
    counts = pd.read_csv(directory/"state_populations.csv")[
        ["cutoff_ns","replica","angle"]].drop_duplicates()
    events = pd.read_csv(directory/"transition_events.csv")
    n = events.groupby(["cutoff_ns","replica","angle"]).size().rename("observed_core_transitions")
    counts.merge(n,on=["cutoff_ns","replica","angle"],how="left").fillna(0).to_csv(
        directory/"state_transition_counts.csv",index=False)
    chosen = manifest[manifest.selection_reason.str.contains("major-cluster")]
    chosen[["conformer","dihedral_cluster","rmsd_cluster","selection_reason",*CORE,
            "asn_backbone_phi","asn_backbone_psi","ala_backbone_phi","ala_backbone_psi","thr_backbone_phi",
            "thr_backbone_psi","ring_Q_A","ring_theta_deg"]].to_csv(directory/"major_cluster_geometries.csv",index=False)

    fig, axes = plt.subplots(2,2,figsize=(10.,7.),layout="constrained")
    rows = []
    for i, (r,color) in enumerate(zip(REPLICAS,COLORS)):
        f = frame[(frame.replica==r)&(frame.time_ps>BURN_PS)]
        axes[0,0].hist(f.ring_theta_deg,bins=np.linspace(0,180,51),density=True,histtype="step",
                       label=f"Replica {i+1}",color=color,lw=1.3)
        axes[0,1].hist(f.ring_Q_A,bins=np.linspace(frame.ring_Q_A.min(),frame.ring_Q_A.max(),42),
                       density=True,histtype="step",color=color,lw=1.3)
        time = f.time_ps.to_numpy()/1000
        ns = np.floor(time-1.e-8).astype(int)
        for ax,key in ((axes[1,0],"water_O_within_3_5_A_asn_OD1"),(axes[1,1],"intramolecular_hbond_count")):
            w = f.assign(window=ns).groupby("window")[key].mean()
            ax.plot(w.index+.5,w,c=color,lw=1.3)
        for cutoff in (n for n in MILESTONES if n<=end):
            u = f[f.time_ps<=cutoff*1000]
            for burn in (.5,5.):
                use = u[u.time_ps>burn*1000]
                rows.append(dict(replica=r,cutoff_ns=cutoff,discard_initial_ns=burn,frames=len(use),
                    positive_phi_core_fraction=(use.linkage_phi>=25).mean(),
                    asn_chi1_trans_core_fraction=(np.abs(wrap(use.asn_chi1.to_numpy()-180))<=30).mean(),
                    phi_psi_occupied_bins=np.count_nonzero(np.histogram2d(
                        wrap(use.linkage_phi),wrap(use.linkage_psi),bins=(BINS,BINS))[0])))
    axes[0,0].set(xlabel="Sugar ring puckering θ (°)",ylabel="Probability density")
    axes[0,1].set(xlabel="Sugar ring puckering Q (Å)",ylabel="Probability density")
    axes[1,0].set(xlabel="1 ns window midpoint (ns)",ylabel="Water O within 3.5 Å of Asn OD1")
    axes[1,1].set(xlabel="1 ns window midpoint (ns)",ylabel="Intramolecular H-bond count")
    axes[0,0].legend(frameon=False)
    fig.suptitle("Sugar-ring geometry and local interactions")
    save(fig,directory,"sugar_ring_and_local_interactions")
    table(directory,"burn_in_sensitivity",rows)

    text_path = directory/"report.md"
    text = text_path.read_text()
    if "## Geometry of the major clusters" not in text:
        table_header = ["| Conformer | Dihedral / RMSD cluster | φ | ψ | Asn χ₁ | Asn χ₂ |",
                        "|---|---|---:|---:|---:|---:|"]
        for row in chosen.itertuples():
            values = f"{row.linkage_phi:.0f}° | {row.linkage_psi:.0f}° | {row.asn_chi1:.0f}° | {row.asn_chi2:.0f}°"
            table_header.append(f"| {row.conformer} | {row.dihedral_cluster} / {row.rmsd_cluster} | {values} |")
        section = ["## Geometry of the major clusters", "",
                   "Each row is an observed medoid frame selected by at least one classification.", "",
                   *table_header,"",
                   f"The [complete medoid geometry table](analysis/{end:03d}ns/major_cluster_geometries.csv) includes backbone torsions.",
                   f"The [sugar-ring and local-interaction figure](analysis/{end:03d}ns/sugar_ring_and_local_interactions.png) shows puckering and hydration by replica.",
                   f"The [burn-in sensitivity table](analysis/{end:03d}ns/burn_in_sensitivity.csv) compares exclusion of the initial 0.5 and 5 ns.", ""]
        updated = text.replace("## Sampling decision", "\n".join(section)+"\n## Sampling decision")
        pending = text_path.with_suffix(".tmp")
        prefix = f"](analysis/{end:03d}ns/"
        updated = updated.replace(prefix + ")", "](./)").replace(prefix, "](")
        pending.write_text(updated)
        pending.replace(text_path)
    marker.write_text(json.dumps({"ns_per_replica":end,"files":["state_transition_counts.csv",
        "major_cluster_geometries.csv","sugar_ring_and_local_interactions.png","burn_in_sensitivity.csv"]},indent=2)+"\n")


def publish_report(destination):
    report_path = DEST/"ANALYSIS_REPORT.md"
    temp = report_path.with_suffix(".md.tmp")
    prefix = destination.relative_to(DEST).as_posix()
    report = (destination/"report.md").read_text()
    report = re.sub(r"\]\((?!https?://)([^)]+)\)", lambda m: f"]({prefix}/{m[1]})", report)
    temp.write_text(report)
    temp.replace(report_path)


def analyze(end):
    destination = DEST / "analysis" / f"{end:03d}ns"
    if destination.exists():
        if not (destination/"report.md").is_file():
            raise ValueError(f"Incomplete existing milestone {destination}")
        enrich(destination, end)
        if end == available()[-1]:
            publish_report(destination)
        return
    anchor = ORIGINAL if end==20 else DEST
    g = geometry()
    coordinates, tables, occupancy = [], [], []
    for r in REPLICAS:
        x, data, pairs, h = read_replica(anchor/r,end*1000,g)
        data["replica"] = np.full(len(x),r)
        coordinates.append(x)
        tables.append(data)
        occupancy.append(h)
        print(f"Validated {r}: {len(x)} snapshots through {end} ns",flush=True)
    data = {key:np.concatenate([d[key] for d in tables]) for key in tables[0]}
    xyz = np.concatenate(coordinates)
    valid = eligible(data,end)
    cutoffs = [c for c in MILESTONES if c<=end]
    destination.parent.mkdir(parents=True,exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{end:03d}ns-",dir=destination.parent))
    structural_outputs(staging,data,xyz,g,np.concatenate(occupancy),pairs,cutoffs,end)
    stats = sampling_tables(data,tuple(g.torsions),cutoffs)
    for key, rows in stats.items():
        fields = ("cutoff_ns","replica","angle","time_ps","state_from","state_to") if key=="transition_events" else None
        table(staging,key,rows,fields)
    cluster = fit_clusters(data,xyz,g,valid)
    selected = representatives(cluster,data,valid)
    if not 20<=len(selected)<=40:
        raise ValueError(f"Expected 20–40 valid representative structures, found {len(selected)}")
    pops, transitions, discovery = cluster_tables(cluster,data,cutoffs)
    table(staging,"cluster_populations",pops)
    table(staging,"cluster_transitions",transitions,("method","cutoff_ns","replica","time_ps","cluster_from","cluster_to"))
    table(staging,"cluster_first_appearance",discovery)
    table(staging,"dihedral_cluster_selection",cluster["dihedral_quality"])
    table(staging,"rmsd_threshold_comparison",cluster["rmsd_quality"])
    table(staging,"pca_dihedral_loadings",cluster["loading"])
    dihedral_figures(staging,data,tuple(g.torsions),end,stats)
    joint_figure(staging,data,end)
    convergence_figure(staging,stats,end)
    cluster_figures(staging,data,cluster,pops,valid,end)
    structures = export_structures(staging,xyz,g,data,selected,cluster,anchor)
    pd.DataFrame({**data,"dihedral_cluster":cluster["dihedral"][0]+1,"rmsd_cluster":cluster["rmsd"][0]+1,
                  "PC1":cluster["pc"][:,0],"PC2":cluster["pc"][:,1]}).to_csv(staging/"frame_observables.csv",index=False)
    metadata = {"ns_per_replica":end,"frame_interval_ps":STRIDE_PS,"analysis_burn_in_ps":BURN_PS,
                "validated_frames":len(xyz),"frames_after_burn_in":int(valid.sum()),"validated_blocks_per_replica":end*1000//BLOCK_PS,
                "torsion_indices_zero_based":g.torsions,"n_representative_conformers":len(structures),
                "ring_order_zero_based":g.ring,"PCA_explained_variance":cluster["pca_variance"].tolist(),
                "dihedral_clustering":"K-means on unweighted sine/cosine pairs, 300 time-stratified training frames per replica",
                "RMSD_clustering":"Exact optimal heavy-atom RMSD and average linkage, same training frame subset",
                "reported_cluster_ids":"Shared model fit at the latest available milestone, all cutoffs assigned to this model",
                "uncertainty":"Initial positive monotone autocorrelation pairs and nonoverlapping block bootstrap with width at least 1 ns or twice g, limited to four blocks minimum"}
    switches = {}
    for r in REPLICAS:
        marker = DEST/r/"platform_migration"/"migration.json"
        if marker.is_file():
            migration = json.loads(marker.read_text())
            if migration["boundary_ps"] < end * 1000:
                switches[r] = migration
    metadata["platform_migrations"] = switches
    (staging/"analysis_metadata.json").write_text(json.dumps(metadata,indent=2)+"\n")
    report(staging,end,stats,cluster,structures,pops,discovery,data)
    if switches:
        report_path = staging/"report.md"
        report_text = report_path.read_text()
        boundaries = ", ".join(f"{name} at {record['boundary_ps']/1000:.3f} ns"
                               for name, record in switches.items())
        note = (f"OpenMM continued on OpenCL after a documented CPU state transfer: {boundaries}. "
                "Coordinates, velocities and box lengths were retained within numerical precision. "
                "The OpenCL Langevin and barostat random streams were reinitialized. ")
        report_path.write_text(report_text.replace("## Coverage and slow coordinates",
                                                  note + "\n\n## Coverage and slow coordinates",1))
    enrich(staging, end)
    staging.rename(destination)
    publish_report(destination)
    print(f"Completed {end} ns analysis and {len(structures)} conformers in {destination}",flush=True)


def available():
    milestones = [20]
    for end in MILESTONES[1:]:
        ready = True
        for name in REPLICAS:
            progress = DEST/name/"progress.json"
            if not progress.exists() or json.loads(progress.read_text())["completed_ps"] < end*1000:
                ready = False
        if not ready:
            break
        milestones.append(end)
    return milestones


def watch():
    while True:
        cuts = available()
        for end in cuts:
            analyze(end)
        if cuts[-1]==100:
            return
        for r in REPLICAS:
            progress = DEST/r/"progress.json"
            completed = progress.exists() and json.loads(progress.read_text())["completed_ps"] >= 100000
            if completed:
                continue
            states = [subprocess.run(["systemctl","--user","is-active",f"liten-charmm-100ns-{kind}{r}.service"],
                                     capture_output=True,text=True).stdout.strip() for kind in ("","gpu-")]
            pending = DEST/r/"gpu_switch_pending.json"
            transitioning = pending.exists() and time.time() - pending.stat().st_mtime < 180.
            if not transitioning and not any(state in {"active","activating","reloading","deactivating"}
                                             for state in states):
                raise RuntimeError(f"Production stopped early for {r}: {states}")
        time.sleep(45)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ns",type=int,choices=MILESTONES,default=20)
    parser.add_argument("--watch",action="store_true")
    args=parser.parse_args()
    plt.rcParams.update({"font.size":9,"axes.spines.top":False,"axes.spines.right":False,"pdf.fonttype":42})
    if args.watch:
        watch()
    else:
        if args.ns not in available():
            parser.error("Requested common production milestone is still running")
        analyze(args.ns)
