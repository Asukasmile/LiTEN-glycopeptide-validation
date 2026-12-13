"""Build independent LiTEN-FF geometric test sets from completed CHARMM trajectories."""

import argparse
import json
from pathlib import Path
import tempfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from openmm import unit
from openmm.app import PDBFile
import pandas as pd

from analyze_replicas import COLORS
from extended_replica_geometry import N_SOLUTE, REPLICAS, SYSTEM, align, geometry
from extended_replica_statistics import BINS, BURN_PS, wrap
from run_md import dihedral
from independent_conformer_inputs import (
    ARCHIVE, CHART_LABELS, CORE_GAP_PS, INPUT, PRIOR_DUPLICATE_A, SEPARATED_PS,
    STATES, STRIDE_PS, SUSTAINED_PS, WORKSPACE, exclude_old, load_inputs,
    source_for, state_codes, state_statistics, table, visits,
)
from independent_conformer_selection import (
    MIN_DUPLICATE_A, TIER_LIMITS, centered_coordinates, choose_A, choose_B, features, state_fit,
)

OUT = ARCHIVE / "independent_liten_test_sets"


def save(fig, out, name):
    fig.savefig(out/f"{name}.png",dpi=300)
    fig.savefig(out/f"{name}.pdf")
    plt.close(fig)


def state_plots(out, frame, stats, cluster):
    fig, ax = plt.subplots(figsize=(9.5,4.2),layout="constrained")
    for i,replica in enumerate(REPLICAS):
        r = stats[stats.replica==replica]
        vals = 100*r.saved_frame_fraction.to_numpy()
        ax.bar(np.arange(9)+(i-1)*.25,np.r_[vals,100-vals.sum()],width=.24,
               color=COLORS[i],label=f"Replica {i+1}")
    ax.set(xlabel="Combination of linkage and Asn side-chain cores",ylabel="Saved-frame fraction (%)")
    ax.set_xticks(np.arange(9), [*CHART_LABELS,"Outside cores"],rotation=25,ha="right")
    ax.legend(frameon=False)
    ax.set_title("Observed combination-state populations by replica")
    save(fig,out,"replica_state_populations")

    fig,axes = plt.subplots(2,4,figsize=(12,5.5),sharey=True,layout="constrained")
    for code,ax in enumerate(axes.flat):
        data=cluster[cluster.state_code==code]
        for i,replica in enumerate(REPLICAS):
            view=data[data.replica==replica]
            ax.bar(view.cluster_id+(i-1)*.25,view.fraction_within_state*100,width=.24,
                   color=COLORS[i],label=f"Replica {i+1}")
        ax.set(title=CHART_LABELS[code],xlabel="State-local cluster",ylim=(0,105))
        ax.set_xticks(sorted(data.cluster_id.unique()))
        if code%4==0:
            ax.set_ylabel("Within-state frames (%)")
    axes.flat[0].legend(frameon=False,fontsize=7)
    fig.suptitle("State-local clusters from periodic angles and heavy-atom RMSD")
    save(fig,out,"state_cluster_distributions")

    fig,axes = plt.subplots(2,2,figsize=(8.5,6.9),layout="constrained")
    keys=("linkage_phi","linkage_psi","asn_chi1","asn_chi2")
    labels=dict(zip(keys,("Glycosidic φ","Glycosidic ψ","Asn χ₁","Asn χ₂")))
    for ax,(x,y) in zip(axes.flat,((keys[0],keys[1]),(keys[0],keys[2]),(keys[0],keys[3]),(keys[2],keys[3]))):
        v = np.histogram2d(wrap(frame[x]),wrap(frame[y]),bins=(BINS,BINS))[0]
        p=v/v.sum()
        im=ax.pcolormesh(BINS,BINS,np.ma.masked_equal(p.T,0.),cmap="viridis")
        ax.set(xlabel=labels[x]+" (°)",ylabel=labels[y]+" (°)",aspect="equal")
        for k,draw in ((x,ax.axvline),(y,ax.axhline)):
            bounds = {"linkage_phi":(-25,25),"asn_chi1":(-150,-90,-30,150),"asn_chi2":(-25,25)}.get(k,())
            for angle in bounds:
                draw(angle,c="#9c6280",lw=.55,ls="--",alpha=.8)
        fig.colorbar(im,ax=ax,label="Observed probability per bin")
    fig.suptitle("Joint angular distributions and combination-state boundaries")
    save(fig,out,"joint_state_distributions")


def overlay(out, chosen, frame, xyz, g):
    fig,axes=plt.subplots(2,4,figsize=(13,6.2),layout="constrained")
    edges=[(a,b) for a,b in g.bonds if a in g.heavy and b in g.heavy]
    for code,axis in enumerate(axes.flat):
        ids=[i for i in chosen if frame.at[i,"state_code"]==code]
        axis.set(title=CHART_LABELS[code],aspect="equal")
        axis.set_axis_off()
        if not ids:
            axis.text(.5,.5,"No selected structures",transform=axis.transAxes,ha="center")
            continue
        aligned=align(xyz[ids],xyz[ids[0]],g.backbone)
        center=aligned[:,g.backbone].mean(axis=(0,1))
        atoms=aligned[:,g.heavy].reshape(-1,3)-center
        _,_,vec=np.linalg.svd(atoms,full_matrices=False)
        projection=(aligned-center)@vec[:2].T
        for n,coords in enumerate(projection):
            color=COLORS[n%3]
            for a,b in edges:
                axis.plot(coords[[a,b],0],coords[[a,b],1],c=color,lw=1.01,alpha=.71)
        axis.autoscale()
    fig.suptitle("Dataset A structures overlaid after peptide-backbone alignment")
    save(fig,out,"representative_structure_overlays")


def clusters_csv(frame):
    rows=[]
    for (state,cluster),block in frame[frame.state_code>=0].groupby(["state_code","cluster"],sort=True):
        for rep in (*REPLICAS,"pooled"):
            f=block if rep=="pooled" else block[block.replica==rep]
            total=((frame.state_code==state)&((frame.replica==rep)|(rep=="pooled"))).sum()
            rows.append(dict(state_code=state,state_label=CHART_LABELS[state],cluster_id=cluster,
                             replica=rep,state_frames=int(total),cluster_frames=len(f),
                             fraction_within_state=len(f)/total if total else 0.))
    return pd.DataFrame(rows)


def export(out, chosen, matches, frame, coords, g):
    top = PDBFile(str(SYSTEM/"solute.pdb")).topology
    labels = [a.element.symbol for a in top.atoms()]
    torsion_arrays = g.torsions
    conformers = out/"conformers"
    conformers.mkdir()
    ids = {i:f"A{j:02d}" for j,i in enumerate(chosen,1)}
    extra = [i for i in dict.fromkeys(row[k] for row in matches for k in ("i","j")) if i not in ids]
    ids.update({i:f"B{j:02d}" for j,i in enumerate(extra,1)})
    records = []
    for i,name in ids.items():
        row = frame.loc[i]
        x = coords[i].astype(float)
        calculated = np.array([dihedral(x,k) for k in torsion_arrays.values()])
        if np.max(np.abs(wrap(calculated-row[list(torsion_arrays)].to_numpy(dtype=float)))) > .05:
            raise ValueError(f"Exported geometry angles disagree with source metadata for {name}")
        path, slot = source_for(row.replica,int(row.time_ps))
        with (conformers/f"{name}.pdb").open("x") as handle:
            PDBFile.writeFile(top,x*unit.angstrom,handle,keepIds=True)
        with (conformers/f"{name}.xyz").open("x") as handle:
            handle.write(f"{N_SOLUTE}\n{name} charge=0 multiplicity=1 units=angstrom {row.replica} frame={row.frame_id} time_ps={row.time_ps} unoptimized\n")
            for symbol,p in zip(labels,x):
                handle.write(f"{symbol:2s} {p[0]:.9f} {p[1]:.9f} {p[2]:.9f}\n")
        codes = STATES[int(row.state_code)]
        reuse = [p["pair_id"] for p in matches if i in {p["i"],p["j"]}]
        records.append(dict(conformer_id=name,dataset_A=i in chosen,dataset_B=bool(reuse),replica=row.replica,
                            frame_id_zero_based=int(row.frame_id),time_ps=int(row.time_ps),state_code=int(row.state_code),
                            phi_sign=codes[0],chi1_rotamer=codes[1],chi2_sign=codes[2],
                            cluster_id=f"S{row.state_code}_C{row.cluster}",visit_id=int(row.visit_id),
                            separated_visit_group=int(row.separated_visit),phi_episode=int(row.phi_episode),
                            source_dcd=str(path.resolve().relative_to(WORKSPACE)),source_block_frame_zero_based=slot,
                            pdb_file=f"conformers/{name}.pdb",xyz_file=f"conformers/{name}.xyz",
                            minimum_previous_diagnostic_RMSD_A=row.prior_min_heavy_RMSD_A,
                            selection_reason=chosen.get(i,"supplemental torsion-matched pair endpoint"),
                            matched_pairs=";".join(reuse),**{key:row[key] for key in torsion_arrays},
                            ring_Q_A=row.ring_Q_A,ring_theta_deg=row.ring_theta_deg,
                            ring_phase_deg=row.ring_phase_deg))
    all_frames = pd.DataFrame(records)
    table(out/"unique_conformers.csv",all_frames)
    table(out/"dataset_A.csv",all_frames[all_frames.dataset_A])
    for result in matches:
        a,b = result.pop("i"),result.pop("j")
        result.update(conformer_A=ids[a],conformer_B=ids[b],
                      replica_A=frame.at[a,"replica"],replica_B=frame.at[b,"replica"],
                      time_A_ps=int(frame.at[a,"time_ps"]),time_B_ps=int(frame.at[b,"time_ps"]),
                      target_A_deg=frame.at[a,result["target_dihedral"]],
                      target_B_deg=frame.at[b,result["target_dihedral"]])
    table(out/"dataset_B_pairs.csv",matches)
    return all_frames


def report(out, frame, stats, a, pairs, unique, events, phi):
    tot=stats[stats.replica=="pooled"]
    positive=phi[phi.phi_sign=="positive"]
    text=["# 独立糖肽构象测试集","",
          "数据来自完整糖肽 Ac–Asn(βGlcNAc)–Ala–Thr–NHMe 的三条 100 ns 无约束 CHARMM 显式水轨迹。每条排除初始 0.5 ns，以 5 ps 保存步长分析，共 "+f"**{len(frame):,}** 帧。筛选脚本仅读取几何、轨迹出处和已有诊断集的坐标。测试对象为 pretrained 和 QCell fine-tuned LiTEN-FF。","",
          "## 联合状态与有效访问","",
          "φ 的核心区为 ≤−25° 和 ≥25°。χ₁ 的 gauche− 核心为 −90° 至 −30°，trans 为 |χ₁|≥150°。χ₂ 按观测到的正负两侧分布采用 ≤−25° 和 ≥25°。三项同时进入核心才分配组合状态。ψ 始终是连续角度。χ₂ 边界的 ±20°、±25°、±30° 敏感性见 [state_threshold_sensitivity.csv](state_threshold_sensitivity.csv)。布居的分母包含核心区之外的帧。","",
          "| 状态 | 核心帧数 | R1 / R2 / R3 帧比例 | 持续访问 / 间隔访问 | 最长访问跨度 (ps) | A 构象 |",
          "|---|---:|---:|---:|---:|---:|"]
    for v in tot.itertuples():
        reps=[stats[(stats.state_code==v.state_code)&(stats.replica==r)].saved_frame_fraction.iloc[0] for r in REPLICAS]
        n=sum(frame.at[i,"state_code"]==v.state_code for i in a)
        longest=str(int(v.sustained_span_max_ps)) if pd.notna(v.sustained_span_max_ps) else "—"
        text.append(f"| {v.state_label} | {v.state_frames:,} | {' / '.join(f'{100*x:.2f}%' for x in reps)} | {v.sustained_visits} / {v.time_separated_visits} | {longest} | {n} |")
    text+=["","访问在同一核心状态下允许跨越 ≤100 ps 的未分类间隙，遇到其他核心状态即分开。持续访问至少含 50 ps 的核心帧。间隔访问指同一 Replica、同一状态下相距至少 1 ns 的持续访问组，是筛选用的操作性独立指标。表中的最长跨度含短间隙，核心内停留时间另见 CSV。初始与末端区间在访问表中标有截断。","",
           f"三条轨迹一共观察到 **{len(events)} 次**正负 φ 核心交换。正 φ 核心帧只来自 **{len(positive)} 段**较长的 φ 访问。"]
    for ep in positive.itertuples():
        text.append(f"- {ep.replica} 的正 φ 段自 {ep.first_core_ps/1000:.3f} ns 起，区间至 {ep.last_interval_ps/1000:.3f} ns"+("，左端截断。" if ep.left_censored else "。"))
    text+=["","同一正 φ 段内出现的多个 χ₁/χ₂ 组合，仍可能共享同一个慢变量历史。这里的帧比例和构象库用于覆盖采样到的结构，平衡概率需要更充分的独立交换。","",
           "## Dataset A 与 Dataset B","",
           f"- **A 包含 {len(a)} 个代表构象。** 每个状态先取状态 medoid，再优先选结构有差异的快照，结合 Replica、访问过程、状态内 Cluster 和时间间隔。无法满足间隔与几何差异的稀有状态按实际可用数保留。",
           "- 状态内聚类将全部关键二面角编码为 sine/cosine，并与刚体对齐后的整糖肽重原子 RMSD 等权结合。两项分别按状态内训练帧的中位距离缩放。多初值 k-medoids 的候选数及轮廓系数见 [cluster_model_selection.csv](cluster_model_selection.csv)。",
           f"- **B 包含 {len(pairs)} 对。** 同一 Pair 只翻转一个目标核心标签，连续匹配其他连接区二面角、六个主链二面角和骨架 RMSD。两端的原始糖环差异也随表保存。",
           "- 优先级是严格几何门槛、不同正 φ 访问、复用 A 和已选端点，以及不同组合背景和 Replica。较宽匹配层的阈值和每对残余差异均可审计。配对是对实际快照的对照，端点间的能差还可能包含其他几何差异。",
           f"- A 和 B 合计 **{len(unique)} 个唯一坐标**。B 共复用了 A 的 **{len(unique[unique.dataset_A & unique.dataset_B])} 个不同构象**；旧诊断坐标与新测试集通过原始帧和重原子 RMSD 去重，旧结果单独在 [prior_diagnostic_index.csv](prior_diagnostic_index.csv) 中索引。","",
           "| 配对 | 目标角变化 | 肽骨架 RMSD | 匹配层 | 复用 A 的端点数 |",
           "|---|---:|---:|---|---:|"]
    for p in pairs:
        text.append(f"| {p['pair_id']} | {p['target_A_deg']:.1f}° → {p['target_B_deg']:.1f}° | {p['backbone_RMSD_A']:.2f} Å | {p['matching_tier']} | {p['reused_A_endpoints']} |")
    text += ["", "## 稀有状态的使用范围", "", "A 按组合状态覆盖几何多样性，其各状态频数不作为热力学权重。"]
    for row in tot.itertuples():
        if row.time_separated_visits > 1:
            continue
        selected = unique[(unique.state_code==row.state_code)&unique.dataset_A]
        if selected.empty:
            continue
        observations = ", ".join(f"{item.conformer_id}（{item.replica}，{item.time_ps/1000:.3f} ns"
                                  + ("，短时核心片段" if item.separated_visit_group<0 else "，持续核心访问") + ")"
                                  for item in selected.itertuples())
        text.append(f"- {row.state_label} 只有 {row.time_separated_visits} 个时间间隔访问组。A 中保留 {observations}。这些构象提供几何覆盖。")
    text += ["","[Dataset A](dataset_A.csv) · [Dataset B](dataset_B_pairs.csv) · [唯一构象清单](unique_conformers.csv) · [组合状态布居图](replica_state_populations.png) · [结构叠合图](representative_structure_overlays.png)",""]
    (out/"ANALYSIS_REPORT.md").write_text("\n".join(text))


def main(output):
    if output.exists():
        raise FileExistsError(f"Use a new analysis output directory: {output}")
    stage = Path(tempfile.mkdtemp(dir=output.parent,prefix=f".{output.name}-"))
    g = geometry()
    frame, coords = load_inputs(g)
    residence, phi = visits(frame)
    stats = state_statistics(frame,residence)
    table(stage/"state_statistics.csv",stats)
    table(stage/"state_visits.csv",residence)
    table(stage/"phi_episodes.csv",phi)
    raw = pd.read_csv(INPUT/"transition_events.csv")
    edges = raw[(raw.cutoff_ns==100)&(raw.angle=="linkage_phi")]
    if len(edges) != int(len(phi)-len(REPLICAS)):
        raise ValueError("φ episode count did not match the validated trajectory analysis")
    table(stage/"phi_core_transitions.csv",edges)
    threshold = []
    for cut in (20.,25.,30.):
        states=state_codes(*(frame[k].to_numpy() for k in ("linkage_phi","asn_chi1","asn_chi2")),chi2_cut=cut)
        for r in REPLICAS:
            for state in range(-1,8):
                threshold.append(dict(chi2_core_deg=cut,replica=r,state_code=state,
                                      frame_count=int(np.sum((frame.replica==r)&(states==state)))))
    table(stage/"state_threshold_sensitivity.csv",threshold)

    centered = centered_coordinates(coords,g.heavy)
    bb = centered_coordinates(coords,g.backbone)
    catalog = exclude_old(frame,centered,g)
    table(stage/"prior_diagnostic_index.csv",catalog)
    print(f"Removed {int(frame.excluded_prior.sum())} frames from test selection due to prior provenance or geometry.",flush=True)
    periodic = features(frame,g.torsions)
    labels, fits, selection = state_fit(frame,centered,periodic)
    frame["cluster"] = labels
    a = choose_A(frame,centered,periodic,fits)
    matches, counts = choose_B(frame,centered,bb,a)
    table(stage/"pair_candidate_counts.csv",counts)
    if not 20<=len(a)<=30:
        print(f"Geometry criteria yielded {len(a)} Dataset A entries",flush=True)
    cluster = clusters_csv(frame)
    table(stage/"cluster_distributions.csv",cluster)
    table(stage/"cluster_model_selection.csv",selection)
    table(stage/"frame_state_assignments.csv",frame[["replica","frame_id","time_ps","state_code","cluster","phi_episode",
          "visit_id","separated_visit",*g.torsions,"prior_exact_frame","prior_min_heavy_RMSD_A","excluded_prior"]])
    unique = export(stage,a,matches,frame,coords,g)
    state_plots(stage,frame,stats,cluster)
    overlay(stage,a,frame,coords,g)
    report(stage,frame,stats,a,matches,unique,edges,phi)
    meta = dict(burn_in_ps=BURN_PS,stride_ps=STRIDE_PS,minimum_visit_core_time_ps=SUSTAINED_PS,
                bridged_intermediate_gap_ps=CORE_GAP_PS,separated_visit_interval_ps=SEPARATED_PS,
                minimum_prior_distance_A=PRIOR_DUPLICATE_A,minimum_selected_distance_A=MIN_DUPLICATE_A,
                pair_tier_columns=["psi_max_deg","other_link_angle_max_deg","backbone_RMSD_max_A",
                                   "backbone_torsion_rms_max_deg","max_backbone_torsion_gap_deg"],
                pair_tier_limits=TIER_LIMITS,source=str(INPUT.relative_to(WORKSPACE)),
                dataset_A=len(a),dataset_B_pairs=len(matches),unique_coordinates=len(unique))
    (stage/"dataset_metadata.json").write_text(json.dumps(meta,indent=2)+"\n")
    (stage/"REPRODUCE.md").write_text(
        "# Regenerate the geometry test sets\n\n"
        "From `test/`, run `python -B glycopeptide_baseline/build_independent_conformer_test_sets.py "
        "--output glycopeptide_baseline/replicas_100ns/independent_liten_test_sets_reproduced`. "
        "Use the existing LiTEN environment with NumPy, SciPy, Pandas, scikit-learn, MDTraj, OpenMM and Matplotlib. "
        "The original DCD archives and prior diagnostic XYZ files are expected at their repository locations.\n")
    stage.rename(output)
    print(f"Wrote {len(a)} representatives, {len(matches)} matched pairs, {len(unique)} unique geometries to {output}",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,default=OUT)
    args=parser.parse_args()
    plt.rcParams.update({"font.size":9,"axes.spines.top":False,"axes.spines.right":False,"pdf.fonttype":42})
    main(args.output.resolve())
