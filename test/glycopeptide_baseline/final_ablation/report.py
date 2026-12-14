"""Render checkpoint and graph ablations once the evaluation receipts exist."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from evaluate import ROOT, prior


plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "axes.axisbelow": True, "grid.alpha": .23,
                     "svg.fonttype": "none", "pdf.fonttype": 42})
COLORS = ["#24567b", "#b65435", "#138173", "#765388"]


def table(name):
    return pd.read_csv(ROOT/f"{name}.csv")


def save(fig, name):
    where = ROOT/"figures"
    where.mkdir(exist_ok=True)
    for extension in ("png","svg","pdf"):
        fig.savefig(where/f"{name}.{extension}",dpi=300,bbox_inches="tight",facecolor="white")
    plt.close(fig)


def figures(scores, runs, labels):
    fig, axes = plt.subplots(1,3,figsize=(10.4,3.6),layout="constrained")
    for ax, domain, name in zip(axes,("qcell","spice_combined","glyco_A"),
                                ("QCell validation","SPICE retention","Glycopeptide A")):
        values=scores.query("graph=='A' and domain==@domain").set_index("run").loc[runs,"force_mae"]
        bars=ax.bar(range(len(runs)),values,color=COLORS)
        ax.bar_label(bars,fmt="%.2f",padding=3,fontsize=8)
        ax.set(title=name,xticks=range(len(runs)),xticklabels=labels,ylabel="Force MAE (kcal/mol/Å)")
        ax.tick_params(axis="x",labelrotation=25)
        ax.margins(y=.19)
    save(fig,"01_loss_ablation")
    fig,axes=plt.subplots(1,3,figsize=(10.4,3.55),layout="constrained")
    frozen=scores.query("graph=='A' and domain=='glyco_A'").set_index("run").loc[runs]
    for ax,key,title,unit in zip(axes,("energy_centered_mae","gap_mae","torque_mae"),
        ("Centered energy MAE","Matched energy-gap MAE","Torsional torque MAE"),
        ("kcal/mol","kcal/mol","kcal/mol/rad")):
        bars=ax.bar(range(len(runs)),frozen[key],color=COLORS)
        ax.bar_label(bars,fmt="%.2f",padding=3,fontsize=8)
        ax.set(title=title,xticks=range(len(runs)),xticklabels=labels,ylabel=unit)
        ax.tick_params(axis="x",labelrotation=25)
        ax.margins(y=.19)
    save(fig,"05_glycopeptide_energy_and_torque")
    fig,axes=plt.subplots(2,3,figsize=(10.4,6.1),layout="constrained")
    for column,domain in enumerate(("qcell","spice_combined","glyco_A")):
        rows=scores.query("domain==@domain and graph=='A'").set_index("run")
        steps={"pretrained":0,**{f"fdelta_step_{i:06d}":i for i in (10,100,500)},
               **{f"fdelta_epoch_{i:02d}":5500*i for i in range(1,6)}}
        for row,(key,label) in enumerate((("force_mae","Force MAE (kcal/mol/Å)"),
                                           ("force_regression_slope","Force regression slope"))):
            ax=axes[row,column]
            series=[(step, rows.loc[run,key]) for run,step in steps.items() if run in rows.index]
            ax.plot(*zip(*series),"o-",color=COLORS[3],label="F+ΔE")
            ax.scatter(27500,rows.loc["efd_best",key],marker="D",color=COLORS[2],label="E+F+ΔE")
            ax.set(xscale="symlog",xlabel="Optimizer step",ylabel=label)
            if row==0:
                ax.set_title(("QCell validation","SPICE retention","Glycopeptide A")[column])
            else:
                ax.axhline(1,color="#666",ls="--",lw=.8)
    axes[0,0].legend(frameon=False)
    save(fig,"02_checkpoint_trajectory")
    graph=scores.query("run.str.startswith('graph_') and domain=='glyco_A'",engine="python")
    senior=("graph_pretrained","graph_ef_best","graph_efd_best","graph_fdelta")
    fig,axes=plt.subplots(1,3,figsize=(11.2,3.5),layout="constrained")
    for ax,metric,label in zip(axes,("force_mae","gap_mae","torque_mae"),
        ("Force MAE (kcal/mol/Å)","Energy-gap MAE (kcal/mol)","Torque MAE (kcal/mol/rad)")):
        for i,g in enumerate(("A","B")):
            values=graph[graph.graph==g].set_index("run").loc[list(senior),metric]
            ax.bar(np.arange(4)+(i-.5)*.34,values,width=.34,color=COLORS[i],label=f"Graph {g}")
        ax.set(xticks=range(4),xticklabels=labels,ylabel=label)
        ax.tick_params(axis="x",labelrotation=25)
    axes[0].legend(frameon=False)
    save(fig,"03_neighbor_graph_errors")
    sens=table("neighbor_sensitivity").query("run=='graph_pretrained' and trial!='repeat'")
    fig,axes=plt.subplots(1,2,figsize=(8.1,3.6),layout="constrained")
    tests=("rotation","permutation","perturbation")
    for ax,key,label in zip(axes,("changed_edges","force_component_mae"),("Changed directed edges","Force change MAE (kcal/mol/Å)")):
        for i,g in enumerate(("A","B")):
            x=sens[sens.graph==g].groupby("trial")[key].median().reindex(tests)
            ax.bar(np.arange(3)+(i-.5)*.34,x,width=.34,color=COLORS[i],label=f"Graph {g}")
        ax.set(xticks=range(3),xticklabels=[s.capitalize() for s in tests],ylabel=label)
    axes[0].legend(frameon=False)
    save(fig,"04_graph_sensitivity")
    bins=table("force_bin_metrics").query("domain=='glyco_A' and graph=='A'")
    fig,axes=plt.subplots(1,2,figsize=(9.4,3.65),layout="constrained")
    for ax,key,ylabel in zip(axes,("mae","regression_slope"),("Force MAE (kcal/mol/Å)","Force regression slope")):
        for model,label,color in zip(runs,labels,COLORS):
            values=bins.loc[bins.run==model]
            ax.plot(values.bin,values[key],"o-",color=color,label=label)
        ax.tick_params(axis="x",labelrotation=25)
        ax.set(xlabel="DFT force magnitude percentile",ylabel=ylabel)
    axes[1].axhline(1,color="#666",ls="--",lw=.8)
    axes[0].legend(frameon=False)
    save(fig,"06_force_magnitude_bins")


def report():
    scores=table("epoch_metrics")
    selection=json.loads((ROOT/"selection.json").read_text())
    best=f"fdelta_epoch_{selection['selected_epoch']:02d}"
    expected={f"fdelta_epoch_{i:02d}" for i in range(1,6)}|{f"fdelta_step_{i:06d}" for i in (10,100,500)}
    expected|={"graph_pretrained","graph_ef_best","graph_efd_best","graph_fdelta"}
    if not expected.issubset(scores.run):
        raise RuntimeError(f"Missing evaluations: {sorted(expected-set(scores.run))}")
    best_runs=["pretrained","ef_best","efd_best",best]
    labels=["Pretrained","E+F","E+F+ΔE","F+ΔE"]
    figures(scores,best_runs,labels)
    g=scores.query("graph=='A' and domain=='glyco_A'").set_index("run")
    q=scores.query("graph=='A' and domain=='qcell'").set_index("run")
    s=scores.query("graph=='A' and domain=='spice_combined'").set_index("run")
    end="fdelta_epoch_05"
    cfg=json.loads((ROOT/"training/config.json").read_text())
    cfg.update(seed=2026,pair_seed="2026 + zero-based epoch",batch_size=2,optimizer="AdamW",
               weight_decay=1e-8,gradient_clip_norm=1,steps_per_epoch=5500,split_counts=[11000,1400,1100],
               initialization="LiTEN_SPICE.model",split_sha256=prior.sha(ROOT/"training/split.json"),
               original_checkpoint_sha256=prior.sha(prior.CHECKPOINTS["pretrained"]))
    prior.save_json(cfg, ROOT/"training_config.json")
    graphs=table("neighbor_graph_metrics").query("run=='graph_pretrained'")
    cap=json.loads((ROOT/"predictions/graph_pretrained_status.json").read_text())["graph_cap"]
    perf=table("neighbor_performance")
    sens=table("neighbor_sensitivity")
    parity=table("device_parity")
    graph_scores=scores.query("domain=='glyco_A'").set_index(["run","graph"])
    lines=["# LiTEN-FF 前期研究最终消融","","## 绝对能量项消融","",
        f"F+ΔE 从原始 LiTEN-SPICE 开始，用原划分和配对策略训练 5 轮，共 27,500 次更新。"
        f"评估了所有 5 个 epoch 和第 10、100、500 步权重。QCell validation 按原标准选中第 {selection['selected_epoch']} 轮。"
        "下表中的 F+ΔE 第 5 轮用于同轮次比较。", "",
        "| 模型 | 糖肽中心化 E MAE | 糖肽 ΔE MAE | 糖肽力 MAE | 糖肽力斜率 | 糖肽力矩 MAE | QCell 力 MAE | SPICE 力 MAE |",
        "|---|---:|---:|---:|---:|---:|---:|---:|"]
    models=[*zip(best_runs,labels)]
    if best!=end:
        models.append((end,"F+ΔE epoch 5"))
    for run,label in models:
        x=g.loc[run]
        lines.append(f"| {label} | {x.energy_centered_mae:.3f} | {x.gap_mae:.3f} | {x.force_mae:.3f} | "
                     f"{x.force_regression_slope:.3f} | {x.torque_mae:.3f} | {q.loc[run,'force_mae']:.3f} | {s.loc[run,'force_mae']:.3f} |")
    efd=g.loc["efd_best"]
    f=g.loc[end]
    lines.extend(["","能量单位为 kcal/mol，力为 kcal/mol/Å，力矩为 kcal/mol/rad。糖肽能量与力使用 A 的 24 帧，"
        "能差与力矩使用 B 的 9 对。SPICE 合计 729 帧，含 120 个官方二肽构象。", "",
        f"历史预测和早期糖肽预测沿用 CPU 结果，其余新评估移至 CUDA。相同输入和权重的数值抽检中，"
        f"能量及力分量的最大差分别为 {parity.max_energy_difference_kcal_mol.max():.4f} kcal/mol 和 "
        f"{parity.max_force_difference_kcal_mol_A.max():.4f} kcal/mol/Å，边集合一致。", "",
        f"同为第 5 轮，去除绝对能量项后，QCell 验证中心化 E MAE 从 {q.loc['efd_best','energy_centered_mae']:.3f} 变为 "
        f"{q.loc[end,'energy_centered_mae']:.3f}，SPICE 力 MAE 从 {s.loc['efd_best','force_mae']:.3f} 变为 {s.loc[end,'force_mae']:.3f}，"
        f"糖肽力 MAE 从 {efd.force_mae:.3f} 变为 {f.force_mae:.3f}，糖肽力方向余弦从 {efd.force_mean_cosine:.3f} 变为 {f.force_mean_cosine:.3f}。"
        "数据基准差异和共享网络参数漂移仍是机制假设，消融只检验去掉这一损失项后发生的变化。", "",
        f"QCell validation 中，各化学身份的平均能量偏移取中位数后，E+F+ΔE 为 "
        f"{q.loc['efd_best','energy_median_energy_offset']:+.1f} kcal/mol，F+ΔE 第 5 轮为 "
        f"{q.loc[end,'energy_median_energy_offset']:+.1f} kcal/mol。中心化能量和绝对基准的变化应分别解读。", "",
        f"早期轨迹显示不同域的指标在不同时间改善。第 100 步，糖肽力 MAE 从预训练的 {g.loc['pretrained','force_mae']:.3f} 降到 "
        f"{g.loc['fdelta_step_000100','force_mae']:.3f}，斜率为 {g.loc['fdelta_step_000100','force_regression_slope']:.3f}。"
        f"同一步 SPICE 力 MAE 已从 {s.loc['pretrained','force_mae']:.3f} 升到 {s.loc['fdelta_step_000100','force_mae']:.3f}。"
        f"从第 1 到第 5 轮，QCell 验证力 MAE 继续下降，而糖肽力 MAE 从 {g.loc['fdelta_epoch_01','force_mae']:.3f} 上升到 {f.force_mae:.3f}。"
        "这些是冻结诊断集上的事后观察，选模仍沿用 QCell 验证规则。由于缺失 E+F+ΔE 的早期权重，无法判定早期改善是否由移除绝对能量项带来。", "",
        "## 邻居图消融", "",
        f"现有模型前向接口要求显式边。Graph B 将旧版原生 `radius_graph` 调用生成的边送入同一前向，使用 checkpoint 的 5 Å 半径与 {cap} 邻居上限。"
        "原生调用默认 source-to-target，查询中心位于边张量第二行，而现有消息聚合用第一行索引。对稠密双向图两方向等价，截断后必须区分。"
        "CUDA 核按原子索引顺序保留首批半径内邻居，CPU 核使用未排序的 KD-tree 搜索。实测图使用 CUDA。"
        " [CUDA 源码](https://github.com/rusty1s/pytorch_cluster/blob/1.6.3/csrc/cuda/radius_cuda.cu) · [CPU 源码](https://github.com/rusty1s/pytorch_cluster/blob/1.6.3/csrc/cpu/radius_cpu.cpp)", "",
        f"42 帧中全图共 {int(graphs.degree_A_target.sum()):,} 条有向边，Graph B 共 {int(graphs.degree_B_target.sum()):,} 条，"
        f"有 {int((graphs.omitted_target>0).sum()):,} 个原子-帧实例丢失至少一条入边，Graph B 保留 {int(graphs.self_edge_B.sum()):,} 个自环。", "",
        "| 模型 | 相对 E MAE A → B | ΔE MAE A → B | 力 MAE A → B | 力斜率 A → B | 力矩 MAE A → B |",
        "|---|---:|---:|---:|---:|---:|"])
    for run,label in zip(("graph_pretrained","graph_ef_best","graph_efd_best","graph_fdelta"),labels):
        a,b=graph_scores.loc[(run,"A")],graph_scores.loc[(run,"B")]
        cells=[f"{a[key]:.3f} → {b[key]:.3f}" for key in ("energy_mae","gap_mae","force_mae",
                                                         "force_regression_slope","torque_mae")]
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    pre_a,pre_b=graph_scores.loc[("graph_pretrained","A")],graph_scores.loc[("graph_pretrained","B")]
    lines.extend(["",f"预训练模型切到截断图后，相对能量 MAE 从 {pre_a.energy_mae:.2f} 变为 {pre_b.energy_mae:.2f} kcal/mol，"
                 f"力分量 MAE 从 {pre_a.force_mae:.2f} 变为 {pre_b.force_mae:.2f} kcal/mol/Å。"
                 "能量与力指标对图变化的响应并不相同。该对照检验的是已有权重在推理时换图，未用 Graph B 训练模型。"])
    for gname in ("A","B"):
        stress=sens.query("run=='graph_pretrained' and graph==@gname").groupby("trial").median(numeric_only=True)
        p=perf.query("run=='graph_pretrained' and graph==@gname").set_index("forces")
        lines.extend(["",f"Graph {gname} 的预训练模型中，旋转、原子重排及 0.001 Å RMS 扰动的边变化中位数分别为 "
                      f"{stress.loc['rotation','changed_edges']:.0f}、{stress.loc['permutation','changed_edges']:.0f}、"
                      f"{stress.loc['perturbation','changed_edges']:.0f}。能量及能量加力耗时中位数分别为 "
                      f"{p.loc[False,'median_ms']:.2f} 和 {p.loc[True,'median_ms']:.2f} ms，峰值增量显存分别为 "
                      f"{p.loc[False,'peak_allocated_delta_bytes']/2**20:.1f} 和 {p.loc[True,'peak_allocated_delta_bytes']/2**20:.1f} MiB。"])
    reordered=sens.query("run=='graph_pretrained' and trial=='permutation'").groupby("graph").force_component_mae.median()
    lines.extend(["", f"将相同坐标的原子重排后映射回原顺序，Graph B 的力分量变化中位数为 {reordered.loc['B']:.3f} kcal/mol/Å，"
                  f"Graph A 为 {reordered.loc['A']:.5f} kcal/mol/Å。这种输入顺序依赖是当前 CUDA 截断规则的实测表现。"])
    lines.extend(["", "## Implications for Novel Model Development", "",
        "- **Energy representation and loss function**。分子内能差和力对固定组成的能量基准平移不敏感。跨化学组成的绝对能量若用于训练，应把参考基线独立处理，并用消融结果检验其价值。",
        "- **Geometric feature representation**。保持旋转等变及原子重排一致性。对图构建与消息传递整体做不变性回归测试。",
        "- **Neighbor aggregation**。在糖基化连接区核对实际保留下的原子邻域和有向边约定。用结构一致性、误差和吞吐量共同选择邻居规则。",
        "- **Training data coverage**。训练与验证分开监测强力区、酰胺和糖基化连接区。用独立验证数据共同评估片段学习和原数据域保留，覆盖早期训练步。参考方法和结构覆盖的影响需要独立控制。",
        "- **Fragment-to-glycopeptide transferability**。片段内误差下降后继续检查完整连接环境、匹配能差及局部力矩。", "",
        "## Limitations and Unresolved Questions", "",
        "只有一个糖肽和一组训练随机种子。气相冻结几何结果只覆盖静态能量与力。SPICE 的训练重叠未知。历史早期微调权重缺失，只有 F+ΔE 可以完整追踪早期变化。"
        "当前 CUDA 截断实现及共享 GPU 性能样本仅适用于记录的环境。没有原始 SPICE 训练运行的邻居图证据。", "",
        "[总表](model_comparison.csv) · [逐权重评估](epoch_metrics.csv) · [区域误差](region_metrics.csv) · [图件](figures/)"])
    (ROOT/"ANALYSIS_REPORT.md").write_text("\n".join(lines)+"\n")


if __name__=="__main__":
    report()
