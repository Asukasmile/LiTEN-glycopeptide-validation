"""Write the evidence and limits of the checkpoint and retention comparison."""

import json

import numpy as np
import pandas as pd

from infer import BENCHMARK, OUT, TEST, save_json
from summarize import PRIMARY, RUNS, completed


DISPLAY={"pretrained":"预训练","ef_best":"E+F best","ef_last":"E+F epoch 5","efd_best":"E+F+ΔE best / epoch 5"}


def table(name):
    return pd.read_csv(OUT/f"{name}.csv")


def json_file(name):
    return json.loads((OUT/f"{name}.json").read_text())


def report():
    primary=table("comparison_summary").set_index("run")
    gap=table("gap_metrics")
    torque=table("torque_metrics")
    domains=table("comparison_domain")
    calibration=table("comparison_calibration").set_index("run")
    bins=table("comparison_bins").query("dataset=='A'")
    regional=table("comparison_region").query("dataset=='all'")
    geom=table("geometry_force_associations")
    drift=table("parameter_drift_layers").query("run=='efd_best'").set_index("layer")
    graph=table("glyco_neighbor_graph_audit")
    neighbor_cap=json_file("checkpoints")["settings"]["checkpoint_neighbor_cap"]
    interactions=drift.loc[drift.index.str.startswith("Interaction.")].relative_l2
    force_refs=table("reference_force_distributions").query("metric=='atom_vector_magnitude'").set_index("dataset")
    ef,efd=(json.loads((TEST/folder/"config.json").read_text())
            for folder in ("qcell_pair_control","qcell_pair_relative"))
    config_differences={key:[ef.get(key),efd.get(key)] for key in sorted(ef.keys()|efd.keys())
                        if ef.get(key)!=efd.get(key)}
    fd=table("force_finite_difference_summary").query("step_A==0.005").set_index("run")
    q=domains.query("domain=='qcell' and group=='all'").set_index("run")
    a=json_file("qcell_audit_status")
    d=json_file("qcell_near_duplicate_status")
    offsets=table("qcell_reference_offset_diagnostic").set_index("model")
    spice_sources={source:json_file(f"{source}_selection")
                   for source in ("spice","spice_supplement","spice_peptide")
                   if (OUT/f"{source}_selection.json").is_file()}
    status={r:{domain:completed(domain,r) for domain in ("glyco","qcell",*spice_sources)} for r in RUNS}
    if not spice_sources or not all(all(domains.values()) for domains in status.values()):
        raise ValueError("At least one checkpoint evaluation is incomplete")
    archive=pd.read_csv(BENCHMARK/"model_predictions.csv")
    replay=table("glyco_energy_comparison")
    forces=table("glyco_force_comparison")
    old_forces=pd.read_csv(BENCHMARK/"model_forces.csv")
    replay_check=[]
    for run, old in (("pretrained","pretrained"),("efd_best","qcell_finetuned")):
        e=replay.loc[replay.run==run].merge(archive.loc[archive.method==old],left_on="record_id",right_on="conformer_id",
                                                  validate="one_to_one")
        f=forces.loc[forces.run==run].merge(old_forces.loc[old_forces.method==old],
                       left_on=["record_id","index","element"],right_on=["conformer_id","index_zero_based","element"],
                       validate="one_to_one")
        de=float(np.max(abs(e.predicted_energy-e.energy_kcal_mol)))
        df=float(np.max(abs(f[["fx","fy","fz"]].to_numpy()-f[["fx_kcal_mol_A","fy_kcal_mol_A","fz_kcal_mol_A"]].to_numpy())))
        if len(e)!=42 or len(f)!=42*77 or de>1e-4 or df>1e-4:
            raise ValueError(f"Could not reproduce archived {run}: energy {de}, force {df}")
        replay_check.append(dict(run=run,max_energy_difference=de,max_force_component_difference=df))
    retention=domains.loc[domains.domain.str.startswith("spice")&domains.group.eq("all")]
    retention_id="spice_combined" if len(spice_sources)>1 else next(iter(spice_sources))
    rr=retention.loc[retention.domain==retention_id].set_index("run")
    if not all(r in rr.index for r in RUNS):
        raise ValueError("SPICE metrics are incomplete")
    summary_lines=[
        "# LiTEN-FF 微调退化分析", "",
        "**同轮次对照中，加入 ΔE 改善了纯 E+F 微调的糖肽结果。两套微调仍明显低估力幅值，并且在 SPICE retention 样本上的表现下降。**", "",
        "所有糖肽评估使用相同的 42 个冻结构象，以及已有 PBE0-D3(BJ)/def2-TZVP 能量与解析力。"
        "预测采用同一原生 5 Å 全邻居图、自环、零晶格位移和 cosine cutoff。只运行已有模型推理。", "",
        "## 1. 消融与同轮次对照", "",
        "| 模型 | Epoch | A 相对能量 MAE | A 中心化能量 MAE | B 能差 MAE | A 力分量 MAE | A 力回归斜率 | B 力矩 MAE |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for run in RUNS:
        x=primary.loc[run]
        ga=gap.query("run==@run and subset=='all' and target=='all'").mae.iloc[0]
        to=torque.query("run==@run and subset=='all' and target=='all'").mae.iloc[0]
        summary_lines.append(f"| {DISPLAY[run]} | {int(x.epoch)} | {x.energy_mae:.3f} | {x.energy_centered_mae:.3f} | "
                             f"{ga:.3f} | {x.force_mae:.3f} | {x.force_regression_slope:.3f} | {to:.3f} |")
    summary_lines.extend([
        "", "能量与能差单位为 kcal/mol，力为 kcal/mol/Å，力矩为 kcal/mol/rad。A 有 24 个构象，B 有 9 对。"
        "扭矩使用断开中心共价键后图的一侧位移和 τ = Σᵢ Fᵢ·(∂xᵢ/∂θ) 计算。", "",
        f"两次训练归档的 ΔE 权重为 {ef['relative_weight']:g} 和 {efd['relative_weight']:g}，"
        f"力损失权重均为 {ef['force_weight']:g}。"
        "训练数据、划分和学习率一致，两份配置的全部差异载于 `analysis_status.json`。", "",
        f"同为第 5 轮，E+F+ΔE 相比纯 E+F 的中心化能量误差从 {primary.loc['ef_last','energy_centered_mae']:.3f} "
        f"降到 {primary.loc['efd_best','energy_centered_mae']:.3f}，力误差从 {primary.loc['ef_last','force_mae']:.3f} "
        f"降到 {primary.loc['efd_best','force_mae']:.3f}。B 的严格与同氢键子集见[能差表](gap_metrics.csv)。"
        "本实验中，ΔE 目标缓解了纯 E+F 微调的域外退化。", "",
        "## 2. 力幅值和局部响应", "",
        "| A 集 DFT 力幅值分箱 | 微调 E+F 力回归斜率 | 微调 E+F+ΔE 力回归斜率 | E+F+ΔE 力分量 MAE |",
        "|---|---:|---:|---:|",
    ])
    for name,xx in bins.groupby("bin",sort=False):
        t=xx.set_index("run")
        summary_lines.append(f"| {name} | {t.loc['ef_best','regression_slope']:.3f} | "
                             f"{t.loc['efd_best','regression_slope']:.3f} | {t.loc['efd_best','mae']:.2f} |")
    summary_lines.extend(["","两套微调在多个力值区间都低估幅值，强力区因此产生更大的绝对误差。"
                          "表中的斜率是预测和参考笛卡尔分量的过原点回归系数。", "",
                          "| 42 构象分组 | 预训练 MAE | E+F MAE | E+F+ΔE MAE |","|---|---:|---:|---:|"])
    for kind,group in (("region","glycan"),("region","peptide"),("linkage","linkage"),("atom","ASN:CG"),
                       ("atom","ASN:ND2"),("element","O")):
        t=regional.query("group_type==@kind and group==@group").set_index("run")
        summary_lines.append(f"| {group} | "+" | ".join(f"{t.loc[r,'mae']:.3f}" for r in PRIMARY)+" |")
    g=geom.query("run=='efd_best' and group=='all_heavy' and metric=='bond_deviation'").iloc[0]
    atom_stats=regional.query("run=='efd_best' and group_type=='atom'").set_index("group")
    oxygen=regional.query("group_type=='element' and group=='O'").set_index("run")
    c=calibration.loc["efd_best"]
    t=torque.query("run=='efd_best' and subset=='all' and target=='all'").iloc[0]
    phi_torque=torque.query("subset=='all' and target=='phi'").set_index("run")
    summary_lines.extend([
        "", f"E+F+ΔE 的 CG 和 ND2 力斜率分别为 {atom_stats.loc['ASN:CG','regression_slope']:.3f} 和 "
        f"{atom_stats.loc['ASN:ND2','regression_slope']:.3f}，平均方向余弦分别为 "
        f"{atom_stats.loc['ASN:CG','mean_cosine']:.3f} 和 {atom_stats.loc['ASN:ND2','mean_cosine']:.3f}。"
        f"这两个原子主要表现为幅值低估。氧的方向余弦从 {oxygen.loc['pretrained','mean_cosine']:.3f} 降至 "
        f"{oxygen.loc['efd_best','mean_cosine']:.3f}，也有方向退化。",
        "", f"用每条键在 42 帧中的中位值作为参照，E+F+ΔE 重原子误差与键长偏离的 Spearman ρ 为 {g.spearman:.3f}，"
        f"控制 DFT 力幅值后为 {g.partial_rank_controlling_force_norm:.3f}。这组数据不支持把主要退化归于局部键长偏离本身。"
        "角度分析参见[几何关联表](geometry_force_associations.csv)。", "",
        f"用 A 拟合一个标量 {c.factor:.3f} 放大 E+F+ΔE 的力，B 力 MAE 从 {c.original_mae:.3f} 降到 {c.scaled_mae:.3f}，"
        f"同时力矩 MAE 从 {t.mae:.3f} 升到 {t.scaled_mae:.3f}。未缩放时，φ 的力矩 MAE 由"
        f"预训练的 {phi_torque.loc['pretrained','mae']:.3f} 降至微调的 {phi_torque.loc['efd_best','mae']:.3f}。"
        "因此力幅值与局部转动响应需要同时保留为独立指标。", "",
        "## 3. 单位、原子参考与数据审计", "",
        "QCell adapter 将 eV 和 eV/Å 转为 Hartree 和 Hartree/Å，保留原生力方向。LiTEN SPICE loader "
        "将坐标从 Bohr 转为 Å，读取 Hartree formation energy，并将 Hartree/Bohr 梯度取负转换成力。"
        "训练及推理的力均从模型能量的负 autograd 梯度得到，无额外力标准化。两套微调使用相同的按原子数归一化"
        "绝对能量 MAE 和逐分量力 MAE，ΔE 实验额外加入同分子的未按原子数归一化能差 MAE。", "",
        f"三个模型都收到 QCell 与原糖肽 benchmark 共用的显式邻居图。糖肽中单原子最多有 "
        f"{int(graph.max_neighbors_with_self.max())} 个近邻（含自环），"
        f"{int((graph.atoms_above_checkpoint_fallback_cap>0).sum())}/42 帧存在超过 checkpoint 自动建图上限 "
        f"{neighbor_cap} 的原子。本对照使用显式全图，原始 SPICE 训练运行实际送入的图未能确认。", "",
        f"实测 4 个构象、3 个关键原子、3 个轴及 3 种步长，扰动前后邻居图一致。步长 0.005 Å 的"
        f"中央差分对三模型力 MAE 依次为 {fd.loc['pretrained','mae']:.3f}、{fd.loc['ef_best','mae']:.3f}、"
        f"{fd.loc['efd_best','mae']:.3f} kcal/mol/Å。更小步长的误差较大，符合 float32 能量相减的分辨率限制。"
        "没有发现足以解释约三成幅值压缩的单位或梯度符号问题。", "",
        f"从原始 HDF5 重算了 {a['recomputed_graphs']:,} 个化学图，{a['agrees_with_archived_labels']:,} 个和训练归档相符。"
        f"0.05 Å 对称性感知重原子 RMSD 查到 {d['n_within_split']:,} 对集合内近重复和 {d['n_cross_split']} 对跨集合近重复。"
        "没有跨集合相同的异构标签或同几何哈希。按连接骨架合并立体异构体，测试集 8 个标签中有 7 个与训练集共享骨架，"
        "占测试 1,100 帧中的 1,000 帧。QCell 化学图的来源是坐标推断。", "",
        f"QCell formation energy 逐条复现为总能量减去 QCell 孤立原子表，最大残差 {a['max_abs_formation_relation_eV']:.1e} eV。"
        f"在归档同一 QCell 分子的 300 帧上，预训练相对分子标签的均值偏移为 "
        f"{offsets.loc['pretrained','mean_model_minus_qcell_kcal_mol']:+.2f} kcal/mol，中心化 MAE 仅 "
        f"{offsets.loc['pretrained','centered_mae_kcal_mol']:.3f}。"
        f"该组成的 SPICE 中性原子表减 QCell 原子表为 "
        f"{offsets.loc['pretrained','mean_neutral_atomic_table_difference_kcal_mol']:+.2f} kcal/mol。"
        f"直接对预测加这个差会留下 {offsets.loc['pretrained','mean_residual_after_naive_table_change_kcal_mol']:+.2f} kcal/mol 偏移。"
        "跨电子结构方法的绝对总能量也不同，单独换原子表不能把模型绝对基线对齐。固定组成的常数对力及分子内能差求导无贡献，"
        "未经对齐的绝对损失仍可能驱动共享网络参数更新。", "",
        "## 4. 轮次与 SPICE retention", "",
        "| 模型 | QCell 验证中心化能量 MAE | QCell 验证力 MAE | QCell 力斜率 | SPICE 中心化能量 MAE | SPICE 力 MAE | SPICE 力斜率 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for run in RUNS:
        r=rr.loc[run]
        v=q.loc[run]
        summary_lines.append(f"| {DISPLAY[run]} | {v.energy_centered_mae:.3f} | {v.force_mae:.3f} | {v.force_regression_slope:.3f} | "
                             f"{r.energy_centered_mae:.3f} | {r.force_mae:.3f} | {r.force_regression_slope:.3f} |")
    if "spice_peptide" in spice_sources:
        isolated=retention.query("domain=='spice_peptide'").set_index("run")
        summary_lines.extend(["",f"单独查看 {int(isolated.iloc[0].energy_n)} 个 SPICE 二肽构象，"
            "预训练、E+F best、E+F+ΔE 的力分量 MAE 依次为 "
            + "、".join(f"{isolated.loc[run,'force_mae']:.3f}" for run in PRIMARY)+" kcal/mol/Å。"])
    summary_lines.extend([
        "",
        "E+F 保留第 4 轮 best 和第 5 轮 last。E+F+ΔE 的 best 和 last 张量哈希一致，均为第 5 轮。没有其它 "
        "Epoch 1–5 的权重。逐轮图使用原有 QCell 训练日志和实际可用权重的评估点；缺失权重对应的斜率与糖肽结果留空。"
        f"E+F+ΔE 的六个交互层相对 L2 漂移为 {interactions.min():.2%}–{interactions.max():.2%}，"
        f"能量读出层为 {drift.loc['readout_energy','relative_l2']:.2%}。较小的参数漂移已经伴随明显的域外性能退化。"
        "纯 E+F 第 4 至第 5 轮糖肽与 SPICE 误差继续上升，支持该阶段继续训练有代价。早期权重缺失，最佳停止轮次仍不可判断。", "",
        "Retention 样本包括 " + "、".join(
            f"{spice_sources[key]['n_records']} 个{label}" for key,label in (
                ("spice","公开 SPICE 1 中性 CHNO 构象"),
                ("spice_supplement","公开 SPICE 2 中性 CHNO 补充构象"),
                ("spice_peptide","官方 SPICE 中性 CHNO 二肽构象")) if key in spice_sources)
        + "。" + ("补充样本覆盖酰胺及氨基酸复合物环境，官方二肽子集未形成可用输出。"
                   if "spice_peptide" not in spice_sources else "")
        +"LiTEN 的原始 SPICE 测试划分及与预训练的重合情况未能确认，因此只作为 retention benchmark。"
        "样本上的能量和力误差上升，同时 QCell 验证力误差下降，是微调导致原数据域能力损失的证据。"
        f"能量在每个分子内部中心化，其中 {int(rr.iloc[0].energy_n_multiconformer_records)} 帧属于多构象分子。"
        "汇总 CSV 另列仅纳入多构象分子的能量 MAE，以核对单构象分子对总体 MAE 的影响。 "
        "[SPICE 1 样本](https://zenodo.org/records/15461060) · "
        "[SPICE 2 样本](https://zenodo.org/records/15421048) · [SPICE 1.1.4](https://zenodo.org/records/8222043)", "",
        "## 5. 数据分布与下一轮", "",
        f"QCell 训练集原子力幅值 P90/P99 为 {force_refs.loc['QCell_train','p90']:.1f}/{force_refs.loc['QCell_train','p99']:.1f}，"
        f"糖肽 DFT 为 {force_refs.loc['Frozen_glycopeptide_DFT','p90']:.1f}/{force_refs.loc['Frozen_glycopeptide_DFT','p99']:.1f}，"
        f"SPICE retention 为 {force_refs.loc['SPICE_retention','p90']:.1f}/{force_refs.loc['SPICE_retention','p99']:.1f} kcal/mol/Å。"
        "QCell 训练标签覆盖的强力尾部明显小于另外两组。", "",
        "糖肽参考来自未在当前 DFT 方法下重新优化的 CHARMM 快照，QCell 糖苷键片段来自预优化及 PBE0+MBD，"
        "SPICE 使用 ωB97M-D3(BJ)/def2-TZVPPD。参见[参考力分位数](reference_force_distributions.csv)。"
        "这些差异可以共同造成迁移挑战。本基准没有对同一组坐标用各参考层级重新计算，不能拆分它们的贡献。 "
        "[QCell](https://doi.org/10.1088/3050-287X/ae5267) · [SPICE](https://github.com/openmm/spice-dataset)", "",
        "下一轮先把可拟合的组成能量偏移独立于几何网络处理，在同一 epoch、同一划分和相同力权重下比较"
        "力加分子内 ΔE 与带已对齐绝对能量的目标。模型选择同时看 QCell、SPICE retention 和独立糖肽验证集，"
        "补进强力和酰胺环境后监测力幅值斜率及力矩。固定 42 帧只保留作当前诊断基准，后续模型选择宜另设验证构象。", "",
        "## 结果文件", "",
        "[糖肽汇总](comparison_summary.csv) · [逐原子对比](glyco_force_comparison.csv) · [力幅值分箱](comparison_bins.csv) · "
        "[元素与区域](comparison_region.csv) · [力矩](torque_metrics.csv) · [逐层权重](parameter_drift_layers.csv) · "
        "[逐轮日志](qcell_epoch_history.csv) · [参考原子能](data_atomic_reference_energies.csv) · "
        "[QCell 身份审计](qcell_identity_audit.csv) · [近重复](qcell_near_duplicate_pairs.csv) · "
        "[有限差分](force_finite_difference.csv) · [QCell 与 SPICE 指标](comparison_domain.csv) · "
        "[QCell 与 SPICE 力幅值分箱](comparison_domain_bins.csv) · "
        "[糖肽邻居图检查](glyco_neighbor_graph_audit.csv) · [图件](figures/)",
    ])
    (OUT/"ANALYSIS_REPORT.md").write_text("\n".join(summary_lines)+"\n")
    n_spice=int(rr.energy_n.iloc[0])
    save_json(dict(complete=True,checkpoint_results=status,archive_reproduction=replay_check,
                   training_config_differences=config_differences,
                   spice_pretraining_overlap="unknown",n_spice=n_spice,spice_sample_target_met=500<=n_spice<=1000,
                   spice_official_dipeptides="spice_peptide" in spice_sources,
                   figures=sorted(path.name for path in (OUT/"figures").iterdir())),OUT/"analysis_status.json")
    print("Analysis report and verification status written",flush=True)


if __name__=="__main__":
    report()
