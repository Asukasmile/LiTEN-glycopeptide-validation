"""Visualize verified glycopeptide benchmark metrics with shared model scales."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


MODELS = ("pretrained", "qcell_finetuned")
NAMES = ("Pretrained", "QCell fine-tuned")
COLORS = ("#286291", "#d45c37")
SUBSETS = {"all_9": "All 9", "strict_8": "Strict 8", "same_hbond_7": "Same H bond 7"}
TORSIONS = {"phi": "φ", "chi1": "χ₁", "chi2": "χ₂", "all": "Overall"}
FORCE = "force_component_mae_kcal_mol_A"
ENERGY = "relative_energy_mae_kcal_mol"

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.labelcolor": "#283844", "grid.alpha": .28,
                     "figure.dpi": 115, "svg.fonttype": "none", "pdf.fonttype": 42})


def save(out, fig, name):
    folder = out / "figures"
    folder.mkdir(exist_ok=True)
    for suffix in ("png", "svg", "pdf"):
        fig.savefig(folder / f"{name}.{suffix}", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def panels(number, width=8, height=3.2):
    fig, axes = plt.subplots(1, number, figsize=(width, height), layout="constrained", squeeze=False)
    return fig, axes[0]


def parity(out, reference, values, xlabel, ylabel, file, *, size=22, alpha=.65):
    fig, axes = panels(2, width=7.4, height=3.4)
    lo = min(reference.min(), min(y.min() for y in values))
    hi = max(reference.max(), max(y.max() for y in values))
    pad = max(.001, .04*(hi-lo))
    limits = (lo-pad, hi+pad)
    for ax, model, color, y in zip(axes, NAMES, COLORS, values):
        ax.plot(limits, limits, lw=1, color="#667781", ls="--", zorder=0)
        ax.scatter(reference, y, s=size, alpha=alpha, color=color, edgecolors="none", rasterized=True)
        ax.set(xlim=limits, ylim=limits, xlabel=xlabel, ylabel=ylabel, title=model, aspect="equal")
        ax.grid()
    save(out, fig, file)


def bars(ax, table, key, metric, order, labels, ylabel):
    piv = table.pivot(index=key, columns="method", values=metric).reindex(order)
    x = np.arange(len(piv))
    for i, (method, title, color) in enumerate(zip(MODELS, NAMES, COLORS)):
        if method in piv:
            ax.bar(x + (i-.5)*.34, piv[method], width=.32, color=color, label=title)
    ax.set_xticks(x, labels)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y")
    ax.set_axisbelow(True)


def a_plots(out, et, ft, reference):
    energy = pd.read_csv(out / "individual_conformer_energy_errors.csv")
    atomic = pd.read_csv(out / "individual_atomic_force_errors.csv")
    parity(out, energy.dft_relative_kcal_mol.to_numpy(),
           [energy[f"{m}_relative_kcal_mol"].to_numpy() for m in MODELS],
           f"DFT relative energy vs {reference} (kcal/mol)", "Predicted relative energy (kcal/mol)",
           "01_relative_energy_parity")
    force_cols = ["fx_kcal_mol_A", "fy_kcal_mol_A", "fz_kcal_mol_A"]
    parity(out, atomic.loc[atomic.method.eq(MODELS[0]), [f"dft_{c}" for c in force_cols]].to_numpy().ravel(),
           [atomic.loc[atomic.method.eq(m), [f"model_{c}" for c in force_cols]].to_numpy().ravel() for m in MODELS],
           "DFT force component (kcal/mol/Å)", "Predicted force component (kcal/mol/Å)",
           "02_atomic_force_parity", size=6, alpha=.22)
    overall_force = ft.loc[ft.region.eq("all")]
    datasets = (et, overall_force)
    keys = (ENERGY, FORCE)
    titles = ("Relative energy MAE (kcal/mol)", "Force component MAE (kcal/mol/Å)")
    fig, axes = panels(2, width=7.6)
    for ax, table, key, title in zip(axes, datasets, keys, titles):
        bars(ax, table.loc[table.scope.eq("overall")], "group", key, ["all"], ["Dataset A"], title)
    axes[0].legend(frameon=False)
    save(out, fig, "03_overall_energy_force_errors")
    fig, axes = panels(2, width=8.8, height=4.5)
    for ax, table, key, title in zip(axes, datasets, keys, titles):
        states = table.loc[table.scope.eq("joint_state")]
        order = states.group.drop_duplicates()
        val = states.pivot(index="group", columns="method", values=key).reindex(index=order, columns=MODELS).to_numpy()
        graphic = ax.imshow(val, cmap="YlGnBu", vmin=0, aspect="auto")
        ax.set(xticks=[0, 1], xticklabels=NAMES, yticks=np.arange(len(order)), yticklabels=order, title=title)
        for i, j in np.ndindex(val.shape):
            ax.text(j, i, f"{val[i,j]:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if val[i,j] > .60*np.nanmax(val) else "black")
        fig.colorbar(graphic, ax=ax, shrink=.76)
    save(out, fig, "04_state_resolved_error_heatmap")
    fig, axes = panels(2, width=8.6)
    for ax, table, key, title in zip(axes, datasets, keys, titles):
        bars(ax, table.loc[table.scope.eq("phi_region")], "group", key, ["negative", "positive"],
             ["Negative φ", "Positive φ"], title)
    axes[0].legend(frameon=False)
    save(out, fig, "05_phi_region_errors")
    fig, (ax,) = panels(1, width=10.8, height=3.3)
    x = np.arange(len(energy))
    for i, (m, title, color) in enumerate(zip(MODELS, NAMES, COLORS)):
        ax.bar(x+(i-.5)*.36, energy[f"{m}_signed_error_kcal_mol"], width=.34, label=title, color=color)
    ax.axhline(0, color="#65727c", lw=.9)
    ax.set(xticks=x, xticklabels=energy.conformer_id, ylabel="Relative energy error (kcal/mol)")
    ax.tick_params(axis="x", rotation=55)
    ax.legend(frameon=False)
    save(out, fig, "06_conformer_energy_errors")
    fig, (ax,) = panels(1, width=6.5)
    bars(ax, ft.loc[ft.scope.eq("overall")], "region", FORCE, ["glycan", "peptide", "linkage"],
         ["Glycan", "Peptide", "Linkage"], "Force component MAE (kcal/mol/Å)")
    ax.legend(frameon=False)
    save(out, fig, "09_regional_force_errors")


def b_plots(out, table, metrics, torques):
    if not table.dft_pair_complete.all():
        return
    fig, (ax,) = panels(1, width=10.3, height=3.7)
    x = np.arange(len(table))
    for i, (name, label, color) in enumerate(zip(("dft", *MODELS), ("DFT", *NAMES), ("#495459", *COLORS))):
        ax.bar(x+(i-1)*.25, table[f"{name}_gap_kcal_mol"], width=.24, color=color, label=label)
    ax.axhline(0, color="#65727c", lw=.9)
    ax.set(xticks=x, xticklabels=[name.replace("B_", "").replace("chi", "χ") for name in table.pair_id],
           ylabel="Matched energy gap B − A (kcal/mol)")
    ax.legend(frameon=False, ncols=3)
    save(out, fig, "07_matched_pair_energy_gaps")
    for data, ylabel, metric, output in (
        (metrics, "Energy-gap MAE (kcal/mol)", "gap_mae_kcal_mol", "08_torsion_group_energy_gap_errors"),
        (torques, "Endpoint torque MAE (kcal/mol/rad)", "torque_mae_kcal_mol_rad", "10_torsional_torque_errors"),
    ):
        fig, axes = panels(3, width=10.4, height=3.5)
        ylim = max(.01, 1.12 * data[metric].max())
        for ax, (subset, title) in zip(axes, SUBSETS.items()):
            bars(ax, data.loc[data.subset.eq(subset)], "target", metric, list(TORSIONS),
                 list(TORSIONS.values()), ylabel)
            ax.set(ylim=(0, ylim), title=title)
        axes[0].legend(frameon=False)
        save(out, fig, output)


def table_value(table, metric, **criteria):
    for key, value in criteria.items():
        table = table.loc[table[key].eq(value)]
    return table.set_index("method")[metric].reindex(MODELS).to_numpy()


def change(values):
    return f"{values[0]:.3f} → {values[1]:.3f}"


def finalize(out, frame, e, a, b, qcell, historical):
    pairs, metrics, torques = b
    lines = [
        "# 糖肽迁移能力 DFT 基准", "",
        f"DFT 能量与解析力已核验 **{len(e)}/{len(frame)}** 个构象。两个 LiTEN-FF checkpoint 已在同一套固定坐标上各完成 42 个预测，均使用 5.0 Å cutoff、原生 cosine 权重及相同的非周期图。",
        "",
        "Dataset A 包含 8 个状态各 3 个构象，所有构象等权。Dataset B 包含 9 对，并分别分析严格匹配的 8 对和氢键身份一致的 7 对。下列比较依次给出预训练和 QCell 微调的数值。",
    ]
    if a is not None:
        et, ft, reference = a
        e0 = table_value(et, ENERGY, scope="overall")
        f0 = table_value(ft, FORCE, scope="overall", region="all")
        rho = table_value(et, "spearman_rho", scope="overall")
        centered = table_value(et, "centered_energy_mae_kcal_mol", scope="overall")
        region = {r: table_value(ft, FORCE, scope="overall", region=r) for r in ("glycan", "peptide", "linkage")}
        direction = table_value(ft, "direction_cosine_mean", scope="overall", region="all")
        lines.extend([
            "", "## Dataset A 整体能量与力", "",
            f"三个方法均以 DFT 能量最低的 **{reference}** 为同一参考构象，并各自减去该构象的能量。",
            "",
            f"- 相对能量 MAE 为 **{change(e0)} kcal/mol**。去均值偏移后 MAE 为 {change(centered)} kcal/mol，Spearman ρ 为 {change(rho)}。",
            f"- 原子力分量 MAE 为 **{change(f0)} kcal/mol/Å**。平均力方向余弦为 {change(direction)}。",
            f"- 糖基、肽链、连接区的力分量 MAE 分别为 {change(region['glycan'])}、{change(region['peptide'])}、{change(region['linkage'])} kcal/mol/Å。",
            "",
            "| 构象分组 | 相对能量 MAE（kcal/mol） | 力分量 MAE（kcal/mol/Å） |",
            "|---|---:|---:|",
        ])
        for scope, name in et.loc[et.scope.ne("overall"), ["scope", "group"]].drop_duplicates().itertuples(index=False):
            pe = table_value(et, ENERGY, scope=scope, group=name)
            pf = table_value(ft, FORCE, scope=scope, group=name, region="all")
            lines.append(f"| {name} | {change(pe)} | {change(pf)} |")
        a_plots(out, et, ft, reference)
    else:
        lines.extend(["", "Dataset A 的 24 个 DFT 参考全部返回后，才确定统一的最低能构象并生成整体及分状态指标。"])

    lines.extend(["", "## Dataset B 匹配构象对", ""])
    if pairs.dft_pair_complete.all():
        lines.extend([
            "能差方向为 B − A。组内力矩 MAE 统计两个端点，参考力矩采用 PBE0 和 D3(BJ) 的力之和投影。",
            "",
            "| 配对范围 | 目标角 | 能差 MAE（kcal/mol） | 正确排序数 | 力矩 MAE（kcal/mol/rad） |",
            "|---|---|---:|---:|---:|",
        ])
        for subset, label in SUBSETS.items():
            for target, torsion in TORSIONS.items():
                options = dict(subset=subset, target=target)
                error = table_value(metrics, "gap_mae_kcal_mol", **options)
                n = table_value(metrics, "n_ordering_correct", **options)
                denom = table_value(metrics, "n_ordering_evaluated", **options)
                torque = table_value(torques, "torque_mae_kcal_mol_rad", **options)
                lines.append(f"| {label} | {torsion} | {change(error)} | {n[0]}/{denom[0]} → {n[1]}/{denom[1]} | {change(torque)} |")
        changes = []
        for subset in SUBSETS:
            values = table_value(metrics, "gap_mae_kcal_mol", subset=subset, target="all")
            changes.append(values[1] - values[0])
        lines.extend(["", f"全部、严格和氢键一致子集的总体能差 MAE 变化（微调减预训练）分别为 "
                      f"{changes[0]:+.3f}、{changes[1]:+.3f}、{changes[2]:+.3f} kcal/mol。"])
        for name in ("B_chi1_03", "B_chi2_01"):
            row = pairs.loc[pairs.pair_id.eq(name)].iloc[0]
            lines.append(f"- {name} 的 DFT 能差为 {row.dft_gap_kcal_mol:+.3f} kcal/mol，"
                         f"模型的能差绝对误差为 {row.pretrained_absolute_error_kcal_mol:.3f} → "
                         f"{row.qcell_finetuned_absolute_error_kcal_mol:.3f} kcal/mol。")
        lines.extend(["", "逐对的三个能差、绝对误差和微调改善量见[配对明细](pair_energy_gaps.csv)。"])
    else:
        lines.append(f"目前 **{int(pairs.dft_pair_complete.sum())}/9** 对拥有两端的 DFT 参考。模型能差已在配对表中列出，待计算的误差留空。")
    lines.extend([
        "",
        "**B_chi1_03** 保留正 φ 下的 χ₁ 切换，同时伴有乙酰胺角差 25.8°、非目标连接角差 15.08°、主链 RMSD 0.508 Å 及一处氢键变化。**B_chi2_01** 达到严格几何门槛，同时伴有一处氢键变化。严格子集排除前者，氢键一致子集排除两者。",
        "",
        "## 历史比较与下一阶段", "",
    ])
    q_e = [qcell[m]["summary"]["centered_energy_mae_kcal_mol"] for m in ("pretrained", "fine_tuned")]
    q_f = [qcell[m]["summary"]["force_component_mae_kcal_mol_A"] for m in ("pretrained", "fine_tuned")]
    lines.append(f"此前 QCell 分组测试集的中心化能量 MAE 为 {change(q_e)} kcal/mol，力分量 MAE 为 {change(q_f)} kcal/mol/Å。该记录的化学身份审计状态为 **{qcell['chemical_identity_audit']}**，参考能量层级和构象来源与本基准不同。")
    historical_groups = {
        "phi_negative_basin": "φ 负角区快照",
        "chi1_initial_and_low_energy": "χ₁ 初始与低能 Pair",
        "chi2_water_snapshots": "χ₂ 水中快照",
        "chi2_controlled_backbone": "χ₂ 受控主链",
    }
    lines.extend(["", "| 历史诊断组 | 配对数 | 能差 MAE（kcal/mol） |", "|---|---:|---:|"])
    for group, label in historical_groups.items():
        old = historical.loc[historical.history_group.eq(group)].set_index("model").reindex(MODELS)
        lines.append(f"| {label} | {int(old.loc[MODELS[0], 'n_pairs'])} | {change(old.gap_mae_kcal_mol.to_numpy())} |")
    lines.extend(["", "历史诊断的构象来源、部分预训练 taper 设置和配对条件不同，统计独立保存在[历史对照表](historical_pair_metrics.csv)。"])
    if a is not None and pairs.dft_pair_complete.all():
        gap = table_value(metrics, "gap_mae_kcal_mol", subset="strict_8", target="all")
        q_compare = ("一致" if (q_e[1] < q_e[0]) == (centered[1] < centered[0]) else "相反")
        f_compare = ("一致" if (q_f[1] < q_f[0]) == (f0[1] < f0[0]) else "相反")
        lines.append(f"本基准中，中心化能量 MAE 与 QCell 内部测试的变化方向{q_compare}，整体力分量 MAE 的变化方向{f_compare}。严格配对能差 MAE 为 {change(gap)} kcal/mol。")
        for target, group in (("phi", "phi_negative_basin"), ("chi1", "chi1_initial_and_low_energy"),
                              ("chi2", "chi2_water_snapshots")):
            current = table_value(metrics, "gap_mae_kcal_mol", subset="all_9", target=target)
            old = historical.loc[historical.history_group.eq(group)].set_index("model").reindex(MODELS)
            previous = old.gap_mae_kcal_mol.to_numpy()
            direction = "一致" if np.sign(current[1] - current[0]) == np.sign(previous[1] - previous[0]) else "不同"
            lines.append(f"- {TORSIONS[target]} 组能差 MAE 的变化方向与 {historical_groups[group]}{direction}。")
        if e0[1] <= e0[0] and f0[1] <= f0[0] and gap[1] <= gap[0]:
            lines.append("气相静态结果支持将微调版与预训练版共同纳入下一阶段受控水中 MD 验证。构象稳定性和转换行为仍需通过溶液轨迹评估。")
        else:
            lines.append("微调版在相对能量、严格配对能差或整体力中至少有一项退化。下一阶段应根据分状态和分区域结果先定位退化来源。")
    else:
        lines.append("完整 DFT 参考返回后再判断两版本的迁移表现及下一阶段 MD 取舍。")
    lines.extend([
        "",
        "## 解释边界与指标定义", "",
        "- PBE0-D3(BJ)/def2-TZVP 在冻结气相坐标上计算势能和力。溶液布居、转换和自由能需独立验证。Dataset B 的能差包含两端完整结构的全部几何差异。",
        "- 轨迹仅观察到 3 次正负 φ 核心区交换，正 φ 来自两段访问。构象间可能存在时间相关性，每个 A 状态只有 3 个结构，状态误差作描述性比较。",
        "- 力分量指标对三个坐标分量等权。向量误差是逐原子欧氏范数的平均值，方向余弦排除零范数。糖基与肽链覆盖全部 77 个原子，连接区为 φ、χ₁、χ₂ 定义涉及的重原子，与前两组重叠。",
        "- 中心化 MAE 去除所报子集的平均有符号偏差。能差排序按 DFT 能差符号比较，绝对能差 ≤10⁻⁶ kcal/mol 视作数值平局。",
        "- 扭转力矩为 −∂E/∂θ。旋转原子由切开 PSF 共价图中的中心键确定，坐标旋转与轨迹二面角的符号一致。另用 D3(BJ) 能量与解析梯度做有限差分验证。CB–CG–ND2–C1 是本项目糖苷 ψ 原子序列的反向写法。",
        "",
        "[冻结清单](benchmark_manifest.csv) · [计算状态](computational_status.csv) · [DFT 能量](dft_energies.csv) · [DFT 力](dft_forces.csv) · [模型能量](model_predictions.csv) · [模型力](model_forces.csv) · [配对能差](pair_energy_gaps.csv) · [扭转力矩](torsional_torques.csv) · [力矩有限差分](torsion_fd_validation.csv)",
    ])
    staging = out / ".analysis_report.pending"
    staging.write_text("\n".join(lines) + "\n")
    staging.replace(out / "ANALYSIS_REPORT.md")
    b_plots(out, pairs, metrics, torques)
