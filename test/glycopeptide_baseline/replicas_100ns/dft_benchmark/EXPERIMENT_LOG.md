# DFT 能量与力验证实验记录

## 2026-12-13 · 固定测试集与启动

- 冻结 Dataset A 原版 24 个构象与 Refined Dataset B 的 18 个端点。PDB 和 XYZ 坐标符合 0.001 Å 级 PDB 输出精度，元素与 CHARMM PSF 一致。对共价键长和排除 1–2、1–3 邻接后的非键接触进行了检查。原始坐标和所属状态保存在 [benchmark_manifest.csv](benchmark_manifest.csv)。
- 选择 A01 与 BR15 试算，分别覆盖负 φ 的 Dataset A 构象与正 φ 的 Dataset B 构象。第一次后台启动随命令会话中断，没有产生可用参考结果。16:22 UTC 已在普通用户服务 `liten-glyco-dft-benchmark.service` 内重启两项，沿用默认 SCF 设置。完成两个试算并通过能量与力核验后，队列自动执行剩余构象。
- PySCF 2.9.0 与 dftd3 1.7.0 沿用项目历史环境。固定几何用气相 PBE0-D3(BJ)/def2-TZVP、密度拟合、3 级积分网格及 10⁻⁹ Hartree SCF 能量阈值。解析梯度包含积分网格响应、辅助基组响应和 D3(BJ) 梯度。已核实 C、H、N、O 的辅助基组均为 def2-TZVP-JKFIT，见[方法核验](method_validation.json)。
- 批量任务最多同时运行 4 个。每个任务配置 12 个 CPU 线程和 45,000 MiB PySCF 内存预算，启动前检查可用内存。每个构象保留独立日志和结果校验码。已完成的构象在恢复队列时跳过。
- 两个原生 LiTEN-FF checkpoint 已各完成 42 个固定坐标的能量和 3,234 个原子力向量。两者使用同一 5.0 Å cutoff 和原生 cosine 权重。采用确定性单线程 CPU 推理，两次输出的 CSV 逐字节一致。A01 与 BR15 的 φ、χ₁、χ₂ 共 6 项 D3(BJ) 力矩有限差分已通过，最大误差约 3.45 × 10⁻⁹ kcal/mol/rad。
- A01 与 BR15 的默认 SCF 分别在 14 与 13 个周期收敛，用时 22.5 和 22.2 分钟。两项均实际使用 def2-TZVP-JKFIT，共 3,643 个辅助基函数，随后进入含色散修正的解析梯度流程。已核对本轮 42 个坐标中无原版 B 专属端点，见[独立性核验](independence_audit.json)。

## 2026-12-13 17:01 UTC · 试算验收与批量启动

- A01 和 BR15 分别以约 39.3 和 38.8 分钟完成气相能量与解析力。DFT 能量和三分量力均核对了 PBE0 与 D3(BJ) 的加和。两项的总力向量范数均低于 10⁻⁵ kcal/mol/Å。
- 队列通过两项试算后启动 A02、A03、A04、A05。实测参考已写入 [DFT 能量表](dft_energies.csv) 和 [逐原子力表](dft_forces.csv)。后续构象按冻结清单执行，结果齐备后自动更新图表与报告。

## 2026-12-13 23:58 UTC · 基准完成

- 42 个构象的气相 DFT 能量和解析力均已核验，共 3,234 个原子力向量。9 对匹配构象的能差和扭转力矩对照已全部完成。
- 已生成 10 张图，每张提供 300 dpi PNG、SVG 和 PDF。参见 [分析报告](ANALYSIS_REPORT.md) 和 [图表目录](figures/)。

## 追踪与复现

计算状态和每个分子的阶段在 [computational_status.csv](computational_status.csv) 中更新，队列事件见 [queue.log](queue.log)。完整 DFT 耗时依共享服务器负载而变化。队列结束后自动运行分析，汇总于 [ANALYSIS_REPORT.md](ANALYSIS_REPORT.md)。

从仓库的 `test/` 目录运行 `python -B glycopeptide_baseline/analyze_dft_benchmark.py`，即可根据已归档的 DFT 与模型输出重建指标和图表。

重新计算参考需使用项目的 PySCF 和 dftd3 环境。重新推理需提供清单中对应的两个 checkpoint，包括本地验明哈希的 QCell 微调权重。冻结脚本检测到已有目录时会核验清单，计算队列会跳过已有合格结果的构象。

```bash
python -B glycopeptide_baseline/run_dft_benchmark.py prepare
python -B glycopeptide_baseline/predict_dft_benchmark.py --threads 1
python -B glycopeptide_baseline/analyze_dft_benchmark.py --validate-torque
python -B glycopeptide_baseline/run_dft_benchmark.py run --workers 4 --threads 12 --memory-mib 45000
```

## 项目边界

Dataset A、原版 Dataset B 和历史诊断 Pair 保持原始文件。计算读取已经冻结的 42 个构象，不启动几何优化、微调或新的 MD。
