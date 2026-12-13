# 期末报告（8 页）

最终文件为 [report.pdf](report.pdf)，可编辑源文件为 [report.tex](report.tex)。报告按课程要求覆盖问题背景、模型与算法、实现与优化、实验设置、主要结果、局限及参考资料，没有重复粘贴全部源代码。

报告包含原四算法正式基准、重启分析、梯度损失实验、古籍规则条带实验、不规则二维重建，以及本次新增的预热重复计时和独立随机种子验证。所有新增文件均位于本目录，原算法和归档实验未修改。

## 内容安排

1. 问题背景、建模与评价指标。
2. 四种搜索算法、复杂度及实现优化。
3. 实验环境、计时口径与正确性验证。
4. 四算法主要结果及 SSD 最优但恢复错误的实例。
5. 预热重复计时、资源消耗与随机波动。
6. 梯度损失及真实古籍扫描的配对实验。
7. 不规则二维重建结果与局限。
8. 复现入口、资源估计、来源及参考资料。

## 重建报告

从仓库根目录执行（已有原图和 `data/processed/`）：

```powershell
python output/pdf/audit_results.py
python output/pdf/make_figures.py
Set-Location output/pdf
xelatex -interaction=nonstopmode -halt-on-error report.tex
xelatex -interaction=nonstopmode -halt-on-error report.tex
pdfinfo report.pdf
```

制图使用 Python、NumPy、Pillow、Matplotlib；排版使用 XeLaTeX、ctex、Fandol 字体，均已在当前环境验证。制图脚本直接读取逐实例 JSON 和新增 CSV，不依赖展示用 PDF。重新测量后表格会更新，正文中概述的数值需同步校对。

## 本次新增验证

```powershell
python output/pdf/validate_and_benchmark.py
```

脚本顺序执行 39 项 unittest、DP 穷举对照脚本和局部搜索专项脚本；核对两机 220 个结果；对 `kodim07` 的 8、16、32 条先预热一次再测量五次；对十张图的 8、16 条运行种子 0、1、2、3、4 的 Local（每次 10 次 Insertion 启动）。DP 仅运行至 16 条。Windows 测试需要正常的子进程管道及临时目录权限。

本次全部测试通过；新验证约耗时 50 秒。硬件为 i5-1035G1（4 核、8 逻辑处理器），单工作进程、数值库线程设为 1；Python 3.13.9、NumPy 2.3.5、Pillow 12.0.0、SciPy 1.16.3、Matplotlib 3.10.6。

新增数据在 `validation/`：

- `timing_raw.csv`：70 条原始计时，含构矩阵与求解，验证在计时结束后进行。
- `timing_summary.csv`：每配置五次测量的均值、中位数、样本标准差和范围。
- `seed_raw.csv`：100 条独立种子求解及完整预测排列。
- `seed_summary.csv`：每个种子先对十张图等权汇总。
- `run.json`：环境、范围及源码哈希；`tests.json`、`test_*.txt`：测试命令和日志。
- `claim_audit.json`：对原始输入、保存的预测及报告主要结论的数值核对。
- `figure_sources.json`：用于图表的正式实验 JSON 哈希。

## 扩展实验复现

在仓库根目录执行，输出目录必须是新路径：

```powershell
python supplementary_experiment/run_experiment.py --output output/pdf/repro_seam
python ancient_book_experiment/run_experiment.py --dataset ancient_book_experiment/dataset --output output/pdf/repro_ancient
python -m irregular_reconstruction.run_dataset --dataset-output output/pdf/repro_irregular_data --output output/pdf/repro_irregular --pieces 8 --seeds 42 --max-size 256
```

完整四算法正式基准的原命令保存在 `results/final_benchmark/computer_B/run_manifest.json`，包括 220 次 `python -m src.evaluation` 调用。重新运行应把 `--output` 改为新目录；不要直接覆盖 computer_A 或 computer_B。

## 交付时需由成员核实的项目元信息

报告中的成员姓名取自现有 `slides/slides.tex`。当前仓库根 README 仍有待完善内容：成员具体分工、项目全程 AI 使用说明、真实仓库地址及最终交付 commit。报告已记录本次 Codex 在整理、制图和核验中的用途，但这不能替代两位成员对历史开发过程的声明。课程要求的最终压缩包学号命名、最终提交与邮件发送不属于本次报告生成操作。

Kodak 原图的分发按项目原有说明处理；古籍来源链接与许可记录见 `ancient_book_experiment/来源.md`。本次没有更改来源许可声明。

## 五项自查与结论证据

| 自查问题 | 核验结果 |
|---|---|
| 是否说明实质性工作？ | 列明开放路径适配、统一评价、重复验证、接缝损失与二维扩展；未宣称新通用算法。 |
| 表述是否清晰？ | 区分接缝准确率、完全恢复率、最优性差距；区分放置完成与正确恢复。 |
| 实验效果是否有依据？ | 结论来自原始 JSON/CSV；保留梯度方法无提升、二维 0/4 恢复的结果。 |
| 评价是否完整？ | 增补预热重复计时与独立种子波动；旧实验缺失环境及有限样本在正文说明。 |
| 方法假设是否合理披露？ | 明确规则条带、无缺损、直角旋转等限制；不将合成切割外推为真实撕裂能力。 |

| 结论 | 证据 | 状态 |
|---|---|---|
| Greedy、Beam 在小规模达到 SSD 最优 | 40 个输入逐实例与 DP 比较 | 已核对 |
| SSD 最优不代表正确恢复 | DP 8/40 完全恢复；kodim01 的错误最优值低于真值 | 已核对 |
| Local 存在初始化影响 | 五个独立种子，16 条时准确率与代价差距非零标准差 | 已核对 |
| 梯度损失未改善 Kodak 恢复指标 | 30 个配对输入，三个损失的指标逐实例一致 | 已核对 |
| 二维基线尚不能完整重建 | 四页归档结果，完全恢复 0/4 | 已核对 |
| 10--20 分钟完整复现 | 基于已有分阶段耗时的保守估计 | 已标为估计，非端到端实测 |
