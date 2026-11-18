# Computer B 实验记录

本目录独立保存本机四个算法的基准结果，对照目录为 `../computer_A/`。

本次运行已完成：220/220 组成功，无失败或超时，汇总校验通过。正式求解批次于北京时间 2026-11-18 19:40:06 至 19:44:11 运行，约 4 分 5 秒（不包含启动前的数据校验）。

逐实例对照 computer_A，全部 220 组的预测排列、相邻准确率、完全恢复标记和 SSD 总代价均一致；检查结果见 `comparison_with_A.json`。耗时和峰值内存单独记录，不要求两台电脑一致。

- 代码版本：`d82ba7f`（完整提交号见 `run_manifest.json`）。
- 实验分支：`exp/computer-b-benchmark`。
- CPU：Intel Core i5-1035G1 @ 1.00 GHz，4 核、8 逻辑处理器。
- 系统可见物理内存：16,937,574,400 字节（约 15.77 GiB）。
- Python：3.13.9，项目 `.venv`；NumPy 2.5.5；Pillow 13.0.0。
- 操作系统与完整运行环境：见 `run_manifest.json`。
- 同伴样例使用 Python 3.11.7、NumPy 1.26.4；运行时间差异包含硬件和软件环境的影响。

## 实验配置

10 张图片：kodim01、02、05、07、08、13、14、16、20、21。

| 算法 | 纸条数 | 组数 | 参数 |
| --- | --- | --- | --- |
| Greedy | 6、8、12、16、24、32 | 60 | 默认多起点贪心 |
| Beam Search | 6、8、12、16、24、32 | 60 | 默认束宽 100 |
| Local Search | 6、8、12、16、24、32 | 60 | 默认 insertion、10 次重启 |
| Held–Karp | 6、8、12、16 | 40 | 精确 DP |

共 220 组，串行运行，每组一次。数据种子、求解种子均为 42，超时限额为 180 秒；与 computer_A 一致，传入的 `solver_kwargs` 为 `{}`。开始前对 60 组数据检查打乱排列和纸条数量，并将真实顺序重建的 RGB 像素与原图逐像素比较。原图及元数据 SHA-256 保存在清单中。

## 运行与输出

在项目根目录使用 PowerShell：

```powershell
.\.venv\Scripts\python.exe -u results/final_benchmark/computer_B/run_benchmark.py
```

脚本通过 `python -m src.evaluation` 逐组启动统一评价器，使用 `--output` 将 JSON 写到本目录四个算法子目录，全部成功后自动调用已有汇总脚本。实际完整命令写入 `run_manifest.json`。评价器需要允许创建本机子进程及通信管道的运行环境。

- `greedy/`、`beam_search/`、`local_search/`、`held_karp/`：逐实例 JSON。
- `progress.json`：已完成数量、最近实例和失败列表。
- `run_manifest.json`：状态、代码版本、配置、环境、数据哈希及起止时间（UTC）。
- `run.log`：运行输出，按项目现有 `.gitignore` 忽略。
- `benchmark_detail.csv`：220 行实验明细，全部成功后生成。
- `benchmark_summary.csv`：22 行按算法、纸条数分组的汇总，全部成功后生成。
- `comparison_with_A.json`：本次完成后与 computer_A 的逐实例结果一致性核对。

脚本拒绝覆盖已有正式实验结果；再次开展实验应另建运行目录并相应调整脚本。重新生成汇总可执行：

```powershell
.\.venv\Scripts\python.exe scripts/summarize_final_benchmark.py --root results/final_benchmark/computer_B
```

首次受限启动在评价器建立 Windows 进程通信管道时遇到 `PermissionError: [WinError 5]`，未进入算法求解。`sandbox_attempt_*` 和 `sandbox_attempt.log` 仅记录该次启动故障，不作为实验结果；正式结果以 `run_manifest.json` 及四个算法子目录为准。

求解时间只统计 `solve` 调用，排除图片读取、代价矩阵计算、进程启动和写盘。峰值内存为求解子进程的生命周期峰值，包含解释器。汇总标准差反映同一纸条数下不同图片的差异，不是重复计时的波动。
