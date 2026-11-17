# 拼接算法统一评价接口

`src/evaluation.py` 负责结果合法性检查、质量评分、计时、峰值内存记录和分组汇总；`src/matching_cost.py` 继续负责统一的 SSD 代价计算。现有算法文件不需要重复实现评分。

## 1. 每个算法的接口

例如在 `src/greedy.py` 中实现：

```python
def solve(cost_matrix, *, seed=42):
    """返回纸条编号的排列，例如 [1, 3, 0, 2]。"""
    # 在这里实现算法，最终返回 order。
    raise NotImplementedError
```

- 输入：`(n, n)` 的 NumPy 浮点矩阵；`cost_matrix[i, j]` 表示 i 在左、j 在右的代价，对角线为正无穷。
- 输出：长度为 n 的整数列表、元组或一维 NumPy 整数数组，恰好包含 `0..n-1`。不要返回 `(order, cost)`、生成器或字典。
- 优化目标：`sum(C[order[k], order[k+1]] for k in range(n-1))`，不计算末尾回到开头的代价。
- `seed` 是算法随机种子。随机算法应使用局部随机数生成器，例如 `np.random.default_rng(seed)`；确定性算法可以忽略该参数，但必须接受它。
- 算法只根据输入矩阵求解，不读取原图、`metadata.json` 或正确顺序。评价器只把矩阵传给算法；这属于协作约定，并不是文件访问沙箱。
- 可在自己的输入副本上修改矩阵，评价器始终使用原矩阵评分。
- 统一基准暂限单进程算法，不另开子进程。额外算法参数可通过 `benchmark_solver(..., solver_kwargs={"beam_width": 100})` 传入，必须为 JSON 可表达的字典，不能覆盖 `seed` 和 `cost_matrix`。算法应将额外参数声明为可选关键字参数；旧接口保持兼容。不同参数设置分别报告。
- 模块导入时不自动运行实验；计时代码外的模块级预计算也会破坏公平性，应放入 `solve`。

## 2. 单次结果的固定字段（schema_version = 1）

| 字段 | 类型/单位 | 定义 |
| --- | --- | --- |
| `status` | 字符串 | `ok`、`invalid_order`、`error` 或 `timeout` |
| `error` | 字符串或 null | 无错误时为 null，否则为原因 |
| `algorithm` | 字符串 | 实际调用入口，例如 `src.greedy:solve` |
| `n_strips` | 整数 | 纸条数量 n，要求 n ≥ 2 |
| `order` | 整数列表或 null | 合法的预测排列；失败时为 null |
| `adjacency_accuracy` | 0–1 或 null | 预测与真实排列共有的有向相邻对数量 / (n−1) |
| `exact_reconstruction` | 布尔 | 预测是否与正确顺序完全一致；失败为 false |
| `total_cost` | 非负浮点数或 null | 原矩阵上 n−1 条相邻边的 SSD 总和，越低越好 |
| `solve_time_s` | 秒或 null | 仅一次 `solve(matrix, seed=...)` 调用的墙钟时间 |
| `peak_rss_mib` | MiB 或 null | 独立算法进程的生命周期峰值物理内存，1 MiB = 1,048,576 字节 |
| `memory_error` | 字符串或 null | 内存测量失败原因；不会伪装成 0 MiB |
| `memory_scope` | 字符串 | 固定为 `worker_process_lifetime_peak_before_result_transfer` |
| `solver_seed` | 非负整数 | 算法种子，与数据打乱种子分开记录 |
| `solver_kwargs` | 对象 | 额外算法参数，例如 `{"beam_width": 100}`；省略时为 `{}`，使用算法默认值 |
| `timeout_s` | 秒 | 本次运行时间限额 |
| `environment` | 对象 | Python、NumPy、操作系统版本 |

命令行结果另含 `instance`（数据目录）、`source_image`、`data_seed` 和 `cost_metric`（`ssd_boundary_rgb`）。报告实验时另记录代码提交号、CPU、内存配置及算法参数。

相邻对按方向比较：`i→j` 与 `j→i` 不同。真实顺序 `[0,1,2,3,4]`、预测 `[2,3,4,0,1]` 时，相邻正确率是 3/4，完全恢复为 false。每组只有一个完全恢复标记；多组结果的平均值才是“完全恢复成功率”。

SSD 低不保证真实顺序正确，所以质量与代价必须同时报告。不同图像及纸条数量的原始 SSD 尺度不同，应在相同实例上比较算法；跨实例平均代价仅适合在完全相同的测试集合间比较。

## 3. 时间、内存与失败的统计口径

每次调用 `benchmark_solver` 都通过 `spawn` 新建独立进程，防止前一次算法留下的分配影响下一次。

- **求解时间**：排除进程启动、模块导入、读取图片、计算矩阵、评分和结果写盘；包含算法在 `solve` 内做的预处理及返回排列。
- **内存**：采用操作系统维护的进程峰值，不做周期采样。包含解释器、模块导入、输入矩阵、算法工作内存及少量计量开销；不包含主进程的图片加载和评分。它不是“算法新增内存”，也不是磁盘占用。峰值在结果传输前读取。
- Windows 使用 [PeakWorkingSetSize](https://learn.microsoft.com/en-us/windows/win32/api/psapi/ns-psapi-process_memory_counters)，Linux/macOS 使用 [resource.getrusage](https://docs.python.org/3/library/resource.html#resource.getrusage) 的 `ru_maxrss` 并换算单位。不应把不同操作系统上的绝对值直接横向比较。
- **超时**：限额覆盖进程启动、导入、求解和返回结果的等待，与纯求解耗时口径不同；应给启动留出余量。超时进程会被终止，无法回收的时间和内存指标为 null，不用限额冒充实际求解时间。
- **非法排列/异常**：不计算恢复质量和总成本，准确率/成本为 null，完全恢复为 false；已取得的时间和内存可以保留用于诊断。
- **实验配置错误**：如矩阵非法、真实答案无效、文件缺失，直接报错，先修正数据再比较，不记作某个算法失败。

短任务的时间波动较大，应在相同机器和软件环境下重复运行。随机算法采用事先确定的种子列表，不能根据正确答案选种子或选最好的一次。

## 4. 运行命令

先生成数据，并在算法文件中实现约定的 `solve`。从项目根目录执行：

```powershell
python -m src.evaluation --algorithm src.greedy:solve --image kodim07 --n 8 --seed 42 --solver-seed 42 --timeout 60
```

`src/greedy.py` 已实现多起点贪心的 `solve`，可直接使用上述命令。把 `--algorithm` 改成其他模块的入口即可评价其他算法。重建图片和批量处理方法见 [贪心算法说明](greedy.md)。

评价器会读取纸条，在主进程中直接调用 `matching_cost.py` 的 `load_strips` 和 `compute_cost_matrix`，确保评分使用当前纸条对应的矩阵，无需先运行 `matching_cost.py`。它不读取或覆盖可能过期的 `cost_matrix.npy`。

默认写入：

```text
data/processed/kodim07/n008_seed42/evaluations/src_greedy_solve_seed42.json
```

该路径被现有 `.gitignore` 忽略。同一算法、同一算法种子重复运行会覆盖同名报告；重复测量时，用 `--output` 指定不同 JSON 文件名保留每次结果。运行失败也写出报告并返回非零退出码。

命令行还可通过 `--solver-kwargs` 传入 JSON 对象；非空参数会在默认文件名中增加稳定的参数摘要，避免不同配置相互覆盖。若显式指定 `--output`，由调用者选择不同文件名。束搜索更便于使用 `python src/beam_search.py --beam-width 100`，并在报告中直接记录束宽，见 [束搜索说明](beam_search.md)。

## 5. 在实验脚本中调用及汇总

```python
from src.evaluation import benchmark_solver, summarize_results

if __name__ == "__main__":
    # matrix 来自 compute_cost_matrix(strips)，truth 来自 metadata["correct_order"]。
    # 在此加载 matrix 和 truth，然后运行：
    results = [
        benchmark_solver("src.greedy:solve", matrix, truth, seed=seed)
        for seed in (42, 43, 44)
    ]
    summary = summarize_results(results)
```

以上为接口示意，需先加载变量。Windows 的多进程要求保留 `if __name__ == "__main__":` 保护；推荐在脚本中调用，不从交互式控制台调用。

按“算法 + solver_kwargs 参数 + 纸条数量”分组，给每张图相同的重复次数；不同束宽不能混合统计。旧报告缺少 `solver_kwargs` 时视为 `{}`。省略参数和显式传入默认值也视为不同配置，以免无意混合。`summarize_results` 返回：

- `n_runs`、`n_valid`、`n_failed`：运行、合法完成及失败次数。
- `exact_reconstruction_rate`：完全恢复次数 / 全部运行次数，失败计入分母。
- 四个数值指标各自的 `count`、`mean`、`std`：只统计 `status=ok` 且该指标非 null 的运行；`std` 使用总体标准差（`ddof=0`）。没有有效样本时均值和标准差为 null。

必须同时报告失败数量和有效样本数，不能只展示成功实例的均值。质量、代价、时间、内存的标准差分别计算；超时较多的算法不能仅凭有效运行均值认定更快。

模块也提供 `evaluate_order(matrix, predicted, truth)`，用于仅对已有排列评分，不会伪造时间和内存指标。最优性差距需后续接入可信的精确算法参考值，本版没有用真实排列的 SSD 冒充全局最优代价。

## 6. 检查评价模块

```powershell
python -m unittest discover -s tests -v
```

测试涵盖有向相邻关系、不闭环的路径代价、非法输出、独立进程、超时/异常、输入修改隔离和汇总失败统计。测试用求解器仅用于验证评价器，不是项目的拼接算法。
