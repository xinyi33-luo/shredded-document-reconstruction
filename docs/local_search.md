# 多起点局部搜索拼接算法

实现：`src/local_search.py`。基于有向 SSD 代价矩阵，通过 **Swap / Insertion 邻域**、**Best Improvement（最佳改进）** 与**随机重启**寻找低成本纸条排列。局部搜索不保证 SSD 全局最优，适用于比 Held–Karp DP 更大的纸条规模。

## 优化目标

对于纸条排列 `p=(p_1,...,p_n)`，总拼接代价为

\[
L(p)=\sum_{k=1}^{n-1}C[p_k,p_{k+1}],
\]

其中 `C[i,j]` 表示将纸条 `j` 接在 `i` 右侧的 SSD 代价。路径不闭环，纸条恰好使用一次。求解过程只使用代价矩阵，不读取真实排列。

## 邻域操作

给定当前排列 `p`，通过局部修改产生候选排列：

1. **Swap（交换）**：选取两个不同位置 `i<j`，交换对应纸条。一次枚举 `n(n-1)/2` 个候选。
2. **Insertion（插入）**：取出位置 `i` 的纸条，插入到另一位置 `j`。实现枚举所有 `i != j`，共 `n(n-1)` 次生成操作；其中可能出现相同的最终排列。

两种操作都保持纸条编号的合法排列，不会重复或遗漏纸条。

## Best Improvement 搜索规则

1. 从一个完整的初始排列出发，计算当前 SSD 总成本。
2. 枚举指定邻域内的所有候选排列，逐一计算总成本。
3. 选择其中**成本最低且严格优于当前解**的候选，更新当前排列。
4. 如果所有邻居都不能严格降低成本，则停止；此时得到相对于所选邻域的局部最优解。

代码中的 `local_search(cost_matrix, initial_order, method="swap")` 返回 `(order, cost, iterations)`，其中 `iterations` 是成功执行的改进轮数。

当前实现对每个邻居**重新计算整条排列的 SSD 总成本**，单次计算为 `O(n)`；一轮邻域枚举为 `O(n²)`，因此每轮时间为 **`O(n³)`**。若实际改进轮数为 `I`，单次局部搜索的时间为 `O(I·n³)`。这里的 `I` 取决于数据和初始排列，不是固定常数；不应将该算法描述为具有固定多项式总时间上界。实现按生成器逐个产生邻居，额外工作空间主要为当前排列与候选排列，约 `O(n)`（不含输入矩阵）。

## 随机重启

由于局部搜索可能停在不同的局部最优解，`multi_start_local_search()` 使用随机种子初始化随机数生成器，多次生成随机排列，分别执行局部搜索，最后返回 SSD 代价最低的一次结果。

```python
multi_start_local_search(
    cost_matrix, method="swap", restarts=10, seed=42
) -> (best_order, best_cost, total_iterations)
```

- `method`：`swap` 或 `insertion`。
- `restarts`：随机初始排列数量，必须至少为 1。
- `seed`：控制随机初始化，使相同输入与配置可复现。
- `total_iterations`：所有重启中成功改进轮数的总和。

重启次数增加会增加搜索机会，但也增加计算量；对于同一随机种子，前 `r` 次运行结果构成前 `r+1` 次运行的前缀，因此**保留历史最优值时**最佳 SSD 不会变差。该结论不意味着每次增加重启都必然带来改进，也不保证找到全局最优。

## 算法接口与默认配置

核心函数：

```python
local_search(cost_matrix, initial_order, method="swap")
multi_start_local_search(cost_matrix, method="swap", restarts=10, seed=42)
```

统一评价器接口：

```python
solve(cost_matrix, *, seed=42) -> list[int]
```

统一接口的**默认实验配置为 `Insertion + 10 次随机重启`**，仅返回最佳排列。该配置依据此前邻域比较结果选为主要近似算法版本；Swap 仍保留，用于邻域消融与对照实验。

注意：直接运行 `python src/local_search.py` 时，命令行的默认邻域仍是 **Swap**。因此，复现实验时应明确指定 `--method insertion`，避免与统一接口的默认配置混淆。

## 运行方式

在项目根目录执行单组 Insertion 实验：

```powershell
python src/local_search.py --image kodim07 --n 8 --seed 42 --method insertion --restarts 10
```

单组 Swap 对照：

```powershell
python src/local_search.py --image kodim07 --n 8 --seed 42 --method swap --restarts 10
```

通过统一评价器运行默认 Insertion 配置，并**另存**结果：

```powershell
python -m src.evaluation --algorithm src.local_search:solve --image kodim07 --n 8 --seed 42 --solver-seed 42 --timeout 180 --output results/unified_benchmark/local_search/kodim07_n8.json
```

已有批量与分析脚本：

```powershell
python scripts/benchmark_local_search.py
python scripts/analyze_restarts.py
```

具体命令行选项及输入输出以仓库内脚本为准。原始批量结果为 `results/local_search_benchmark.csv`；重启分析位于 `results/restart_analysis/`。通过统一评价器重新运行的 60 组 Insertion 实验分别保存在 `results/unified_benchmark/local_search/`，并汇总进 `results/unified_benchmark/unified_benchmark.csv`。这些文件与原始 CSV 分开保存。

## 评价指标与计时口径

评价器 `src/evaluation.py` 统一记录：

- **SSD 总成本**：预测排列的相邻边代价之和。
- **完全恢复**：预测排列是否等于真实排列。
- **相邻关系准确率**：正确的**有向**相邻纸条对数除以 `n-1`。
- **求解时间**：仅统计 `solve()` 调用；对局部搜索而言包含全部 10 次随机重启，不包括 SSD 矩阵构建与图片读取。
- **峰值内存**：评价子进程生命周期峰值 RSS，不等于算法独占内存。

统一实验的时间、内存与旧批量脚本可能存在不同计量口径，跨算法对比应使用同一评价框架的数据。

## 正确性与稳定性验证

`tests/test_local_search.py` 已用于检查邻域生成、输出排列合法性、局部最优性、固定随机种子的可重复性，以及小规模实例中与 DP 最优代价的关系。统一 `solve()` 接口适配后，原有测试仍通过。

```powershell
python tests/test_local_search.py
```

DP 的最优值用于**评价**局部搜索结果，不作为局部搜索求解过程的输入；局部搜索不借助真实排列挑选候选解。

## 已有实验记录

### Swap 与 Insertion 对比

在 10 张 Kodak 图像、6 种纸条数量 `n=6,8,12,16,24,32`、数据种子 `42` 下，分别测试两种邻域，每组配置使用 10 次随机重启，共 **120 个图像—规模—邻域配置**。

- 在 60 个相同图像—规模实例中，Insertion 的最佳 SSD 成本**低于 Swap 的有 48 个，持平 12 个**。
- 对于 `n<=16` 的 40 个实例，Insertion 有 **32/40** 次达到 DP 的 SSD 全局最优值；Swap 为 **12/40**。
- 对 `n=6,8,12,16`，此前批量结果中的平均相对 DP 最优性差距（按规模分别计算）为：

| 纸条数 | Swap 平均差距 | Insertion 平均差距 |
| --- | ---: | ---: |
| 6 | 0.49% | 0.00% |
| 8 | 36.99% | 0.00% |
| 12 | 147.69% | 3.31% |
| 16 | 163.20% | 16.63% |

上述差距衡量**SSD 优化质量**，并不等同于图像恢复准确率。对于本组数据，Insertion 明显优于 Swap，但不能据此断言它在所有图像和配置上都占优。

### 随机重启次数分析

基于每组配置保留的 10 次随机起点结果，比较取前 `1、3、5、10` 次重启时的最佳 SSD。已有分析输出包括：

```text
results/restart_analysis/restart_detail.csv
results/restart_analysis/restart_summary.csv
results/restart_analysis/restart_improvement.png
results/restart_analysis/restart_dp_success.png
```

从 1 次增加到 10 次重启，平均相对 SSD 改善为 **Swap 29.64%**、**Insertion 27.67%**（按此前分析脚本的统计口径）。在 40 个有 DP 基准的小规模实例中，达到 DP 最优的实例数如下：

| 重启次数 | Swap | Insertion |
| --- | ---: | ---: |
| 1 | 5/40 | 15/40 |
| 3 | 9/40 | 25/40 |
| 5 | 10/40 | 28/40 |
| 10 | 12/40 | 32/40 |

增加重启通常改善最佳解质量，但计算时间也相应增加，因此需结合求解时间选择配置。

### 统一评价实验

随后使用统一评价器，对 Insertion + 10 次重启在 10 张图像 × 6 种规模下重新运行 **60 组**，全部返回 `status="ok"`；记录包含统一口径的 SSD、相邻关系准确率、完全恢复、求解时间和峰值内存。

例如 `kodim07/n008_seed42` 的 Insertion 最佳 SSD 为 **761283**，达到 DP 的全局最优代价；相邻关系准确率为 **6/7 ≈ 85.71%**，但未完全恢复原图。说明**达到 SSD 全局最优不等于完全恢复真实排列**。

## 作用与局限

局部搜索在不枚举全部排列的前提下尝试降低 SSD，可用于 `n=24,32` 等 DP 当前未覆盖的规模；Swap 与 Insertion 对比、重启次数分析则用于解释算法选择和搜索稳定性。

主要局限包括：可能陷入局部最优；结果受邻域和随机初始排列影响；当前实现对每个邻居重新计算总成本，存在优化空间；单列 SSD 边界代价本身也未必与真实排列完全一致。最终四算法比较应同时报告**重建质量、SSD 代价、时间和内存**，并保持数据、种子及计时口径一致。
