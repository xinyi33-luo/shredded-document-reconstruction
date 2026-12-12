# 古籍不规则碎片二维重建

CPU 传统方法基线：**不规则切割 → 打乱与随机旋转 → 两两匹配 → 二维组装 → 评价**。不需要 GPU、训练数据或模型权重。

这是基于 Voronoi 分区、FFT 相关与束搜索的独立实现，**不是 PairingNet、JigsawNet、Crossing Cuts 或 ReassembleNet 的官方代码或论文复现**。方法与来源见 [METHODS.md](METHODS.md)。

## 支持范围

- 不规则二维碎块，边界可弯曲，允许非凸形状。
- 保持朝向或随机旋转 0°、90°、180°、270°；求解整数像素平移及这四种朝向。
- RGBA PNG 的透明通道保存有效像素掩码，背景不参与匹配。
- 当前假设完整、无损碎片，不处理连续任意角度、翻面、纸张形变、多页混入或缺失碎片。
- 无损切割产生互补轮廓，形状本身提供很强的线索，结果不能直接等同于真实撕裂实验。
- 搜索可能错拼或只放置部分碎片。`complete` 只表示全部碎片已放置。

## 安装

以下命令均在仓库根目录执行。建议使用 Python 3.10 或更新版本；本地验证环境为 Python 3.13。

入口同时支持 `python -m irregular_reconstruction.run_dataset ...` 和 `python irregular_reconstruction/run_dataset.py ...`。在 IDE 中运行时，需要配置命令行参数；相对路径相对于工作目录解析，建议将工作目录设为仓库根目录。

```powershell
python -m pip install -r irregular_reconstruction/requirements.txt
```

如果镜像报 `SSLError` 或 `UNEXPECTED_EOF_WHILE_READING`，随后出现 `No matching distribution`，先检查前面的网络错误。这可能是没有成功取得包列表，而非 Python 版本不兼容。可临时改用官方 PyPI，安装到运行实验所用的同一个环境：

```powershell
.\.venv\Scripts\python.exe -m pip install -r irregular_reconstruction/requirements.txt --index-url https://pypi.org/simple --only-binary=:all:
.\.venv\Scripts\python.exe -c "import numpy, PIL, scipy; print(numpy.__version__, PIL.__version__, scipy.__version__)"
```

以上显式路径适用于 Windows 项目根目录下的 `.venv`。若使用其他环境，请换成相应解释器。`--index-url` 仅覆盖本次安装使用的索引，不改变全局镜像配置；参见 [pip 官方文档](https://pip.pypa.io/en/stable/cli/pip_install/#cmdoption-i)。安装成功并确认导入后，再运行实验。

## 先运行一张图

生成甲戌本的约 8 个不规则碎片，最长边不超过 256 像素，固定种子并随机按 90° 旋转：

```powershell
python -m irregular_reconstruction.generate_fragments --image ancient_book_experiment/raw/jiaxu.jpg --output irregular_reconstruction/data/jiaxu_n8 --pieces 8 --max-size 256 --seed 42 --rotations quarter
```

拼接，并在结束后读取真实答案进行评价：

```powershell
python -m irregular_reconstruction.run_experiment --fragments irregular_reconstruction/data/jiaxu_n8/fragments --output irregular_reconstruction/results/jiaxu_n8 --evaluate-with irregular_reconstruction/data/jiaxu_n8/evaluation/ground_truth.json
```

也可去掉 `--evaluate-with`，仅凭碎片求解。`--fragments` 必须指向只含碎片 RGBA PNG 的目录，不能指向整个实例目录。

**输出目录必须是新目录**；再次运行时更换目录名，例如 `jiaxu_n8_v2`，避免覆盖旧实验。

## 批量运行四幅古籍图像

默认复用 `ancient_book_experiment/raw/` 中的 `jiaxu.jpg`、`bencao.png`、`chengjia.png`、`diamond.jpg`。许可见 [原图来源说明](../ancient_book_experiment/来源.md)。

```powershell
python -m irregular_reconstruction.run_dataset --dataset-output irregular_reconstruction/data/ancient_v1 --output irregular_reconstruction/results/ancient_v1 --pieces 8 --seeds 42 --max-size 256
```

比较多种碎片数量和种子：

```powershell
python -m irregular_reconstruction.run_dataset --dataset-output irregular_reconstruction/data/ancient_multi --output irregular_reconstruction/results/ancient_multi --pieces 6 8 12 --seeds 42 43 --max-size 256
```

`summary.csv` 汇总逐实例质量与耗时。批量命令遇到错误会停止并保留已完成结果，可用单实例命令继续剩余实例。

建议先使用 6–8 个碎片，再增加规模。两两匹配次数随碎片数平方增加，分辨率和搜索参数也会影响耗时。

## 参数

| 切割参数 | 默认值 | 含义 |
|---|---:|---|
| `--pieces` | 8 | 初始区域数；断开的区域拆成独立碎片，实际数量可能更多 |
| `--seed` | 42 | 切割、打乱与旋转种子 |
| `--max-size` | 256 | 最长边上限；保持比例，不放大小图 |
| `--roughness` | 0.12 | 扰动强度，范围 0–0.5；0 为普通 Voronoi |
| `--rotations` | quarter | `quarter` 为直角旋转，`none` 为保持原朝向 |

保持朝向实验需在**生成和求解两个命令**中都加入 `--rotations none`；批量入口只需设置一次。

求解参数见 [configs/default.json](configs/default.json)，复制后通过 `--config 路径` 指定：

| 配置项 | 默认值 | 含义 |
|---|---:|---|
| `rotations` | quarter | 搜索四种朝向或只搜索原朝向 |
| `top_k` | 8 | 每对碎片、每朝向保留的平移候选数 |
| `min_contact` | 6 | 最少接触像素边数 |
| `color_weight` | 3.0 | RGB 接缝误差惩罚；0 为纯形状对照 |
| `beam_width` | 4 | 每轮保留的布局数；1 为贪心式扩展 |
| `expansion_limit` | 80 | 每个布局最多检查的扩展数 |

增加候选数、束宽或扩展数会增加计算量，不保证提升恢复率。

## 文件与输出

```text
irregular_reconstruction/
├── generate_fragments.py     # Voronoi 切割、打乱与旋转
├── matching.py               # FFT 轮廓接触与 RGB 接缝评分
├── assembly.py               # 拒绝重叠的二维束搜索
├── evaluation.py             # 独立评价与整体坐标对齐
├── common.py                 # 图像、掩码、坐标变换、渲染
├── run_experiment.py         # 单实例求解
├── run_dataset.py            # 四幅古籍的批量实验
├── test_pipeline.py          # 小规模正确性检查
├── configs/default.json
├── requirements.txt
├── METHODS.md
├── data/<实例>/
│   ├── fragments/*.png       # 唯一求解输入：RGBA 碎片
│   ├── shuffled.png
│   └── evaluation/
│       ├── original.png
│       ├── ground_truth.json
│       ├── generation.json
│       └── verified_reconstruction.png
└── results/<实例>/
    ├── reconstruction.png   # 算法输出
    ├── poses.json            # 局部坐标到预测布局的变换
    ├── pairwise_matches.json
    ├── input_fragments.png
    ├── config.json
    ├── run.json              # 耗时、版本、源码与输入哈希
    ├── metrics.json          # 指定评价答案时生成
    └── aligned_reconstruction.png
```

数据与结果的实例子目录默认被 Git 忽略；本次归档的 `data/ancient_v1/` 与 `results/ancient_v1/` 例外，包含四幅古籍的完整输入和输出。结果解读见 [首轮实验报告](results/ancient_v1/报告.md)。`verified_reconstruction.png` 是**用真实答案检查切割正确性**的图，不能当作算法恢复结果。

## 评价与防止答案泄漏

匹配与组装只接收碎片及掩码，不读取原图、真实邻接、切割种子或原始位置。真实变换单独保存在 `evaluation/`，只有保存预测之后才用于评价。可将 `fragments/` 复制到独立目录运行求解。

采用像素中心坐标，x 向右、y 向下；齐次变换满足 `[x_world,y_world,1]^T = T @ [x_local,y_local,1]^T`。旋转采用 NumPy `rot90` 的逆时针约定。

整体平移与朝向没有唯一答案。评价尝试以每个已放置碎片为锚点作整体刚体对齐，选择同编号碎片掩码重叠面积最大的方式；只改变整体坐标，不调整碎片相对位置。

- `placed_fraction`：放置比例，不代表正确率。
- `area_weighted_mask_recall`：同编号碎片与真实位置重叠的面积除以所有碎片总面积，未放置按 0 计。
- `pixel_correspondence_accuracy`：同一局部像素被放回原坐标的比例。
- `exact_pose_fraction`：位置与朝向完全正确的碎片比例。
- `exact_reconstruction`：全部碎片变换正确。
- `adjacency_precision/recall`：接触邻接的精确率与召回率，四邻域接触即计为邻接。
- 质心 RMSE 与平均角度误差仅在已放置碎片上计算，需结合放置比例阅读。

单独评价已有预测：

```powershell
python -m irregular_reconstruction.evaluation --fragments irregular_reconstruction/data/jiaxu_n8/fragments --prediction irregular_reconstruction/results/jiaxu_n8/poses.json --ground-truth irregular_reconstruction/data/jiaxu_n8/evaluation/ground_truth.json --output irregular_reconstruction/results/jiaxu_n8_evaluation
```

## 验证情况

```powershell
python -m unittest irregular_reconstruction.test_pipeline -v
```

6 项测试覆盖脚本与模块入口、连通切片、复现、逐像素还原、旋转坐标、人工曲线接缝匹配、重叠拒绝、整体变换不影响评分和不覆盖已有数据。

甲戌本流程检查采用最长边 128、6 个初始碎片、种子 42、扰动 0.12、随机直角旋转与默认求解配置。全部 6 块均被放置，完全正确碎片比例为 50%，面积加权掩码召回约为 55.9%。这是单个冒烟样例。

随后运行的四幅古籍首轮实验已归档于 `ancient_v1`：请求 8 块、最长边 256、种子 42，平均面积加权掩码召回约 48.1%，没有完整恢复的页面。该结果仅代表一组固定参数和一个种子，详见首轮实验报告。复现时请换新的输出目录，避免与已归档数据冲突。
