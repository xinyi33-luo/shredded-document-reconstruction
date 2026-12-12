# 方法、来源与适用限制

代码为项目内独立实现，没有复制第三方论文仓库源码或权重。采用现成数值库实现经典分区、互相关和束搜索思路，不声称复现某篇论文的结果。

## 不规则切割

以随机候选最远点采样选取种子，对二维坐标施加平滑随机位移，查询最近种子，得到带扰动的 Voronoi 分区。断开的连通分量各自成为一个碎片。每个像素恰属于一个碎片，无间隙或重叠。

- 最近种子查询：[SciPy cKDTree](https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.cKDTree.html)。
- 扰动平滑：[SciPy gaussian_filter](https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.gaussian_filter.html)。
- 连通分量：[SciPy label](https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.label.html)。

真实位置来自裁剪及旋转变换，仅供评价。四种直角旋转不会引入插值误差；生成前的缩放属于预处理，记录在配置中。该模型不模拟纸纤维撕裂；可能产生小碎片，实际数量可能超过请求数。

## 两两匹配

搜索允许的旋转与全部整数平移。通过掩码互相关计算重叠，通过四邻域掩码相关计算接触边数。排除重叠或接触过少的候选。

设接触边数为 C，两侧 RGB（缩放到 0–1）的通道平均平方差为 E，颜色权重为 w，碎片四邻域周长为 P1、P2：

`score = C * exp(-w * E) / sqrt(P1 * P2)`

颜色差也通过相关运算计算，各朝向保留若干不同的平移候选。实现使用 [SciPy fftconvolve](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.fftconvolve.html)。高分表示较多接触、较连续颜色，但不是概率。

## 全局组装

以面积最大的碎片为坐标锚点。由已放置和未放置碎片之间的配对生成新变换，检查其与全部已有碎片是否重叠。合法扩展的增益为新碎片与已有碎片之间的 `C * exp(-w * E)` 之和。

每层只保留有限数量的高分布局，每个布局只检查有限数量的扩展。无法继续时输出部分拼图和未放置编号，不借助真实答案补齐。没有全局最优保证，也没有连续角度估计或后续几何松弛。

## 调研项目

以下仅为后续升级的研究参考，没有作为本基线的运行依赖：

- [PairingNet（ECCV 2024）](https://github.com/zhourixin/PairingNet)：学习式碎片检索与轮廓匹配，附数据生成代码。
- [JigsawNet（TIP 2019）](https://github.com/Lecanyu/JigsawNet)：CNN 配对评分与闭环组装；用户数据还需准备两两对齐候选，依赖较旧。
- [Crossing Cuts（CVPR 2021）](https://icvl.cs.bgu.ac.il/pages/researches/Computational-Polygonal-Puzzle-Solving.html)：随机直线切割多边形的专用模型及求解器。
- [ReassembleNet（ICCV 2025）](https://github.com/adeeislam/ReassembleNet)：关键点与扩散模型驱动的二维重建。

引入上述实现时应另行记录源码版本、许可证、配置与权重，并分别报告结果。
