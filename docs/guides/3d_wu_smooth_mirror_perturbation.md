# Wu 八分域：原扰动与光滑镜像兼容扰动

本功能只改变算例初始材料界面的几何函数。笛卡尔控制方程、压力平衡模型、独立 theta、DG/FV、BR1、镜像/远场条件及中心处理均沿用原有实现。原扰动保持为默认选项。

## 运行时切换

```text
--interface-perturbation=true
--perturbation-form=original|smooth-mirror
--perturbation-amplitude=0.03
--perturbation-wavenumber=32
--perturbation-bandlimit=0
```

- `original`：原正八分域 egg-carton 公式，再按坐标绝对值镜像。原几何表达式未替换。
- `smooth-mirror`：拟合原镜像几何的有限球谐展开，三个坐标面均光滑镜像兼容。
- `--interface-perturbation=false`：两种选择都退化为半径 R0 的无扰动球。
- `bandlimit=0`：自动取 `max(8,3*k)`，向上取偶数；k=32 时 L=96。显式带宽必须是 2..192 的偶数，光滑版本支持 k=1..64。
- 带宽若保留不到原扰动 90% 的径向方差，程序拒绝运行，避免重新缩放一个已丢失主导尺度的初场。默认保留约 99.9405%。

固定网格和动态 AMR 使用同一入口 `dgsem3d_wu_air_sf6_implosion_octant_amr_mpi`；`--mesh-path=uniform` 为全域固定均匀细化，`fixed` 为初始化后固定的非均匀网格，`dynamic` 为动态 AMR。中心赋值仍由原开关独立控制。

## 构造与匹配

原函数为

\[
R_{old}=R_0[1+A f],\quad f=\cos(k\theta)\cos(k\sin\theta\,\phi).
\]

先按三个坐标面镜像到全球，再投影到有限的 RMS 正交实球谐基底

\[
B_{\ell0}=\sqrt{2\ell+1}P_\ell(\cos\theta),\qquad
B_{\ell m}=\sqrt{\frac{2(2\ell+1)(\ell-m)!}{(\ell+m)!}}
P_\ell^m(\cos\theta)\cos(m\phi),\quad m>0.
\]

只使用偶数 ell、偶数 m 和余弦分支，且 `ell<=L`。这同时保证 x、y、z 三个独立镜像条件；只限制 ell 为偶数不能保证三面对称。有限球谐展开在球面上光滑，包括极点。基底定义可对照 [NIST DLMF 14.30](https://dlmf.nist.gov/14.30)。

新几何为

\[
R_{new}/R_0=b+A s\sum_{\ell\ge2,m}c_{\ell m}B_{\ell m},\quad
s=\sqrt{\frac{\langle(f-\langle f\rangle)^2\rangle}{\sum c_{\ell m}^2}}.
\]

平均半径参数 b 通过三次半径积分调整，使新旧尖锐几何的包围体积相同；重新缩放只作用于波动部分，保证中心化 RMS 位移一致。拟合系数来自原公式，不引入随机种子，不改变规定扰动的相位来源。

默认参数的连续几何结果：

| 量 | 结果 |
|---|---|
| R0、参考 A、k | 0.1 m、0.03、32 |
| 新旧中心化 RMS 位移 | 约 1.5004143017 mm |
| 球谐主峰 | ell=44，两者一致；k 不等于球谐次数 |
| 带宽 L | 96 |
| 原扰动径向方差保留比例 | 约 0.99940514226 |
| 几何包围体积 | 匹配 |
| 新扰动平均半径 / R0 | 约 0.999977017696 |

最大位移不是匹配目标，光滑拟合可能有少量谱超调。其极值、保守半径界均单独输出。初始均值积分和初始 AMR 使用该保守半径界，不能继续假设界面一定落在旧的 R0*(1±A) 内。半径界通过有限球谐在大圆上的 Bernstein 导数界与规则角向网格覆盖距离构造，并非简单把采样极值当作严格界。

**几何体积匹配不意味着有限厚度界面下的 SF6 质量严格相同。** 两组继续使用同一 tanh 厚度和独立 Gauss 单元均值；实际组分质量应比较 `initialization_audit.csv` 和 history 初始积分。不能把连续几何 RMS 当作保存的 DG 等值面的 RMS。

## 日志与新增审计输出

保留既有的时间、rho/p/T 范围、闭合偏差、质量/能量收支、限制器、重试、中心赋值和 AMR 日志。新增：

- `Perturbation`：所选形式、有效开关、实际带宽、原式参考 RMS 和选定 RMS。
- `Spectral fit`：保留方差比例、带内原式/选定谱峰、RMS 缩放因子；注明匹配的是连续界面几何。
- `interface_perturbation_audit.csv`：均值半径、RMS、几何体积、谱峰、采样极值和保守半径界。原式没有做球谐拟合时，谱峰记为 -1，不能解读为实际主峰不存在。
- `interface_perturbation_geometry.csv`：C++ 初值函数直接导出的正八分域角向几何网格，后处理优先读取它。
- `interface_mirror_compatibility.csv`：三面对称点附近，按实际 N 做单侧 LGL 求导，并逐级减半测试宽度。**这是解析初场的采样导数，不是保存状态或 RK 阶段的 BR1 梯度。**
- 光滑版本另存 `interface_perturbation_coefficients.csv`、`interface_perturbation_spectrum.csv`。系数对应 R/R0，B_00=1；频谱只统计 ell>=2 的中心化径向波动。

解析的零法向导数并不保证粗网格中经过均值拟合和保正后的离散导数严格为零。应检查导数随加密趋近于零，而不是硬改面节点来制造零梯度。

## 本机初场对照：不推进时间

构建：

```sh
cmake --build build_mpi --target dgsem3d_wu_air_sf6_implosion_octant_amr_mpi dgsem_test_wu_mirror_perturbation_3d -j 4
```

下面分别导出 N=3、32³ 的同网格初场。两个命令均为 `initial-only=true`，没有物理时间推进：

```sh
mpiexec -n 4 build_mpi/dgsem3d_wu_air_sf6_implosion_octant_amr_mpi \
  --degree=3 --base-elements=8,8,8 --levels=2 --mesh-path=uniform \
  --center-assignment=none --initial-refine=false --amr-repartition=false \
  --initial-only=true --projection-depth=3 --interface-perturbation=true \
  --perturbation-form=original \
  --output-dir=docs/results/3d/navier_stokes/wu_perturbation_initial_comparison/batch_001/original

mpiexec -n 4 build_mpi/dgsem3d_wu_air_sf6_implosion_octant_amr_mpi \
  --degree=3 --base-elements=8,8,8 --levels=2 --mesh-path=uniform \
  --center-assignment=none --initial-refine=false --amr-repartition=false \
  --initial-only=true --projection-depth=3 --interface-perturbation=true \
  --perturbation-form=smooth-mirror \
  --output-dir=docs/results/3d/navier_stokes/wu_perturbation_initial_comparison/batch_001/smooth
```

只读后处理，使用已有包含 NumPy/Pandas/Matplotlib/SciPy 的环境：

```sh
python scripts/3d/navier_stokes/compare_3d_wu_perturbation_initial.py \
  docs/results/3d/navier_stokes/wu_perturbation_initial_comparison/batch_001/original \
  docs/results/3d/navier_stokes/wu_perturbation_initial_comparison/batch_001/smooth \
  --output-dir=docs/results/3d/navier_stokes/wu_perturbation_initial_comparison/batch_001/plots \
  --cache-dir=/tmp/wu_perturbation_initial_cache
```

输出包括规定几何/原生 DG/连续显示重构对比、角向谱与幅值匹配、法向导数随测试宽度变化、三面对称切面的保存组分场。后处理不求解流动，也不修改 VTU。

## 超算后续对照

在原生产参数上只切换 `--perturbation-form=original` 与 `--perturbation-form=smooth-mirror`，保持 N、网格、MPI 数、中心开关、外层、输运、厚度、采样深度和输出时刻一致；完整演化须使用 `--initial-only=false`。原生产配置的 end time、快照和其余参数保持原值，不把本机 smoke 的纳秒终止时间带到生产运行中。

此对照检验扰动镜像光滑性的敏感性。它没有消除笛卡尔方向误差，也不能预先保证长指消失。谱截断不可避免地改变一部分局部峰谷；结果需要结合起长时间、近轴径向速度、再冲击时序、RMS/频谱和初始质量共同判断。

本机只进行几何专项、现有对称通量/装配回归、小网格纳秒级 NS/MPI smoke 和零时间步初场导出，不执行完整汇聚或再冲击验证。

## 本批验证记录

Release 下几何专项、对称通量/装配串行与三进程回归、Wu 串行与三进程 NS 回归和输出 smoke，共 7 项通过。输出 smoke 包含 `smooth`、`smooth_initial`、`smooth_refine` 三种路径；物理终止时间仅为 8 ns 或零时间步。

上面的两组 N=3、32³、4 进程初场已导出，history 均只有 Initial 行，`steps=0`。初始离散 SF6 质量相对差约 `3.72e-8`。原始字段积分独立复算与 history 的相对差约 `8.6e-14`。

对初始原生状态复算三面对称通量，归一化禁止通量残差约 `1.38e-16`，无 HLLC 回退。x=0 界面带内、逐单元原始变量多项式的法向组分导数面积加权 RMS，从原式约 `32.80 1/m` 降至光滑版本约 `4.09 1/m`。y/z 面原式已满足连续一阶条件，此网格上的残余离散导数没有同步全部减小，不能把新形式描述为“粗网格面梯度严格清零”。这些局部导数不是完整 BR1 梯度。

几何专项中，x=0 代表点的新式解析初场单侧 N=3 LGL 导数，在 h=3.125、1.5625、0.78125、0.390625 mm 时约为 -1.7125、-0.2868、-0.03746、-0.00472 1/m，趋向解析值零。原式同类导数趋向约 65.84 1/m。

初场图与摘要位于 `docs/results/3d/navier_stokes/wu_perturbation_initial_comparison/batch_001/plots/`。目前尚未验证完整演化中长指是否减弱。
