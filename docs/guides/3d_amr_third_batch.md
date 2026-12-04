# 三维原生 AMR 第三批：压力平衡双曲耦合、正性与 DG/FV

后续 BR1 与 NS 接入进展见[第四批说明](3d_amr_fourth_batch.md)。

本批在第一批的原生八叉树、第二批的串行非共形双曲算子上，接入已有压力平衡多组分 Euler 模型。
仍使用笛卡尔物理控制方程、仿射六面体和完整串行叶网格快照，不引入球坐标源项或 p4est/p8est。

## 已完成的接口

- `AdaptiveDGSpatialOperator3D` 支持配套的压力平衡体积积分与 Rusanov/HLLC 面通量，
  独立处理共形面、物理边界、四细面 mortar 的非守恒涨落。
- 支持 Standard、配套 split FD、一级子单元 FV、HG DG/FV；单组分 Euler 同样可用已有 FV/HG 核。
- `computeBlendingWeights()` 在当前叶拓扑上平滑 HG 指示器；`computeRHSWithBlendingWeights()` 可显式指定 HG 权重以隔离三个分支。
- `AdaptivePressureEquilibriumPositivityHook3D` 复用现有三维正性核心，按实际物理 `J*w` 求均值。
  对整个七分量状态共用缩放系数；先处理候选副本，失败不改调用者状态。
- `transferPressureEquilibriumWithPositivity3D()` 在守恒转移后处理细化和粗化候选。
- RK4 增加阶段钩子，新增 SSPRK3 和仅捕获正性异常的步长重试。
- 新增独立串行验证入口 `dgsem3d_amr_pressure_equilibrium` 和回归/输出 smoke。

这些接口还没有构成动态 MPI AMR 求解器：BR1 粗细面、实际 MPI 交换和迁移、时间推进中的适应事务与控制器分别留给后续批次。
既有固定网格 MPI 算例没有切换到这套 AMR 算子。新增入口不能通过 `mpiexec -n P` 获得分布式计算；每个进程会独立运行同一个串行问题。

## 模型和非守恒面项

二元状态仍为

\[
Q=(\rho u,\rho v,\rho w,\rho E,\rho_{air},\rho_{He},\theta),\quad
\rho=\rho_{air}+\rho_{He},\quad
p=\frac{\rho E-|\boldsymbol m|^2/(2\rho)}{\theta}.
\]

前六项守恒；`theta` 满足非守恒对流方程，其守恒数值通量恒为零。
阶段限制、面迹保护和转移都不使用组分重置 `theta`，闭合偏差保持为独立诊断。

两侧涨落分别调用配套数值通量的 `nonconservativeFluctuation()`：
HLLC 退回 Rusanov 时，theta 耗散也按已有配套实现切换。不能把一侧涨落取负当成另一侧。
在 mortar 上采用 fine 实际外法向，守恒面通量反向回投影；非守恒涨落按 coarse 外法向单独回投影。
二维的两个细面改为三维四细面，面积比例系数为 4，反投影矩阵自身已经包含各切向的 1/2。

粗面投影可能产生负部分密度。投影迹以粗单元物理均值为中心作整体凸缩放，均值非法则抛出带稳定单元编号、面、象限和阶段时间的正性异常。
默认面迹下限为部分密度 0、压力/总密度/theta `1e-12`。

当迹保护把 `P(theta_c)` 改为 `theta_m` 后，coarse 侧强形式还需要原粗面与新投影迹之间的对流一致性项。
在细面度量下，加到 coarse 涨落的项为

\[
(\boldsymbol u_m\cdot\boldsymbol N_{c,m})
\,[\theta_m-P(\theta_c)].
\]

它在不触发保护时为零，避免守恒能量使用保护后的迹，而 theta 仍隐含原投影迹。
这里使用合法的保护后速度，不对可能含负密度的原投影状态计算速度。
该项是本仓库压力平衡强形式与面迹保护的配套处理；并非声称 Trixi 提供了本仓库这一模型的完整实现。
回归包含触发该保护的反例，检查压力/速度/温度平衡以及六项积分守恒。

## HG 权重

先调用现有指示器得到逐单元原始 `alpha_raw`，关闭其共形拓扑平滑；再沿当前共形面及 coarse–fine 邻居做一次

\[
\alpha_e=\max\bigl(\alpha_{raw,e},\tfrac12\alpha_{raw,neighbor}\bigr).
\]

始终使用原始值，避免顺序遍历造成多跳传播。一个粗单元考虑相邻四个细面。

守恒 HG 核和非守恒 theta 体积项使用同一组权重。
FV 已包含内部子单元 theta 涨落，因此只额外添加 `(1-alpha)*theta_DG`，不重复计算 FV theta。
沿用既有规则：`alpha=0` 使用 default DG；非零权重混合 high-order DG 与 FV。
全 FV 模式必须全部 `alpha=1`。压力平衡模式目前只允许一级子单元，不支持其 MUSCL 重构。

## 阶段与转移正性

默认阶段下限与面迹一致。可通过 `AdaptivePressureEquilibriumFloors3D` 设置阶段和转移下限。
阶段限制器默认关闭二元守恒均值修复；可显式使用既有小量均值修复容差，未增加新的裁剪规则。
若物理均值不合法，普通节点缩放不能补救，应拒绝该时间步。

细化时，八个子单元共用一个系数，围绕旧父单元均值缩放整个状态。
这能处理“旧父节点合法，但投影后的某些子单元均值为负”的情况，而逐子单元限制会失败。
一次跨多级细化时，同一旧叶单元的全部新后代使用共同系数。
前六个守恒量和独立 theta 的转移积分在舍入误差范围内保持；不是通过重算 theta 来实现正性。

粗化后以新父单元物理均值限制。若新父均值非法，则拒绝整个候选，旧场和旧森林保持不变。
后续适应事务可以据此撤销对应粗化请求；本批尚未接入运行时自动适应。

SSPRK3 的 RHS 时刻为 `t, t+dt, t+dt/2`，RK4 为 `t, t+dt/2, t+dt/2, t+dt`。
初值副本、中间阶段及最终场均经过钩子。`advanceAdaptiveSSPRK3WithRetry()` 只捕获
`HyperbolicPositivityFailure3D` 派生异常，默认每次将 dt 减半、最多重试 8 次、下限 `1e-14`。
其他程序、拓扑和参数错误直接传播。没有增加 checkpoint。
这些是数值保护机制，不构成对任意多组分 NS 激波问题的全离散保正定理。

## 验证入口与参数

```bash
cmake --build build_3d_release --target dgsem3d_amr_pressure_equilibrium -j 4
./build_3d_release/dgsem3d_amr_pressure_equilibrium \
  --problem=contact --mode=hybrid --volume=split --flux=hllc \
  --degree=3 --base-level=1 --t-end=0.005 --cfl=0.04 \
  --vtk=1 --output=build_3d_release/amr_pressure_contact
```

- `--problem=contact|sharp-contact|shock`：光滑材料接触、纯组分接触、弱激波 smoke。
- `--mode=dg|hybrid|fv`；`--volume=standard|split`；`--flux=hllc|rusanov`。
- 周期单位立方体，N 默认 3，一级均匀细化后再细化第一个叶单元：15 叶单元、6 个 mortar，网格在推进中固定。
- `--base-level` 允许 1–3；`--degree` 允许 1–6。本入口用于小规模回归，不是生产计算的规模建议。
- 归一化空气/氦参数：gamma=(1.4,5/3)，R=(1,2077/287)。各气体 R 同比缩放；不将此 smoke 时间解释为真实 SI 秒。
- 光滑接触：phi=0.5+0.4*sin(2*pi*(x+y+z))，部分密度=(1-phi,phi/R_He)，p=T=1，速度=(0.4,-0.3,0.2)。
- 纯组分接触：x<0.5 为空气、另一侧为氦，p=T=1，速度同上。
- 弱激波 smoke：同样的纯组分平台，速度为零，x<0.35 压力 1.3、其他区域压力 1；用于耦合健全性，不是文献激波精度验证。
- SSPRK3，CFL 默认 0.04，终止时间默认 0.005，`--max-steps=100000`，`--log-interval=10`。
- `--vtk=0|1` 默认关闭；开启后保存初始与最终单文件 VTU，只含网格和七分量单元均值，含 TimeValue、层级和稳定编号。
  还没有 AMR 高阶节点重构或 PVTU。

## 日志与 CSV

屏幕先输出方程、case、体积/面通量、积分器、串行 rank 数、N、叶单元/mortar 数、边界和时间范围。
推进日志包含：

- `Time`：固定小数；step、dt。
- 总密度最小值、部分密度最小值、压力和温度范围。
- 接触模式的压力、速度、温度最大误差；激波模式不将这些变化误称为误差。
- 闭合偏差、总质量和能量变化、alpha 最大值、活跃混合单元数、累计阶段受限单元数和拒绝次数。

`history.csv` 额外保存 degree、mpi_ranks=1、叶数、mortar 数、七变量 DOFs、theta 最小值、
空气/氦各自质量变化、alpha 均值和当前 RHS 的受保护 mortar 象限数。
阶段受限数是累计应用次数中的单元计数，包含后来被拒绝的时间步尝试。
`limited_mortar_patches` 是该次报告 RHS 的计数，不是全程累计数。
没有自动收敛 PASS/FAIL，也没有把这些非收敛算例附加理论阶数。

## 回归与来源

新增回归覆盖全 DG/混合/全 FV、Standard/split、Rusanov/HLLC 的材料平衡和随机六量守恒；
常 theta 与跳变速度、共形算子对照、跨 mortar 一跳平滑、八种面排列及两种粗侧角色、
真实阶段边界/源项时间、阶段压力/theta/组分下限、非法均值回滚、跨一/两级共同转移限制、
粗化限制、面迹保护的一致性、指定权重验证与定向正性重试。
输出 smoke 为三种 contact 分支和一次 shock，检查 CSV 与初/末 VTU。

```bash
ctest --test-dir build_3d_release \
  -R 'dgsem_test_(adaptive_pressure_equilibrium_3d|amr_pressure_equilibrium_output_3d_smoke)' \
  --output-on-failure
```

实现参考：

- 本仓库 `src/operators/2d/adaptive_spatial_operator_2d.cpp` 的双侧非守恒 mortar 和面积回投影。
- 本仓库 `src/limiters/2d/pressure_equilibrium_positivity_2d.cpp` 的父均值/共同子单元限制。
- [Trixi 原生树三维 DGSEM](https://github.com/trixi-framework/Trixi.jl/blob/main/src/solvers/dgsem_tree/dg_3d.jl)：四细面 mortar 与 DG/FV 的组织。
- [Trixi 三维阶段与 AMR 正性限制](https://github.com/trixi-framework/Trixi.jl/blob/main/src/callbacks_stage/positivity_zhang_shu_dg3d.jl)：阶段均值限制，细化后八子单元共同系数、粗化后父单元限制。
- Trixi 同一源码引用的 [Babbar–Chandrashekar, JCP, 2025, Remark 3](https://doi.org/10.1016/j.jcp.2024.113622)。本仓库在此共同系数思路上按独立 theta 的可接受条件进行检测和二分。

这里借鉴离散组织和限制器机制，压力平衡方程、热力学闭合与配套 HLLC/Rusanov 仍使用本仓库的模型。

本批本机验证结果（均为基础回归或小规模 smoke，无生产计算）：

- Release：相关 15 项通过，包含前两批 AMR 和现有压力平衡/NS/FV/限制器/时间积分回归。
- UBSan：新增压力平衡 AMR、空间算子和输出 smoke 共 3 项通过。
- MPI 开关开启的 Release 构建：同样的 3 项串行测试通过；这不代表已验证 AMR 多进程通信。
- N=3、15 叶单元、6 个 mortar、t=0.001：光滑 contact 的 DG/HG/FV 三分支
  压力、速度和温度误差小于 `1e-15`，质量/能量变化小于 `5e-16`，无重试。
- 纯组分移动 contact 的 HG smoke：压力误差 `1.22e-15`、速度误差 `5.83e-16`、温度误差 `1.33e-15`；
  总质量变化 `-2.50e-16`、能量变化 `-1.33e-15`，正性限制实际触发，重试 0 次。
- 弱激波 HG smoke 到 t=0.001：压力和温度保持正值，质量/能量变化在 `1e-15` 内，无重试。

这些结果确认短时耦合和保护机制，不能替代完整激波–气泡、黏性或动态分布式 AMR 验证。
