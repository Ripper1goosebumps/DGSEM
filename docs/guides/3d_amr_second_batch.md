# 三维原生 AMR 第二批：非共形双曲空间算子

本批在第一批原生八叉树、仿射叶几何与四子面连接上，实现串行、固定非共形网格的完整双曲 RHS。
支持标量线性对流和单组分 Euler，复用现有方程、数值通量、Standard/FluxDifferencing 体积积分及双曲边界接口。
没有修改笛卡尔控制方程。压力平衡非守恒项、DG/FV 混合、完整阶段正性、BR1、MPI 通信和动态适应留给后续批次。

## 数值组织

`AdaptiveDGSpatialOperator3D` 拥有一个不可变叶网格快照。构造时编译共形面、物理边界和 mortar 计划并检查覆盖与几何。
体积积分使用只读几何视图；该视图没有伪造共形 face topology，也不逐叶创建临时网格。
Pimpl 保持几何视图指向的内部存储地址稳定，算子移动后仍有效。
当前空间算子要求完整串行叶分区，不接受第一批的局部 owned/ghost 集合用于伪全域计算。

共形面只计算一份面积加权数值通量，两侧使用相反贡献。物理边界继续调用现有 `numericalFlux` 回调，并传入当前 RK 阶段时间。
mortar 上先按粗面参数方向投影四块状态，再按 `finePermutations` 匹配细面节点，在细面外法向下计算共同通量。
细面直接接收通量，粗面使用四块反向张量投影的和及 `-4` 因子；反向矩阵每个切向方向已包含二分缩放。
该因子仅与本实现的“细面面积加权外向通量 + 当前反投影矩阵”约定配套，不能在其他位置重复乘除。
最后按 LGL 端点提升与体积 Jacobian 加入强形式的数值通量减物理通量修正。

Euler 的正节点数据在子面插值后可能失去正性。本批增加了 mortar 迹保护：
对整块投影状态采用共同系数，向物理体积加权粗单元均值缩放，密度/压力下限为 `1e-12`；
它只改变通量使用的面迹，不裁剪或修改体积自由度。两侧仍共享一份通量，因此保持界面积分配对。
不可容许粗均值或非有限投影会抛出包含 root/path/level/face/quadrant/time 的错误。
`AdaptiveRHSStatistics3D` 可统计发生迹缩放的子面数。这里不提供 RK 阶段正性、重试或强激波稳定性保证。

CFL 估计沿用现有三维逆映射波速公式，并检查邻居与 mortar 迹的波速，包含迹保护后的状态和细单元尺度。
这是显式步长估计，不是整个高阶算法保正的充分条件。

`AdaptiveRK4Integrator3D` 用于当前固定网格的光滑验证，四个阶段分别使用 `t,t+dt/2,t+dt/2,t+dt`。
源项与边界都按当前阶段评估；阶段失败不修改输入解。不在 RK 阶段间细化/粗化。
完整 AMR 事务、缓存重建和并行时间推进仍按开发计划后续接入。

## 独立短时收敛驱动

目标：`dgsem3d_amr_hyperbolic_convergence`。

```bash
cmake -S . -B build_3d_release -DDGSEM_ENABLE_MPI=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build build_3d_release --target dgsem3d_amr_hyperbolic_convergence dgsem_test_adaptive_spatial_operator_3d -j 4
./build_3d_release/dgsem3d_amr_hyperbolic_convergence --problem=advection --meshes=2,4 --t-end=0.005 --vtk=1 --output=build_3d_release/amr_hyperbolic_smoke/advection
./build_3d_release/dgsem3d_amr_hyperbolic_convergence --problem=entropy --volume=ranocha --meshes=2,4 --t-end=0.005 --vtk=1 --output=build_3d_release/amr_hyperbolic_smoke/entropy
```

该程序是串行固定非共形网格验证，不是 MPI 生产算例，不应使用多进程同时写同一目录。
即使使用启用 MPI 的构建，本批驱动也只执行串行路径。后续第五批再接入实际进程间面通信和迁移。
本机只运行上述小网格短时 smoke，不运行完整物理演化。

默认参数：N=3、基础 K=2,4、终止时间 0.05、CFL=0.08、Rusanov 面通量、Standard 体积积分、关闭 VTU。
可切换 `--volume=central` 或 Euler 的 `--volume=ranocha`，也可设置 `--degree`、`--meshes`、`--t-end`、`--cfl`、`--vtk`。
有效 CFL 按已有三维收敛例习惯取 `base_CFL*K^(-max(0,(N-2)/4))`，降低高阶测试中的时间误差影响。

区域 `[0,1]^3`，三向周期，背景速度 `(0.7,-0.4,0.2)`。
单根森林先均匀细化至 K³，逻辑坐标下方八分体 `[0,0.5]^3` 再加一级，随后保持固定。
K 为递增的 2 的幂；日志的 base Kx/Ky/Kz 指基础网格，并非实际叶网格的三向总数。
K=2 和 K=4 分别有 15、120 个叶单元，6、24 个 mortar。
参考 `mesh_size=1/K`，最小尺寸 `h_min=1/(2K)`，相邻测试采用相同几何细化模式。

线性对流精确解为

\[
q=1+0.1\sin\bigl(2\pi(x+y+z-(a_x+a_y+a_z)t)\bigr).
\]

Euler 熵波采用相同的密度分布，常速度、p=1、gamma=1.4，五个守恒变量均推进。
它是光滑熵波，不是等熵涡或激波算例。Ranocha 通量的复用也不等同于已经证明整个非共形离散熵稳定。

## 日志、CSV 与 VTU

日志按现有三维精度例输出起始网格和每级结果，包括：

- degree、mpi_ranks=1、基础 Kx/Ky/Kz、实际叶数和 mortar 数；
- 含所有守恒分量的 dofs、mesh_size、h_min；
- 过积分 RMS L2、采样点 Linf、观测 L2/Linf 阶、理论 N+1；
- 标量积分或 Euler 质量变化、Euler 能量变化、终止时间、步数和 wall_time。

时间使用普通小数。L2 定义为 `sqrt(integral(error^2)/volume)`，分析 LGL 阶数为 `2N+3`。
Linf 是同一分析网格上的逐点最大误差，不是 RMS；Euler 收敛报告针对密度。
第一档网格没有观测阶。只正常输出阶数，不进行自动收敛 PASS/FAIL 判断。
`expected=N+1` 表示光滑解 L2 精度的目标阶数，Linf 阶同时输出供观察。
CSV 含同样的误差、规模、阶数、时间和收支字段，首档 observed_order/linf_order 留空。

可选最终 VTU 使用第一批网格诊断写器，新增 `TimeValue` 元数据，保存层级和各守恒分量单元均值 `q0_average...`。
它用于查看网格和平均状态，不是高阶节点流场重构，不含 PVTU 或 checkpoint。

## 验证范围

```bash
ctest --test-dir build_3d_release -R 'dgsem_test_(adaptive_spatial_operator_3d|amr_hyperbolic_output_3d_smoke)' --output-on-failure
```

空间测试覆盖：六个 mortar 方向上的精确多项式残差、八种参数排列的两种粗侧角色、周期常量保持、
随机不连续标量与五分量 Euler 的积分守恒、开放边界通量收支、现有滑移壁面、
Standard/Ranocha FD 与现有共形空间算子的一致性、mortar 迹保护及对应 CFL、
非法连接/非守恒不配对策略拒绝（第三批现已接入 FV）、RK 源项/边界阶段时间、阶段失败输入不变和短时对流加密趋势。
输出 smoke 覆盖标量 Standard 与 Euler Ranocha 的 CSV、最终时间和 VTU 元数据。

本批验证不替代后续压力平衡、DG/FV、BR1、动态适应及多进程验证。

本次本机结果：Release 下新增空间/输出测试、第一批基础/输出测试和既有体积/表面/空间算子共 7 项通过；
UBSan 的新增 2 项通过；启用 MPI 构建后的新增 2 项串行基础测试通过。
独立解析 CSV/VTU，核对叶数、变量自由度、最终时间、质量变化和字段数量。
本机只运行 N=3、基础 K=2,4、t=0.005 的独立算例 smoke：

| 模式 | K=2 RMS L2 | K=4 RMS L2 | 观测 L2 阶 | 目标阶 |
|---|---:|---:|---:|---:|
| 标量 Standard | 3.390989e-3 | 2.263485e-4 | 3.905088 | 4 |
| Euler 熵波 Ranocha | 3.387153e-3 | 2.261383e-4 | 3.904796 | 4 |

这些是初始插值与短时演化的综合误差，不作为完整周期的精度验证。
两档实际叶数为 15、120，mortar 数为 6、24；K=4 的质量变化为零（当前浮点输出），Euler 能量变化约 `4.44e-16`。

参考：[本仓库二维自适应空间算子](../../include/dgsem/operators/2d/adaptive_spatial_operator_2d.hpp)、
[Trixi 原生树三维 mortar](https://github.com/trixi-framework/Trixi.jl/blob/main/src/solvers/dgsem_tree/dg_3d.jl)、
[Trixi 三维面积加权通量投影约定](https://github.com/trixi-framework/Trixi.jl/blob/main/src/solvers/dgsem_p4est/dg_3d.jl)。
参考其数值处理不引入 p4est/p8est 后端依赖。
