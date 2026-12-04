# 三维 Navier–Stokes：第四批——曲线六面体、自由流与 MPI

后续更新：[真实黏性壁面](3d_navier_stokes_viscous_walls.md)已增加无滑移等温／绝热和切向运动壁面，支持串行、曲线面及 MPI。下文保留第四批交付时的范围记录。

## 完成范围

BR1 现在支持**静态、共形、高阶曲线六面体的串行和 MPI 计算**。复用原有 invariant-curl 几何、直接生成本地曲线网格和两阶段黏性面交换，生产 MPI 算例不复制全局高阶网格。

- 原仿射限制替换为正 Jacobian、有限度量和逆度量 `Ja/J` 一致性检查。
- BR1 构造时逐单元检查离散度量恒等式、尺度面法向与体积度量边界迹的一致性；原公共面坐标、排列、反向法向检查保留。
- 梯度与保守黏性散度使用同一套离散度量，三方向张量积求导，不构造三维稠密求导矩阵。
- 保留 Standard／Ranocha flux differencing、RK4／SSPRK3／2N54、全局双 CFL、逐阶段源项、失败同步和回滚。
- 误差积分使用分析节点处的坐标多项式导数行列式，MPI 按相同的分析体积加权归约，不再假设单元内 J 恒定。
- 原 NS 制造解 MPI 入口增加曲线几何选项；Cartesian 默认参数不变。

**尚未完成 NS 无滑移／等温／绝热壁面、黏性 DG/FV 混合、AMR/mortar、移动网格、隐式/IMEX、正式黏性 TGV 验证。**曲线物理边界只验证了已有外推测试条件，不能视为真实黏性壁面已可用。本批不添加 checkpoint、调度脚本或 VTK 输出。

## 与 Trixi 的对应

核对固定版本 `7412b4ecc69250bd50463a4b387fa80b8fb3f0c9` 的 [dg_3d_parabolic.jl](https://github.com/trixi-framework/Trixi.jl/blob/7412b4ecc69250bd50463a4b387fa80b8fb3f0c9/src/solvers/dgsem_p4est/dg_3d_parabolic.jl)，尤其 `calc_volume_integral_gradient!` 和黏性散度的 `calc_volume_integral!`：梯度先求参考导数再乘转置度量，散度先投影为逆变通量再求参考导数。本仓库采用等价的 strong-form SBP 写法及中央 BR1 迹。

```text
G_a W = (Ja1_a Dr W + Ja2_a Ds W + Ja3_a Dt W)/J
        + face_lift[nJ_a (W* - W)]/J

div Fv = [Dr(Ja1·Fv) + Ds(Ja2·Fv) + Dt(Ja3·Fv)]/J
         + face_lift[Fv*_nJ - Fv·nJ]/J
```

梯度不能随意把 Ja 移入导数：离散求导不满足通常的乘法法则。梯度也不能使用另一套坐标叉乘逆度量，而散度仍使用 invariant-curl 度量。已通过带单元跳跃的热传导测试验证这对算子的离散分部积分关系和耗散符号，不只是测试常量解。

MPI 延续[第三批](3d_navier_stokes_third_batch.md)的 W 迹交换和五分量法向黏性通量交换，公共尺度法向精确反向。对应 [dg_3d_parabolic_parallel.jl](https://github.com/trixi-framework/Trixi.jl/blob/7412b4ecc69250bd50463a4b387fa80b8fb3f0c9/src/solvers/dgsem_p4est/dg_3d_parabolic_parallel.jl)，没有复制非共形 mortar 能力。

黏性 CFL 继续使用逐节点逆度量平方的保守最大界及 `(N+1)^4` 缩放，不是任意扭曲单元上的锐利谱稳定性保证，也未复制 Trixi 的 CFL 系数；扭曲网格应检查质量，必要时降低 CFL。

## 曲线制造解 MPI 入口

源文件 `examples/3d/navier_stokes/convergence_study_3d_navier_stokes_mms_mpi.cpp`，目标 `dgsem3d_navier_stokes_mms_convergence_mpi`。新增参数：

- `--geometry=cartesian|curvilinear`，默认 Cartesian。
- `--geometry-degree=0`，0 跟随解阶数 N，也可指定正整数 G。
- `--warp-amplitude=0.04`，范围 `[0,0.06]`；0 提供无扰动基准。

从逻辑 `[-1,1]^3` 映到物理 `[0,1]^3`：

```text
b = sin(pi*r) sin(pi*s) sin(pi*t)
x = (r+1)/2 + A b
y = (s+1)/2 - 0.75 A b
z = (t+1)/2 + 0.625 A b
```

边界扰动为零，周期面相差单位平移。A 是全局物理坐标中的固定振幅，加密时不缩小。制造解和解析源项按物理坐标求值，密度、三个速度和温度均时空变化，`p=rho*T`；不因坐标映射改写物理源项。

独立几何阶数沿用已有模块：先在 G 阶 LGL 表示几何，再在 N 阶解节点求值，最后以解节点坐标构造离散度量。**G>N 不表示完整保留高于 N 阶的几何多项式**，也不是独立高阶几何积分方案；过粗或低阶采样可能弱化映射，正式验证建议先用 G=N=3。

其他默认不变：N=3，K=10/20/40，t_end=0.2，gamma=1.4，mu=0.01，Pr=0.72，双 CFL 均 0.15，RK4、Ranocha 体通量、Rusanov 面通量、BR1 黏性项。只报告误差和阶数，不自动判断收敛通过／失败。

曲线模式默认 CSV：`docs/results/3d/navier_stokes/curvilinear_mms_mpi/ns_curvilinear_mms_3d_mpi_convergence.csv`，不会覆盖 Cartesian 默认结果。显式 `--csv=path` 优先，`--csv=` 关闭；不同作业应指定不同路径。

超算命令示例（不是作业脚本）：

```sh
cmake -S . -B build_ns_mpi -DCMAKE_BUILD_TYPE=Release \
  -DDGSEM_ENABLE_MPI=ON -DCMAKE_CXX_COMPILER=mpicxx
cmake --build build_ns_mpi --target dgsem3d_navier_stokes_mms_convergence_mpi -j 8
yhrun -n 512 ./build_ns_mpi/dgsem3d_navier_stokes_mms_convergence_mpi \
  --geometry=curvilinear --geometry-degree=3 --warp-amplitude=0.04 \
  --degree=3 --meshes=10,20,40 --t-end=0.2 \
  --mu=0.01 --prandtl=0.72 --cfl=0.15 --cfl-parabolic=0.15 \
  --integrator=rk4 --volume-form=ranocha \
  --csv=docs/results/3d/navier_stokes/curvilinear_mms_mpi/my_run/convergence.csv
```

最粗网格只有 1000 单元，不能用 1024 ranks；512 ranks 可用，但粗网格每 rank 单元很少，性能需实测。完整收敛研究未在本机执行；应检查各变量误差趋势，必要时减小时间步排除时间误差。

## 日志与误差定义

保留第三批日志和简洁两行收敛摘要，时间为固定小数：

- 配置：方程、变量、通量、BR1、边界、区域、积分器、MPI ranks、N、网格列表、mu/Pr、终止时间、双 CFL；曲线模式还显示映射振幅和几何阶数。
- 每层：degree、mpi_ranks、Kx/Ky/Kz、dofs、mesh_size、time、五个原始变量的 RMS L2／Linf、综合 RMS L2、最大 Linf、综合及各变量的 L2/Linf 观测阶、理论空间阶 N+1。
- 状态：密度／压力范围、原始 mass_change、对流／黏性 dt、实际 dt 范围、步数、最大 wall time。
- 新增 metric_residual、jacobian_range、analysis_volume；CSV 末尾还记录几何模式、几何阶数、振幅。

`RMS L2=sqrt(integral(error^2)/volume)`，分析阶为 2N+3。先插值守恒变量再转原始变量；对坐标多项式的导数插值再求 determinant，而不是插值已有的低阶节点 J。MPI 用同一积分定义的局部体积加权，不直接平均各 rank 的 RMS。Linf 是分析节点的最大绝对误差，不是 RMS。

mesh_size=1/K 为逻辑划分尺度；曲线单元实际物理尺寸不均匀。analysis_volume 应接近 1，J 严格为正，度量残差应接近舍入误差。mass_change 含制造源项，不是扣除源项的守恒余额。综合原始变量 RMS 未按特征量无量纲化，应同时查看各变量误差。

## 本机验证范围

新增串行 `dgsem_test_curvilinear_navier_stokes_3d`：N=2/3/4、不同几何采样阶、非恒定 J、自由流、常物理通量散度、三个 RK、零黏度精确退化、周期守恒、带跳跃热传导 SBP 关系、黏性 CFL、可表示物理多项式精确梯度和曲线误差积分体积。另用 determinant 含六次项的 Q3 几何及已知解析体积，检查直接插值低阶节点 J 的混叠问题；还测试拒绝负 J、Ja/J 不一致、破坏度量恒等式、翻转面法向。

扩展四 rank `dgsem_test_navier_stokes_mpi_3d`：直接本地曲线网格与极小串行全局参考对照，覆盖梯度、黏性/完整 RHS、源项、三个 RK、双 CFL、过积分误差和体积、自由流、周期守恒、热传导 SBP、零黏度退化，以及仿射和曲线公共面全部八种排列。全局网格仅用于测试，不出现在生产 MPI 算例中。

八项新增曲线 MMS smoke：RK4 的 1/2/4 ranks、SSPRK3、2N54、Standard，以及 G=2/4；均为 N=3、3³→6³、t=0.002，包含不均匀分区。这些是实现通路与并行一致性验证，**不是完整空间收敛性认证**。

```sh
ctest --test-dir build_mpi \
  -R '^dgsem_test_(curvilinear_navier_stokes_3d|navier_stokes_mpi_3d|navier_stokes_curved_mms_mpi_3d_.*_smoke)$' \
  --output-on-failure
```

2026-10-20 本机验证：相关 Release 回归 28 项全部通过；MPI-disabled UBSan 串行回归 9 项、MPI-enabled UBSan 回归 9 项全部通过。保留先前对本机 ASan 运行时初始化问题的说明，没有声称本批通过 ASan。

RK4 曲线 smoke 的 K=6 综合 RMS L2，1/2/4 ranks 分别为 `3.058565676435804e-4`、`3.058565676435759e-4`、`3.058565676435757e-4`，观测阶约 `3.57838`。该层 metric_residual 约 `3.30e-17`，analysis_volume 与 1 的差约 `2e-14` 或更小。小网格／短时间结果只用于并行一致性，不据此宣称已经达到理论四阶。
