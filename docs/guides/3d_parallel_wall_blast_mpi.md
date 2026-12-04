# 两平行壁面之间高压球爆破 DGSEM MPI 算例

入口：`examples/3d/euler/main_3d_euler_parallel_wall_blast_mpi.cpp`。
初值、边界和柱坐标速度：`examples/3d/euler/parallel_wall_blast_problem.hpp`。
构建目标：`dgsem3d_euler_parallel_wall_blast_mpi_example`。

本算例独立于现有 Pan-Xu 球面 Riemann、Sedov 和统一激波验证集。
不改变它们的初值、默认参数、输出文件或行为；不含 checkpoint/restart，
不提供超算提交脚本。

## 论文依据与物理设置

Du, Yuan and Wang, *A High-Order Modified Finite Volume WENO Method on 3D
Cartesian Grids*, Communications in Computational Physics 26 (2019), 768-784,
DOI: [10.4208/cicp.OA-2018-0254](https://doi.org/10.4208/cicp.OA-2018-0254)。
采用 §3.2.2 的工况及图 3 的最终时刻，不复现论文的 FV WENO 算法。

| 参数 | 默认设置 |
| --- | --- |
| 方程与气体 | 三维理想气体 Euler，gamma=1.4 |
| 计算域 | [0,1.5] × [0,1.5] × [0,1] |
| 球心、半径 | (0,0,0.4)，r0=0.2 |
| 球内 | rho=1，速度=0，p=5 |
| 球外 | rho=1，速度=0，p=1 |
| x=0、y=0 | 对称面，仅反射法向速度 |
| z=0、z=1 | 两个真实反射固壁，仅反射法向速度 |
| x=1.5、y=1.5 | 零梯度/复制内侧状态的出流 |
| 网格 | 75 × 75 × 50 固定 Cartesian 六面体，hx=hy=hz=0.02 |
| 终止时间 | t=0.7 |
| DG 多项式次数 | N=3，仓库选取，不是论文的 WENO-Z7 参数 |
| CFL | 0.08，仓库 DG 时间步定义；不同于论文 CFL=0.5 |

默认网格按用户要求改为 75×75×50；论文图 3 使用 150×150×100。
这里只改变网格分辨率，计算域、初值、边界和其他数值参数均不变。

镜像 x/y 对称面后是整个壁面夹层中的球体；本域仅占四分之一，不是八分之一。
两面壁面分别距球心 0.4 和 0.6，反射后流场不再球对称，理想连续解仍绕 z 轴
轴对称。不能把球面 Sod 或一维径向 Euler 解作为此时的参考。

出流复用现有 `SupersonicOutflowEulerBoundary3D` 的复制内侧状态实现；
这里只取它的零梯度/透射行为，不假定流动处处超声速，也不声称严格无反射。
论文只写 outflow，未给出具体鬼单元细节。

## DGSEM 和 MPI

- 高阶 DG 体积分：Ranocha flux differencing；DG 单元面通量：Rusanov。
- HG 指示器：rho*p，alpha_max=0.5，alpha_min=0.001，MPI 邻面平滑。
- FV 子单元：默认 HLLC + 内部 MUSCL-MC 原始变量重构。
- 默认 `hybrid`，可选择 `full-fv` 作耗散对照；后者不是纯 DG 算例。
- SSPRK54，逐 RK 阶段正性缩放，rho/p 下限 1e-12，全局拒步/减步长重试。
- 本地生成长方体拓扑与几何，每个进程只保留自己的单元与解；面迹交换复用
  已有 MPI 缓存，时间步取全局最小值。

初值按偏移球心的真实半径在 LGL 节点上直接采样，不平滑。
rho=1 因而离散初始质量应等于域体积 2.25；初始压力曲面不对齐网格，
离散能量可与连续积分不同。日志同时报告连续与离散初始质量/能量，
后续变化以离散初始值为基准。

默认 281,250 个 DG 单元、每单元 64 节点、五个守恒变量合计
90,000,000 个标量 DOFs。不能把同数量的 FV 单元当作相同计算成本；
1024 MPI 进程平均约 275 个单元/进程，实际按笛卡尔块分配。

## 超算构建与直接运行

```sh
cmake -S . -B build_mpi -DCMAKE_BUILD_TYPE=Release -DDGSEM_ENABLE_MPI=ON
cmake --build build_mpi --target dgsem3d_euler_parallel_wall_blast_mpi_example -j 8

mpiexec -n 1024 build_mpi/dgsem3d_euler_parallel_wall_blast_mpi_example \
  --elements-x 75 --elements-y 75 --elements-z 50 \
  --degree 3 --t-end 0.7 --cfl 0.08 \
  --output-dir docs/results/3d/euler/parallel_wall_blast_mpi/run_001
```

在相应超算上可将 `mpiexec -n 1024` 换成平台要求的 `yhrun -n 1024`，
申请资源需与启动进程数一致。以上是运行命令，不是提交脚本。
每次运行使用独立输出目录，避免覆盖旧数据。

网格无需是 2 的幂或整除进程拓扑，但每个方向须有足够单元覆盖进程划分。
`--elements K` 会将三个方向都设为 K；保持等边单元宜按 3:3:2 比例设置三个
方向，例如 30×30×20、60×60×40、120×120×80。

常用选项：

- `--elements-x/y/z`、`--elements`、`--degree`、`--cfl`、`--t-end`。
- `--sphere-radius`、`--inner-density/pressure`、`--outer-density/pressure`。
  球心和计算域固定；半径必须小于 0.4，避免球体初始穿过壁面。
- `--low-order-flux hllc|rusanov`、`--reconstruction first-order|muscl-minmod|muscl-mc`。
- `--volume-mode hybrid|full-fv`、`--alpha-max/min`、`--no-alpha-smoothing`。
- `--density-floor`、`--pressure-floor`、`--max-retries`、`--retry-factor`、`--minimum-dt`。
- `--analysis-interval`、`--output-dir`、`--csv`。
- `--profile-bins-r/z`、`--no-cylindrical-profile`。
- `--vtk-interval`、`--vtk-format binary|ascii`、`--vtk-compression none|zlib`、
  `--vtk-subcells`、`--vtk-fields`、`--no-initial-vtk`、`--no-final-vtk`、`--no-vtk`。

## 日志包括哪些内容

启动日志参照已有三维激波算例，列出论文出处及 DGSEM 方法差异、域、球心/半径、
内外状态、六个边界、网格/N/DOFs、MPI 进程拓扑、通量/重构、时间/CFL、
正性重试设置、初始总量、Jacobian/度量残差和输出计划。

默认每 25 步，加初始和最终时刻，输出：

- step、time、dt、累计 wall_time。**time 使用普通小数，不用科学计数法**。
- 密度、压力范围，最大速度和 Mach 数。
- 柱坐标径向速度范围、轴向速度范围、周向速度绝对最大值和体积归一化 RMS。
- 上下两面物理壁面的压力最小值、最大值和面积加权平均值。
- 相对初始球心的超压范围代理 `overpressure_extent_from_center`：
  压力不低于外压加当前峰值超压 10% 的最远节点距。
  **反射后它不是唯一的激波半径，也不是解析误差。**
- HG alpha 范围/均值、混合单元数量/比例、累计正性限制和拒步数。
- 质量、三方向动量、总能量相对离散初始状态的变化量。

history CSV 另外保留完整守恒总量、分阶段正性统计和限幅前后最小 rho/p。
壁面压力统计是 DG 内侧迹的面 LGL 积分，不是单节点压力或壁面通量重建压力。
墙面施力使动量可变化；x/y 出流使质量/能量可变化，不输出自动守恒 PASS/FAIL。
不输出光滑问题 N+1 收敛阶或虚构解析误差。

柱坐标半径 R=sqrt(x²+y²)，u_R=(x*u+y*v)/R，u_phi=(-y*u+x*v)/R，
u_z=w。轴线上周向基无定义，u_R/u_phi 诊断取零，保留 u_z。
反射会产生真实的非球面径向运动，但理想无旋轴对称解的 u_phi 仍应为零。
u_phi 只是一项诊断，不能单独证明密度/压力完全轴对称。

## 输出与论文作图比对

独立前缀 `parallel_wall_blast_3d`：

1. `parallel_wall_blast_3d_mpi_history.csv`：运行历史。
2. `parallel_wall_blast_3d_cylindrical_step_XXXXXXXX.csv`：
   初始/最终 (R,z) 分箱，不是球壳平均。保存上下界、加权平均位置、节点数、
   离散体积、rho/p/u_R/u_z 均值与标准差、u_phi RMS、alpha 均值。
   每个进程本地累加 LGL weight*Jacobian，MPI 归约后仅根进程写入；
   不 gather 全量解。默认 128×100 箱，空箱省略。
3. 分进程 VTU + PVTU：默认保存初始与最终，默认 binary、无压缩、原生 LGL 子网格。

VTK 字段：density、velocity_x/y/z、pressure、mach、shock_indicator_alpha、
cylindrical_radius、entropy_measure、cylindrical_radial_velocity、azimuthal_velocity、
sphere_center_distance。最后一项距 (0,0,0.4)，不同于 R。

(R,z) 箱内标准差还包含径向/轴向变化，不能直接当作轴对称误差。
R>1.5 的圆环被方形出流域截断，角向覆盖不完整；分箱是离散采样统计，
不是完整圆环的解析平均。它也不是 y=0 的单侧轴截面。

论文图 3 的主要对比应使用 t=0.7 时的三维压力结构及 **y=0 的 x-z 截面**，
配套 0.781 到 1.475 的 30 条等间距压力等值线，并同时检查全场压力范围，
避免窄色标隐藏过冲。不要用一条球壳曲线替代壁面反射结构的比较。

## 本机只做 smoke test

回归使用 5×5×4、N=3：检查偏移球心初值、四个反射/对称面与两个复制出流面、
柱坐标投影、串行/MPI RHS、全局 CFL 和四个 1e-4 小步的 SSPRK/正性一致性。
输出测试仅 4³、N=2、t=0.002，覆盖初始/中间/最终 PVTU、字段筛选、
history CSV、初始/最终 (R,z) CSV 与 MPI 节点计数。

```sh
cmake --build build_mpi --target dgsem3d_euler_parallel_wall_blast_mpi_example \
  dgsem_test_parallel_wall_blast_3d dgsem_test_parallel_wall_blast_mpi_3d -j 4
ctest --test-dir build_mpi -R parallel_wall_blast --output-on-failure
```

smoke test 不能证明 t=0.7 的壁面反射结构已验证；完整生产网格和完整物理时段
仅在超算上运行。本机不执行默认 75×75×50、t=0.7 算例。
