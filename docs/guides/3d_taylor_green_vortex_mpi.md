# 无黏 Taylor–Green 涡 DGSEM MPI 非线性演化

入口：`examples/3d/euler/main_3d_euler_taylor_green_vortex_mpi.cpp`。  
初值与涡量诊断：`examples/3d/euler/taylor_green_vortex_problem.hpp`。  
构建目标：`dgsem3d_euler_taylor_green_vortex_mpi_example`。

这是独立的三维 Euler 算例，不修改已有等熵涡、激波或二维黏性 TGV 算例。
没有 checkpoint/restart，不提供超算提交脚本。本机仅执行小网格短时 smoke test。

## 论文初值与默认参数

依据 Shu 等，*Numerical Convergence Study of Nearly Incompressible, Inviscid
Taylor–Green Vortex Flow*，Journal of Scientific Computing 24 (2005)，
DOI：[10.1007/s10915-004-5407-y](https://doi.org/10.1007/s10915-004-5407-y)，
方程 (13)–(17) 的初值，演化至图 3 所示的 t=3、5。
采用论文物理设置，但数值方法使用本仓库 DGSEM，不复现论文的 Fourier 滤波方法。

计算域为 \([0,2\pi]^3\)，三个方向全部周期，\(\gamma=1.4\)：

\[
\begin{aligned}
\rho_0&=1,\\
u_0&=\sin x\cos y\cos z,\\
v_0&=-\cos x\sin y\cos z,\\
w_0&=0,\\
p_0&=100+\frac{(\cos 2z+2)(\cos 2x+\cos 2y)-2}{16}.
\end{aligned}
\]

这里保留论文压力公式的 **−2/16** 常数项：初始平均压力为 99.875，
压力范围为 [99.5,100.25]。这不同于一些采用平均压力 100 的标准 TGV 初值。
背景高压使初始 Mach 数约为 0.08；求解的仍是可压缩 Euler，而非不可压缩投影方程。
没有物理黏性，也不是常见的 Re=1600 Navier–Stokes TGV。

| 项目 | 默认设置 |
| --- | --- |
| 多项式次数 | N=3，每单元 4×4×4 个 LGL 节点 |
| 网格 | 64×64×64 固定 Cartesian 六面体 |
| 时间 | t=0 到 5，不将其解释为一个已知周期 |
| DG 体积分 | Ranocha flux differencing |
| 单元面通量 | EulerRanochaRusanovFlux3D：Ranocha 中心通量 + Rusanov 耗散 |
| 体积模式 | dg，默认不混入 FV、不启用 HG 指示器 |
| 时间积分 | CarpenterKennedy2N54，五阶段四阶低存储 RK |
| CFL | 0.15，使用仓库全局可压缩双曲时间步估计 |
| 正性保护 | 逐 RK 阶段缩放，rho/p 下限均为 1e-12 |
| 拒步 | 最多 8 次尝试（包含首次），失败步长减半，下限 1e-14 |
| 日志与 history CSV | 每 100 步，另含初始、最终及快照时刻 |
| VTU/PVTU | t=0、3、5，默认二进制、无压缩、原生 LGL 子网格 |

初始 w=0 不意味着二维计算：初值在 z 方向变化，压力梯度会立即产生 z 动量，
并发生真正三维的非线性演化。没有已知的完整演化解析解，因此不输出解析误差、
理论 N+1 阶或自动物理 PASS/FAIL。

默认共有 262,144 个 DG 单元、16,777,216 个 DG 节点，
五个守恒变量合计 83,886,080 个标量 DOFs。DG 单元数、重复面节点、非均匀 LGL
节点分布及数值耗散均与 Fourier 不同；不能把 64³ 个 N=3 DG 单元直接宣称为
论文 256³ 个 Fourier 配点的等价分辨率。论文图 3 的方法为 F-EF-16，
这里没有施加其 Fourier 指数滤波。

## MPI 与可选方法

每个进程直接生成自己的 Cartesian 单元、拓扑与几何，交换进程间周期面的解迹；
不在根进程构建或收集全局三维解。诊断通过局部积分与 MPI 归约汇总，
时间步取全局最小值，拒步判断在进程间保持一致。

- `--volume-mode dg|hybrid|full-fv`：默认 dg；hybrid 使用 rho*p 的 HG 指示器、
  alpha_max=0.5、alpha_min=0.001，并默认进行 MPI 邻面平滑。
  full-fv 为纯子单元 FV 体积项，作为耗散对照，不是纯高阶 DG。
- `--surface-flux ranocha-rusanov|rusanov|hllc`：控制 DG 单元面通量。
- `--low-order-flux rusanov|hllc`、
  `--reconstruction first-order|muscl-minmod|muscl-mc`：仅作用于非 dg 模式的
  FV 子单元体积项。MUSCL 是仓库现有的内部原始变量重构，不改变单元面通量。
- `--integrator ck54|ssprk54`：均为四阶；默认 ck54。
- 还支持 `--alpha-max/min`、`--no-alpha-smoothing`、正性与拒步参数。

这是近不可压缩演化问题，不能为了让曲线平滑就直接将大量单元切成 FV。
比较体积模式、面通量或网格时，应同时检查涡量结构、动能和总能量，
判断差异是否来自数值耗散；smoke test 不保证长期欠分辨演化稳定。

## 日志和 history CSV 包含什么

启动日志列出论文与方法差异、计算域/边界、N、网格、DOFs、MPI 进程拓扑、
通量/体积模式、时间积分/CFL、正性重试设置、初始总量、Jacobian/度量残差、输出计划。
进度日志遵循其他三维非定常算例的风格，time 使用普通小数，不用科学计数法。

主要诊断为：

\[
K(t)=\int_\Omega\frac12\rho|\boldsymbol u|^2\,dV,\qquad
\mathcal Z(t)=\int_\Omega\frac12|\boldsymbol\omega|^2\,dV,\qquad
\boldsymbol\omega=\nabla\times\boldsymbol u.
\]

- step、time、dt、累计 wall_time；K、K/K0；enstrophy、Omega/Omega0。
- 最大涡量模、速度散度的体积归一化 RMS、最大速度/Mach 数、rho/p 范围。
- 总质量、三方向动量和总能量相对离散初始值的变化。
- 实际应用的 alpha 范围/均值、混合单元数，以及累计正性限制单元数、拒步次数。
  dg 模式的 alpha 为 0，full-fv 为 1，不误报未实际使用的混合系数。

CSV 文件为 `taylor_green_3d_mpi_history.csv`，另保存完整守恒总量、混合比例、
累计限制器调用/密度限制/压力限制/失败统计及限幅前后最小 rho/p；每次报告刷新文件。
累计限制数量是各 RK 阶段、各进程的计数，不是去重后的不同单元数。

诊断使用本算例的 LGL 体积求积，未另做过积分。
初始连续参考值为
\(M_0=8\pi^3\)、\(K_0=\pi^3\)、\(\mathcal Z_0=3\pi^3\)，
初始总能量为 \([8(100-0.125)/(\gamma-1)+1]\pi^3\)。
日志同时给出离散初值；所有变化和归一化比值使用实际离散初值，
避免将粗网格的初值采样/导数误差算成后续演化损失。

涡量和散度通过**单元内 DG 速度插值多项式的物理导数**计算：
先对三个参考方向求导，再通过逆度量转到物理方向。不加入面跳跃提升项，
也不跨单元或跨进程平均，属于 broken DG 导数。
因此它不是论文的全局 Fourier 导数；欠分辨时，单元间跳跃不会计入 enstrophy。
full-fv 模式也采用这一诊断定义，而不是 FV 环量重构。不同网格/方法比较时需说明口径。
enstrophy 定义中没有密度因子。

周期 Euler 应监测质量、动量和**总能量**守恒。
动能可以通过压力功与内能交换，不要求动能严格不变，也不能将全部动能下降都视为
数值耗散；enstrophy 也不是三维 Euler 的守恒量。随网格加密比较其演化曲线及空间结构，
不能仅凭某一个比值或有限时刻的峰值判断方法正确或证明奇异性。

## 可视化与快照

每个 MPI 进程写 VTU，根进程写引用各块的 PVTU，前缀为
`taylor_green_3d_step_XXXXXXXX`。默认保存 t=0、3、5；
`--vtk-times LIST` 可更改中间物理时刻，求解器缩短时间步准确到达该时刻，
不是对两个时间层插值。初始/最终输出由独立开关控制；
若关闭最终输出，即使最终时刻列在 vtk-times 中也不额外写最终快照。

VTK 的 14 个标量字段：

`density`、`velocity_x`、`velocity_y`、`velocity_z`、`pressure`、`mach`、
`kinetic_energy_density`、`vorticity_x`、`vorticity_y`、`vorticity_z`、
`vorticity_magnitude`、`enstrophy_density`、`velocity_divergence`、`shock_indicator_alpha`。

其中 `enstrophy_density=|curl u|²/2` 对应论文图 3 所研究的局部涡量平方场，
不同于 history 中的体积积分 enstrophy。可用 ParaView 打开 PVTU，查看三维结构与
相同位置的切片；与论文比较时需匹配物理时刻、截面、取值范围和变量定义，
不能将涡量模与 enstrophy 密度混为同一变量。

输出选项：`--vtk-times 1,2,3,4,5`、`--vtk-interval N`、
`--no-initial-vtk`、`--no-final-vtk`、`--no-vtk`、
`--vtk-format binary|ascii`、`--vtk-compression none|zlib`、
`--vtk-subcells N`、`--vtk-fields LIST`。
zlib 需要构建时检测到该库，并使用 binary 格式。默认 `--vtk-subcells 0` 保留
原生 LGL 节点；正数为可视化均匀子网格，过小会遗漏高阶结构。
筛选变量可以降低输出体积，但不会减少求解 DOFs 或改变 history 诊断。
`--no-vtk` 仍写 history CSV。没有默认 gather 三维全场 CSV。
完整快照涉及大量节点与 14 个字段，超算上应提前考虑存储配额与文件数，
每次运行采用独立目录，避免覆盖已有数据。

## 超算构建与运行命令

```sh
cmake -S . -B build_mpi -DCMAKE_BUILD_TYPE=Release -DDGSEM_ENABLE_MPI=ON
cmake --build build_mpi --target dgsem3d_euler_taylor_green_vortex_mpi_example -j 8

mpiexec -n 1024 build_mpi/dgsem3d_euler_taylor_green_vortex_mpi_example \
  --elements 64 --degree 3 --t-end 5 --cfl 0.15 \
  --vtk-times 3,5 \
  --output-dir docs/results/3d/euler/taylor_green_vortex_mpi/run_001
```

可将启动器换成平台要求的 `yhrun -n 1024`，申请的资源须与 MPI 进程数一致。
以上只是命令，不是提交脚本。网格、次数、终止时间和 CFL 均为运行时参数；
方向网格可分别用 `--elements-x`、`--elements-y`、`--elements-z` 指定。
三方向须有足够单元容纳进程划分，且至少每进程一个单元。
若进行分辨率研究，分别运行不同网格，并使用不同输出目录。

## 本机 smoke test 范围

新增三项测试：

1. 单进程初值、压力常数、初始质量/动能/总能量、解析涡量对照、线性速度场物理导数。
2. 四进程 5×4×3、N=3，检查周期面 MPI RHS、全局 CFL、涡量和四个 1e-5 时间步
   与串行参考一致，并覆盖 dg、hybrid、full-fv。
3. 两进程输出测试：3³、N=2、t=0.0004，覆盖三种体积模式、两种四阶积分器、
   表面/低阶通量、正性统计、初始/中间/最终 ASCII VTU/PVTU、CSV 和关闭 VTK；
   另用 4×5×3、N=3、t=0.0001 检查默认二进制输出与字段筛选。

```sh
cmake --build build_mpi --target dgsem3d_euler_taylor_green_vortex_mpi_example \
  dgsem_test_taylor_green_vortex_3d dgsem_test_taylor_green_vortex_mpi_3d -j 4
ctest --test-dir build_mpi -R taylor_green --output-on-failure
```

以上测试不运行默认 64³、t=5，也不能代替超算上的完整非线性演化验证。
