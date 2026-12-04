# 三维球面 Riemann MPI 算例

算例入口：`examples/3d/euler/main_3d_euler_spherical_riemann_mpi.cpp`。
物理初值与边界构造：`examples/3d/euler/spherical_riemann_problem.hpp`。
构建目标：`dgsem3d_euler_spherical_riemann_mpi_example`。

参考 Liang Pan、Kun Xu，*An Arbitrary-Lagrangian-Eulerian High-Order
Gas-Kinetic Scheme for Three-Dimensional Computations*，Journal of Scientific
Computing **88:8 (2021)**，第 4.3 节：
[论文 PDF](https://www.math.hkust.edu.hk/~makxu/PAPER/ALE-GKS-3D.pdf)，
[DOI](https://doi.org/10.1007/s10915-021-01525-9)。

这里复现论文的球面 Riemann **物理工况**，使用仓库的固定网格 DGSEM。
没有引入论文的 ALE、Lagrangian 网格运动、网格平滑或自适应移动网格。
没有加入 checkpoint/restart，也没有编写超算提交或绘图脚本。

## 默认参数与边界

| 项目 | 设置 |
| --- | --- |
| 方程 | 三维理想气体 Euler，gamma = 1.4 |
| 计算域 | [0,1] × [0,1] × [0,1]，完整球体的正八分之一区域 |
| 球心、半径 | (0,0,0)，r0 = 0.5 |
| r ≤ r0 | rho = 1，u = v = w = 0，p = 1 |
| r > r0 | rho = 0.125，u = v = w = 0，p = 0.1 |
| 网格 | 50 × 50 × 50 个固定笛卡尔六面体，沿用论文初始网格数量 |
| 多项式阶数 | N = 3；这是本仓库 DGSEM 的参数，不是论文 GKS 的离散参数 |
| 终止时间 | t = 0.25，沿用论文展示结果的时刻 |
| 时间推进 | SSPRK54，五阶段四阶 |
| DG 体积分 | Ranocha 通量差分 |
| DG 面通量 | Rusanov |
| FV 子单元 | HLLC + 内部 MUSCL-MC 原始变量重构 |
| 混合模式 | HG DG/FV，density × pressure 指示量，alpha_max = 0.5，alpha_min = 0.001，邻面平滑 |
| 正性 | 每个 RK 阶段缩放限制，rho/p 下限均为 1e-12，失败时全局减步长重试 |
| CFL | 0.08，各进程时间步取全局最小值 |
| 分析间隔 | 每 25 步，以及初始、最终时刻 |

x=0、y=0、z=0 使用滑移壁面实现对称条件，即仅反射法向速度。
x=1、y=1、z=1 使用 `CharacteristicFarfieldEulerBoundary3D`，参考状态取球外状态。
后者是仓库现有的**特征非反射近似**，不是严格三维透明边界。
球外状态也延拓到立方体中 r>1 的部分，不留未定义的角区。

初值在每个单元的 LGL 节点上按真实半径采样，不进行平滑。
曲面与六面体网格通常不对齐，因此初始离散质量/能量不一定恰好等于连续球体积分。
日志同时输出这两组初始总量；后续变化量以**离散初始总量**为基准。
正八分之一区域中的球内体积为 pi*r0^3/6。

## MPI 和直接运行

沿用三维本地笛卡尔拓扑/几何生成和面通信缓存。
每个进程只构造自己负责的网格与解，不在每个进程建立完整三维网格。
K 不要求是 2 的幂，也不要求被进程拓扑的每个方向整除；但每个方向必须
有足够单元覆盖该方向的进程划分，且每个进程至少负责一个单元。

在超算上用已有 MPI 编译器配置；以下是命令示例，不是提交脚本：

```sh
cmake -S . -B build_mpi -DCMAKE_BUILD_TYPE=Release -DDGSEM_ENABLE_MPI=ON
cmake --build build_mpi --target dgsem3d_euler_spherical_riemann_mpi_example -j 8

mpiexec -n 512 build_mpi/dgsem3d_euler_spherical_riemann_mpi_example \
  --elements 50 --degree 3 --t-end 0.25 --cfl 0.08 \
  --output-dir docs/results/3d/euler/spherical_riemann_mpi/run_001
```

超算使用 yhrun 时，用 `yhrun -n 512` 替换 `mpiexec -n 512`；具体启动命令以
集群配置和已分配资源为准。初始 50^3 个单元，N=3，五个守恒变量合计
40,000,000 个标量自由度；512 个进程平均约 244 个单元/进程。
64^3 运行只需改为 `--elements 64`，总标量自由度变为 83,886,080。
应在不同输出目录运行，避免覆盖先前同名 CSV 和快照。

所有参数都可在命令行传入，完整列表见 `--help`。常用选项：

- `--elements K`，或单独指定 `--elements-x/y/z`。
- `--degree N`：N≥2，沿用 HG 指示器的阶数要求。
- `--sphere-radius`、`--inner-density/pressure`、`--outer-density/pressure`：运行时调整初值。
  球半径必须在 (0,1)，内压必须高于外压，密度和压力必须高于正性下限。
- `--volume-mode hybrid|full-fv`：HG 混合或全 FV。
- `--low-order-flux hllc|rusanov`、`--reconstruction first-order|muscl-minmod|muscl-mc`。
- `--alpha-max/min`、`--no-alpha-smoothing`、`--density-floor`、`--pressure-floor`。
- `--max-retries`、`--retry-factor`、`--minimum-dt`。
- `--analysis-interval`、`--output-dir`、`--csv`。

## 运行日志

日志参考现有三维激波算例，不输出自动收敛通过/失败，也不虚构光滑问题的 N+1 阶数。

启动时输出：论文出处、与 ALE 的区别、初始内外状态、球心/半径、方程和通量、
体积分/重构方式、六面边界、MPI 进程数/进程拓扑、N、三个方向单元数、DOFs、
gamma、时间区间、CFL、正性/重试设置、初始离散/连续质量与能量、Jacobian 和
度量残差、分析与可视化计划、输出路径。

每个分析时刻输出：

- step、time、dt、累计墙钟时间；**time 固定小数输出，不用科学计数法**。
- 密度和压力最小/最大值，速度和 Mach 最大值。
- 径向速度最小/最大值，切向速度最大值和体积归一化 RMS。
- `shock_radius_proxy`：压力不低于外压加 10% 当前峰值超压的最大节点半径。
  这是可复现的阈值定位指标，**不是严格的激波位置或解析参考值**。
- HG alpha 的范围/均值、激活混合的单元数/占比。
- 累计正性限制单元数和拒绝重试次数。
- 相对于离散初值的质量、三个动量和总能量变化。

history CSV 还保存所有守恒总量、分阶段限制统计、限制前后最小密度/压力等。
限制统计为累计计数，同一单元在不同阶段/步数被限制时会重复计数。

这里的动量是**八分之一区域动量**，会受三个对称面的压力作用而变化；
不能拿它直接要求与全空间球对称问题的总动量一样保持零。
质量/能量在外边界有通量时也可变化；应结合波是否到达外边界判断。
这些变化量不被程序标记成“守恒误差通过/失败”。

## CSV 与可视化

默认目录：`docs/results/3d/euler/spherical_riemann_mpi`。

1. `spherical_riemann_3d_mpi_history.csv`：初始、分析间隔及最终状态的诊断历史。
2. `spherical_riemann_3d_radial_step_XXXXXXXX.csv`：初始及最终径向分箱剖面。
3. `spherical_riemann_3d_step_XXXXXXXX.pvtu` 及各进程 VTU：默认保存初始和最终快照。

径向剖面不是逐节点全量 CSV，而是各进程对径向壳层累加 LGL 的 weight*Jacobian，
一次 MPI 向量归约后由根进程写入，避免大规模 gather 完整三维解。
它包含壳层上下半径、实际加权平均半径、节点采样数、离散壳层体积、
密度/压力/径向速度均值和标准差、切向速度 RMS 及 alpha 均值。
壳层范围为 [0,sqrt(3)]，默认 256 箱；没有节点的空箱不输出。
共享几何点的 DG 节点样本按各自单元权重计入；壳层体积是离散积分权重，
不是精确的解析壳层体积。标准差同时包含箱内径向变化和角向变化，
不能直接解释成纯球对称误差。
`--profile-bins N` 改变箱数，`--no-radial-profile` 关闭这两个剖面 CSV。
该壳层平均与论文图 8 的 y=z=0 轴线剖面不同，比较时要区分采样方式。

VTU/PVTU 默认包含：density、velocity_x/y/z、pressure、mach、
shock_indicator_alpha、radius、entropy_measure、radial_velocity、tangential_speed。
速度直接从守恒变量恢复，不从 Mach 数反推。
`entropy_measure` 为 p/rho^gamma，不是对数形式的热力学熵。

- `--vtk-interval N`：按步数额外保存中间快照；默认 0。
- `--no-initial-vtk`、`--no-final-vtk`：独立关闭相应快照。
- `--no-vtk`：完全关闭 VTU/PVTU，但保留 history 和径向 CSV。
- `--vtk-format binary|ascii`，默认 appended-raw binary。
- `--vtk-compression none|zlib`，默认 none，zlib 需要构建支持。
- `--vtk-fields density,pressure,radial_velocity,tangential_speed`：选择字段。
- `--vtk-subcells 0`：默认原生 LGL 子网格；`--vtk-subcells 1` 大幅减少输出，
  但会丢失高阶单元内部结构，不建议把低分辨率可视化当作解本身的精度评价。

## 如何评价完整计算结果

先检查有限、正密度/压力、重试频率、波的径向传播和球形等值面，以及非物理
切向速度是否随网格加密减弱。径向密度/压力应表现出膨胀波、接触间断和向外激波。
然后比较 50^3、64^3 等网格的径向剖面、波位置、间断厚度和振荡。

严格的误差评价需要独立高分辨率**球对称径向 Euler**参考解：

\[
Q_t + F(Q)_r = -\frac{2}{r}
\begin{pmatrix}\rho U\\ \rho U^2\\ U(\rho E+p)\end{pmatrix},\qquad
F(Q)=\begin{pmatrix}\rho U\\ \rho U^2+p\\ U(\rho E+p)\end{pmatrix}.
\]

本次没有新增该一维参考求解器，也没有将平面 Sod 的解析解直接套用到球面问题。
因此新算例输出物理解和诊断，不输出相对于参考解的 L1/L2/Linf 或误差收敛阶。

## 本机验证范围

新增串行及 4 进程回归：核对球内外初值、对称/特征边界、径向投影，
并在 5^3、N=3 网格上比较串行/MPI 右端项和四个 SSPRK54 小时间步，检查正性。
输出 smoke test 覆盖初始/中间/最终 CSV、字段筛选及 VTU/PVTU 分进程输出。
另做 8^3、N=3、t=0.005 的 MPI smoke test，检验默认 HG/HLLC/MUSCL-MC 路径和径向 CSV。
完整 50^3、t=0.25 计算留给超算运行；本机 smoke test 不等同于物理验证已通过。

本次还尝试了现有 ASan/UBSan 构建：编译完成，但本机 macOS 的 ASan 运行时
在进入 main 之前的 shadow-memory 初始化路径自旋（进程采样确认），两次尝试
均已终止。因此**不能声称本次 ASan/UBSan 动态检查已通过**；普通串行/MPI
回归和输出 smoke test 已通过。
