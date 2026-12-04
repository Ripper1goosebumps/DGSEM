# 后续三维压力平衡双组分 Euler/NS 的模型依据

步骤 3 的方程层、无黏空间离散、阶段正性、串行/MPI 时间推进以及后续 NS 应力、导热、组分扩散和扩散焓均已接通。无黏平面/球面/平滑材料接触见[材料界面 MPI 验证](3d_pressure_equilibrium_contact_mpi.md)；新增的实际密度 BR1 状态、物性闭合和 NS 制造解/精确扩散/均匀混合气验证见[多组分 NS 输运与 MPI](3d_pressure_equilibrium_navier_stokes_mpi.md)。完整物理激波–气泡与变物性解析 MMS 仍属后续验证。

根据用户要求，后续三维双组分 Euler/NS 以压力平衡扩展模型为主线，不安排普通守恒多组分模型的独立开发分支。物理模型主要参考曾卫刚《激波驱动多介质界面失稳及湍流混合的高分辨率数值模拟》第二章；数值离散沿用本仓库 DGSEM、HG DG/FV、BR1 与 MPI 框架，并参考现有二维压力平衡实现。

## 1. 已核对的原文位置

以下页码均为论文印刷页码；PDF 阅读器页码比它大 10。

| 内容 | 原文位置 |
|---|---|
| 多组分 NS 守恒方程、对流与黏性通量 | §2.1.1，页 21–22，式 (2-1)–(2-7) |
| 理想混合气体 EOS、内能与比热比混合关系 | 页 22–23，式 (2-8)–(2-11) |
| Chapman–Enskog 黏度、导热与扩散闭合 | 页 23–25，式 (2-12)–(2-20) |
| 均匀界面对流中压力/温度无数值振荡的必要条件 | §2.1.2，页 25–28，式 (2-21)–(2-31) |
| theta 扩展状态、非守恒源项、完整 NS 通量 | §2.2.1，页 29–30，式 (2-32)–(2-36) |

论文采用 ALE 有限体积、MDCD-WENO 重构和 HLLC。此处采纳其物理扩展系统与闭合规则，在固定网格上取网格速度为零，采用本仓库 DGSEM 离散；不因引用该模型而引入 ALE 或替换成 WENO 有限体积求解器。

## 2. 七变量状态与 theta 的含义

按现有二维实现的分密度排列习惯，三维双组分状态为

\[
Q=(\rho u,\rho v,\rho w,\rho E,\rho_1,\rho_2,\theta)^T,
\qquad \rho=\rho_1+\rho_2,\qquad Y_i=\rho_i/\rho.
\]

前三个动量、总能量和两个分密度是六个守恒量；theta 是第七个、非守恒辅助量。论文使用总密度/组分密度的排列，上述选择使用两个分密度之和给出总密度，避免重复推进线性相关的密度变量。

式 (2-30) 对应

\[
\theta=\frac{1}{\gamma-1},\qquad
\partial_t\theta+\boldsymbol u\cdot\nabla\theta=0.
\]

若写成散度形式，必须保留

\[
\partial_t\theta+\nabla\cdot(\theta\boldsymbol u)
=\theta\nabla\cdot\boldsymbol u.
\]

式 (2-32) 的 theta 源项正是上述非守恒项的另一种表示，不是物理化学反应源项。DGSEM 可采用与二维一致的直接非守恒体积项和界面涨落处理，不要求把它硬拆成普通守恒通量与点源。

**在论文选定的完整 NS 扩展模型中，theta 仍仅作对流输运。** 式 (2-34) 的最后一个黏性通量分量为零：没有 theta 的 Fick 扩散项，也不额外加入由组分扩散推导的热力学链式源项；不得在 RK 阶段后按组分重新覆盖 theta。这里遵循的是论文明确给出的扩展系统，而不是要求离散 theta 在所有混合区始终等于当前组分代数混合所得值。

## 3. 压力、温度和组分物性分别计算

记内能密度为

\[
I=\rho E-\frac{(\rho u)^2+(\rho v)^2+(\rho w)^2}{2\rho}.
\]

按照页 28 的明确说明，输运得到的 theta 用于压力计算：

\[
p_\theta=I/\theta.
\]

温度直接采用内能与混合定容比热关系：

\[
T=\frac{I}{\rho_1c_{v,1}+\rho_2c_{v,2}}.
\]

其他涉及混合物比热比的位置，按组分混合关系计算，例如

\[
\gamma_{mix}=\frac{\sum_iY_i c_{p,i}}{\sum_iY_i c_{v,i}},\qquad
R_{mix}=\sum_iY_iR_i,\qquad c_{v,i}=\frac{R_i}{\gamma_i-1}.
\]

不能将所有物性中的 gamma 都替换为输运 theta 对应的 `1+1/theta`。三维声速/波速闭合应按论文这一约定及二维现有实现逐项核对并测试。

初始化时保证

\[
\theta_{init}=\frac{\sum_i\rho_i c_{v,i}}{\sum_i\rho_iR_i}.
\]

离散推进后同时监测

\[
p_{EOS}=T\sum_i\rho_iR_i,\qquad
\Delta p_{closure}=p_{EOS}-p_\theta.
\]

不能通过每步强制使上述差值为零，悄悄改变选定的 theta 输运模型。该差值用于评估闭合偏差；无黏均匀界面对流的必要条件也不等于任意强激波、物理混合状态下的充分稳定性保证。

## 4. 物理输运与符号约定

沿用本仓库 `+div(Fv)` 的右端号约定，组分扩散量记作

\[
J_i=\rho\left(D_i\nabla Y_i-Y_i\sum_jD_j\nabla Y_j\right),
\qquad \sum_iJ_i=0.
\]

它与通常定义为负浓度梯度方向的物理扩散通量相差一个负号。组分方程为
`partial_t rho_i + div(rho_i u) = div(J_i)`。二元混合物的两个扩散系数相同，修正项消失，两个组分扩散量互为相反数。

三维能量黏性通量为

\[
F_{v,E}=\tau\boldsymbol u+\kappa\nabla T+\sum_i h_iJ_i,
\qquad h_i=c_{p,i}T,
\]

与式 (2-34)–(2-36) 的 `tau*u - q_c - q_d` 一致。组分扩散与扩散焓输运须配套，theta 黏性通量恒为零。

输运物性按式 (2-12)–(2-20) 建立温度/组分相关黏度、导热系数以及温度/压力相关二元扩散系数，并核对量纲。论文表 2.1 给出的是 N2、O2、SF6 参数；空气–氦气目标算例须使用空气和氦气各自的物性数据，保留相同闭合公式。

本构计算中的密度必须明确对应守恒密度 `rho_1+rho_2`。由于独立输运 theta 后 `p_theta` 与 `p_EOS` 可能不同，不能无条件将 `p_theta/(R_mix*T)` 当作该密度。三维 BR1 本构状态应显式携带所需密度、温度、质量分数及本构压力，并检查面迹的一致性。

## 5. 后续实现顺序

1. 七变量压力平衡 Euler 方程、气体物性、变量转换、theta 初始化、两种压力及闭合偏差诊断；纯介质允许缺席组分严格为零。
2. 三维非守恒方程接口、三个方向的 theta 体积分/面涨落、零组分安全的压力平衡通量，以及配套 HG DG/FV、MPI 和边界。
3. 分密度非负、总密度/压力/theta 为正的限制与失败处理；同时检查各组分质量守恒及常数 theta 保持。
4. 先在无黏无扩散条件下验证均匀材料界面的速度、压力和温度保持，再验证多方向/曲面界面对流、激波穿过组分界面。
5. 增加三维应力、热传导、组分扩散、扩散焓与 Chapman–Enskog 本构，接通 BR1、边界、双 CFL、RK、限制与 MPI；所有位置保证 theta 黏性通量为零。
6. 分别验证二元扩散、能量焓输运和完整压力平衡 NS，再建立三维激波–氦气泡 MPI 算例及定量诊断。

物理模型以本章和二维压力平衡模型为依据；Trixi 用于参考 DGSEM/子单元 FV、双曲–抛物组合、MPI 与时间推进的软件组织。不能用普通多组分守恒系统或单组分 Ranocha 通量直接替代 theta 扩展系统的配套离散。

## 6. 步骤 3 已实现的接口与验证

核心接口为 `PressureEquilibriumMulticomponentEulerEquation3D`，路径为
`include/dgsem/equations/3d/pressure_equilibrium_multicomponent_euler_3d.hpp`。
在 `dgsem3d.hpp`、`dgsem/pressure_equilibrium_multicomponent_euler_3d.hpp` 和
`dgsem/equations/pressure_equilibrium_multicomponent_euler_3d.hpp` 中均可访问。

- 构造参数为各组分 `gamma_i`、`R_i` 数组；空气/氦气使用 `(1.4,5/3)`、`(287,2077)`。沿用二维组件数量接口，双组分有 7 个状态分量；单组分配置仅用来核对退化一致性，不另建普通守恒多组分分支。
- `primitiveToConservative` 从组分初始化热力学 theta；`primitiveToConservativeWithTheta` 接受独立 theta；`conservativeToPrimitive` 返回 `(u,v,w,p_theta,rho_1,...,rho_N,theta)` 并保持该独立值。
- 提供分密度、总密度、质量分数、三方向速度、内能密度、温度、比热、混合气体常数、`gamma_mix`、声速及两种压力/闭合偏差。声速估计沿用论文和二维约定 `sqrt(gamma_mix*p_theta/rho)`；这不是将离散 theta 强制恢复为混合值。
- `fluxX/Y/Z` 与任意法向通量返回守恒块，theta 分量严格为零。物性允许缺席组分恰好为零，不要求痕量组分；物理状态求值拒绝负分密度、非正总密度或非有限数据。
- `isAdmissible` 提供组分非负、总密度/压力/theta 下限判定；后续接入的配套阶段限制器为 `PressureEquilibriumPositivityHook3D`。

新增 `NonconservativeEquation3D` 可选接口：

```text
nonconservativeVolumeProduct(Q, dQdx, dQdy, dQdz)
nonconservativeInterfaceFluctuation(Q_minus, Q_plus, normal_minus)
```

前者返回方程左端的 `+B(Q) grad(Q)`，仅 theta 分量为 `u*theta_x+v*theta_y+w*theta_z`，RHS 组装应取负号。后者定义属于 minus 单元的迎风涨落，法向可带正的几何尺度；两侧涨落不要求守恒反对称。界面速度可选二维对应的算术平均或 HLLC 接触速度，后者失败时回退到算术平均；这尚不是完整的压力平衡 HLLC 守恒数值通量。

方程层最初对普通守恒空间组装设置了保护。现在 `DGSpatialOperator3D` 仅允许声明支持该非守恒方程的配套体积分和数值面通量：`PressureEquilibriumVolumeIntegral3D` 搭配压力平衡 HLLC/Rusanov。直接搭配通用 Rusanov、单组分 Ranocha 或遗漏 theta 的普通体积分仍会拒绝。普通面、物理边界和 MPI 面均分别组装 minus 侧 theta 涨落，不把两侧涨落误当作守恒反对称通量。

验证包括：

1. 空气/氦气纯介质、混合物、精确零缺席组分、物性与变量转换、独立 theta 往返、带符号的 `p_EOS-p_theta`、下限与非法输入。
2. 三方向/任意法向守恒通量、旋转协变性、法向缩放与反向、组分交换不变性、二维模型和单组分 Euler 的退化一致性。
3. theta 三方向乘积、常数 theta 在速度间断处的保持、界面迎风方向、两种界面速度、二维退化及度量缩放。
4. 常压常速三维平移接触场的连续 PDE 残差检查。它检查方程层一致性，尚不是 DGSEM 的离散界面保持测试。
5. 四进程 `4x2x2`、`N=2`、七变量面交换，保留精确零组分与独立 theta，热力学/面涨落输入及分布式积分与串行一致，单进程非法 theta 的同步失败和缓存复用。

可运行的小规模回归命令：

```bash
cmake --build build_mpi --target \
  dgsem_test_pressure_equilibrium_multicomponent_euler_3d \
  dgsem_test_pressure_equilibrium_equation_mpi_3d -j
ctest --test-dir build_mpi \
  -R '^dgsem_test_pressure_equilibrium_(multicomponent_euler|equation_mpi)_3d$' \
  --output-on-failure
```

以上两个回归针对步骤 3 方程和面交换。后续增加的 `dgsem_test_pressure_equilibrium_discretization_3d` 与四进程 `_mpi_3d` 覆盖完整空间组装、时间阶段和纯材料接触；独立运行程序为 `dgsem3d_pressure_equilibrium_contact_mpi`。本机仅做小网格短时验证，未运行默认网格的完整周期，未新增超算脚本。
