# 三维可压缩 NS Poiseuille MPI 算例

## 定位：物理体力驱动，而非制造源项

独立的完整可压缩 NS 平行壁面 Poiseuille 验证。区域 `[0,1]^3`，x/z 周期，y=0/1 为静止、无滑移、等温壁面。单组分理想气体 R=1，常 mu、Pr、kappa；压力 p0 恒定。

驱动参数 F 是**单位体积力密度**，不是单位质量加速度；在非均匀密度下，加速度为 F/rho。加入的物理守恒源项为：

```text
S = (0, F, 0, 0, F*u_current)
```

能量做功必须使用每个 RK 阶段的当前数值速度，不能冻结为初始速度，也不能使用解析速度代替。没有额外的制造修正源项来抵消离散误差。周期域不施加入口/出口压差；不要把它与一般可压缩压差驱动通道视为热力学完全相同的工况。

解析解直接由常系数 NS 和 Fourier 定律推导，参数是本仓库的工程验证设置，不声称复现某篇论文的指定工况。输出风格参考已有二维 Poiseuille 的速度/守恒诊断和三维 Couette；没有修改旧二维算例，也没有照搬其恒密度/恒温假设。

## 解析解与收支

```text
kappa = gamma*mu/((gamma-1)*Pr)
B = F/(2*mu)
C = F^2/(192*mu*kappa)
u(y) = B*y*(1-y), v=w=0
T(y) = (1-y)*Tb + y*Tt + C*(1-(1-2*y)^4)
rho(y) = p0/T(y)
rho*E = p0/(gamma-1) + 0.5*rho*u^2
tau_xy(y) = mu*u'(y) = F*(1-2*y)/2
q_y(y) = -kappa*((Tt-Tb) + 8*C*(1-2*y)^3)
```

内部加热项在实现中写成等价的 `8*C*s*(1-2*s), s=y*(1-y)`，避免靠近壁面时 `1-(1-2*y)^4` 的相消。

解析状态满足：

```text
mu*u'' + F = 0
kappa*T'' + mu*(u')^2 = 0
(u*tau_xy + kappa*T')' + F*u = 0
```

只给抛物线速度、保持非零黏性耗散却把温度处处设为常数，不能满足这个完整 NS 能量平衡。

单位域下的解析流量与功率：

```text
Q_volume = integral(u dy dz) = F/(12*mu)
P_force = integral(F*u dV) = F^2/(12*mu)
D_viscous = integral(tau:grad(u) dV) = F^2/(12*mu)
F_bottom_x = F_top_x = -F/2
Q_bottom_out = kappa*(Tt-Tb) + F^2/(24*mu)
Q_top_out = -kappa*(Tt-Tb) + F^2/(24*mu)
```

壁面牵引为**壁面对流体**的黏性切向力，流体对壁面反作用力相反；不含压力法向力。热流正值为向域外流出。两壁均静止，因此壁面机械功严格为零；体力做功不是壁面做功。

## 默认设置

目标：`dgsem3d_navier_stokes_poiseuille_mpi`。

入口：`examples/3d/navier_stokes/main_3d_navier_stokes_poiseuille_mpi.cpp`；解析状态、物理源项和诊断：同目录 `poiseuille_flow_3d.hpp`。

- N=3；K=10/20/40，即 10³、20³、40³ 单元；t_end=0.2。
- gamma=1.4，mu=0.01，Pr=0.72，p0=1，Tb=Tt=1，F=0.02。
- Rusanov 面通量、Ranocha flux differencing、BR1 黏性离散、RK4。
- 对流/扩散 CFL 各 0.15，取两者与剩余时间的最小步长。
- Cartesian 六面体直接 rank-local 生成，复用 MPI 面交换缓存，不收集全局高阶网格/解。
- 默认每 100 步输出进度，初始/最终诊断始终输出。无自动物理稳态或误差收敛通过/失败判定。

默认比较基准：

| 量 | 解析值 |
| --- | --- |
| y=0.5 中心速度 | 0.25 |
| 中心温度/全域最高温度 | 1.004285714286 |
| 最小密度 | 0.9957325747 |
| 体积流量 | 1/6≈0.1666666667 |
| 体积积分驱动力 | +0.02 |
| 底/顶壁对流体的切向牵引 | 各 −0.01 |
| 体力输入功率 | 1/300≈0.003333333333 |
| 底/顶壁向外热流 | 各 1/600≈0.001666666667 |
| 体积黏性耗散 | 1/300≈0.003333333333 |

可配置 `--degree`、`--meshes`、`--t-end`、`--gamma`、`--mu`、`--prandtl`、`--pressure`、`--temperature-bottom`、`--temperature-top`、`--force-x`、`--cfl`、`--cfl-parabolic`、`--integrator=rk4|ssprk3|ck2n54`、`--volume-form=standard|ranocha`、`--log-interval`、`--max-steps`、`--output-dir`、`--profiles=true|false`、`--vtk=true|false`。F 可正、负、零；其他物性、壁温、压力、CFL 和时间须为有限正数。不同壁温叠加温差导热，单侧热流不一定向外；零 F 可退化为导热/均匀平衡。

## 初始化、误差与阶数的正确解读

在解 LGL 节点取连续解析稳态，然后推进完整 NS；**不是从静止启动，也不宣称有限时间已松弛收敛**。

与导热/Couette 有关键区别：这里 T 是四次多项式，默认 N=3 不能精确表示。初始离散残差、温度/密度误差、状态漂移、压力扰动和横向速度可以非零，不能照搬 Couette 的机器精度稳态标准。应看误差随网格加密的变化、初始与最终误差的差异及离散收支，而不是只要求残差严格为零。

N>=4 可以表示解析 u/T，多项式可表示性允许进行更严格的稳态保持单元测试；rho=p0/T 仍是非多项式，其初始插值误差依然存在。这里不以 N>=4 的舍入级保持代替默认 N=3 的演化/误差验证。

误差分析先在解节点恢复 rho/u/v/w/T，再分别张量插值到分析阶 2N+3：

- 速度向量 RMS L2：`sqrt(integral(|velocity-exact_velocity|^2)/volume)`；不除以 sqrt(3)。
- 温度、密度 RMS L2 各按体积归一化，不是按解析幅值归一化的相对误差。
- Linf 是分析节点最大绝对标量误差或速度误差向量模，不作 RMS 归一化。
- pressure_error_linf 与 rho/T/p 范围为解节点诊断。

记录初始误差和最终误差，避免把初始插值误差全部归因于演化。误差口径沿用三维导热/Couette，与旧 MMS 的“先插值 U 再转原始变量”区分。

输出速度/温度/密度观测 L2 阶及 `expected_order=N+1` 作为光滑问题的空间参考阶；时间误差、粗网格及 BR1 的实际离散性质都可能影响观测值。只有相邻误差都超过 `1e-11*max(1,variable_scale)` 才计算阶数，否则日志 n/a、CSV nan；这只是舍入噪声保护，不是物理收敛判据。变量尺度分别为 abs(u(0.5))、max(Tb,Tt)+C、p0/min(Tb,Tt)。

## 日志和守恒诊断

沿用三维 Starting/Degree、Initial/Progress/Final 以及简洁误差摘要。time 为固定小数，wall_time 为普通小数。

- 配置：方程、物理源项、边界、域、阶数、网格、MPI ranks、通量、BR1、积分器、物性、驱动力、解析流量/阻力/功率/热流、时间和双 CFL。
- 每层：DOFs（五个守恒变量均计入）、mesh_size=1/K、误差/阶数/初始误差、压力偏差、状态漂移、横向速度、完整 NS RHS Linf。
- 流量：中心速度、体积流量及解析绝对误差；另记录平均截面质量流量，不误用恒密度假设的 rho0*Q。
- 物理收支：两壁牵引、热流及误差，实际源项积分驱动力和功率、全张量 tau:grad(u) 体积分及误差。
- 原始 mass_change、momentum_x_change、energy_change，双时间步/实际步长范围、步数和耗时。

中心速度为 y=0.5 平面上的 x/z 面积求积平均，沿 y 用节点多项式插值；偶数 K 取中心面上方单元的一个 DG 迹，避免两侧重复计数。体积流量为 `integral(u dV)/Lx`，平均截面质量流量为 `integral(rho*u dV)/Lx`；本例 Lx=1。这不是任意非充分发展流动的某个特定截面测量。

壁面 traction 和 heat_flux 为面积平均，force/power/balance 为积分量；本例面积和体积均为 1，数值相同但定义不同。源项诊断积分的是算子实际配置的源项，而不是只输出解析参考常数。

```text
wall_force_x = F_bottom_x + F_top_x
force_balance = integral(S_momentum_x) + wall_force_x             -> steady 0
momentum_rate_balance_error = integral(RHS_momentum_x) - force_balance -> 0
heat_flux_balance = Q_bottom_out + Q_top_out                     -> steady P_force
steady_energy_balance_error = heat_flux_balance - integral(S_energy) -> steady 0
energy_rate_balance_error = integral(RHS_energy) + Q_out - integral(S_energy) -> 0
```

rate 余额是当前半离散守恒关系，不是 RK 时间积分后的余额。默认 N=3 的投影误差可使能量/动量缓慢变化，因此 `momentum_x_change`、`energy_change` 不必严格为零；不能把带外力和热交换的原始积分变化直接叫作守恒误差。质量源项为零且壁面不可穿透，mass_change 应很小。本例没有声称已实现时间积分源项/壁面热流的收支诊断。

## 输出与运行

默认目录 `docs/results/3d/navier_stokes/poiseuille_mpi`：

- `poiseuille_3d_mpi_summary.csv`：每层最终结果。
- `poiseuille_3d_mpi_history.csv`：每层 initial/progress/final。
- `poiseuille_p3_k10_profile.csv` 等：最终 y 剖面，包括 rho/u/v/w/p/T/tau_xy/q_y 与解析对照。

剖面按 x/z 面积平均，O(K(N+1)) 行，保留相邻单元的两个 DG 迹。只归约小型剖面数组，不收集三维全场。默认 VTK 关闭；`--vtk=true` 在 `vtk/` 输出各层**最终** appended raw binary VTU/PVTU，不写初始快照。

VTK 字段：density、velocity_x/y/z、pressure、temperature、velocity_x_error、temperature_error、density_error、shear_stress_xy、heat_flux_y、viscous_dissipation_density、driving_power_density。

`--profiles=false` 关闭剖面但保留 summary/history；`--output-dir=` 关闭全部 CSV，此时不能启用 VTK。每次指定新结果目录以免覆盖历史文件。wall_time 为各 rank 最大计算/分析时间，不含最终剖面和 VTK 写盘，不直接代表并行扩展效率。

编译和超算命令示例（不是提交脚本）：

```sh
cmake -S . -B build_ns_mpi -DCMAKE_BUILD_TYPE=Release \
  -DDGSEM_ENABLE_MPI=ON -DCMAKE_CXX_COMPILER=mpicxx
cmake --build build_ns_mpi --target dgsem3d_navier_stokes_poiseuille_mpi -j 8
yhrun -n 512 ./build_ns_mpi/dgsem3d_navier_stokes_poiseuille_mpi \
  --degree=3 --meshes=10,20,40 --t-end=0.2 --force-x=0.02 \
  --temperature-bottom=1 --temperature-top=1 --pressure=1 \
  --mu=0.01 --prandtl=0.72 --cfl=0.15 --cfl-parabolic=0.15 \
  --integrator=rk4 --volume-form=ranocha --log-interval=100 \
  --vtk=false --output-dir=docs/results/3d/navier_stokes/poiseuille_mpi/my_run
```

10³ 只有 1000 单元，不能用 1024 ranks；使用 1024 ranks 时可指定 `--meshes=20,40`。拒绝空 rank，达到 max-steps 会报错而不是伪装完成。MPI-OFF 构建可单进程运行同一目标。无 checkpoint、无超算脚本。

## 本机验证范围

只运行微型测试及 N=3、K=3/6、t=0.002 smoke，不运行默认完整任务。

- 独立解析平衡、EOS、剪切/热流/驱动力和功率符号，正/负/零 F 和不同壁温。
- 均匀周期加速流的时间演化：解析动量增量 F*t、能量增量 F*u0*t+F²*t²/(2*rho)，检查全部三个 RK 的当前阶段速度做功及源项不重加。
- N=2/3 的有限投影误差与加密改善；N=4 的可表示稳态保持；两类体积分、三个 RK、1/2/4 ranks 和不均匀分区。
- 源项/壁面瞬时动量和能量收支、中心平面、流量、MPI 与 MPI_COMM_SELF 比较。
- summary/history/剖面 CSV、最终 binary VTU/PVTU、非法选项和 max-steps 失败。

```sh
ctest --test-dir build_mpi -R '^dgsem_test_poiseuille_flow' --output-on-failure
```

2026-10-27 本机验证：新增 Poiseuille 专用 9 项 Release 测试通过；包含既有导热、Couette、NS/Euler、曲线网格和制造解的相关合并回归 58 项通过。新增测试在 MPI-OFF UBSan 下 2 项通过，在 MPI-ON UBSan 下 8 项通过。未运行默认完整任务，未在超算 Intel 编译器上复验，也没有强扩展性能结论。

4 ranks、N=3、RK4、t=0.002 的代表结果：

| 网格 | 速度 RMS L2 | 温度 RMS L2 | 密度 RMS L2 | 能量变化率余额绝对值 |
| --- | --- | --- | --- | --- |
| 3³ | 3.5204e-9 | 6.6769e-6 | 6.9971e-6 | 3.01e-16 |
| 6³ | 1.1823e-9 | 4.1386e-7 | 4.4258e-7 | 1.11e-15 |

这两层 smoke 的温度/密度观测阶约 4.012/3.983，速度阶约 1.574；不据此声称全部变量达到理论四阶。速度最初可精确表示，其短时误差由温度投影误差耦合产生，正式趋势需要更充分网格/时间研究。

两层中心速度均约 0.25，体积流量约 1/6，驱动力约 0.02，两壁阻力各约 -0.01，体力功率约 1/300。粗/细网格原始能量变化约 9.75e-8/1.17e-8；steady_energy_balance_error 约 -4.82e-5/-5.58e-6，**不等于守恒失败**，因为实际能量变化率正在补偿输入/排热的差异；energy_rate_balance_error 接近舍入水平。N=4 的微型测试另外检查了可表示解析状态的舍入级稳态保持。

这些小规模测试不证明一般三维 NS 的最优阶、非线性熵稳定性、启动流或超算强扩展性能；正式精度结论需要后续完整网格加密结果。
