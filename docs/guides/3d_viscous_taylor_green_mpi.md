# 三维黏性 Taylor–Green 涡 MPI

独立入口：`examples/3d/navier_stokes/main_3d_navier_stokes_viscous_taylor_green_mpi.cpp`。
初值与诊断：`examples/3d/navier_stokes/viscous_taylor_green_3d.hpp`。
目标：`dgsem3d_navier_stokes_viscous_taylor_green_mpi`。

这是完整可压缩 Navier–Stokes 的非线性演化算例。原有 Euler TGV 的入口、初值和输出保持不变。它也不同于二维具有解析衰减解的黏性 TGV：这里初始速度随三个坐标变化，一般时刻没有可用于逐点误差计算的解析解，不能把与初值的差当作误差或据此输出理论收敛阶。

## 参考与物理设置

参考 Trixi 官方的 [p4est 三维 NS TGV](https://github.com/trixi-framework/Trixi.jl/blob/main/examples/p4est_3d_dgsem/elixir_navierstokes_taylor_green_vortex.jl) 和 [TreeMesh 三维 NS TGV](https://github.com/trixi-framework/Trixi.jl/blob/main/examples/tree_3d_dgsem/elixir_navierstokes_taylor_green_vortex.jl) 的初值、物理参数和时间区间。参数与公式直接写在上述官方算例内。这里复用本仓库的 BR1、MPI、CFL 和显式 RK 框架；并未照搬 Trixi 的网格、表面通量和自适应时间积分器。Trixi TreeMesh 文件还列出了 Bull–Jameson（AIAA 2014-3210）作为背景参考。

| 参数 | 默认值 |
|---|---|
| 方程 | 单组分理想气体可压缩 NS，气体常数 R=1，无源项 |
| 区域 | \([-\pi,\pi]^3\)，三个方向周期 |
| 网格 | 直接分进程生成 Cartesian 六面体，\(32^3\) 单元 |
| 多项式次数 | \(N=3\)，每单元 \(4^3\) 个 LGL 点 |
| 参考量 | \(\rho_0=1,\ U_0=1,\ L_0=1\)（L0 不是区域边长） |
| Reynolds 数 | \(Re=1600\)，\(\mu=\rho_0 U_0L_0/Re=0.000625\) |
| 参考 Mach 数 | \(Ma=0.1\)，\(p_0=\rho_0U_0^2/(\gamma Ma^2)=71.428571\ldots\) |
| \(\gamma,Pr\) | 1.4，0.72 |
| 热导率 | \(\kappa=\mu\gamma/[(\gamma-1)Pr]=0.0030381944\ldots\) |
| 时间 | \(t\in[0,20]\)，默认 \(t^*=tU_0/L_0=t\) |
| 对流体积项 | Ranocha flux differencing，可切换 standard |
| 对流表面通量 | EulerRanochaRusanov，可切换 Rusanov/HLLC |
| 黏性离散 | BR1，W=(rho,u,v,w,T)，包含应力功与 Fourier 导热 |
| 时间积分 | Carpenter–Kennedy 2N54，可切换 RK4/SSPRK3 |
| CFL | 对流与黏性分别 0.15，全局归约后取两者与目标时刻剩余时间的最小值 |
| 限制器 | NoOp；不启用 DG/FV 混合、正性限制或失败重试 |

32³ 是可调整的默认起点，不代表 Re=1600 已达到网格无关或 DNS 分辨率。对结果应进行 32³、64³、128³ 等网格/方法敏感性比较。每个 MPI rank 至少需要一个单元；相邻单元只交换界面数据，不复制全局网格或解。

初始条件为

\[
\rho=\rho_0,\quad u=U_0\sin x\cos y\cos z,\quad
v=-U_0\cos x\sin y\cos z,\quad w=0,
\]
\[
p=p_0+\frac{\rho_0U_0^2}{16}(\cos 2x+\cos 2y)(\cos 2z+2),\qquad
E=\frac{p}{\gamma-1}+\tfrac12\rho(u^2+v^2+w^2).
\]

压力没有旧 Euler TGV 中的 `-2/16` 偏置，p0 也不同。`--mach` 是参考速度与参考声速的比值，不是要求每个节点的局部 Mach 数恒定。`--velocity` 设置涡的速度尺度，不添加均匀背景平移。

初值是周期的，解的非线性演化并不每隔 20 时间单位回到初值；t=20 是参考计算终止时间，不能称为“一个精确回归周期”。改变 U0 时，给定物理 t_end 对应的无量纲终点也会变化；例如 U0=0.5、t_end=20 对应 t*=10。

## 日志与 CSV 定义

日志开头列出方程、域、网格、N、MPI ranks、Re/Ma/Pr/gamma、参考尺度、mu/kappa、体积项、表面通量、BR1、RK、双 CFL、限制器和快照设置。

每个初始/过程/最终记录输出：普通十进制 `time` 和无量纲时间、步数、平均动能、K/K0、密度加权平均 enstrophy、动能衰减率、物理黏性耗散率、压力膨胀功、数值耗散估计、质量/总能量变化、密度/压力/温度范围、最大 Mach 数、散度 RMS、实际 dt、两个 CFL 时间步上限及 wall_time。时间不使用科学计数法；dt 和其他较小量允许科学计数法。

根进程写两个 CSV：

- `viscous_tgv_3d_mpi_history.csv`：初始、每 `--log-interval` 步、快照时刻及最终记录；最终记录只写一次。
- `viscous_tgv_3d_mpi_summary.csv`：列名和历史相同，只有一个最终数据行。

CSV 另含 degree、MPI ranks、Kx/Ky/Kz、五个守恒变量的总 DOFs、最大方向单元边长 `mesh_size`、域体积、动能/enstrophy 总积分与体积平均、无量纲值、未加权 enstrophy、内能及其变化率、五个守恒量总积分及变化、相对质量/总能量变化、最大速度/涡量、热流 RMS、dt 最小/最大值和全部物理/方法参数。动量初值接近零，故记录绝对变化，不用除以接近零的初始动量。

令 \(\langle f\rangle=V^{-1}\sum_{e,q}w_qJ_{eq} f_{eq}\)，所有能量/速率诊断使用求解器的 LGL 质量求积，不另作过积分误差范数：

\[
K=\langle\tfrac12\rho|\boldsymbol u|^2\rangle,\quad
Z=\langle\tfrac12\rho|\boldsymbol\omega|^2\rangle,\quad
Z_{unweighted}=\langle\tfrac12|\boldsymbol\omega|^2\rangle,
\]
\[
D=\langle\boldsymbol\tau:\nabla\boldsymbol u\rangle,\quad
P=\langle p\nabla\cdot\boldsymbol u\rangle,\quad
\dot K=\langle\boldsymbol u\cdot R_{\rho\boldsymbol u}-\tfrac12|\boldsymbol u|^2R_\rho\rangle.
\]

其中 R 为当前完整 NS 半离散 RHS，梯度是当前数值解的 BR1 梯度，包含中心界面提升和 MPI 通信。不能用初始解析导数分析演化后的解。动能衰减为 `-Kdot`，物理黏性耗散为 D；两者不必相等。记录

\[
D_{num,estimate}=P-D-\dot K.
\]

该剩余量还包含界面、求积、混叠和上述离散梯度定义与残差的差异；不保证非负，也不是单独的熵产生证明。它是瞬时半离散诊断，不是相邻两行 CSV 的有限差分。热流大小为 \(|-\kappa\nabla T|\)，Q 准则为 \((\|\Omega\|_F^2-\|S\|_F^2)/2\)。

无量纲 K、Z 分别除以 \(\rho_0U_0^2\)、\(\rho_0U_0^2/L_0^2\)，各耗散/衰减速率除以 \(\rho_0U_0^3/L_0\)。`kinetic_energy_ratio` 除以同一网格的离散初始 K，初始值严格为 1。旧无黏入口主要记录总积分且其 enstrophy 未乘 rho，比较前须对齐定义与初值。

仅在 t=0 可独立核对连续积分：K=0.125、Z=0.375、D=0.00046875（默认尺度）。粗网格数值梯度下 Z、D 存在离散误差，不强制等于连续参考值。周期无源 NS 的总能量应近似守恒，黏性把动能转为内能；不应要求总能量随动能一起衰减。压力功也会交换两种能量。

## 可视化

默认 `--vtk=false`，CSV 正常输出。加 `--vtk=true` 后默认只写最终时刻，`--initial-vtk=false --final-vtk=true`。可加 `--initial-vtk=true` 保存初始状态，或 `--vtk-times=5,10,15` 保存指定的内部物理时刻；时间必须严格递增并处于 `(0,t_end)` 内，端点由独立开关控制。也可设置 `--vtk-interval=500`。显式关闭 final-vtk 后，即便最后一步满足步数间隔也不写最终快照。

程序把时间步截到指定时间，再输出真实推进得到的状态，不作跨时间插值。步数、定时、最终条件重合时只写一次。关闭全部 VTK 后，定时列表不再截断步长。

每个快照在 `vtk/` 下产生每进程一个 `.vtu` 和一个根 `.pvtu`，文件名带 p、三个方向单元数及步数，VTU 带真实 `TimeValue`。可用 ParaView 打开 PVTU。重复运行请使用新的 output-dir，程序不会删除旧快照。

20 个可选场：density、velocity_x/y/z、pressure、temperature、mach、kinetic_energy_density、internal_energy_density、vorticity_x/y/z、vorticity_magnitude、enstrophy_density（密度加权）、unweighted_enstrophy_density、velocity_divergence、viscous_dissipation_density、pressure_dilatation、heat_flux_magnitude、q_criterion。

默认 appended binary、无压缩、原生 LGL 点。`--vtk-format=ascii` 可切换 ASCII；有 zlib 的构建可用 `--vtk-compression=zlib`（要求 binary）。`--vtk-fields=density,pressure,q_criterion` 可减少输出字段；`--vtk-subcells=1` 只输出单元角点，适合快速查看，但会丢失高阶单元内部结构；0 保留原生 LGL 点。导出的导数量是数值 LGL 诊断的空间插值。

## 构建与超算运行命令

在仓库根目录：

```bash
cmake -S . -B build_mpi -DCMAKE_BUILD_TYPE=Release -DDGSEM_ENABLE_MPI=ON
cmake --build build_mpi --target dgsem3d_navier_stokes_viscous_taylor_green_mpi -j 8
```

超算的 MPI 编译器需和运行时一致。以下只是运行命令，不提供调度脚本：

```bash
yhrun -n 512 ./build_mpi/dgsem3d_navier_stokes_viscous_taylor_green_mpi \
  --degree=3 --elements=64 --t-end=20 \
  --reynolds=1600 --mach=0.1 --prandtl=0.72 \
  --volume-form=ranocha --surface-flux=ranocha-rusanov --integrator=ck2n54 \
  --cfl=0.15 --cfl-parabolic=0.15 --log-interval=100 \
  --vtk=true --initial-vtk=false --vtk-times=5,10,15 --final-vtk=true \
  --vtk-fields=density,pressure,vorticity_magnitude,q_criterion \
  --output-dir=docs/results/3d/navier_stokes/viscous_taylor_green_mpi/batch_001
```

也可使用 `mpiexec -n ...`。`--elements-x/y/z` 在 `--elements` 后覆盖相应方向。选项支持 `--key=value` 或 `--key value`。`--output-dir=` 关闭 CSV（此时必须 vtk=false）。`--log-interval=0` 只禁用步数间隔诊断，初始/最终和已启用的快照诊断仍保留。`--max-steps` 超限会非零退出，不写伪装为已完成的最终记录。

## 如何判断结果

先核对初始积分/物理量、周期质量和总能量守恒、rho/p/T 始终正且有限，再画 K(t*)、-Kdot(t*)、D(t*)、P(t*)、Z(t*) 及数值耗散估计。比较网格与通量改变后曲线和耗散峰位置是否趋于稳定；检查涡结构三维化、随时间拉伸和小尺度发展。与外部参考曲线比较时必须对齐 Re、Mach、能量/涡量加权与归一化方式。t_end=20 的完整稳定性、峰值和网格无关性需要超算结果支持，本机 smoke 不作此结论。

## 本机验证范围

所有自动化运行均显式使用小网格和短时刻，绝不运行默认 32³、t=20 的完整演化。

- 初值周期性、EOS、Mach/Re 尺度、初始解析导数与独立差分、初始能量/涡量/耗散积分、Q 准则符号。
- Standard/Ranocha 配合 RK4/SSPRK3/2N54 的小网格短时推进、周期守恒、第三方向动量演化、均匀自由流、零黏度恢复 Euler。
- 半离散 Kdot 与独立动能泛函方向差分核对；MPI 与 MPI_COMM_SELF 的梯度诊断/能量/速率一致。
- 1/2/4 ranks 生产入口 smoke、各表面通量、CSV、真实定时快照、binary/ASCII、字段筛选、端点开关、参数拒绝及步数超限退出。

测试入口：`tests/accuracy/3d/viscous_taylor_green_3d.cpp`、`tests/common/3d/verify_viscous_taylor_green_output_3d.cmake`。

2026-10-27 本机结果：新增 Release 10/10 通过；包含既有 NS、导热、Couette、Poiseuille、曲线制造解和旧 Euler TGV 的相关 Release 回归合计 71/71 通过；MPI 关闭的 UBSan 2/2、MPI 开启的 UBSan 10/10 通过。生产入口 smoke 使用 3³ 等小网格，最长 t=0.002；单元测试还使用 3³、N=6 核对初始梯度积分。未在本机运行 t=20 的完整算例。
