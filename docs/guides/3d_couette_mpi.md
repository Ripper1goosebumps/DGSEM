# 三维可压缩 NS Couette MPI 算例

## 定位与解析依据

这是独立的、无源项、包含黏性加热的完整可压缩 NS 平行壁面剪切流。解析平衡直接由常黏度 NS 和 Fourier 定律推导，参数为本仓库的工程验证设置，不声称复现某篇论文指定工况，也不是把旧二维恒温速度剖面直接扩展一维。

区域为 `[0,1]^3`，x/z 周期，y=0 为静止无滑移等温壁面，y=1 为沿 x 运动的无滑移等温壁面。R=1、压力 p0 恒定，顶壁速度 U，解析解为：

```text
A = mu*U^2/(2*kappa)
u = U*y, v = w = 0
T = (1-y)*Tb + y*Tt + A*y*(1-y)
rho = p0/T
rho*E = p0/(gamma-1) + 0.5*rho*u^2
kappa = gamma*mu/((gamma-1)*Pr)
tau_xy = mu*U
q_y = -kappa*((Tt-Tb) + A*(1-2*y))
```

速度没有 y 分量，所有状态只依赖 y，Euler 物理 y 通量仅有恒定压力；黏性 x 动量通量 tau_xy 恒定，能量平衡满足：

```text
kappa*T'' + mu*(u')^2 = 0
Fv_E,y = u*tau_xy + kappa*T' = kappa*(Tt-Tb) + mu*U^2/2  (常量)
```

因此无需制造源项。忽略 `A*y*(1-y)` 而让非零剪切处处恒温，会漏掉黏性加热，不再是这个无源完整 NS 的稳态。

初始状态在解 LGL 节点取解析值，然后推进完整 NS，验证稳态保持；**不是从静止启动、也不是等待残差下降到稳态**。本例不包含扰动/启动模式，不能把 t_end 称作松弛完成时间。若未来增加松弛模式，还必须按初始封闭域质量确定最终压力，不能随意改变初始质量后继续使用同一个 p0。

## 默认参数与入口

目标：`dgsem3d_navier_stokes_couette_mpi`。

入口：`examples/3d/navier_stokes/main_3d_navier_stokes_couette_mpi.cpp`；解析状态与诊断：同目录 `couette_flow_3d.hpp`。

- N=3，K=10/20/40，即 10³、20³、40³ 单元，t_end=0.2。
- gamma=1.4，mu=0.01，Pr=0.72，p0=1，Tb=Tt=1，U=1。
- kappa=7/144，A=0.102857142857，中心温度 1.025714285714；密度最小值约 0.97493036。
- Rusanov 面通量、Ranocha flux-differencing 体积分、BR1 黏性离散、RK4。
- 对流/扩散 CFL 均为 0.15，取两者与剩余时间的最小步长。
- 直接生成 rank-local Cartesian 六面体，复用 MPI 通信缓存，不收集全局高阶解或网格。
- Euler 部分配不可穿透压力壁面；黏性部分配无滑移等温壁面。顶壁为纯切向运动，网格本身不移动。
- 默认每 100 步输出进度，始终输出初始/最终诊断。不自动判断物理收敛通过/失败。

支持 `--degree`、`--meshes`、`--t-end`、`--gamma`、`--mu`、`--prandtl`、`--pressure`、`--temperature-bottom`、`--temperature-top`、`--wall-speed`、`--cfl`、`--cfl-parabolic`、`--integrator=rk4|ssprk3|ck2n54`、`--volume-form=standard|ranocha`、`--log-interval`、`--max-steps`、`--output-dir`、`--profiles=true|false`、`--vtk=true|false`。

壁速可正、负或零；壁温、mu、Pr、压力、时间和 CFL 必须为有限正数。零壁速可退化为导热或均匀平衡。不同壁温可以叠加温差导热，不要求两壁都向外排热；参考热流按实际参数计算。

## 热流、剪切力与功率的符号

本例面积均为 1。默认应满足：

| 量 | 解析值 | 符号含义 |
| --- | --- | --- |
| tau_xy | +0.01 | 流体内部剪切应力 |
| bottom_traction_x | -0.01 | 底壁施加到流体的黏性切向牵引 |
| top_traction_x | +0.01 | 顶壁施加到流体的黏性切向牵引 |
| bottom_wall_power_in | 0 | 静止壁无机械功 |
| top_wall_power_in | +0.01 | 顶壁向流体输入功率 |
| bottom_heat_flux_outward | +0.005 | 从流体流出到下壁 |
| top_heat_flux_outward | +0.005 | 从流体流出到上壁 |
| heat_flux_balance | +0.01 | 两壁积分外向热流之和，不应为零 |
| viscous_dissipation | +0.01 | 体积积分 tau:grad(u) |

流体对壁面的反作用力与 traction 相反。这里 traction 仅指黏性切向牵引，不是含压力的总壁面力。

运动壁面的实际数值黏性能量通量包含机械功：

```text
Fv_E.n = u_wall.(tau*n) - q_out
q_out = u_wall.(tau*n) - Fv_E.n
```

因此绝不能把 `-Fv_E.n` 直接当热流。诊断使用 BR1 实际注册边界数值通量，乘一次表面 Jacobian，分别拆出牵引、机械功和物理热流。

日志/CSV 的壁面 traction 和 heat_flux 为面积平均，wall_power 和 balance 为积分量。本例面积为 1，数值相同，但含义仍不同：

```text
traction_balance = F_bottom_x + F_top_x                           -> 0
momentum_rate_balance_error = integral(RHS_momentum_x) - traction_balance -> 0
heat_flux_balance = Q_bottom_out + Q_top_out                     -> mu*U^2
wall_power_in = P_bottom_in + P_top_in                           -> mu*U^2
steady_energy_balance_error = heat_flux_balance - wall_power_in -> 0
energy_rate_balance_error = integral(RHS_energy) + Q_out - P_in  -> 0
```

后二者不同：steady 余额检验输入/输出是否相等；energy_rate 余额检验**当前半离散能量变化率**是否与边界收支一致，不是 RK 时间积分后的余额。`mass_change`、`momentum_x_change`、`energy_change` 相对初始离散积分，默认稳态下都应很小；没有输出解析总质量或解析总能量求积误差，也没有声称进行了时间积分壁面功/热量诊断。

## 误差、阶数和日志

沿用二维 Couette 的速度/守恒诊断思路，以及当前三维导热的 Starting/Degree、初始/进度/最终日志格式；不改旧二维算例。所有日志的 time 为固定小数，wall_time 为普通小数。

- degree、MPI ranks、Kx/Ky/Kz、DOFs（含五个守恒变量）、mesh_size=1/K、time、steps。
- 速度向量误差 `sqrt(integral(|u-u_exact|²)/volume)`，Linf 为分析节点最大向量模；不再除以 sqrt(3)。
- 温度/密度各自 RMS L2 与分析节点 Linf；压力误差为解节点最大绝对偏差，同时给出解节点 rho/T/p 范围。
- 速度/温度/密度的观测 L2 阶、参考插值阶 N+1，初始误差、五个守恒变量状态漂移、横向速度模、完整 NS RHS Linf。
- 两壁带符号牵引和热流、各自解析绝对误差、壁面机械功、体积黏性耗散、动量与能量收支。
- 原始质量/x 动量/总能量变化、双 CFL 时间步、实际 dt 范围和耗时。

分析阶为 2N+3，采用公共张量插值，不构造三维稠密插值矩阵。**先在解节点恢复原始变量，再分别插值 rho/u/v/w/T**；这与当前导热诊断一致，区别于已有 MMS 的“先插值守恒变量，再转原始变量”。两种口径不应混称。

N>=2 时线性速度和二次温度可被精确表示，误差通常接近舍入水平；不要强求它们显示四阶。rho=p0/T 非多项式，误差包括初始化时即存在的插值误差，应比较初始/最终值和状态漂移，**不能把密度插值阶当成独立 NS 演化精度认证**。N=1 可以运行，但二次温度不再被精确表示，不能套用 N>=2 的舍入级稳态预期。

仅当相邻误差都超过 `1e-11*max(1,variable_scale)` 时计算观测阶；否则日志为 n/a、CSV 为 nan。速度尺度 abs(U)、温度尺度 max(Tb,Tt)+A/4、密度尺度 p0/min(Tb,Tt)。该阈值仅避免对舍入噪声求阶，不是物理通过/失败判据。RMS L2 按体积归一化，不是相对解析解幅值误差，Linf 不做 RMS 归一化。

## 输出文件

默认目录 `docs/results/3d/navier_stokes/couette_mpi`：

- `couette_3d_mpi_summary.csv`：每层网格一行最终结果。
- `couette_3d_mpi_history.csv`：每层 initial/progress/final。
- `couette_p3_k10_profile.csv` 等：各层最终 y 剖面，含 rho/u/v/w/p/T/tau_xy/q_y 和解析对照。

剖面为 x/z 面积求积平均，O(K(N+1)) 行，保留相邻单元的两个 DG 迹；只归约小型剖面数组，不集中整个高阶三维解。节点值重合不能证明单元内部密度插值无误差。

默认 VTK 关闭。`--vtk=true` 后在 `vtk/` 写每层一个**最终** PVTU 和各 rank VTU，不写初始快照；appended raw binary、不压缩。字段：density、velocity_x/y/z、pressure、temperature、velocity_x_error、temperature_error、density_error、shear_stress_xy、heat_flux_y、viscous_dissipation_density。

`--profiles=false` 只关闭剖面；`--output-dir=` 关闭全部 CSV，此时不能开启 VTK。每次运行使用独立目录，避免覆盖历史结果。wall_time 是各 rank 最大计算/分析时间，不含最终剖面与 VTK 写盘，不能直接视为强扩展结论。

## 编译与超算运行命令（不是调度脚本）

```sh
cmake -S . -B build_ns_mpi -DCMAKE_BUILD_TYPE=Release \
  -DDGSEM_ENABLE_MPI=ON -DCMAKE_CXX_COMPILER=mpicxx
cmake --build build_ns_mpi --target dgsem3d_navier_stokes_couette_mpi -j 8
yhrun -n 512 ./build_ns_mpi/dgsem3d_navier_stokes_couette_mpi \
  --degree=3 --meshes=10,20,40 --t-end=0.2 \
  --wall-speed=1 --temperature-bottom=1 --temperature-top=1 --pressure=1 \
  --gamma=1.4 --mu=0.01 --prandtl=0.72 --cfl=0.15 --cfl-parabolic=0.15 \
  --integrator=rk4 --volume-form=ranocha --log-interval=100 \
  --vtk=false --output-dir=docs/results/3d/navier_stokes/couette_mpi/my_run
```

最粗 10³ 网格只有 1000 单元，不能使用 1024 ranks；程序拒绝空 rank。若分配 1024 ranks，可显式改为 `--meshes=20,40` 等兼容列表；核数越多不保证粗网格越快。MPI-OFF 构建可单进程运行同一目标。`--max-steps` 达上限会报错，不会把未到终止时间的状态标作完成。无 checkpoint、无调度脚本。

## 本机验证范围

只做微型测试和 N=3、K=3/6、t=0.002 smoke，不跑默认 10³→40³、t=0.2 的完整研究。

- 解析 EOS、剪切应力、黏性加热、恒定能量通量、热流/功率符号。
- N=2/3/4，Standard/Ranocha，三个 RK，正/负/零壁速、不同壁温。
- 1/2/4 ranks、不均匀分区，MPI 与 MPI_COMM_SELF 结果比较。
- 初始/最终误差、状态漂移、完整 RHS、牵引/功/热/耗散、动量/能量余额。
- summary/history CSV 字段与普通小数时间、法向剖面、最终 binary VTU/PVTU、运行参数和非法输入集体拒绝。

```sh
ctest --test-dir build_mpi -R '^dgsem_test_couette_flow' --output-on-failure
```

2026-10-27 本机结果：新增 Couette 专用 9 项 Release 测试通过；包含已有 Euler、曲线网格、NS、壁面、导热和制造解的相关合并回归共 49 项通过。新增测试在 MPI-OFF UBSan 下 2 项通过，在 MPI-ON UBSan 下 8 项通过。未执行默认完整任务，未在超算 Intel 编译器上复验，也未进行强扩展性能测试。

4 ranks、RK4、N=3、t=0.002 的代表结果如下；单进程与多进程结果通过一致性测试：

| 网格 | 速度向量 RMS L2 | 温度 RMS L2 | 密度 RMS L2（含初始插值） | 状态漂移 Linf |
| --- | --- | --- | --- | --- |
| 3³ | 2.86e-17 | 5.02e-16 | 1.0856e-6 | 8.55e-17 |
| 6³ | 5.79e-17 | 4.85e-16 | 6.8554e-8 | 2.08e-16 |

两壁对流体的牵引分别约为 -0.01、+0.01，两壁外向热流各约 +0.005，壁面输入功率、总外向热流及体积黏性耗散均约 0.01。瞬时能量变化率余额绝对值小于 3e-15。速度/温度阶数显示 n/a，密度插值误差下降不能单独用来认证 NS 演化精度。

这些验证不证明一般三维 NS 的非线性熵稳定性、启动流正确性、高雷诺数湍流或超算强扩展性能。后续已新增[独立 Poiseuille MPI](3d_poiseuille_mpi.md)，黏性 TGV 仍待独立建立。
