# 三维 NS 两平行壁面间稳态导热 MPI

## 定位与解析依据

这是独立、无源项的**完整可压缩 NS 稳态保持验证**，不是标量热方程，也不是制造解。根据 Fourier 定律和当前常黏度、常热导率 NS 方程直接构造解析平衡；具体参数是本仓库的验证设置，不声称复现某篇论文的指定工况。

物理区域 `[0,1]^3`，y=0/1 为静止无滑移等温壁面，x、z 周期。R=1、无体力、无源项，解析解为：

```text
T(y) = T_bottom + (T_top-T_bottom)*y
rho(y) = p0/T(y)
u=v=w=0, p=p0
rho*E = p0/(gamma-1)
q_y = -kappa*(T_top-T_bottom)
kappa = gamma*mu/((gamma-1)*Pr)
```

连续性因速度为零而满足；压力恒定使动量方程平衡；应力为零且 `div(kappa grad T)=0` 使能量方程平衡。不能同时假设非恒定 T、恒定 rho 和恒定 p。

初始状态在解 LGL 节点上直接取上述稳态，随后用完整 NS 显式积分到终止时间，检查稳态是否被保持。**不模拟从均匀温度向稳态的松弛过程**，也不把有限终止时间称为“已经收敛”。自然温度松弛还会耦合压力和速度，且封闭域初始质量决定最终压力，不能随意指定一个不同质量的初态再与本解比较。

## 默认参数与实现

入口：`examples/3d/navier_stokes/main_3d_navier_stokes_steady_heat_conduction_mpi.cpp`。

目标：`dgsem3d_navier_stokes_steady_heat_conduction_mpi`。

- N=3，网格 10³、20³、40³，t_end=0.2；时间不对应波周期，因为参考解为稳态。
- gamma=1.4，mu=0.01，Pr=0.72，p0=1，底壁 T=1、顶壁 T=2。
- kappa=7/144≈0.0486111111111，q_y=−7/144，热从顶壁流向底壁。
- 解析总质量 `log(2)`，解析总能量 2.5，区域和两壁面积均为 1。
- Cartesian 直接 rank-local 六面体，不复制全局高阶网格或解。
- Rusanov 面通量、Ranocha flux differencing 体通量、BR1 黏性离散、RK4。
- 双 CFL 都为 0.15，`dt=min(dt_hyperbolic,dt_parabolic,t_end-time)`。
- Euler 物理边界使用不穿透压力壁面，黏性边界使用本仓库新无滑移等温壁面；MPI 面不当作物理壁面。
- 默认每 100 步打印/保存进度，初始和最终诊断始终输出。无自动物理稳态或误差收敛通过/失败判定。

参考解与诊断在 `steady_heat_conduction_3d.hpp`；公共张量插值抽出为 `tensor_analysis_3d.hpp`，保持旧制造解的插值函数接口、公式、源项和参数不变。

## 误差与阶数：避免错误解释

温度、密度先在解节点从守恒变量恢复，再各自插值到分析阶 `2N+3` 的 LGL 节点。报告 `sqrt(integral(error²)/volume)` 和分析节点最大绝对误差 Linf；RMS 归一化只适用于 L2。

这个口径特意与“先插值 U 再转温度”区分。T 是原生 BR1 梯度变量，线性平衡 T 不应因为重新插值非多项式 rho 而获得伪温度误差。原制造解例子仍保留其既有守恒变量插值口径，未被本例修改。

- 线性 T 可被 N≥1 的多项式精确表示，温度误差通常在舍入量级，不能强求显示 N+1。
- rho=1/(1+y) 非多项式，过积分密度误差包含**初始化时就存在的插值误差**。必须比较 `initial_density_rms_l2_error` 与最终值，以及 `state_drift_linf`，不能把该密度插值阶当成 NS 演化精度已被独立认证。
- 日志/CSV 保留温度、密度观测 L2 阶，以及 `expected_interpolation_order=N+1`。只有相邻两层误差都大于 `1e-11*max(1,变量特征尺度)` 才计算阶数；否则日志显示 n/a、CSV 写 nan。
- 这个阈值只用于避免对舍入噪声计算阶数，不是物理收敛判据。首层阶数也为 n/a。

## 日志与能量收支

配置日志列出方程、解析解、初始化方式、区域/边界、N、网格列表、MPI ranks、通量、积分器、物性、壁温、解析热流、时间、双 CFL 和误差定义。

初始、进度与最终日志包含时间（固定小数）、步数、T/rho/p 范围、最大速度、温度/密度 RMS L2、状态漂移、完整 NS RHS 最大绝对值、底/顶壁外向热流、净外向热流、质量和总能量变化。

每层最终摘要额外列出温度/密度 Linf、观测阶与参考插值阶、DOFs（含五个守恒变量）、mesh_size=1/K、初始密度误差、两壁热流绝对误差、能量变化率余额、双时间步和耗时；沿用已有三维收敛日志的 Starting/Degree 形式及简洁误差摘要。

热流符号必须区分：

```text
q = -kappa grad(T)                 物理热流
Fv_energy = +kappa grad(T)         本例静止壁面的黏性能量通量
Q_bottom_out = +kappa*(T_top-T_bottom)
Q_top_out    = -kappa*(T_top-T_bottom)
```

正值表示从域内流出。日志的壁面热流为面积平均值，`heat_flux_balance` 是两壁**积分**热流之和，解析值为零。壁面热流来自与 BR1 实际边界数值通量一致的计算，不用另一套外推公式掩盖边界误差。

`energy_rate_balance_error = integral(RHS_energy) + Q_bottom_out + Q_top_out` 是当前时刻的半离散收支余额，不是时间积分后的能量余额。`mass_change`、`energy_change` 相对初始离散积分；另有 `mass_quadrature_error`、`energy_integral_error` 相对解析积分。初始离散质量不一定精确等于 log(2)，应与质量泄漏区分。

`state_drift_linf` 为五个守恒变量相对初始节点值的最大绝对变化，未按变量特征量无量纲化；`rhs_linf` 同样未无量纲化。这里的 wall_time 是所有 rank 的最大计算/分析耗时，不包括最后剖面和 VTK 写盘，不用来声称并行加速比。

## 输出文件

默认目录 `docs/results/3d/navier_stokes/steady_heat_conduction_mpi`，rank 0 写：

- `steady_heat_conduction_3d_mpi_summary.csv`：每层网格一行最终结果。
- `steady_heat_conduction_3d_mpi_history.csv`：每层的 initial/progress/final 诊断。
- `steady_heat_conduction_p3_k10_profile.csv` 等：每层一个最终 y 剖面，含 rho/u/v/w/p/T/q_y 及解析 rho/T/q_y。

剖面使用各 y 单元的 LGL 节点，按 x/z 面积求积加权平均，只有 O(K(N+1)) 行；单元交界处保留左右两个 DG 迹。剖面不是体积全场 CSV，也不是全局高阶解收集；节点上的 rho 与解析值一致，并不意味着整个密度插值多项式无误差。

`--vtk=true` 才写最终 VTU pieces/PVTU，放到 `vtk/`，每层仅一组最终快照，不写初始快照。字段是 density、三分量 velocity、pressure、temperature、temperature_error、density_error、heat_flux_y，使用 appended raw binary，不依赖 zlib。

`--profiles=false` 关闭剖面但保留日志和 summary/history；`--output-dir=` 关闭全部 CSV，此时不能开启 VTK。默认关闭 VTK 以避免大网格 I/O 干扰。每次运行应指定新目录，避免覆盖已有 CSV/快照。

## 超算运行命令（不是调度脚本）

```sh
cmake -S . -B build_ns_mpi -DCMAKE_BUILD_TYPE=Release \
  -DDGSEM_ENABLE_MPI=ON -DCMAKE_CXX_COMPILER=mpicxx
cmake --build build_ns_mpi --target dgsem3d_navier_stokes_steady_heat_conduction_mpi -j 8
yhrun -n 512 ./build_ns_mpi/dgsem3d_navier_stokes_steady_heat_conduction_mpi \
  --degree=3 --meshes=10,20,40 --t-end=0.2 \
  --temperature-bottom=1 --temperature-top=2 --pressure=1 \
  --gamma=1.4 --mu=0.01 --prandtl=0.72 --cfl=0.15 --cfl-parabolic=0.15 \
  --integrator=rk4 --volume-form=ranocha --log-interval=100 \
  --vtk=false --output-dir=docs/results/3d/navier_stokes/steady_heat_conduction_mpi/my_run
```

默认最粗网格只有 1000 单元，不能用 1024 ranks；512 ranks 虽可运行，粗网格每 rank 单元少，需自行评估性能。程序拒绝空 rank。支持其他正阶数、递增网格列表、RK4/SSPRK3/2N54 和 Standard/Ranocha；`--help` 显示全部选项。`--max-steps` 是防失控上限，达到上限会报错而不是伪装完成。

## 本机验证范围

只运行微型底层测试和 `N=3,K=3,6,t=0.002` smoke，不执行默认 10³→40³、t=0.2 的完整任务。

- 解析 EOS、Fourier 符号、总质量/能量、热流反向、等温零热流及非法参考参数。
- N=2/3/4、两类体积分、三个 RK 的无源稳态保持、壁面热量/能量变化率余额。
- 1/2/4 ranks，不均匀单元分区，MPI 与单 rank 自 communicator 的误差/质量/热流对照。
- CSV 字段/时间格式、进度日志、法向剖面面积/热流符号、最终 binary VTU/PVTU pieces，以及非法选项集体拒绝。

```sh
ctest --test-dir build_mpi \
  -R '^dgsem_test_steady_heat_conduction' --output-on-failure
```

2026-10-22 本机验证结果：导热专用 9 项 Release 测试通过；包含已有 Euler、曲线网格、NS 算子、壁面、时间积分和制造解的合并回归共 40 项通过。新增测试在 MPI-OFF UBSan 下 2 项通过，在 MPI-ON UBSan 下 8 项通过。未执行默认完整任务，未验证超算 Intel 编译器或大规模并行性能。

短时 RK4 smoke（N=3，t=0.002）的代表结果：

| 网格 | 温度 RMS L2 | 密度 RMS L2（含初始插值误差） | 状态漂移 Linf |
| --- | --- | --- | --- |
| 3³ | 5.32e-16 | 2.8351e-5 | 6.24e-17 |
| 6³ | 5.06e-16 | 1.9655e-6 | 1.92e-16 |

1 与 4 ranks 的这些结果在浮点舍入范围内一致；两壁外向热流分别约为 +0.0486111111111 和 −0.0486111111111，瞬时能量变化率余额绝对值小于 1e-15。温度阶数因误差已处于舍入量级而显示 n/a；上述密度误差下降不能单独作为 NS 演化收敛性的证据。

这些测试不等同于充分验证全部三维黏性效应，也不证明高雷诺数或非线性熵稳定性。后续已新增[独立 Couette MPI](3d_couette_mpi.md)和[独立 Poiseuille MPI](3d_poiseuille_mpi.md)。
