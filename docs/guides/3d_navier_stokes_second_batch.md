# 三维 Navier–Stokes：第二批——黏性 CFL 与显式时间推进

后续更新：[第三批](3d_navier_stokes_third_batch.md)已接通 NS MPI，[第四批](3d_navier_stokes_fourth_batch.md)已补曲线共形六面体。本文保留第二批交付时的串行范围记录；真实黏性壁面仍未开放。

## 完成范围

在[第一批串行 BR1 空间算子](3d_navier_stokes_first_batch.md)之上，新增：

- `estimateParabolicDt3D`，以及空间算子／求解器的双 CFL 接口。
- `HyperbolicParabolicTimeIntegrator3D`：RK4、SSPRK3、Carpenter–Kennedy 2N54，分别为四阶、三阶、四阶。
- `DGHyperbolicParabolicSolver3D`：单步、固定时间步、双 CFL 求解、末步截断及失败状态回滚。
- 每个 RK 阶段重新计算完整 Euler／黏性 RHS 与源项，传入正确阶段时间；黏性项不冻结在步首，源项不重复添加。
- 复用现有阶段 hook，包括 `EulerPositivityPreservingHook3D`。求解器先推进候选状态，阶段失败后调用者状态不变；直接调用积分器没有这个回滚保证。候选状态另外占用一份状态存储。
- 串行全变量 NS 制造解入口，以及小规模热扩散、时间精度和完整 NS 演化测试。

**仍未实现 NS MPI、曲线网格、无滑移／等温／绝热壁面、隐式或 IMEX 推进。**Euler 积分器和旧算例参数未改。串行 BR1 拒绝 MPI 分区面，新制造解程序拒绝多个 MPI ranks；MPI-enabled 编译不代表已实现黏性通信。本批没有超算脚本、checkpoint 或大型本机运行。

## Trixi 对应与时间步公式

核对固定版本 `7412b4ecc69250bd50463a4b387fa80b8fb3f0c9` 的 [stepsize_dg3d.jl](https://github.com/trixi-framework/Trixi.jl/blob/7412b4ecc69250bd50463a4b387fa80b8fb3f0c9/src/callbacks_step/stepsize_dg3d.jl)：参考其扩散系数及逆度量平方变换。双曲／抛物 RHS 分离的结构对应 [semidiscretization_hyperbolic_parabolic.jl](https://github.com/trixi-framework/Trixi.jl/blob/7412b4ecc69250bd50463a4b387fa80b8fb3f0c9/src/semidiscretization/semidiscretization_hyperbolic_parabolic.jl)。接口命名沿用本仓库二维求解器，2N54 系数与已有三维 Euler 版本一致。

**没有照搬 Trixi 的 CFL 数值系数。**该版本 P4est 三维路径使用 `nnodes(dg)` 因子；本批保留本仓库二维已有的较保守 `(N+1)^4` 缩放，两套 CFL 数值不能直接横向比较。

```
nu_max = (mu/rho) * max(4/3, gamma/Pr)
B      = [grad(r)^T; grad(s)^T; grad(t)^T]
G      = B*B^T
rate   = (N+1)^4 * 0.25 * nu_max * sum_ij(abs(G_ij))
dt_v   = CFL_parabolic / max_over_nodes_and_elements(rate)
dt     = min(dt_hyperbolic, dt_v, t_end-time)
```

绝对交叉度量项用于斜仿射单元。正交 Cartesian 情况退化为

```
dt_v = CFL_parabolic /
       ((N+1)^4 * max(nu_max*(1/hx^2 + 1/hy^2 + 1/hz^2)))
```

三方向网格尺度同时减半，黏性时间步约减为四分之一；黏度加倍约减半；密度变化时逐节点取最严格约束。`mu=0` 返回 `dt_v=+infinity`，对流约束仍生效。非法 CFL、状态和扩散系数明确报错。该公式是可调的保守工程估计，不是对任意边界及任意 CFL 的稳定性证明。细网格／强黏性下显式扩散刚性仍然存在。

## API

第一批构造的 `DGHyperbolicParabolicOperator3D ns` 现在可以推进：

```cpp
auto rk = std::make_shared<dgsem::RK4HyperbolicParabolicIntegrator3D>();
dgsem::DGHyperbolicParabolicSolver3D solver(ns, rk);
double dt_h = solver.estimateHyperbolicDt(state, 0.15);
double dt_v = solver.estimateParabolicDt(state, 0.15);
double dt = solver.estimateHyperbolicParabolicDt(state, 0.15, 0.15);
solver.advanceOneStep(state, time, dt);
auto final = solver.solveWithCfl(initial, 0.0, 0.01, 0.15, 0.15);
```

可换成 `SSPRK3HyperbolicParabolicIntegrator3D` 或 `CarpenterKennedy2N54HyperbolicParabolicIntegrator3D`。`solveWithCfl` 每个完整步开始时更新双 CFL，并截断末步，不是按误差容限自适应。浮点时间无法前进时明确报错。单步接口的 `dt` 由调用者提供，不自动裁剪。

求解器第三个参数可以传 `std::make_shared<EulerPositivityPreservingHook3D>()`，每个阶段都会调用；默认是 NoOp。复用该 hook 不等于已证明完整 NS 离散的正性或熵稳定性，也不等于已验证黏性激波算例。

## 全变量制造解

入口：`examples/3d/navier_stokes/convergence_study_3d_navier_stokes_mms.cpp`；解析状态／源项：同目录 `manufactured_solution_3d.hpp`。

默认 `N=3`、`K=2,4`、周期域 `[0,1]^3`、`t_end=0.01`、`gamma=1.4`、`mu=0.01`、`Pr=0.72`、双 CFL 均为 `0.15`、RK4、Ranocha flux differencing、Rusanov 面通量和 BR1 黏性项。这是串行开发验证默认值，不是后续超算生产参数。

令 `wave(mean,A,k,f,phi)=mean+A*sin(2*pi*(k·x-f*t)+phi)`：

| 变量 | mean | A | k | f | phi |
|---|---:|---:|---|---:|---:|
| rho | 2 | 0.10 | (1,1,1) | 0.5 | 0 |
| u | 0.3 | 0.08 | (1,-1,1) | 0.7 | 0 |
| v | -0.2 | 0.07 | (1,1,-1) | 0.9 | 0.3 |
| w | 0.1 | 0.06 | (-1,1,1) | 1.1 | 0.7 |
| T | 1 | 0.05 | (2,-1,1) | 0.8 | 0.5 |

`p=rho*T`，密度、速度、温度、压力均变化。源项为 `S=U_t+div(F_inviscid)-div(F_viscous)`，使用解析一阶导数、空间 Hessian 和乘积法则，不用差分近似源项。测试另外以独立有限差分核对该解析源项。

误差分析采用分析阶数 `2N+3`，先张量积插值守恒变量再转成原始变量，不构造三维稠密插值矩阵。

```sh
cmake -S . -B build_mpi -DCMAKE_BUILD_TYPE=Release -DDGSEM_ENABLE_MPI=ON
cmake --build build_mpi --target dgsem3d_navier_stokes_mms_convergence -j 4
./build_mpi/dgsem3d_navier_stokes_mms_convergence \
  --degree=3 --meshes=2,4 --t-end=0.002 \
  --mu=0.01 --prandtl=0.72 --cfl=0.15 --cfl-parabolic=0.15 \
  --integrator=rk4 --volume-form=ranocha \
  --csv=build_mpi/ns_mms_3d_smoke.csv
```

可选 `--integrator=ssprk3|ck2n54`、`--volume-form=standard`，以及其他正整数阶数和递增网格列表。这里的 `build_mpi` 只表示编译配置允许 MPI；**不要使用多个 ranks 运行此串行程序**。

### 日志与 CSV

每层网格输出：

- `degree, mpi_ranks=1, Kx/Ky/Kz, dofs, mesh_size, time`；DOFs 包含五个守恒变量，时间显示固定小数。
- 五变量各自 `sqrt(integral(error^2)/volume)`，以及五变量 RMS L2 的平方均值开方 `rms_l2_error`。
- 分析节点上的各变量最大绝对误差 `Linf` 及其最大值。**Linf 不是 RMS**，不除以节点数或其平方根。
- 综合误差与各变量 L2／Linf 观测阶、理论空间阶 `N+1`；首层不显示观测阶，CSV 为 `nan`。只输出，不自动判定精度通过／失败。
- 原始 `mass_change`、密度／压力范围、末步估计的对流／黏性时间步、实际时间步范围、步数和耗时。

`mass_change` **不是扣除源项后的守恒误差**。本算例有制造源项，粗网格 LGL 求积还可能有混叠；即使解析密度平均不变，也不能要求粗网格的离散源项积分严格为零。因此当前不把此项标为 `source_balance_error`。

CSV 用 `--csv=path` 显式启用，另外记录 `mu, prandtl, integrator, volume_form`。本批不输出 VTU/PVTU。`expected=N+1` 是空间理论阶，时间误差、粗网格及 BR1 性质仍会影响观测值；不要用 smoke test 代替正式收敛性验证。

## 小规模测试

```sh
cmake --build build_mpi --target dgsem_test_hyperbolic_parabolic_time_3d dgsem_test_navier_stokes_evolution_3d dgsem3d_navier_stokes_mms_convergence -j 4
ctest --test-dir build_mpi -R 'dgsem_test_(hyperbolic_parabolic_time_3d|navier_stokes_evolution_3d|navier_stokes_mms_3d_.*_smoke)$' --output-on-failure
```

`hyperbolic_parabolic_time_3d` 检查网格／黏度／阶数／密度缩放、仿射交叉度量和旋转不变性、双 CFL、零黏度退化、阶段时间、真实正性 hook 调用、时间精度、末步截断、状态回滚及非法输入。

时间精度测试用空间均匀 NS 状态和 `S_E=U_E` 消除空间误差干扰，测得 RK4 约 `3.970` 阶、SSPRK3 约 `2.971` 阶、2N54 约 `3.979` 阶。

`navier_stokes_evolution_3d` 检查解析源项、周期性、三方向周期热扩散和完整 NS 制造解短时演化。热扩散使用测试专用标量 adapter 隔离 BR1／时间推进；“非均匀温度、零速度、无动量源项”并不是完整可压缩 NS 的精确解。

制造解 smoke 仅用 `N=3`、`K=2,4`、`t=0.002`，综合 RMS L2 从约 `1.114e-2` 降至 `9.302e-4`，观测阶约 `3.582`。这只说明小规模演化通路正常。三个独立 smoke 测试覆盖全部新增积分器，并生成各自 CSV。

2026-10-16 验证：MPI-enabled Release 构建中本批测试及既有二维／三维相关回归合计 26 项全部通过；MPI-disabled UBSan 构建中本批五项测试全部通过。未重复运行上一批已确认卡在系统初始化阶段的 ASan，因此不声称本批通过 ASan 检查。

后续首先补真正 NS MPI：每个 RK RHS 先交换梯度变量迹，完成梯度后再交换黏性通量，然后建立超算 NS 收敛性和黏性 TGV 验证。曲线网格及真实黏性壁面仍单独推进。
