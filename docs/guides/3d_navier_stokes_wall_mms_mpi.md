# 三维 NS：带真实黏性壁面的制造解 MPI 算例

目标是定量验证三维 NS 的真实无滑移壁面及热边界，包括体内状态、壁面牵引和热流。算例的三分量速度、密度、温度与压力均随空间和时间变化，既不是稳态通道解，也不是把全部原始变量作为壁面 Dirichlet。

本次只建立该制造解验证。平板边界层不在本次范围，圆柱／圆球绕流留待选定文献后开展。

## 1. 实现与参考范围

程序：`examples/3d/navier_stokes/convergence_study_3d_navier_stokes_wall_mms_mpi.cpp`。

解析解与诊断：`examples/3d/navier_stokes/wall_manufactured_solution_3d.hpp`。

构建目标：`dgsem3d_navier_stokes_wall_mms_convergence_mpi`。

本算例的三角函数解析场是为验证现有壁面条件专门构造的，不冒称来自某篇论文。方法沿用当前 DGSEM、Rusanov、Ranocha/Standard、BR1 和显式 RK；壁面直接调用已有 `SlipWallEulerBoundary3D`、`NoSlipIsothermalWallNavierStokesBoundary3D`、`NoSlipAdiabaticWallNavierStokesBoundary3D`。

Trixi 对照使用已核对的固定提交 `8d0a4421f65436648f3faaff783dbaab1a71f19d` 的 [NS3D NoSlip + Adiabatic/Isothermal 源码](https://github.com/trixi-framework/Trixi.jl/blob/8d0a4421f65436648f3faaff783dbaab1a71f19d/src/equations/compressible_navier_stokes_3d.jl#L506-L567)：梯度阶段施加壁速与对应热条件，散度阶段分别处理牵引、热流与机械功。沿用本仓库二维习惯，等温壁面在壁速下评估黏性功；该点与上述 Trixi 等温散度直接返回内部通量的实现有区别，见[真实黏性壁面说明](3d_navier_stokes_viscous_walls.md)。本次未改动壁面底层策略。

共享的解析源项函数和过积分误差函数从原 NS 制造解中复用：原有制造解的场、源项公式和默认参数不变。新增温度误差作为独立诊断；旧算例的输出字段不变。

## 2. 控制方程与解析场

使用完整可压缩、单组分、常黏度 NS：

\[
U_t+\nabla\cdot F(U)=\nabla\cdot F_v(W,\nabla W)+S(x,t),
\quad W=(\rho,u,v,w,T),\quad p=\rho T.
\]

默认 `gamma=1.4, R=1, mu=0.01, Pr=0.72`，`kappa=mu*cp/Pr`，`cp=gamma/(gamma-1)`，采用 Stokes 假设。

物理域 `[0,1]^3`，令

\[
s=\sin(\pi y),\qquad
m=1+0.25\sin\bigl(2\pi(x-z-0.8t)+0.4\bigr).
\]

解析密度和速度为

\[
\begin{aligned}
\rho&=2+0.1\sin\bigl(2\pi(x+0.5y+z-0.5t)+0.1\bigr),\\
u&=s\,[0.3+0.06\sin\bigl(2\pi(x+z-0.7t)+0.2\bigr)],\\
v&=0.08s\,\sin\bigl(2\pi(x-z-0.9t)+0.6\bigr),\\
w&=s\,[-0.1+0.05\sin\bigl(2\pi(-x+z-1.1t)+0.3\bigr)].
\end{aligned}
\]

两种可切换的温度场：

\[
T_{\rm isothermal}=1+0.08s\,m,\qquad
T_{\rm adiabatic}=1+0.06\cos(2\pi y)\,m.
\]

压力由 `p=rho*T` 得到。解析密度位于 `[1.9,2.1]`；等温配置的体内温度位于 `[1,1.1]`，绝热配置位于 `[0.925,1.075]`。因此解析密度、温度、压力保持正值。

`x,z` 周期，在 `y=0,1`：

- 两种配置均满足 `u=v=w=0`，是真实固定无滑移壁面。
- `--wall=isothermal`：严格 `T_wall=1`，有非零、随切向坐标和时间变化的法向热流。
- `--wall=adiabatic`：严格 `grad(T).n=0`，壁温可沿壁面和随时间变化；不独立给定壁温。

壁面不规定密度，不强制压力等于某个解析值，也不把壁面解节点覆盖成解析状态。无滑移和等温条件通过 BR1 数值迹弱施加，所以有限网格下内部壁面节点仍可能有速度／温度误差。

## 3. 制造源项与壁面参考值

源项精确构造为

\[
S=U_t+\nabla\cdot F-\nabla\cdot F_v.
\]

`ScalarJet` 保存函数值、时间导数、空间梯度和 Hessian，通过解析乘法法则构造守恒变量、无黏通量、应力散度、黏性功和热传导。生产程序不采用有限差分源项；每个 RK 阶段使用实际阶段时间求值。

测试另外以有限差分检查解析导数和物理通量散度，这是独立的源码验证，不参与求解。

壁面单位外法向牵引（黏性力对流体）与物理外向热流为

\[
t_v=\tau n,\qquad
\tau=\mu\left(\nabla u+\nabla u^T-\frac23(\nabla\cdot u)I\right),\qquad
q_{\rm out}=-\kappa\nabla T\cdot n.
\]

静止壁面无机械功，因此实际数值黏性通量的能量分量等于 `-q_out`。诊断读取真正使用的壁面通量，包含 BR1 梯度与热条件处理；不会把解析梯度拿来替换数值梯度后宣称误差为零。

等温配置两面墙的解析热量均流出，且每面面积为 1：

\[
\int_{\Gamma_{\rm bottom}}q_{\rm out}\,dA
=\int_{\Gamma_{\rm top}}q_{\rm out}\,dA
=0.08\pi\kappa.
\]

绝热配置两面的数值热流／静止壁面黏性能量通量严格为零；解析三角函数求值可能留下舍入量级残差，因此其热流误差与阶数不应作为空间精度指标。

## 4. 默认设置和可选网格

| 参数 | 默认值 |
| --- | --- |
| 多项式次数 | `N=3`，状态理论空间阶参考值 `N+1=4` |
| 网格 | `10^3,20^3,40^3`，等比加密 |
| 时间 | `t=0` 到 `0.2` |
| 壁面 | 静止无滑移等温，`T_wall=1` |
| 几何 | 直角 Cartesian 六面体 |
| 面／体通量 | Rusanov / EulerRanochaFlux3D |
| 黏性算子 | BR1，primitive 梯度变量 |
| 时间积分 | 经典 RK4 |
| 双 CFL | `0.15 / 0.15`，实际 dt 取全局双曲／抛物限制及剩余时间的最小值 |
| 中间日志 | `--log-interval=0`，只记录初始与最终诊断 |
| VTK | 默认关闭；开启时每套网格只存最终快照 |

可选 `--geometry=curvilinear`，复用已有周期三角函数映射和 invariant-curl 度量。该映射的六个外表面保持平直，只有内部六面体弯曲；本算例**不代表真正曲面固壁上的制造解验证**。这样可以同时检查曲线体单元与真实黏性热壁面，而不引入解析场与离散曲面法向不一致的问题。

曲线模式默认 `--warp-amplitude=0.04`，允许范围 `[0,0.06]`；`--geometry-degree=0` 表示几何次数跟随 N，也支持显式指定。保持原有单进程／MPI rank-local 网格构造，不复制全局状态。

## 5. 构建与超算命令

```sh
cmake -S . -B build_mpi -DDGSEM_ENABLE_MPI=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build_mpi --target dgsem3d_navier_stokes_wall_mms_convergence_mpi -j 4

yhrun -n 512 ./build_mpi/dgsem3d_navier_stokes_wall_mms_convergence_mpi \
  --wall=isothermal --degree=3 --meshes=10,20,40 --t-end=0.2 \
  --output-dir=docs/results/3d/navier_stokes/wall_mms_mpi/isothermal/cartesian

yhrun -n 512 ./build_mpi/dgsem3d_navier_stokes_wall_mms_convergence_mpi \
  --wall=adiabatic --degree=3 --meshes=10,20,40 --t-end=0.2 \
  --output-dir=docs/results/3d/navier_stokes/wall_mms_mpi/adiabatic/cartesian
```

曲线验证增加 `--geometry=curvilinear`，使用独立输出目录。也可切换 `--volume-form=standard`、`--integrator=ssprk3|ck2n54`，或修改 `--mu`、`--prandtl`、`--gamma`、`--cfl`、`--cfl-parabolic`。所有参数用 `--key=value`，`--help` 给出完整说明。

`10^3=1000` 单元不能使用 1024 ranks；若要 1024 ranks，可把序列改成 `--meshes=20,40`，或自行选定最粗网格。程序拒绝空进程。该显式黏性算例细网格上可能受 `dt ~ h^2` 的抛物限制，计算步数需从双 CFL 日志判断。

默认输出路径按 `<wall>/<geometry>` 分开；显式 `--output-dir` 时请自行保持各作业目录独立。未添加调度脚本、checkpoint 或绕流案例。

## 6. 误差、日志和输出文件

体内分析沿用已有 NS MMS：把守恒变量 `U_h` 插值到 `2N+3` 阶 LGL 分析网格，再转换为 `(rho,u,v,w,p)` 及温度。几何积分使用分析节点处实际坐标多项式的导数行列式。

各变量

\[
e_{L_2,j}=\sqrt{\frac{1}{|\Omega|}\int_\Omega(V_{h,j}-V_j)^2\,dV},\qquad
e_{\rm combined}=\sqrt{\frac15\sum_{j\in\{\rho,u,v,w,p\}}e_{L_2,j}^2}.
\]

温度作为独立指标，不计入五变量综合误差。L2 是体积归一化的绝对 RMS，没有再除以解幅值；Linf 是分析节点上的最大绝对误差，不称为 RMS。

壁面误差采用两面墙总面积归一化：

\[
e_{q,L_2}=\sqrt{\frac{\int_{\Gamma_w}(q_h-q)^2\,dA}{|\Gamma_w|}},\qquad
e_{\tau,L_2}=\sqrt{\frac{\int_{\Gamma_w}\|t_{v,h}-t_v\|_2^2\,dA}{|\Gamma_w|}}.
\]

壁面积分使用实际 DG 面节点、面权和表面 Jacobian；牵引指标包含全部三个分量。它是应力／梯度误差，不能一律要求与状态同样的 `N+1` 阶，程序不为壁面通量强行指定理论阶。

日志包含：

- degree、MPI ranks、Kx/Ky/Kz、包含五个守恒变量的 DOFs、mesh_size、几何／壁面／黏度／积分设置。
- 普通十进制格式 `time`、steps、wall_time；初始、可选 Progress、最终误差。
- 综合原始变量 RMS L2、最大 Linf、各 `rho/u/v/w/p` 的 L2/Linf、相邻网格观测阶、理论 `N+1`；温度误差及温度观测阶。
- 壁面热流和牵引的 RMS 误差、观测阶；上下壁的数值／解析外向总热量。
- 内部壁面节点最大速度、数值壁面质量通量；密度、压力、温度范围；度量残差、双曲／抛物 dt。
- 质量与总能量的原始变化，五个守恒方程的瞬时数值通量／源项收支残差。

完整分变量 Linf 阶数、壁面 Linf 误差、内部壁温误差、上下壁三分量牵引及解析值、面面积、所有守恒量变化、净边界通量、源项积分、Jacobian 范围和 dt 范围记录在 CSV。

输出文件：

- `ns_wall_mms_3d_mpi_convergence.csv`：每套网格最终一行，便于精度作图。
- `ns_wall_mms_3d_mpi_history.csv`：初始、可选进度和最终记录。仅最终记录计算网格加密阶数，避免不同时间点间误比较。
- `--vtk=true`：`vtk/*_final.pvtu` 及每个 rank 的 appended binary VTU，含密度、三分量速度、压力、温度和时间标记。只存最终快照。

首个网格没有相邻网格可比，观测阶记为 `nan`；误差低于 `1e-13` 时不计算不可靠的阶数。程序不作收敛 PASS/FAIL 判断。

收支残差为

\[
B=\int_\Omega\mathrm{RHS}_h\,dV
+\int_{\partial\Omega}(F_h^*-F_v^*)\cdot n\,dA
-\int_\Omega S_h\,dV.
\]

周期和 MPI 内部面不算物理壁面。牵引与热流取实际数值通量，体积分采用求解器的 LGL 质量权重。`B` 检查离散装配；它不等于时间累计收支。含源项的质量／总能量变化也不能单独作为守恒误差。本次仅提供算例专用诊断，不推进之前跳过的通用载荷／累计收支框架。

## 7. 如何评估后续超算结果

先查看 `rho_min,pressure_min,temperature_min` 是否合理，是否正常抵达统一终止时间。再比较 `N=3` 的五变量及温度误差随加密下降、观测阶是否逐步接近 4；必要时缩小双 CFL 区分时间误差与空间误差。

等温墙同时检查上下壁正的外向热流是否接近 `0.08*pi*kappa`，壁面热流／牵引误差是否下降。绝热墙的数值热流为零是边界约束本身，应结合体内温度精度和非零应力误差的加密趋势判断，不能只凭零热流宣布高阶精度通过。

内部壁面节点速度可因弱施加而非零，应结合加密趋势、壁面质量通量和状态误差检查，不要求每个解节点机器精确等于零。

本机只做 N=2/3、2^3/3^3/4^3/6^3 的短时单元和 smoke，以及原有功能回归；不运行默认生产网格和完整 t=0.2。微型 smoke 中约四阶的结果可能主要体现初始插值，不能替代完整时间演化的收敛研究。

本次实际验证：93 项相关 Release 回归全部通过（包含 11 项新壁面 MMS 测试）；UBSan 下 MPI 关闭的 2 项、MPI 开启的 11 项新增测试全部通过。新测试含解析导数和独立通量散度检查、真实壁面注册、热流符号、曲线体网格、三种 RK、两种体积分、MPI 与单进程一致、CSV/二进制 PVTU 及参数检查。

```sh
ctest --test-dir build_mpi -R '^dgsem_test_navier_stokes_wall_mms' --output-on-failure
```
