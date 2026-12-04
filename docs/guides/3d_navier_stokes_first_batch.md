# 三维 Navier–Stokes：第一批（阶段 1–3）

最新进展：[第三批](3d_navier_stokes_third_batch.md)已补 NS MPI，[第四批](3d_navier_stokes_fourth_batch.md)已补曲线共形六面体；下文是第一批交付记录。

## 范围与状态

后续更新：[第二批](3d_navier_stokes_second_batch.md)已接入串行黏性 CFL、显式推进与短时制造解验证。下文保留第一批交付时的范围说明；NS MPI、曲线网格和真实黏性壁面仍未开放。

本批实现**单组分理想气体、常动力黏度、固定 Cartesian／仿射六面体、串行空间离散**：

1. `CompressibleNavierStokesDiffusion3D`：原始梯度变量、本构关系、物理黏性通量。
2. `ParabolicGradient3D`、`BR1ParabolicOperator3D`：三个方向的 BR1 梯度。
3. 黏性通量散度和 `DGHyperbolicParabolicOperator3D`：与现有 Euler RHS 组合。

尚未提供 NS 时间推进接口、黏性 CFL 估计、NS MPI 面交换、曲线网格支持、无滑移／等温／绝热壁面、完整 NS 收敛性算例。本批没有修改现有 Euler 算例参数，没有新增超算脚本，也没有恢复 checkpoint。MPI-enabled 构建能编译这些类，**不意味着 NS 已实现多进程求解**。

构造 BR1 时检查逐单元度量是否为常量；非仿射网格明确报错。接口使用 `Mesh3D`，从而保留后续几何扩展入口，但当前不能据此宣称已验证一般曲线 NS。带 `mpi_rank_`／`mpi_periodic_rank_` 边界名的分区网格也明确拒绝，不能当作串行物理边界计算。

## 与 Trixi 及本仓库二维结构的对应

参考 Trixi.jl 固定版本 `7412b4ecc69250bd50463a4b387fa80b8fb3f0c9`：

- [compressible_navier_stokes_3d.jl](https://github.com/trixi-framework/Trixi.jl/blob/7412b4ecc69250bd50463a4b387fa80b8fb3f0c9/src/equations/compressible_navier_stokes_3d.jl)：Euler 与黏性扩散分离，五个原始梯度变量、三维应力及热通量。
- [solvers_parabolic.jl](https://github.com/trixi-framework/Trixi.jl/blob/7412b4ecc69250bd50463a4b387fa80b8fb3f0c9/src/solvers/solvers_parabolic.jl)：BR1 梯度迹与黏性通量迹均取算术平均。
- [dg_3d_parabolic.jl](https://github.com/trixi-framework/Trixi.jl/blob/7412b4ecc69250bd50463a4b387fa80b8fb3f0c9/src/solvers/dgsem_p4est/dg_3d_parabolic.jl)：三方向梯度与散度分开计算，采用一维张量积求导。本批采用仿射网格上等价的 strong-form 写法，并未复制其完整曲线网格实现。

类名和目录沿用本仓库二维 `navier_stokes_2d`、`parabolic_gradient_2d`、`parabolic_local_kernels_2d`、`br1_parabolic_operator_2d`、`hyperbolic_parabolic_operator_2d` 的分层习惯。已有二维实现不变；三维没有组装尺寸为 `(N+1)^3 × (N+1)^3` 的稠密微分或提升矩阵。

BR1 本身不等于所有条件下都有最优收敛阶／非线性熵稳定性；本批是空间算子的正确性验证，完整 NS 的精度和稳定性仍需后续算例验证。

## 物理约定

守恒变量为 `U = (rho, rho*u, rho*v, rho*w, rho*E)`。气体常数取 `R=1`，梯度变量为

```
W = (rho, u, v, w, T),    T = p/rho
```

`T` 不是压力。密度梯度保留在统一五分量布局中，但单组分 NS 黏性通量不使用它，不产生质量扩散。

对于常数 `mu >= 0`、`Pr > 0` 和 `gamma > 1`，采用 Stokes 假设：

```
tau_ij = mu * (d_j(v_i) + d_i(v_j) - (2/3)*div(v)*delta_ij)
kappa  = gamma*mu / ((gamma-1)*Pr)
q      = -kappa*grad(T)
```

三个方向的黏性通量为：

```
Fv_x = (0, tau_xx, tau_xy, tau_xz, u*tau_xx+v*tau_xy+w*tau_xz+kappa*T_x)
Fv_y = (0, tau_xy, tau_yy, tau_yz, u*tau_xy+v*tau_yy+w*tau_yz+kappa*T_y)
Fv_z = (0, tau_xz, tau_yz, tau_zz, u*tau_xz+v*tau_yz+w*tau_zz+kappa*T_z)
```

组合方程是 `U_t = -div(F_inviscid) + div(F_viscous) + S`，因此 RHS 中黏性散度为**正号**，能量黏性通量包含 `-q = +kappa*grad(T)`。法向投影对法向量线性，支持单位或带尺度法向。

模型的 `maxDiffusivity(U)` 返回 `mu/rho * max(4/3, gamma/Pr)`，与 Trixi 的三维常黏度扩散系数约定对应。这只是物理系数，不是可直接使用的时间步长；后续仍需加入网格、阶数和时间积分稳定域的影响。

## BR1 空间流程

1. 每个体节点把守恒变量转换为 `W`。
2. 沿三方向应用一维 LGL 微分矩阵，按逆度量变换成物理梯度。
3. 公共面用 `W* = (W_L + W_R)/2`，以各自外法向提升 `W* - W_interior`。
4. 用修正后的物理梯度计算三个方向的物理黏性通量。
5. 构造逆变通量 `Ja^i · Fv`，沿参考方向求导后除以 `J`。
6. 公共面只计算一次主侧尺度法向通量平均值，副侧使用其**严格相反数**；再以正号提升数值通量与内部通量之差。
7. Euler RHS 与黏性 RHS 相加。现有 Euler RHS 已包含源项，本批组合不会重复添加源项。

面节点匹配复用 `MeshComputationCache3D` 的排列映射，支持正定向仿射六面体的八种正方形面排列，包括相邻单元局部参考坐标不同的情形。构造时核查配对坐标与相反尺度法向。

物理边界由 `ParabolicBoundaryCondition3D` 的两个独立回调提供：实际梯度迹 `W*` 和单位外法向黏性通量 `Fv*·n`，**不是 ghost state**。回调收到坐标、法向及时间。默认空 registry 仅适用于无物理面的全周期网格；未注册的物理边界报错。当前只提供显式选用的 `ExtrapolateParabolicBoundary3D`，它不是无滑移或热壁面条件。测试中的解析边界仅用于空间算子验证。

## 最小空间 RHS 用法

```cpp
#include "dgsem3d.hpp"
using namespace dgsem;

OrthonormalLegendre3D reference(3);
auto mesh = std::make_shared<CartesianHexMesh3D>(
    -1, 1, -1, 1, -1, 1, 2, 2, 2, reference,
    CartesianPeriodicFaces3D{true, true, true});
auto equation = std::make_shared<EulerEquation3D>(1.4);
DGSpatialOperator3D euler(reference, mesh, equation,
    std::make_shared<RusanovFlux3D>(),
    std::make_shared<HyperbolicBoundaryRegistry3D>());
auto diffusion = std::make_shared<CompressibleNavierStokesDiffusion3D>(
    *equation, 0.01, 0.72);
auto br1 = std::make_shared<BR1ParabolicOperator3D>(reference, mesh, diffusion);
DGHyperbolicParabolicOperator3D ns(euler, br1);
auto state = euler.sample([&](double, double, double) {
  return equation->primitiveToConservative(1, 0.2, 0, 0, 1);
});
auto rhs = ns.computeRHS(state, 0.0);
```

必须使用同一 `Mesh3D` 对象、相同阶数、守恒变量布局和 `gamma`。可以保留现有 Euler 的 Standard 或 Ranocha flux-differencing 体积分选择。这里仅计算空间 RHS；当前三维时间积分器仍接 Euler 接口，不能直接把这段代码当成已完成的 NS 时间推进／MPI 程序。

## 本机小规模测试

```sh
cmake -S . -B build_mpi -DCMAKE_BUILD_TYPE=Release -DDGSEM_ENABLE_MPI=ON
cmake --build build_mpi --target dgsem_test_navier_stokes_3d dgsem_test_br1_parabolic_operator_3d dgsem_test_hyperbolic_parabolic_operator_3d -j 4
ctest --test-dir build_mpi -R 'dgsem_test_(navier_stokes|br1_parabolic_operator|hyperbolic_parabolic_operator)_3d$' --output-on-failure
```

- `navier_stokes_3d`：六应力分量、热通量及做功、法向缩放、旋转协变、刚体转动零应力、`mu=0`、非法参数和梯度容器。
- `br1_parabolic_operator_3d`：`N=1..4` 的小网格；非等距 Cartesian 上解析多项式梯度／散度、端点提升、八种面排列、周期守恒、零质量扩散、热扩散离散耗散恒等式、常量场，以及不支持配置的明确拒绝。
- `hyperbolic_parabolic_operator_3d`：Standard／Ranocha Euler 组合、分离 RHS 之和、时间依赖源项仅计一次、`mu=0` 精确退化为 Euler、不同网格或 `gamma` 拒绝。

这些测试日志只报告各测试是否通过，不是新的生产算例日志，也没有自动判定 NS 收敛阶。本批未进行大型本机运行。

2026-10-16 本机验证：MPI-enabled Release 构建中新测试和现有二维／三维相关回归合计 21 项通过；MPI-disabled UBSan 构建中三个新增测试通过。ASan/UBSan 联合构建成功，但 ASan 在当前 macOS 的 shadow-memory／malloc 运行库初始化中自旋，调用栈尚未进入测试代码；该项未完成，不能记为 ASan 验证通过。已停止这些卡住的测试进程。

上述后续时间推进工作现已在第二批完成；NS MPI 仍需单独实现梯度变量及黏性通量的两阶段面交换。
