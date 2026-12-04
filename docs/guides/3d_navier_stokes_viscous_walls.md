# 三维 NS：真实无滑移黏性壁面

后续新增：[独立稳态导热 MPI 算例](3d_steady_heat_conduction_mpi.md)、[独立 Couette MPI 算例](3d_couette_mpi.md)、[独立 Poiseuille MPI 算例](3d_poiseuille_mpi.md)、[真实黏性壁面制造解 MPI 算例](3d_navier_stokes_wall_mms_mpi.md)。下文保留壁面功能交付时的测试与范围记录。

## 当前范围

在[第四批曲线 NS](3d_navier_stokes_fourth_batch.md)之上新增两类边界：

- `NoSlipAdiabaticWallNavierStokesBoundary3D`：无滑移、零法向热流。
- `NoSlipIsothermalWallNavierStokesBoundary3D`：无滑移、指定壁温。

二者均支持静止／切向运动壁面、常值或坐标与时间回调，适用于当前单组分理想气体、常黏度、原始梯度变量 `W=(rho,u,v,w,T)` 的 NS 模型；`T=p/rho`，气体常数 R=1。名称、目录和等温通量约定沿用本仓库二维实现。现有 forwarding headers 和 `dgsem3d.hpp` 已自动导出这些类。

支持 Cartesian、旋转仿射和静态共形曲线六面体，以及已有 BR1 MPI 两阶段交换。物理壁面在各 rank 本地计算，不增加壁面专用通信；MPI 面仍走原面交换，不经过壁面回调。

**不支持固定网格上的法向壁面运动**：每次评估检查 `u_wall·n≈0`，超出舍入容差明确报错；不能靠给定法向速度实现活塞或运动边界，这需要 ALE/几何守恒。曲线面上的速度回调必须相对实际离散几何保持切向，不能只对解析曲面法向切向而忽略几何离散误差。无滑移为弱施加的数值迹，不强制把边界 LGL 解节点速度覆盖成壁面速度。

没有新增生产 Couette/Poiseuille/TGV 算例、调度脚本、checkpoint 或输出格式；本批导热和 Couette 只作为极小底层回归。没有改动已有 Euler/制造解算例参数，也未修改此前讨论的 Intel NoOp 初始化警告。

## 数值条件与 Trixi 对应

参考固定版本 `7412b4ecc69250bd50463a4b387fa80b8fb3f0c9` 的 [compressible_navier_stokes_3d.jl](https://github.com/trixi-framework/Trixi.jl/blob/7412b4ecc69250bd50463a4b387fa80b8fb3f0c9/src/equations/compressible_navier_stokes_3d.jl)，尤其 NoSlip+Adiabatic/Isothermal 的 Gradient 和 Divergence 两个阶段。梯度数值迹与散度通量必须分别处理，返回的是**实际数值迹**而非 ghost 状态，不应再与内部值平均一次。

| 条件 | BR1 梯度迹 W* | 单位外法向黏性通量 |
|---|---|---|
| 无滑移绝热 | `(rho_inner,u_wall,v_wall,w_wall,T_inner)` | `(0,tau*n,u_wall·(tau*n))` |
| 无滑移等温 | `(rho_inner,u_wall,v_wall,w_wall,T_wall)` | `(0,tau*n,u_wall·(tau*n)+kappa*grad(T)·n)` |

密度不是壁面 Dirichlet 条件；温度不是压力。应力保留 BR1 内部梯度计算结果，不把剪切力置零。绝热只去掉热通量，不去掉运动壁面的机械功；静止绝热壁面的总黏性能量通量严格为零。等温不意味着绝热，热流由施加壁温后的 BR1 梯度决定。

物理外向热流定义为 `q·n=-kappa*grad(T)·n`；上表采用方程右端的黏性通量，因此其能量分量为 `u_wall·tau*n-q·n`，正值代表向计算域输入能量。后续壁面热流诊断应明确这个符号，不能将两者混称。

绝热实现先投影掉温度梯度的法向分量，再用壁面速度和原速度梯度计算黏性通量，并显式令能量分量等于壁面机械功，以消除热流投影舍入残差。

与 Trixi 固定版本的区别须明确：该版本等温 Divergence 回调直接返回 `flux_inner`；本仓库继续采用二维的约定，在壁面速度／温度下重新评估本构通量，以保证离散壁面能量使用 `u_wall·tau*n`，而不是有限分辨率下尚未满足无滑移的内部速度。并非逐行复制其等温散度公式，也不据此宣称整个方案已具非线性熵稳定性。

边界方法返回**单位法向通量**；BR1 在提升时乘一次表面 Jacobian。输入法向先验证再归一化，不应把 `nJ` 再当单位法向通量尺度使用。检查空回调、非法模型、向量尺寸、非有限数据、非正壁温和非法法向；新策略明确拒绝 scalar/未来不同梯度变量模型，而不是按固定索引误用。

## 如何配套 Euler 与黏性边界

一个真实 NS 壁面需要两部分：

1. Euler 部分：`SlipWallEulerBoundary3D` 提供固定、不穿透的压力壁面通量。切向壁面运动不改变这个不可穿透条件。
2. 黏性部分：本批类提供无滑移与热条件。

只添加其中一部分不构成完整 NS 壁面。现有 `ReflectingWallEulerBoundary3D` 也不能单独当作 NS 无滑移壁面。

```cpp
auto hyperBC = std::make_shared<dgsem::HyperbolicBoundaryRegistry3D>();
auto viscousBC = std::make_shared<dgsem::ParabolicBoundaryRegistry3D>();

hyperBC->registerBoundary("bottom", std::make_shared<dgsem::SlipWallEulerBoundary3D>());
hyperBC->registerBoundary("top", std::make_shared<dgsem::SlipWallEulerBoundary3D>());

// 水平通道：底壁静止绝热，顶壁沿 x 方向运动并保持 T=1。
viscousBC->registerBoundary("bottom",
    std::make_shared<dgsem::NoSlipAdiabaticWallNavierStokesBoundary3D>());
viscousBC->registerBoundary("top",
    std::make_shared<dgsem::NoSlipIsothermalWallNavierStokesBoundary3D>(
        Eigen::Vector3d(0.2, 0.0, 0.0), 1.0));

// 用 hyperBC 构造 DGSpatialOperator3D，再把 viscousBC 传给 BR1。
// MPI 必须保留 StaticLocalMesh3D，而非误用串行 meshPtr 构造函数。
auto br1 = std::make_shared<dgsem::BR1ParabolicOperator3D>(
    reference, localMesh, diffusion, viscousBC);
```

串行 BR1 构造函数把上例 `localMesh` 换成对应的 `shared_ptr<Mesh3D>` 即可。所有物理边界名需注册；MPI 分区面无需注册。简单静止等温壁面也可写 `NoSlipIsothermalWallNavierStokesBoundary3D(T_wall)`。

回调类型如下，每个 RK 阶段按该阶段时间重新评估：

```cpp
dgsem::WallVelocityFunction3D velocity =
    [](const Eigen::Vector3d& x, double t) -> Eigen::Vector3d {
      return {0.2 * std::cos(t), 0.0, 0.0}; // 仅用于法向为 y 的固定平壁
    };
dgsem::WallTemperatureFunction3D temperature =
    [](const Eigen::Vector3d& x, double t) { return 1.0 + 0.02 * std::sin(t); };
auto wall = std::make_shared<dgsem::NoSlipIsothermalWallNavierStokesBoundary3D>(
    velocity, temperature);
```

回调应确定、无通信，同一物理坐标/时间应在不同分区下返回相同结果。不要在回调中调用 MPI collective，因为各 rank 物理面数量不同。普通回调异常由现有 NS MPI 分阶段 guard 集体传播；求解器单步失败保持调用者原状态，不能恢复进程被杀或硬件故障。

## 本机验证

`tests/accuracy/3d/navier_stokes_wall_3d.cpp` 同时用于单进程和四进程回归：

- 独立解析应力公式检验全部三维牵引、热流及机械功；法向反向、归一化和整体旋转不变性。
- 梯度迹不反射、不额外平均；密度外推、等温/绝热温度处理、mu=0 退化及非法输入拒绝。
- N=2/3/4 的直角／旋转通道稳态导热和 Couette。后者包含黏性加热：`T=T_wall+mu*|U_wall|^2/(2*kappa)*y*(1-y)`，`rho=p/T`、压力恒定；不是不满足能量方程的恒温剪切。
- 两类体积分、三个显式 RK、实际 RK 阶段时间回调检查。
- 静止绝热封闭域的质量／总能量平衡，运动绝热与等温壁面的边界机械功／热量收支。
- 具有真正弯曲物理壁面和旋转法向的网格；直接生成 rank-local 几何，MPI 梯度/RHS/三个 RK 与串行参考比较。
- 单 rank 非法壁温回调集体报错、无遗留活动交换、求解器状态回滚。

```sh
cmake --build build_mpi --target \
  dgsem_test_navier_stokes_wall_3d dgsem_test_navier_stokes_wall_mpi_3d -j 4
ctest --test-dir build_mpi \
  -R '^dgsem_test_navier_stokes_wall(_mpi)?_3d$' --output-on-failure
```

本批不引入新的生产算例日志。测试日志只报告测试通过／失败与 rank 数；不是自动物理收敛判据。下一步若新增独立导热、Couette、Poiseuille MPI 算例，再分别明确其温度/速度误差、壁面剪切力、热流和能量收支输出。

2026-10-22 本机验证：Release 相关回归 31 项、MPI-disabled UBSan 串行回归 10 项、MPI-enabled UBSan 回归 17 项全部通过。上述均为小规模测试与短时 smoke，不是超算完整验证，也未进行强扩展测试。没有重复运行此前在本机初始化阶段异常的 ASan，不声称本批通过 ASan 或已在 Intel 编译器上复验。
