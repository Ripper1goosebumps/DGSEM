# 三维压力平衡多组分 NS 开放边界与 MPI 验证

本阶段为当前七变量空气–氦气压力平衡模型增加配套的入口、出口和特征远场。它不是普通守恒多组分模型的另一条分支，继续采用独立 theta、实际分密度和完整物理输运。接口也支持其他组分数。

## 1. 实现范围

公共入口：`dgsem/pressure_equilibrium_open_boundary_3d.hpp`，也由 `dgsem3d.hpp` 导出。工厂返回 `PressureEquilibriumOpenBoundaryPair3D`，必须用 `registerBoundary(name, hyperbolicRegistry, parabolicRegistry)` 在双曲和 BR1 两部分同时注册。

| 工厂 | 双曲部分 | BR1 部分 |
| --- | --- | --- |
| `makeSupersonicInflowPressureEquilibriumNSBoundary3D` | 完整给定 Q，检查向内法向超声速 | 给定 Q 转成实际梯度迹 |
| `makeSubsonicInflowPressureEquilibriumNSBoundary3D` | 内外声学信息组合，入流材料信息取参考态 | 使用同一个组合后的 Q |
| `makeSupersonicOutflowPressureEquilibriumNSBoundary3D` | 内部外推，检查向外法向超声速 | 内部梯度变量及黏性通量 |
| `makePressureOutflowPressureEquilibriumNSBoundary3D` | 亚声速施加静压；超声速忽略压力；回流使用显式参考态 | 流出自然处理，流入使用组合后的 Q |
| `makeCharacteristicFarfieldPressureEquilibriumNSBoundary3D` | 根据局部法向流动和声学信息组合；材料信息随接触波方向选择 | 同一边界状态或内部外推 |
| `makeDirichletPressureEquilibriumNSBoundary3D` | 完整时空解析 Q，用于制造解及明确指定的边界 | 给定 Q 的实际梯度迹 |

所有参考态回调均返回完整 `Q=(rho*u,rho*v,rho*w,rho*E,rho_air,rho_He,theta)`，签名为 `Eigen::VectorXd(const Eigen::Vector3d&, double)`。常量状态也有重载；压力出口支持时空静压回调。回流参考态应朝内或切向，否则拒绝；没有回流参考态而出现有限回流时明确报错。

这里的特征远场是局部近似边界，不能称为严格无反射边界。强波、斜入射、回流及边界距离仍需在目标算例中检查。

## 2. 独立 theta 的特征关系

当前扩展 PDE 中

```text
I = rho*E - rho*|u|²/2 = p_theta*theta
D(theta)/Dt = 0
D(I)/Dt + (I+p_theta)*div(u) = 0
```

因此，边界声学特征使用

```text
Gamma_theta = 1 + 1/theta
D(p_theta)/Dt + Gamma_theta*p_theta*div(u) = 0
a_theta² = Gamma_theta*p_theta/rho
```

`pressureEquilibriumBoundaryAcousticSpeed3D` 返回这一特征速度。它与现有体内 `equation.soundSpeed()` 的 `sqrt(gamma_mix*p_theta/rho)` 数值波速约定分别保留；在热力学闭合状态二者一致。本阶段没有修改体内 HLLC/Rusanov 的既有波速估计，没有按组分重置 theta，也没有从 `p/(R_mix*T)` 反推实际密度。

亚声速远场匹配两侧各自冻结材料标签的等熵声学关系。对侧 s：

```text
f_s(p) = 2*a_s/(Gamma_s-1) * ((p/p_s)^((Gamma_s-1)/(2*Gamma_s)) - 1)
f_inner(p_b) + f_reference(p_b) + un_reference - un_inner = 0
un_b = un_inner - f_inner(p_b) = un_reference + f_reference(p_b)
```

正压力根用括区间求解。接触速度向内时选择参考态的组分、theta、等熵密度关系和切向速度，向外时选择内部状态。两侧不共用一个 gamma 或一套熵常数。不能形成有限正压力状态的数据明确失败。

静压出口用内部等熵关系重建密度与法向速度，保留内部组分、theta 和切向速度；若内部或重建速度发生有限回流，改用提供的特征参考态。已知回流和超声速流出均不执行无用的静压回调。

## 3. BR1 为什么增加完整状态接口

压力无关输运中的 W 为 `(rho,u,v,w,T,Y_He)`；压力相关输运另携带 p_theta。前者不能唯一恢复独立 theta，后者也没有必要再做逆转换。

因此 `ParabolicBoundaryCondition3D` 增加：

- `boundaryGradientVariablesWithState(diffusion,face,Q,W,time)`；
- `normalViscousFluxWithState(diffusion,face,Q,W,Wx,Wy,Wz,time)`。

串行和 MPI 的 BR1 在物理面传入同一 RK 阶段的完整 Q，Registry 转发给具体边界。旧边界通过默认适配器保留原行为；MPI 内部面仍只交换原来的 W 和黏性通量，不增加完整 Q 通信。

新开放边界检查 Q/W 一致性。若绕过完整状态接口，旧的 W-only 调用明确拒绝，避免无声重置 theta。

BR1 梯度阶段使用实际 W*，不把它再次平均为 ghost state。散度阶段保留由内部 W、内部梯度得到的黏性通量；应力、Fourier 导热、组分扩散与扩散焓配套，theta 黏性通量保持零。

出流可选择：

- `kExtrapolate`：W*=W_inner，保留内部法向黏性通量；
- `kZeroNormalGradient`：仅在出流黏性通量中去除速度、温度和各独立质量分数的法向导数，保留切向导数。交叉剪切可以非零，不等于把全部黏性通量清零。组分通量与扩散焓同时由投影后的梯度重算。

本次纯氦均匀流测试还暴露了体积梯度 `sum(D_ij*W_j)` 的常数行和舍入残差。现改为解析等价的 `sum(D_ij*(W_j-W_i))`，使常数 W 的导数严格为零，避免在 Y=1 的均匀平台制造缺席组分扩散。它不改变非均匀界面 BR1 扩散仍需正性处理的既有结论。

组织方式参考 Trixi 的[三维 NS Dirichlet Gradient/Divergence](https://github.com/trixi-framework/Trixi.jl/blob/main/src/equations/compressible_navier_stokes_3d.jl)和[双曲/抛物分离](https://github.com/trixi-framework/Trixi.jl/blob/main/src/semidiscretization/semidiscretization_hyperbolic_parabolic.jl)。上述 theta 特征关系、完整 Q 适配及多组分开放边界是本仓库的实现，不声称 Trixi 直接提供相同物理模型。

## 4. 独立 MPI 验证入口

```bash
cmake --build build_mpi --target dgsem3d_pressure_equilibrium_open_boundary_mpi -j 4
```

源文件：`examples/3d/navier_stokes/main_3d_pressure_equilibrium_open_boundary_mpi.cpp`。可复用问题、算子组合与诊断：同目录 `pressure_equilibrium_open_problem_3d.hpp`。

| 模式 | 内容 | 默认时间 |
| --- | --- | --- |
| `uniform` | 六面特征远场；可选纯空气、纯氦、混合物和独立 theta 偏差 | 0.2 |
| `mms` | 全变量 NS 制造解；六面时变完整解析边界，非零黏性/导热/扩散/扩散焓及 theta 源项 | 0.2 |
| `pulse` | 混合物中的小幅右行等熵声包；对比特征远场、静压或外推出口 | 估计出域时刻的 1.5 倍 |
| `contact` | 光滑材料脉冲出域；密度、组分和 theta 变化，p/u/T 常数 | 1.8 |

默认 `N=3`、网格列表 `10,20,40`、RK4、split DG、HLLC、双 CFL=0.15。uniform/mms 使用立方体网格；pulse/contact 仅法向按列表加密，横向默认各 4 个单元并周期。可选 x/y/z 法向、笛卡尔或三角函数曲线网格、三种 RK、standard/split、DG/HG/full-FV、HLLC/Rusanov。

常系数默认 mu=0.001、kappa=0.002、D=0.0005；contact 默认 D=0，保留非零应力/导热系数，其解析解的速度和温度梯度为零，便于隔离材料出域。contact 不接受非零 D 冒充精确对流解。完整非零组分扩散由 MMS 验证。

`--transport=mu-pr` 为 mu 固定、kappa=mu*cp_mix/0.72、D=0；`--transport=inviscid` 将全部物理输运系数置零；`--transport=chapman-enskog` 在本验证入口仅支持 uniform（真实 SI 气体常数、T=300 K）。边界本身没有这个 uniform 限制。

`--helium=0..1` 设置 uniform/pulse 的背景质量分数；contact 要求不超过 0.8。`--theta-factor=...` 在初始化构造独立 theta；uniform 的非 1 因子用于证明边界不会重置闭合偏差。MMS 使用其既定解析场。

超算命令示例（无需调度脚本）：

```bash
# 六面混合物远场，1024 ranks 小于最粗网格单元数
yhrun -n 1024 ./build_mpi/dgsem3d_pressure_equilibrium_open_boundary_mpi \
  --problem=uniform --meshes=20,40 --theta-factor=1.03 --t-end=0.2 \
  --output-dir=docs/results/3d/navier_stokes/pe_open/uniform

# 非周期时变解析边界；输出各变量误差及网格加密阶
yhrun -n 512 ./build_mpi/dgsem3d_pressure_equilibrium_open_boundary_mpi \
  --problem=mms --meshes=10,20,40 --geometry=curvilinear --t-end=0.2 \
  --output-dir=docs/results/3d/navier_stokes/pe_open/mms

# 小声包：将 outlet 改为 pressure 并换输出目录，可直接比较
yhrun -n 128 ./build_mpi/dgsem3d_pressure_equilibrium_open_boundary_mpi \
  --problem=pulse --meshes=40,80,160 --transverse-elements=2 \
  --mu=0.00001 --kappa=0.00002 --outlet=farfield \
  --output-dir=docs/results/3d/navier_stokes/pe_open/pulse_farfield

# 材料出域，可换 direction=y/z 检查方向一致性
yhrun -n 128 ./build_mpi/dgsem3d_pressure_equilibrium_open_boundary_mpi \
  --problem=contact --meshes=40,80,160 --transverse-elements=2 \
  --t-end=1.8 --output-dir=docs/results/3d/navier_stokes/pe_open/contact
```

各级网格都需满足 ranks<=总单元数；很少的本地单元通常无法获得良好并行效率。

## 5. 日志、误差与收支

日志参考已有二维/三维驱动，包含：

- 配置：problem、degree、MPI ranks、Kx/Ky/Kz、方程、输运、边界、几何、RK 和空间形式。
- 状态：step、普通十进制 time、rho/p/T/Y 范围、theta 下限（CSV）、闭合偏差、限制次数和耗时。
- 误差：rho/u/v/w/p/T/Y_He/theta/两分密度的体积归一化绝对 RMS L2、点值 Linf（CSV）与观测阶。分析阶数为 2N+3；综合误差为前五个原始变量误差的 RMS。MMS/contact 输出理论 N+1（full-FV 为 1），只报告，不做自动通过/失败判断。
- 收支：六个守恒量的原始积分变化及瞬时 `integral(RHS)+net_out-integral(source)`，net_out 使用求解器实际数值双曲/黏性边界通量，排除 MPI 内部面。theta 不当作守恒量统计。该量验证空间离散接口，**不是跨时间累计收支**。
- 回流：原本背景流向为流出/切向的物理面节点中，当前组合边界态向内的节点数；不将正常入口计为回流。共享边角节点按各边界面分别统计。

pulse 没有精确演化 NS 解，误差和阶数为 nan。声学分解用背景阻抗 `Z0=rho0*a_theta0`：`A±=|dp±Z0*dun|/2`，除以初始压力幅值。每个接受时间步监测全域节点最大值，记录全程和估计声包出域后的最大入射幅值，与日志采样间隔无关。

声学指标含离散、黏性与非线性影响，不能视为纯边界反射系数。比较两个出口必须保持网格、初值、输运和时间相同。

CSV：`<output-dir>/<problem>/<geometry>/<outlet>/pe_ns_open_boundary_3d_mpi_history.csv`。开启 `--vtk=true` 时，每级网格仅保存最终 VTU/PVTU，字段为十个观测量、p_EOS 和闭合差；不输出 checkpoint。

## 6. 验证边界

新增回归覆盖完整 Q/W 区分、独立 theta、零缺席组分、单组分退化、三个组分、法向缩放与旋转、时空回调、亚/超声速分支、回流、法向导数处理及扩散焓。有限差分通量导数独立核对 theta 扩展系统声学特征向量。曲线/笛卡尔非周期网格比较串行与 MPI RHS，覆盖三种 RK、standard/split、DG/HG/full-FV、实际面通量收支、单进程边界异常的全局同步、状态回滚与缓存复用。

输出 smoke 使用 2³/4³ 小网格，声包 12×1×1，材料出域 1×1×12；检查 CSV/PVTU、独立 theta 不被重置、纯介质、参数拒绝和正常终止。本机只运行这些小规模测试，不将其称为完整生产网格精度或强汇聚工况验证。

```bash
ctest --test-dir build_mpi -R '^dgsem_test_pressure_equilibrium_open_' --output-on-failure
```

2026-11-05 本机验证：新增 3 项 Release 测试（单进程、四进程、含两进程驱动的输出/出域 smoke）及 11 项相关既有回归全部通过；新增边界的单进程/四进程两项 UBSan 回归通过。MPI 动态启动需要本地通信套接字，沙箱内禁止套接字时应在允许本机 MPI 通信的环境运行。

同一 12×1×1、N=2、mu=0.00001、kappa=0.00002、D=0.0005 小声包测试到 t=0.75，特征远场的出域后最大归一化入射幅值为约 1.0660e-5，静压出口对照约 0.5990；1×1×12 材料出域测试到 t=1.8 的压力 RMS 约 1.46e-14。曲线均匀流中设置的 3% 初始闭合偏差被保留，原始变量误差在舍入量级。这些只是 smoke 指标，不是生产网格的精度结论。
