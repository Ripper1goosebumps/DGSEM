# 三维原生 AMR 第四批：BR1 黏性粗细面耦合

实际 MPI 交换与迁移的后续进展见[第五批说明](3d_amr_fifth_batch.md)。

本批接通固定叶网格上的单组分 NS 与压力平衡多组分 NS：梯度变量、BR1 梯度、物理黏性通量、
非共形通量散度、真实壁面/开放边界，以及双曲—抛物时间推进。
物理控制方程仍为笛卡尔形式，独立 theta 的定义及输运模型未改变。

网格范围继续采用前三批的完整串行叶分区、2:1 平衡和正 Jacobian 的仿射六面体，包括旋转/剪切映射。
本批尚未实现分布式 AMR 的两次 MPI 迹交换、负载迁移、运行时适应控制器或曲线根单元 AMR。
既有固定网格 MPI 算例保持原入口；新增串行入口不能通过多次启动变成分布式求解器。

## 接口和数据组织

- `AdaptiveBR1ParabolicOperator3D(shared_hyperbolic, diffusion, boundary)` 保持双曲快照的共享所有权，
  与双曲部分使用同一个 reference、叶编号、几何和连接。几何不重复分配，移动 BR1 对象不使内部几何视图失效。
- `computeGradientVariables()` 返回同一叶布局上的 W；`computeGradient()` 返回同样排序的三个物理梯度场。
- `computeParabolicRHS()` 返回 `+div(Fv)`，可通过 `AdaptiveParabolicStatistics3D` 同时得到物理边界 outward Fv 通量积分。
- `AdaptiveHyperbolicParabolicOperator3D` 组合双曲 RHS 与 BR1 RHS，源项仅由双曲部分添加一次。
- RK4、SSPRK3 和定向正性重试新增组合算子重载，共用第三批的阶段算法与限制器，未复制两套 RK 算法。
- `estimateHyperbolicParabolicDt()` 同时计算两项约束后取最小值，避免用零扩散或无穷大步长掩盖错误参数。

扩散模型必须通过 `validateForEquation()`。物理边界若用 registry，所有现有边界名都必须在 BR1 registry 中注册。
组合时拒绝把来自不同双曲快照的算子混在一起。

## 两次 mortar 耦合

第一步，在体节点由真实守恒状态 Q 得到梯度变量 W，复用现有 `computeBR1VolumeGradient3D()`。
在每个粗面象限上插值粗侧 W，与排列对齐的细侧 W 取 BR1 中心迹：

\[
W^*_m=\tfrac12(P_m W_c+W_{f,m}).
\]

细面用自己的外法向对 `W* - W_f` 作梯度提升。
粗面迹为四象限的面积加权反投影：

\[
W^*_c=\sum_{m=0}^{3} R_m W^*_m.
\]

这里没有额外的负号或因子 4；二维张量反投影自身含象限面积权重 1/4。

第二步，在各单元合法的体节点 W 与完整 BR1 梯度上调用已有物性模型，得到三个笛卡尔黏性通量。
将粗侧三个通量分量插值到象限后，与细侧通量取平均，再与细面实际外向缩放法向点乘：

\[
\widehat F_{v,f,m}=\tfrac12\boldsymbol N_{f,m}\cdot
(P_m\boldsymbol F_{v,c}+\boldsymbol F_{v,f,m}).
\]

粗面守恒通量为

\[
\widehat F_{v,c}=-4\sum_m R_m\widehat F_{v,f,m}.
\]

梯度迹和度量通量的这两种回投影不能混用。最终采用正散度符号，与 Euler 通量残差的负散度区分。
本批未增加 BR2、SIP 或人工惩罚系数。

W 的插值迹只用于梯度提升，不在可能超出原变量范围的插值 W 上重新计算物性。
黏性通量始终先在真实体节点计算，再投影和平均；没有对投影温度或组分额外裁剪。

## 多组分和边界

直接复用 `PressureEquilibriumMulticomponentNavierStokesDiffusion3D`，保留黏性应力、导热、
质量修正组分扩散和扩散焓。theta 的黏性通量仍为零；BR1 不根据组分重置 theta。
支持常系数、mu/Pr 无组分扩散及已有 Chapman–Enskog 物性。
需要真实压力的物性会携带额外的 p_theta 梯度变量，仍使用已有模型的定义。

物理面调用 `boundaryGradientVariablesWithState()` 和 `normalViscousFluxWithState()`，
同时传入当前 RK 阶段的真实 Q、W、梯度、坐标、外法向和时间。
这样独立 theta 与组分不闭合时，开放边界也能得到正确的实际状态。

真实等温/绝热壁面直接使用现有类。无滑移速度是 BR1 的实际梯度迹，等温壁面保留热通量，
移动壁面的能量通量保留壁面速度与黏性应力作功。
开放边界通过已有 NS boundary pair 在双曲和 BR1 registry 同名注册。
回归覆盖六面特征远场的两种黏性处理以及纯组分/混合物、非零闭合偏差。

## 独立验证入口

```bash
cmake --build build_3d_release --target dgsem3d_amr_navier_stokes -j 4
./build_3d_release/dgsem3d_amr_navier_stokes \
  --problem=mms --degree=3 --meshes=2,4 --t-end=0.001 \
  --mode=dg --integrator=rk4 --cfl=0.04 --cfl-viscous=0.2 \
  --vtk=1 --output=build_3d_release/amr_ns_mms
```

共用配置：

| 参数 | 默认值/含义 |
|---|---|
| problem | `mms`；可选 `diffusion`、`wall` |
| degree | 3；支持 1–6 |
| meshes | 2,4；表示基础 Kx=Ky=Kz，允许递增的 2 的幂，范围 2–16 |
| 网格 | 单位立方体；每档基础均匀细化后，把低 x/y/z 八分之一区域再细化一级 |
| 实际规模 | K=2：15 叶、6 mortar；K=4：120 叶、24 mortar；推进中网格不变 |
| mode | `dg`；可选 `hybrid`、`fv`，后两者分别为 HG 和全一级子单元 FV |
| 高阶体积项 | 单组分 Euler Ranocha；压力平衡配套 split FD + split theta |
| 面通量 | 单组分 HLLC / 压力平衡配套 HLLC |
| HG | alpha_max=0.5、alpha_min=0.001、跨粗细面一跳平滑 |
| integrator | `rk4`；可选 `ssprk3`，后者使用定向正性重试 |
| 时间 | t_end=0.001；max_steps=100000；本开发入口采用归一化量 |
| CFL | 双曲 0.04，抛物 0.2；使用两者和剩余时间的最小值 |
| vtk | 默认 0；设为 1 时保存每档 `kK/initial.vtu`、`kK/final.vtu` |

令时间积分阶为 r，双曲 CFL 乘以 `K^(-max(0,(N+2-r)/r))`，降低时间误差污染。
抛物步长复用既有三维核，在正交网格上尺度为 `CFL_v/((N+1)^4*nu_eff*sum(1/h_i^2))`。
此处 nu_eff 为已有模型的最大扩散率估计，不是任意畸变网格上的严格谱稳定上界。

### mms：真实不同气体的制造解

复用既有 `pressure_equilibrium_ns_verification_3d.hpp` 的解析源项，未使用离散 BR1 残差反算源项。
模型 gamma=(1.4,5/3)、R=(1,2077/287)，mu=0.01、kappa=0.02、D_i=0.005。
六个原始变量均随空间和时间变化。写成
`a0+A*sin(2*pi*(kx*x+ky*y+kz*z-f*t)+phase)`，参数为：

| 变量 | a0 | A | (kx,ky,kz) | f | phase |
|---|---:|---:|---|---:|---:|
| rho | 2 | .1 | (1,1,1) | .5 | 0 |
| u | .3 | .08 | (1,-1,1) | .7 | 0 |
| v | -.2 | .07 | (1,1,-1) | .9 | .3 |
| w | .1 | .06 | (-1,1,1) | 1.1 | .7 |
| T | 1 | .05 | (2,-1,1) | .8 | .5 |
| Y_He | .3 | .08 | (-1,2,1) | .6 | .2 |

初始解析 theta=cv_mix/R_mix，数值 theta 独立推进；源项包含它的非守恒对流方程所需项。
六面周期。该模式同时激发应力、热传导、组分扩散和扩散焓。

### diffusion：独立组分扩散

为了把输运耦合与热力学差异分开，使用相同热力学标签 gamma_i=1.4、R_i=1，而非真实空气/氦参数。
rho=T=p=1、速度=(.3,-.2,.1)、theta=2.5，

\[
Y_{He}=0.4+0.1e^{-12\pi^2Dt}\sin(2\pi(x+y+z-0.2t)),\quad D=0.005.
\]

无制造源项，六面周期，mu=0.01、kappa=0.02。
这一模式用于检验无源扩散及压力/温度保持；不同气体下的扩散焓由 mms 和回归另外覆盖。

### wall：两壁面稳态导热

单组分 gamma=1.4、R=1、mu=0.01、Pr=0.72。
x/z 周期，y=0/1 为静止无滑移等温壁面，壁温分别 1 和 1.5；双曲部分配套滑移反射。
解析解为 T=1+0.5y、rho=1/T、p=1、速度零，无源项。
HLLC 保持静止接触，避免 Rusanov 对粗细面密度插值差异增加耗散。

这个稳态问题的误差主要反映密度插值与状态保持，不能单独证明非稳态 NS 的整体精度。
回归还用移动壁面的 Couette 二次温度剖面检查黏性作功与热传导抵消。

## 输出和误差解释

参考二维/已有三维收敛算例，屏幕给出配置、`Starting degree ...`，随后每档一行：

- N、MPI ranks=1、Kx/Ky/Kz、实际叶数、mortar 数、含全部守恒状态分量的 DOFs。
- 普通小数 `time`；步数、双曲/抛物允许步长和运行时间。
- `rms_l2_error`：过积分保守状态的组合 RMS，`sqrt(sum_i(integral(error_i^2)/volume)/nvars)`；分析阶 2N+3。
- `max_linf_error`：同一过积分分析点上的各分量最大误差。
- 观测阶数；DG 的目标阶 N+1、全一级 FV 的理论阶 1。HG 在光滑区恢复 DG 时目标为 N+1，粗网格活跃混合可能降低观测阶。
- 质量/能量变化、密度/压力/温度范围、LGL 节点温度误差、alpha_max、阶段受限计数和重试数。
- `parabolic_budget_error=max|integral(rhs_v)-boundary_flux|`；有源模式的质量/能量变化不直接称为守恒误差。

`convergence.csv` 保存同样信息，增加 h_min；首档观测阶留空，不做自动收敛判断。
VTU 继续使用前三批的单元均值写器，含 TimeValue、level、稳定编号及 q*_average；不是高阶流场重构或 PVTU。

## 回归和参考

空间/阶段回归涵盖：六方向多项式梯度与拉普拉斯残差、八种排列和两种粗侧角色、非正交仿射根网格，
周期常量保持和扩散收支、共形 BR1/NS 算子及步长对照，等温/绝热/移动黏性壁面，
常系数、mu/Pr、Chapman–Enskog 多组分输运，组分扩散总密度不变、theta 零黏性通量，
真实 Q 的边界适配、六面特征远场、源项仅加一次、阶段时间、正性重试回滚与错误配置拒绝。

```bash
ctest --test-dir build_3d_release \
  -R 'dgsem_test_(adaptive_br1_parabolic_operator_3d|amr_navier_stokes_output_3d_smoke)' \
  --output-on-failure
```

实现参考本仓库二维 `src/operators/2d/adaptive_br1_parabolic_operator_2d.cpp`，并核对
[Trixi 原生树三维抛物 DGSEM](https://github.com/trixi-framework/Trixi.jl/blob/main/src/solvers/dgsem_tree/dg_3d_parabolic.jl)
的变量转换、梯度迹与黏性散度两阶段组织。
具体物性、压力平衡 theta、扩散焓与边界模型仍复用本仓库已有定义，没有改用普通守恒多组分模型。

本批本机验证结果（仅基础回归和短时 smoke）：

- Release：相关 18/18 项通过，包含前三批 AMR、既有 BR1/NS/压力平衡/壁面/开放边界/激波捕捉及曲线 NS 回归。
- UBSan：新 BR1 回归、NS 输出 smoke 和既有两个 AMR 空间回归，共 4/4 项通过。
- 启用 MPI 的 Release 构建：同样 4/4 项串行测试通过；尚无 AMR 多进程交换测试。
- 独立解析输出的 32 列 CSV 与初/末 VTU，核对实际叶数、变量 DOFs、最终时间和正密度/压力/温度。

N=3、K=2/4、t=0.0002 的短时结果：

| 模式 | K=2 组合 RMS L2 | K=4 组合 RMS L2 | 观测阶 | K=4 黏性收支残差 |
|---|---:|---:|---:|---:|
| 不同气体 mms | 1.225757e-1 | 1.075861e-2 | 3.510110 | 3.47e-18 |
| 独立组分 diffusion | 1.812751e-3 | 1.206925e-4 | 3.908773 | 5.96e-19 |
| 两壁面 wall | 5.238487e-6 | 3.488620e-7 | 3.908422 | 6.93e-17 |

diffusion 的温度节点误差约 2.22e-16；wall 的温度节点误差在本次输出精度下为零。
HG 与全 FV 的 SSPRK3 单档扩散 smoke 也通过，温度节点误差约 4.44e-16。

这些短时结果主要覆盖初始插值与少量演化步骤。
mms 含较高波数，最粗两档尚未给出完整渐近精度结论；wall 的阶数主要来自密度插值。
不能据此把完整 NS 激波–气泡或动态 MPI AMR 精度验证标记为完成。
