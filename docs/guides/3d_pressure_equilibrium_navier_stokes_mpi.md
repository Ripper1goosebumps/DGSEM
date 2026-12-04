# 三维压力平衡多组分 NS：物理输运与 MPI 验证

本步在已有七变量压力平衡 Euler、配套 theta DG/FV 离散之上，接入三维应力、Fourier 导热、组分扩散和扩散焓，复用 BR1、共形曲线几何、MPI 与三个显式 RK。物理模型仍按[曾卫刚论文第二章的模型约定](3d_pressure_equilibrium_multicomponent_model.md)，不另建普通守恒多组分分支。

## 1. 状态、温度和实际密度

双组分守恒状态不变：

```text
Q=(rho*u,rho*v,rho*w,rho*E,rho_air,rho_helium,theta)
rho=rho_air+rho_helium
I=rho*E-0.5*rho*|u|^2
p_theta=I/theta
T=I/(rho_air*cv_air+rho_helium*cv_helium)
```

theta 独立输运，所有黏性通量中的 theta 分量严格为零，不在 RK 阶段后按组分重置它。p_EOS 与 p_theta 可有偏差，诊断保留两者及其差。

新本构 `PressureEquilibriumMulticomponentNavierStokesDiffusion3D` 使用

```text
W=(rho,u,v,w,T,Y_He)              6 个 BR1 变量，压力无关输运
W=(rho,u,v,w,T,Y_He,p_theta)      7 个 BR1 变量，压力相关输运
```

rho 始终携带实际守恒密度，不用 p_theta/(R_mix*T) 重建。rho 与可选 p_theta 的梯度不进入本构通量；其节点和面迹值供物性及 rho*D*grad(Y) 使用。推广到 N 个组分时，只独立携带 Y_1..Y_(N-1)，Y_0=1-sum(Y_i)。本构支持精确缺席组分，不引入人工痕量组分。

二维/三维输运系数共用 `equations/multicomponent_transport.hpp`，原有二维类名、构造参数和 name() 保留。三维头文件在 `equations/3d/multicomponent_transport_3d.hpp`；这次没有修改二维扩散通量中既有的密度重建方式，三维显式携带 rho 的规则独立实现。

## 2. 通量和物性闭合

仍使用 `U_t+div(F)=div(Fv)+S`：

```text
tau = mu*(grad(u)+grad(u)^T-(2/3)*div(u)*Identity)
J_i = rho*(D_i*grad(Y_i)-Y_i*sum_j(D_j*grad(Y_j)))
sum_i J_i = 0
Fv_momentum = tau
Fv_energy = tau*u + kappa*grad(T) + sum_i(cp_i*T*J_i)
Fv_rho_i = J_i
Fv_theta = 0
```

这里 J 的符号与常用物理扩散质量通量相反，因为它放在 RHS 的正散度中。二元同 D 时，两个组分扩散通量精确互为相反数。组分通量与扩散焓一起进入能量方程，不提供静默关闭扩散焓的开关。

提供三类输运：

| 接口 | 用途 |
|---|---|
| `ConstantMulticomponentTransport3D(mu,kappa,D_vector)` | 常系数验证；各系数可为零，便于分别隔离应力、热传导和组分扩散 |
| `ConstantMuPrNoSpeciesDiffusion3D(N,mu,Pr)` | 常 mu/Pr，kappa=mu*cp_mix/Pr，组分扩散严格为零 |
| `BinaryChapmanEnskogTransport3D(species_data)` | 沿用二维 Chapman–Enskog 公式：mu(T,Y)、kappa(T,Y)、二元 D(T,p_theta) |

Chapman–Enskog 输入的 T 是 K、p_theta 是 Pa；分子量为 g/mol，epsilon/k_B 为 K，sigma 为 Angstrom，输出 mu 为 Pa*s、D 为 m²/s。空气/氦气数据沿用已有二维设置 `(28.97,78.6,3.711,0.71)`、`(4.002602,10.2,2.551,2/3)`。300 K、101325 Pa 的回归值为 mu_air≈1.84518e-5、mu_He≈2.02365e-5、D≈7.14051e-5。无量纲验证系数不能直接混用这些 SI 物性公式，新的 uniform 分子物性模式会同时使用有量纲 R=(287,2077)、T=300。

黏性 CFL 取当前三维模型的工程上界，覆盖动量、温度和组分扩散：

```text
max(4*mu/(3*rho), kappa/(rho*cv_mix), species_diffusion_bound)
```

热扩散用 cv，保证单组分退化与原三维 NS 一致。同 D 的二元扩散使用 D；不等 D 的修正通量采用更保守的 2*max(D_i)。它接入既有逆度量平方及 (N+1)^4 步长估计，不是任意强耦合工况的锐利稳定性证明。

## 3. BR1、MPI、边界与阶段处理

- BR1 梯度与黏性散度复用现有三维张量积算子，支持笛卡尔和静态共形曲线六面体。
- 每个 RHS 先交换 6/7 个 W 迹，完成梯度后交换 7 个守恒黏性通量分量；theta 通量保持零。
- 完整 RHS 为配套压力平衡 DG/FV 对流项加完整 BR1 物理输运；HG 不缩放应力、导热、组分扩散或扩散焓。
- RK4、SSPRK3、2N54 每阶段更新全部通量与源项。七变量正性异常在 MPI 中保留类型，NS retry 从步前状态重新计算整个候选步；一般异常不重试。
- 复用自然外推边界，新增 `PressureEquilibriumDirichletParabolicBoundary3D`：梯度阶段由完整解析状态获得实际 W 迹，散度阶段保留内部黏性通量。
- 新增不可渗透、非催化的 `PressureEquilibriumNoSlipWallBoundary3D`：无滑移、等温/绝热、所有组分法向扩散通量为零。能量通量同步去除扩散焓，保留壁面速度做功及相应热流。Euler 部分需搭配压力平衡滑移反射壁面；网格固定，壁速必须切向。

此结构参考 Trixi 的[三维抛物梯度/散度组织](https://github.com/trixi-framework/Trixi.jl/blob/main/src/solvers/dgsem_p4est/dg_3d_parabolic.jl)及[双曲–抛物组合和边界配对](https://github.com/trixi-framework/Trixi.jl/blob/main/src/semidiscretization/semidiscretization_hyperbolic_parabolic.jl)。本仓库独立支持守恒变量数与梯度变量数不同；没有照搬该文件中的变量数量限制，也不声称 Trixi 直接提供本压力平衡七变量物理模型。

## 4. 新的独立 MPI 验证程序

源文件 `examples/3d/navier_stokes/main_3d_pressure_equilibrium_navier_stokes_mpi.cpp`，目标 `dgsem3d_pressure_equilibrium_navier_stokes_mpi`。解析场、源项、误差积分在同目录 `pressure_equilibrium_ns_verification_3d.hpp`。

| `--problem` | 验证内容 | 主误差 |
|---|---|---|
| `mms`（默认） | 不同 gamma/R 的双组分全变量制造解，rho、三速度、T、Y_He 均时空变化；同时检验应力、导热、扩散焓与组分扩散 | rho/u/v/w/p 五个原始变量 RMS L2 的平方均值开方 |
| `diffusion` | 相同 gamma=1.4、R=1 的两个组分标签，周期三维正弦质量分数的平移与精确扩散衰减 | Y_He RMS L2 |
| `uniform` | 均匀混合物的热力学/输运保持；支持常系数、mu-Pr 和 SI 分子物性 | 五变量漂移，不输出收敛阶 |

MMS 中用解析 jets 的一阶/二阶导数构造 `S_conservative=Q_t+div(F)-div(Fv)`，theta 源项单独为 `theta_t+u·grad(theta)`。源项不使用数值差分或离散 BR1 梯度。精确场采用 theta=cv_mix/R_mix；这是解析制造场的定义，不是数值阶段中的 theta 重置。

diffusion 的两个标签热力学相同，用于把组分扩散隔离成已知精确解，不冒称它是空气–氦气的真实分子扩散基准：

```text
rho=T=p=1, velocity=(0.3,-0.2,0.1), theta=2.5
Y_He=0.4+0.1*exp(-12*pi²*D*t)*sin(2*pi*(x+y+z-0.2*t))
```

该模式无源项，扩散焓因两组分 cp 相同而相消；不同 cp 的扩散焓由 MMS 和独立本构回归共同验证。物理组分扩散开启后，不把无扩散材料接触的 p/T 保持要求照搬成任意混合气的解析解。

## 5. 参数与运行

默认 N=3，网格 10³、20³、40³，t_end=0.2，域 [0,1]^3，周期，笛卡尔网格；mu=0.01、kappa=0.02、两组分 D=0.005。默认 RK4、配套 split DG、HLLC 面通量、双 CFL 均为 0.15、七变量正性与默认缩步重试。MMS 的 gamma=(1.4,5/3)，无量纲 R=(1,2077/287)。

可选参数：

```text
--problem=mms|diffusion|uniform
--transport=constant|mu-pr|chapman-enskog
--geometry=cartesian|curvilinear
--boundary=periodic|dirichlet|walls-isothermal|walls-adiabatic
--volume-form=split|standard
--mode=dg|hybrid|full-fv
--flux=hllc|rusanov
--integrator=rk4|ssprk3|ck2n54
--degree=3 --meshes=10,20,40 --t-end=0.2
--mu=0.01 --kappa=0.02 --diffusivity=0.005 --prandtl=0.72
--cfl=0.15 --cfl-parabolic=0.15
--log-interval=0 --max-steps=1000000 --vtk=false --output-dir=...
```

mu-pr 模式的 D=0、kappa=mu*cp_mix/Pr；Chapman–Enskog 模式由状态求物性，仅在本独立驱动的 uniform 模式开放，不使用常系数 MMS 源项冒充变物性制造解。变物性非均匀场的本构、BR1、曲线 MPI 和 RK 已有小规模回归。

walls 模式只允许静止 uniform 验证，六面采用无滑移/零组分通量；解析 Dirichlet 支持 MMS。曲线模式使用已有固定三角函数映射，六个外表面仍平直。

```bash
cmake -S . -B build_mpi -DDGSEM_ENABLE_MPI=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build_mpi --target dgsem3d_pressure_equilibrium_navier_stokes_mpi -j

# 本机仅小网格短时 smoke
mpiexec -n 4 build_mpi/dgsem3d_pressure_equilibrium_navier_stokes_mpi \
  --problem=mms --degree=3 --meshes=3,6 --t-end=0.002 \
  --vtk=true --output-dir=docs/results/3d/navier_stokes/pe_ns_smoke

# 超算制造解参考入口；曲线几何可改为 --geometry=curvilinear
mpiexec -n 512 build_mpi/dgsem3d_pressure_equilibrium_navier_stokes_mpi \
  --problem=mms --degree=3 --meshes=10,20,40 --t-end=0.2 \
  --output-dir=docs/results/3d/navier_stokes/pe_ns_mms

# 精确二元扩散；默认 D=0.005
mpiexec -n 512 build_mpi/dgsem3d_pressure_equilibrium_navier_stokes_mpi \
  --problem=diffusion --degree=3 --meshes=10,20,40 --t-end=0.2 \
  --output-dir=docs/results/3d/navier_stokes/pe_ns_diffusion
```

最粗 10³ 不能使用 1024 进程；1024 进程可改为 meshes=20,40。未增加调度脚本或 checkpoint，未在本机运行默认生产网格。

## 6. 日志、误差和输出

日志参考已有三维 NS 制造解：参数头、Starting degree/Kx/Ky/Kz、Initial/Progress/Final，时间使用十进制。输出：

- degree、MPI ranks、网格、七变量 DOFs、物性/几何/边界/通量/RK、双 CFL。
- 主 RMS L2、观测阶、理论参考阶；DG 为 N+1，full-FV 为 1，HG 激活时还需观察混合对光滑精度的影响。uniform 只检查保持，CSV expected_order=0 表示不做阶数比较。
- 控制台输出 rho/u/v/w/p/T/Y_He/theta/两个分密度的独立 RMS L2 及其观测阶；CSV 同时保留各变量 Linf 和 primitive_rms_l2_error，避免 diffusion 模式的恒定原始变量掩盖组分误差。
- 两组分质量、三动量、总能量及原始变化；MMS 有源、Dirichlet 边界有通量，不能将其原始变化当作守恒失衡。
- rho、p、T、theta 下限，Y 范围，p_EOS-p_theta 最大绝对偏差，实际最大扩散率。
- 双曲/抛物/接受 dt、步数、限幅/失败/拒绝次数和耗时。

误差在 2N+3 阶分析网格上过积分，使用真实坐标多项式导数的 determinant，MPI 先归约平方积分与体积再开方；Linf 是点态最大绝对误差。只输出误差与阶数，不自动判定物理收敛通过/失败。

CSV 路径为 `<output-dir>/<problem>/<geometry>/<boundary>/pressure_equilibrium_ns_3d_mpi_history.csv`。开启 vtk 时，每层网格仅写最终 `pe_ns_kK_final.pvtu` 和分进程附加二进制 VTU，字段含十个观测量、p_EOS、闭合差、mu、kappa、D_He 和最大扩散率。

## 7. 本机验证与后续范围

核心回归覆盖三维应力旋转、扩散/焓符号、二元零总质量扩散、theta 零通量、实际 rho 与独立 theta 的压力偏差、SI 物性数值及单组分退化；独立有限差分 PDE 残差核对解析源项，周期 BR1 验证二元扩散的负耗散及 SBP 关系。

笛卡尔/曲线、多种输运、标准/分裂/HG/FV、MPI/串行 RHS 与三个 RK 一致性、七变量失败重试和缓存复用均做小规模回归。独立程序另覆盖 1/2/4 进程、解析边界、不可渗透热壁面、CSV/VTU/PVTU 和非法参数。

新独立程序的网格加密演化仅为 3³→6³、t=0.002 的 smoke；SI 分子物性均匀流因声速尺度更大，短时检查用 t=1e-6。N=3 制造解的 smoke 综合观测阶约 3.83，二元扩散 Y 观测阶约 3.96；它们不代替完整网格加密验证。

Release 相关回归共 139 项全部通过，包含原有二维多组分、三维 Euler/NS 和新增 MPI 输运验证。新增部分另通过串行 UBSan 2 项、MPI UBSan 18 项检查，未检出未定义行为；没有进行本机完整生产算例。

常系数 MMS 和精确二元扩散已得到用户提供的超算四阶收敛结果。[无源空气–氦气变物性混合层及独立一维数值参考](3d_air_helium_mixing_layer_mpi.md)的用户超算数据已用于比较剖面、误差、闭合偏差及输运通量。之后新增[激波/材料层 NS MPI 隔离验证](3d_air_helium_shock_interface_mpi.md)，支持三方向、方法对照及开放收支。对严格纯介质的小幅负组分均值，现已接入[二元组分守恒均值修复](3d_pressure_equilibrium_mean_repair.md)，该激波入口默认启用，其他已有驱动保留原设置；本机只做小网格 smoke。它是全局守恒补救，不代表 BR1 扩散通量本身已具备局部非负性保证。后续继续验证生产网格的修复量和界面误差，并完善局部非负扩散、特征开放边界及有文献参数的三维激波–氦气泡。当前没有新增完整激波–气泡物理算例、AMR、反应、Soret/Dufour 或变物性解析 MMS。

## 后续已接通：多组分开放边界

[压力平衡多组分 NS 开放边界](3d_pressure_equilibrium_open_boundaries.md)已新增特征入口、静压出口、特征远场和回流，以及配套 BR1 完整阶段状态接口。上文自然外推/Dirichlet 是初始批次范围；新接口不通过温度和组分重建独立 theta。完整球泡和 AMR 仍属于后续阶段。
