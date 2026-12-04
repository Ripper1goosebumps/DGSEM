# 三维空气–氦气变物性混合层 MPI

本步增加无制造源项的周期双混合层，用不同 gamma、R、cp 的空气/氦气检验组分扩散、扩散焓、导热、应力和热力学演化的耦合。它是为输运验证构造的初值，不宣称复现某篇实验或某个已发表混合层基准。

程序目标：

- `dgsem3d_air_helium_mixing_layer_mpi`：三维 DGSEM/BR1/MPI，网格加密、参考解误差、剖面、收支和可选 VTK。
- `dgsem3d_air_helium_mixing_reference_1d`：单进程独立 FD4/RK4 数值参考，保存粗细两套完整七变量状态。

主程序在 `examples/3d/navier_stokes/main_3d_air_helium_mixing_layer_mpi.cpp`；物理初值及参考求解器在 `air_helium_mixing_layer_3d.hpp`；两程序的公共命令行在 `air_helium_mixing_options_3d.hpp`。原有 MMS、精确二元扩散和材料接触入口不变。

## 1. 模型与初值

继续采用[既定压力平衡七变量模型](3d_pressure_equilibrium_multicomponent_model.md)：

```text
Q=(rho*u,rho*v,rho*w,rho*E,rho_air,rho_He,theta)
theta_t+u·grad(theta)=0
Fv_theta=0
```

没有制造源项、theta 扩散或 RK 阶段后的 theta 重置。实际 rho=sum(rho_i) 显式进入本构；温度由内部能和组分 cv 求得，压力仍用独立 theta。物理扩散后 p、T 和 p_EOS-p_theta 可以演化；不能将无黏均匀材料接触的常压/常温保持标准照搬到本问题。

立方体 `[0,L]^3` 六面周期。以整数波向量 m 定义

```text
phase = frac(m·x/L)
normal = m/|m|
normal_period = L/|m|
Y_He = Y_low + (Y_high-Y_low)/2 * [1+tanh(cos(2*pi*phase)/(2*pi*width))]
T = T0 * [1+temperature_amplitude*sin(2*pi*phase)]
rho = p0 / [R_mix(Y)*T]
```

仅初始化时令 theta=cv_mix/R_mix，并由 p0、rho_i 构造能量。两个界面位于 phase=1/4、3/4；tanh(cos) 在周期接缝光滑匹配。默认质量分数接近两端组分，但未设置尖锐纯介质跳跃。

`direction=x/y/z` 对应 m 的三个单位坐标向量；`diagonal` 对应 m=(1,1,1)，三个坐标方向均有梯度，且周期严格兼容。对角线模式的法向周期为 L/sqrt(3)，参考网格长度同步改变。相同 L/width 的轴向和对角线模式具有不同的物理法向尺度，不能直接将两者的同一时刻剖面当作完全相同问题比较。

## 2. 默认参数与量纲

| 参数 | 默认值 |
|---|---|
| 多项式阶数、网格 | N=3；10³、20³、40³ |
| 物理域、终止时间 | L=0.001 m；t_end=0.000002 s |
| 初始压力、温度、速度 | 101325 Pa；300 K；(0,0,0) m/s |
| 组分区间、层宽参数 | Y_low=0.02，Y_high=0.98；width=0.04（相对法向周期） |
| 温度相对扰动 | 0；可配置非零值隔离检验导热 |
| gamma、R | (1.4,5/3)；(287,2077) J/(kg K) |
| 物性 | Chapman–Enskog |
| 空间与时间 | 配套 split DG、HLLC、BR1、RK4 |
| 双曲/抛物 CFL | 0.15 / 0.15 |
| 一维参考 | 粗 512、细 1024 个周期点；FD4/RK4；CFL 0.25/0.12 |
| 输出 | 每 500 步日志；初始/最终剖面；最终 VTK 默认关闭 |

物性闭合及 SI 单位沿用[多组分 NS 输运指南](3d_pressure_equilibrium_navier_stokes_mpi.md)。空气作为有效单组分，Lennard–Jones 参数沿用已有二维代码；没有把空气拆成 N2/O2/Ar。物性数据 `(M[g/mol],epsilon/kB[K],sigma[Angstrom],Pr)` 为：

```text
air: (28.97,    78.6, 3.711, 0.71)
He : (4.002602, 10.2, 2.551, 2/3)
```

300 K、101325 Pa 的已有回归值为纯空气 mu≈1.84518e-5 Pa s、纯 He mu≈2.02365e-5 Pa s、二元 D≈7.14051e-5 m²/s；气体常数使用既有舍入值，而非从分子量重新计算。它们是当前选定模型的输入，不能据此声称已经验证任意高温范围的实验物性准确性。

可切换 `transport=constant`，默认 mu=1.85e-5 Pa s、kappa=0.03 W/(m K)、D=7.14e-5 m²/s，仍使用真实不同的 cp/R。相同命令行中显式给出的 mu/kappa/D 只影响常系数模式，Chapman–Enskog 模式会按状态求值。

本步使用光滑纯 DG，未增加激波或 HG 参数。组分扩散、扩散焓同步开启；theta 的黏性通量严格为零。

## 3. 独立一维数值参考

参考状态是法向坐标 s 上的同一七变量系统，保留全局三个动量和 theta：

```text
Q_conservative_t = -D4(F_normal-Fv_normal)
theta_t = -u_normal*D4(theta)
```

`D4 f_i=[8(f_(i+1)-f_(i-1))-(f_(i+2)-f_(i-2))]/(12*ds)`。W 的梯度也由 D4 求得，再投影到三维本构；不是 DGSEM/BR1 的降维复用。参考与主程序共用热力学和输运闭合，因此独立性针对空间离散和 RK 组装，不是另一个完全独立的物性数据库。

采用点值 FD4 和独立经典 RK4，周期守恒通量的离散散度求和抵消；theta 为非守恒对流，未将其改成守恒输运。没有额外滤波或人工扩散。每个阶段检查状态，出现非正值时回退整个参考步并减半 dt，不裁剪组分或覆盖 theta。黏性/声学步长均按参考网格单独估计。

同时计算 Nref 与 2Nref，误差对细参考评估，并输出两参考之间的 RMS 差。**细参考也是数值解，粗细差不是严格误差上界。** 完整验证时应增加参考点数、减小参考 CFL，确认所关注的 DG 误差和阶数对参考分辨率不敏感；参考差宜明显小于 DG 误差。极细 DG 网格下参考误差可能成为平台。

文件 `reference_1d.csv` 保存粗/细两组原始七变量点值、法向坐标、观测量和输运/焓通量。首行包含物理参数、方向、物性、最终时间的严格签名；主程序集体拒绝不匹配或不完整文件。

## 4. 编译与运行

```bash
cmake -S . -B build_mpi -DDGSEM_ENABLE_MPI=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build_mpi --target dgsem3d_air_helium_mixing_layer_mpi \
  dgsem3d_air_helium_mixing_reference_1d -j

# 本机仅 smoke，以下参数已经刻意改成小网格、宽而平滑的层及极短物理时间
mpiexec -n 4 build_mpi/dgsem3d_air_helium_mixing_layer_mpi \
  --meshes=3,6 --t-end=0.000000005 --layer-width=0.15 --y-low=0.2 --y-high=0.8 \
  --reference-points=32 --profile-points=32 --log-interval=0 \
  --output-dir=docs/results/3d/navier_stokes/air_he_smoke

# 在超算上先用一个进程生成参考，避免数百个 MPI 进程等待 rank 0
build_mpi/dgsem3d_air_helium_mixing_reference_1d \
  --transport=chapman-enskog --direction=x --reference-points=512 \
  --output-dir=docs/results/3d/navier_stokes/air_he_reference

# 默认物理参数，N=3，10³/20³/40³；更换平台启动器时保留程序参数
mpiexec -n 512 build_mpi/dgsem3d_air_helium_mixing_layer_mpi \
  --reference-file=docs/results/3d/navier_stokes/air_he_reference/reference_1d.csv \
  --output-dir=docs/results/3d/navier_stokes/air_he_production
```

不提供参考文件时，MPI 主程序在 rank 0 自动计算并广播同一参考对。默认最粗 10³ 不能使用 1024 进程；1024 进程可将 `meshes` 改为 20,40。对角线、变温初值或常系数模式须分别生成匹配参考。

参数列表：

```text
--degree=3 --meshes=10,20,40
--length=0.001 --t-end=0.000002 --direction=x|y|z|diagonal
--pressure=101325 --temperature=300 --temperature-amplitude=0
--velocity=0,0,0 --y-low=0.02 --y-high=0.98 --layer-width=0.04
--transport=chapman-enskog|constant --mu=0.0000185 --kappa=0.03 --diffusivity=0.0000714
--volume-form=split|standard --flux=hllc|rusanov --integrator=rk4|ssprk3|ck2n54
--cfl=0.15 --cfl-parabolic=0.15 --max-steps=1000000 --log-interval=500
--reference-points=512 --reference-cfl=0.25 --reference-cfl-parabolic=0.12
--reference-max-steps=1000000 --reference-file=...
--profile-points=512 --vtk=false --output-dir=...
```

reference-points 是粗参考点数；细参考自动为两倍。读取文件时以文件中的实际分辨率为准。独立参考程序只允许一个进程，公共解析器中的 degree/meshes/VTK 不参与一维计算。显式物理扩散和声学步长均可能限制完整运行成本；本机未执行默认参数完整验证。

## 5. 日志与作图文件

日志沿用现有三维 NS 的参数头、Starting/Initial/Progress/Final，物理时间用十进制。包括：

- degree、MPI ranks、Kx/Ky/Kz、七变量 DOFs、实际网格尺度与 SI 参数。
- 最终 Y_He RMS L2、Linf、观测阶、理论参考 N+1；十个观测量的 RMS L2 和观测阶。无自动收敛 PASS/FAIL。
- 粗细参考差；它与三维误差采用相同体积归一化和分析点。误差在 2N+3 分析网格过积分；不是除以解析解幅值的相对误差。
- rho、p、T、theta 下限，Y 范围，mu/kappa/D 范围，闭合相对偏差。
- 周期无源的两组分质量、总能量相对变化；CSV 同时保留原始积分、绝对变化和三动量。
- J_He、扩散焓的最大绝对值，总组分扩散通量与 theta 黏性通量的零值检查；CSV 另含 Fourier 通量和横向速度漂移。
- 双曲/抛物/接受 dt、步数、限幅/失败/重试次数和耗时。

只在 Final 计算对最终数值参考的误差；Initial/Progress 的误差栏为 NaN，表示该时刻没有执行误差分析。误差太接近舍入量级时对应观测阶也为 NaN，不能据此判断状态存在 NaN。

输出目录是 `<output-dir>/<transport>/<direction>/`：

- `air_helium_mixing_3d_mpi_history.csv`：历史及逐变量误差、Linf、参考差和观测阶。
- `reference_1d.csv`：本次使用的完整数值参考对，方便追溯。
- `mixing_kK_initial_profile.csv`、`mixing_kK_final_profile.csv`：实际三维解在法向直线上的高阶插值，与参考剖面并列。不是将三维解按相位粗分箱平均；每个点由唯一 MPI 单元采样。初始文件的参考列为解析初值。
- `mixing_kK_final.pvtu` 和分进程附加二进制 VTU：仅 `vtk=true` 时保存每层网格的最终时刻，含 20 个密度/速度/压力/温度/组分/物性/扩散焓等字段。

所有标记 RHS 的通量都使用 `+div(Fv)` 符号；物理 Fick 质量通量与 J_rhs 反号。`mixing_measure=<4Y(1-Y)>_V`，`integral_mixing_width=normal_period*mixing_measure/2` 是明确约定的积分宽度，不是 10%–90% 阈值距离；初始组分平台非零，因此初始积分宽度也包含平台贡献。

## 6. 验证与范围

新增回归对独立 FD4/RK4 做有精确解的平移正弦扩散四阶检查；检验周期性、守恒散度抵消、不同 cp 的非零扩散焓、theta 不重置、CSV 七变量往返与错误元数据拒绝。

MPI smoke 覆盖 1/2/4 进程、x/y/z/对角线、常系数/Chapman–Enskog、三个 RK、标准/分裂体积分、HLLC/Rusanov、变温及背景平移。输出回归对比不同 MPI 进程数下的逐点三维剖面，并检查无源收支、参考文件读取、非法参数、未完成退出和 VTU/PVTU。

Release 相关回归 34 项通过（新增 15 项，连同原多组分 NS 核心/MMS/扩散/边界 smoke）；新增部分的 MPI OFF UBSan 2 项、MPI ON UBSan 15 项通过。默认 N=3、10³/20³/40³ 的轴向和倾斜初值另对所有不同相位的代表单元做过积分插值正性检查，不分配或推进完整生产立方体。

本机三维演化只用 3³/6³、t=0.000000005 s 的 smoke，未运行默认生产网格或完整物理时间；这些极粗网格与参考分辨率不用于认定物理混合层的收敛阶。完整参考独立性、网格收敛、层厚变化和输运参数影响需要后续超算结果评估。本步没有加入激波、特征开放边界或 AMR。
