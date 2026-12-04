# 三维空气–氦气激波/材料层 NS MPI 验证

本步在已验证的[无源变物性混合层](3d_air_helium_mixing_layer_mpi.md)之后，增加平面入射激波与材料层相互作用的独立入口 `dgsem3d_air_helium_shock_interface_mpi`。它用于隔离检查七变量非守恒离散、HG DG/FV、完整物理输运、阶段正性、MPI 和开放边界的耦合。它是自定义实现验证，不宣称复现某篇实验或文献中的激波–气泡；物理初值无制造源项。

源文件为 `examples/3d/navier_stokes/main_3d_air_helium_shock_interface_mpi.cpp`，可复用的初值、算子组装与收支在同目录 `air_helium_shock_interface_3d.hpp`。本步新增驱动和验证，底层 DG/FV、BR1 和时间推进仍复用已有实现。

## 1. 模型与数值方法

沿用[曾卫刚论文第二章所对应的既定扩展系统](3d_pressure_equilibrium_multicomponent_model.md)：

```text
Q=(rho*u,rho*v,rho*w,rho*E,rho_air,rho_He,theta)
theta_t + u·grad(theta) = 0
Fv_theta = 0
p_theta=I/theta, T=I/(rho_air*cv_air+rho_He*cv_He)
```

不按组分重置 theta，不逐点裁剪组分，也不关闭扩散焓。对 BR1 造成的小幅负组分均值，显式启用[二元组分守恒均值修复](3d_pressure_equilibrium_mean_repair.md)，超出容差则拒绝候选步。p_EOS 与 p_theta 分别保留。模型中 theta 独立输运，物理组分扩散后两种压力可有闭合偏差；它不是本算例的解析误差。

- 默认配套 split DG，HG 的子单元块为压力平衡 HLLC 和一阶 FV；theta 使用同一 alpha 与配套涨落。可切换 standard、Rusanov、full-FV 或纯 DG。
- 应力、Fourier 导热、组分扩散和扩散焓全部用现有 BR1，不乘 HG 的 `1-alpha`。
- 默认 SSPRK3，每阶段重算通量并做七变量正性；可切换 RK4、2N54。失败只对正性异常做全步回退和缩步重试，最终时间用实际接受 dt 推进。
- 仅直接生成本进程笛卡尔拓扑/几何，两个横向周期。法向低端采用固定组分储库的双曲外态和 BR1 Dirichlet 迹，高端双曲及黏性自然外推。

软件组织参考 Trixi 的[双曲/抛物独立算子与配套边界](https://github.com/trixi-framework/Trixi.jl/blob/main/src/semidiscretization/semidiscretization_hyperbolic_parabolic.jl)及[三维抛物梯度/散度](https://github.com/trixi-framework/Trixi.jl/blob/main/src/solvers/dgsem_p4est/dg_3d_parabolic.jl)。七变量压力平衡模型和多组分本构沿用本仓库，不能声称 Trixi 直接提供此物理算例。

本入口采用简单储库/外推边界，不是多组分特征无反射边界。正式比较应关注相互作用区域，并检查波是否到达出口；较长时间的出域/回流需要后续特征边界验证。

## 2. 初值与默认参数

区域 `[0,L]^3`，法向坐标 `s=x/y/z`。`shock-position`、`interface-position`、`interface-width` 均为相对 L 的比例，width 是材料过渡层的半宽：

```text
r=(s/L-interface_position)/interface_width
Y_He = Y_left                           r <= -1
     = Y_left+(Y_right-Y_left)/2*(1+sin(pi*r/2))  -1 < r < 1
     = Y_right                          r >= 1
```

初始材料层静止、常压常温，rho=p/(R_mix*T)，theta 仅在初始化由组分计算。紧支撑 C1 过渡层两侧精确等于输入的质量分数；width=0 是尖锐界面。必须保证激波与材料层初始分离。

不连续面恰好经过单元面时，按单元内部所在侧取初始 DG 迹，并用舍入容差统一平面上的节点分类。这样同一物理平面不会因三线性坐标的 ulp 差异混入两种激波状态，也保留左右单元各自的真实迹。

激波左侧由实际左侧混合物的 gamma、R 和声速构造 Rankine–Hugoniot 状态，组分比例保持不变：

```text
a1=sqrt(gamma1*R_mix1*T1), D=Mach*a1
rho2/rho1=(gamma1+1)*Mach²/((gamma1-1)*Mach²+2)
p2/p1=1+2*gamma1/(gamma1+1)*(Mach²-1)
u2=D*(1-rho1/rho2), T2/T1=(p2/p1)/(rho2/rho1)
```

它规定入射激波两端状态，不是黏性激波内部剖面的精确解，也不是随后多组分相互作用的解析解。

| 参数 | 默认值 |
|---|---|
| N / 法向和两个横向单元数 | 3 / 80、8、8 |
| 方向 / 长度 | x / L=0.01 m |
| 初始未压缩 p / T | 101325 Pa / 300 K |
| 入射 Mach | 1.5，相对于左侧未压缩气体 |
| 激波位置 / 材料层中心 / 半宽 | 0.2 L / 0.5 L / 0.02 L |
| 左/右氦质量分数 | 0.02 / 0.98，显式有限比例的空气富集/氦气富集混合物 |
| 终止时间 | 0.000008 s |
| 输运 | Chapman–Enskog，完整组分扩散和扩散焓 |
| HG | rho*p，alpha_max=1，alpha_min=0.001，MPI 邻居平滑 |
| 双曲/抛物 CFL | 0.08 / 0.1 |
| 日志 | 每 100 步；Initial/Final 始终输出 |
| VTK | 默认关闭；打开时默认只保存最终快照 |

方向 y/z 时，80 个法向单元自动放在对应坐标方向。横向少量单元适合此一维退化验证，程序实际保留完整三维 DGSEM/BR1 和 MPI。512 或 1024 进程均不超过默认 5120 个全局单元；实际并行效率还需测量。无意引入横向扰动，本问题不能验证气泡曲率、斜压涡量或三维界面失稳。

`--problem` 提供以下模式；两项隔离检查的超算命令与判断方法见[隔离检查指南](3d_air_helium_isolation_mpi.md)：

| 模式 | 初值 |
|---|---|
| shock-interface | 入射激波 + 上述空气富集/氦气富集材料层 |
| shock | 纯空气入射激波，无材料层；忽略 y-left/y-right |
| shock-mixture | 全域初始 Y_He=y-left 的单激波，与 shock-interface 入射混合气相同，无材料层 |
| contact | 上述静止材料层，无入射激波 |
| uniform | Y_He=0.5、静止均匀混合气，无入射激波 |

后两种的 Mach/RH 参数不参与初值。`inviscid` 把全部物理输运系数严格置零，用于 Euler 退化对照；`constant` 采用显式 mu/kappa/D；Chapman–Enskog 按状态求值。SI 物性与空气/He 数据沿用[多组分 NS 输运](3d_pressure_equilibrium_navier_stokes_mpi.md)。

## 3. 严格纯组分与守恒均值修复

默认 0.02/0.98 是公开的物理输入，不是阶段内的痕量组分修补。用户仍可设置 `--y-left=0 --y-right=1`，但当前 BR1 组分扩散**不具备纯介质平台的非负性保证**。短时小网格已复现：初始缺席组分为零的单元出现负的组分平均变化率，随后单元均值变负；缩小 dt 不能消除该空间离散问题。

本入口现已默认启用 `--species-mean-repair-tol=0.0000001`，参照二维对小幅欠冲作等量组分转移，并用 MPI 全局补偿保持两组分各自的质量积分。修复自身保持逐节点总密度、动量、总能量及独立 theta，不改变 p_theta；温度按调整后的组分重新计算。随后继续执行七变量节点凸限制。

超阈值或全局补偿容量不足时同步拒绝候选步，修复计划未提交；重试耗尽后非零退出并保持调用方步前状态。设置容差为 0 恢复原有严格拒绝路径，两种情况均有回归覆盖。

该机制是全局守恒的组分重新分配，不是局部保持非负的 BR1 扩散通量。HG 仍只混合双曲部分，不能替代该处理。完整纯空气–纯氦气的生产运行仍需监测累计修复量、法向加密趋势和剖面误差，后续可继续完善局部守恒、保持组分非负的扩散离散/通量限制，并同步处理扩散焓。

## 4. 编译与超算入口

```bash
cmake -S . -B build_mpi -DDGSEM_ENABLE_MPI=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build_mpi --target dgsem3d_air_helium_shock_interface_mpi -j

# 本机 smoke：只有 6x2x2 个 N=2 单元，极短时间
mpiexec -n 4 build_mpi/dgsem3d_air_helium_shock_interface_mpi \
  --degree=2 --normal-elements=6 --transverse-elements=2 \
  --t-end=0.00000002 --log-interval=0 \
  --output-dir=docs/results/3d/navier_stokes/air_he_shock_smoke

# 超算：默认物理参数，80x8x8，保存最终 PVTU 和所有进程 VTU
mpiexec -n 512 build_mpi/dgsem3d_air_helium_shock_interface_mpi \
  --vtk=true --output-dir=docs/results/3d/navier_stokes/air_he_shock_k80

# 法向加密：与前一次结果比较，相同终止时间、物性、横向网格和初值
mpiexec -n 512 build_mpi/dgsem3d_air_helium_shock_interface_mpi \
  --normal-elements=160 --vtk=true \
  --output-dir=docs/results/3d/navier_stokes/air_he_shock_k160
```

仅提供程序参数，不新增调度脚本或 checkpoint。大规模计算交由超算；本机不推进默认生产网格。

完整参数可用 `--help`：

```text
--problem=shock-interface|shock|shock-mixture|contact|uniform --direction=x|y|z
--degree=3 --normal-elements=80 --transverse-elements=8 [--elements=K]
--length=0.01 --pressure=101325 --temperature=300 --mach=1.5
--shock-position=0.2 --interface-position=0.5 --interface-width=0.02
--y-left=0.02 --y-right=0.98
--transport=chapman-enskog|constant|inviscid
--mu=0.0000185 --kappa=0.03 --diffusivity=0.0000714
--mode=hybrid|full-fv|dg --volume-form=split|standard
--surface-flux=hllc|rusanov --fv-flux=hllc|rusanov
--theta-speed=hllc-contact|arithmetic
--alpha-max=1 --alpha-min=0.001 --alpha-smooth=true
--integrator=ssprk3|rk4|ck2n54 --t-end=0.000008
--cfl=0.08 --cfl-parabolic=0.1
--profile-times=0.0000002,0.000001,0.000004 (可选，仅额外剖面 CSV，单位 s，严格在 0 与 t-end 之间)
--retry-attempts=8 --retry-factor=0.5 --minimum-dt=0.00000000000001
--species-mean-repair-tol=0.0000001
--log-interval=100 --max-steps=1000000
--vtk=false --vtk-initial=false --output-dir=...
```

`--elements=K` 统一三个方向，再由显式 normal/transverse 参数覆盖。参数与重复键严格校验；达到 max-steps 而未到终止时间时非零退出，不能把未完成运行当作成功。

## 5. 日志、剖面与收支含义

日志参照已有三维 NS 激波驱动，包含：

- degree、MPI ranks、Kx/Ky/Kz、七变量 DOFs、法向网格尺度、SI 初值/物性/边界/方法与材料组分比例。
- 十进制物理时间、步数，rho/p/T/Y_He/法向速度范围和 theta 下限。
- HG alpha 最大/均值和激活单元比例，正性限制/失败的累计单元阶段数、拒绝次数、双曲/抛物/实际接受 dt 和耗时。
- 均值修复容差、修复/补偿累计单元阶段数、最大绝对/相对均值改变量、累计重分配组分质量；后者不是质量损失，口径见[修复指南](3d_pressure_equilibrium_mean_repair.md)。
- 两组分质量及总能量原始变化，六个守恒分量的瞬时收支；CSV 另存三动量、原始积分、RHS 积分及边界净流出。
- p_EOS-p_theta 的相对闭合差、J_He/Fourier/扩散焓通量最大值、总组分扩散通量和 theta 黏性通量零值检查、横向速度漂移。
- 全域物理加权相对闭合差均值/RMS及极值位置、温度峰值位置/超出初始最高温度的幅度、环境压力偏离和初始组分范围越界量；口径见[隔离检查指南](3d_air_helium_isolation_mpi.md)。

本算例无已知相互作用后解析解，不输出伪造的误差、理论阶或自动收敛合格判断。

开放边界下原始质量/能量变化通常不为零。应检查

```text
rate_balance = integral(RHS_conservative) + boundary_integral(Fhat_advective-Fhat_viscous)
```

它是**当前时刻的半离散收支**，不是时间积分后的累计守恒误差。theta 非守恒，不纳入六分量守恒收支。`relative_rate_balance` 各分量用 `max(|rate|+|net_out|, V*a1/L*Qscale)` 归一化，`Qscale=(rho1*a1,rho1*a1,rho1*a1,rho1*a1²,rho1,rho1)`，避免横向零动量或零初始组分造成除零。限制/失败统计也包括失败尝试，不能理解为去重后的单元数量。

输出目录 `<output-dir>/<problem>/<transport>/<direction>/`：

- `air_helium_shock_interface_3d_mpi_history.csv`：Initial/Progress/Final 和参数、收支、物性范围。
- `shock_interface_initial_profile.csv`、`shock_interface_final_profile.csv`：法向每单元的全部 LGL 节点，横向按物理面积加权平均 24 个原始量/输运量。包括 normal_cell、lgl_node、s、normal_fraction；交界处两行同坐标属于不同 DG 迹，不能用含重复横坐标的普通插值直接重采样。
- `shock_interface_sample_0001_profile.csv` 等：指定 profile-times 时在排序后的目标时刻保存，历史增加唯一时间的 Profile 行及 profile_index；初末输出保留，额外时刻不写 VTU/PVTU。
- `shock_interface_final.pvtu` 和每进程 binary VTU：`vtk=true` 时保存最终快照。额外指定 `vtk-initial=true` 才保存初始快照，需同时 vtk=true。

剖面和 VTK 包括 rho、三速度、p_theta、T、Y_He、theta、分密度、p_EOS、闭合差、mu/kappa/D、组分/Fourier/扩散焓通量、最大扩散率、总能量、alpha、法向速度和法向黏性应力。剖面不对激波做高阶空间插值，因此不会在绘图采样阶段凭空制造负组分；它仍保留真实离散解的振荡和两侧迹。标记 RHS 的扩散通量放在 `+div(Fv)`，其符号与通常物理 Fick 通量相反。

`integral_mixing_width=L*<4Y(1-Y)>_V` 是单层积分混合指标。默认有限组分比例在平台上也有贡献，不应直接解释为阈值意义的界面厚度。

## 6. 验证范围与后续

新增回归验证纯空气及混合物入射 RH、初始层的常 p/T、严格零缺席组分输入、x/y/z 方向、HG/FV 与完整 BR1 的加和、Euler 零输运退化、六分量开放收支、串行/MPI RHS 和三种 RK 阶段一致性。另覆盖关闭均值修复时纯组分 BR1 扩散失败/状态不提交，以及开启后的三种 RK 推进。

输出 smoke 检查 6x2x2、N=2 极小网格推进到 t=0.000008 s 的相互作用后状态、有限性/组分范围/收支、初末 CSV、初末附加二进制 VTU/PVTU、十进制时间、非法参数与未完成退出。其他 smoke 只推进到 t=0.00000002 s，覆盖 1/2/4 进程、不同方向/物性/通量/体积项/RK 和四种隔离模式。极小网格不用于认定激波分辨率或物理网格收敛。

另检查 N=3、80x1x1 的短时推进，以及 N=3 三方向、激波和尖锐材料面与单元面重合时的平面流保持。新增严格纯介质的 1/2/4 进程、N=2/N=3 和尖锐材料面短时 smoke；关闭修复和超阈值/容量不足的失败路径仍保留。上述小网格结果不替代生产网格的完整物理验证。

接入均值修复后的 Release 相关回归 31/31 通过；MPI OFF/ON UBSan 分别 3/3 通过。具体纯组分修复量和验证参数见[均值修复记录](3d_pressure_equilibrium_mean_repair.md)。

完整物理比较仍需超算的法向加密结果：比较反射/透射波位置与幅值、rho/u/p/T/Y/theta 剖面、输运通量、闭合偏差、累计修复量及限制活跃区域。后续可继续完善纯介质扩散的局部非负性、多组分特征开放边界，最后按确定的文献参数建立三维激波–气泡验证。

## 后续开放边界接口

[多组分 NS 特征开放边界及独立 MPI 验证](3d_pressure_equilibrium_open_boundaries.md)现已接通。本文材料层入口继续保留原储库/外推设置；新的配对工厂可供后续激波–球泡驱动选用。
