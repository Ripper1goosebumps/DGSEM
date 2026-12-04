# 球对称多组分 NS 参考与三维球形内爆背景 MPI

这是同心球形内爆–球泡方案的前置验证：先建立独立球对称参考和无气泡三维背景。当前已有完整空气/氦压力平衡 NS 方程及输运参考、三维 DG/FV+BR1 耦合、预演化状态映射与中心反射诊断。含同心球泡已新增[独立入口与参考](3d_concentric_shock_bubble_mpi.md)，不覆盖本背景算例；其完整粗网格计算仍在超算开展，随后推进 AMR。

## 物理依据和工况性质

内爆问题参考 Ponchaut, Hornung, Pullin & Mouton, *On imploding cylindrical and spherical shock waves in a perfect gas*, JFM (2006), [DOI](https://doi.org/10.1017/S0022112006000590)。球对称 NS 几何和原点正则性可参照 Chen, Huang & Zhu, *Global Spherically Symmetric Solutions of the Multidimensional Full Compressible Navier–Stokes Equations with Large Data*, ARMA 248:101 (2024), [式 (1.1)–(1.7)](https://doi.org/10.1007/s00205-024-02018-3)。后者讨论的是单气体；这里的多组分、独立 theta 和输运闭合严格对应本仓库已有三维压力平衡 NS 模型，并未把上述文献当作多组分 theta 模型的依据。

本仓库使用**自行定义的有限 Mach 径向初值问题**，不是复现上述论文的某张图，也不是初始化其相似解。独立径向解属于数值参考，不是解析解。初始 RH 跳跃后方的径向平台会因球坐标散度而演化，不能把球面保持常速或将 Sedov 速度取负当作精确解。

## 方程与离散

径向活动变量是

\[
q=(\rho u_r,E,\rho_{air},\rho_{He},\theta)^T.
\]

这是三维七变量模型的球对称约化，两个独立切向速度为零；角向应力仍被保留。定义

\[
\rho=\rho_{air}+\rho_{He},\quad Y=\rho_{He}/\rho,\quad
p_\theta=(E-\tfrac12\rho u_r^2)/\theta,\quad
T=\frac{E-\tfrac12\rho u_r^2}{\rho c_{v,mix}}.
\]

温度按当前内能和组分热容计算，允许存在已有模型中的热力学闭合偏差。**不从组分覆盖重置独立 theta**。令 `Fv` 采用本仓库的 `+div(Fv)` 符号约定，则四个守恒变量满足

\[
\partial_t q_c+\frac1{r^2}\partial_r[r^2(F_c-F_{v,c})]
=(2(p_\theta-\tau_{tt})/r,0,0,0)^T,
\]

\[
F_c=(\rho u_r^2+p_\theta,(E+p_\theta)u_r,\rho_{air}u_r,\rho_{He}u_r)^T,
\]
\[
F_{v,c}=(\tau_{rr},u_r\tau_{rr}+\kappa T_r+T\sum_i c_{p,i}j_i,j_{air},j_{He})^T,
\]
\[
\tau_{rr}=\frac43\mu(\partial_r u_r-u_r/r),\quad
\tau_{tt}=\tau_{\phi\phi}=-\frac12\tau_{rr},\quad
j_{He}=\rho[(1-Y)D_{He}+YD_{air}]\partial_rY,\quad j_{air}=-j_{He}.
\]

`j_i` 是 Fv 中的组分通量，与物理扩散质量通量的符号相反。独立 theta 满足

\[
\partial_t\theta+u_r\partial_r\theta=0,
\]

没有球坐标守恒密度源项，也没有黏性/扩散通量。实现中使用速度乘以 theta 差值的配对涨落，避免将其误写成 `div(u theta)`，并在常 theta 场中消除乘积相消误差。

参考程序独立实现：球壳 FV、原始变量 MUSCL、HLLC（无效星区回退 HLL）、SSPRK3、双 CFL 与无效状态步长重试。共享现有三维热力学参数和输运物性函数，**不调用 DGSEM RHS、BR1、DG 阶段限制器或 DG RK 装配**。不裁剪负组分、密度或压力。

使用精确球壳体积 `(r_right³-r_left³)/3` 和面面积 `r²`，积分 `2r(p-tau_tt)` 动量源。径向黏性采用 `u/r` 对 `r²` 的差商，热和组分梯度采用标量对 `r²` 的差商，以保留原点正则性。原点面积为零、速度为奇函数，标量为偶函数；`u=a*r` 的偏应力为零。外端为给定初场储库状态，并设在三维外接球之外，正式验收需检查径向域扩大后结果是否稳定，扩大时按比例增加球壳数以保持径向步长。

支持：

- `--transport=chapman-enskog`：默认，复用空气/氦二元 Chapman–Enskog、混合黏度、导热和压力相关扩散。
- `--transport=constant`：常 mu/kappa/D，便于隔离验证。
- `--transport=inviscid`：同方程的无黏对照。
- `--problem=implosion`：默认，在纯空气或**均匀组成混合物**中建立有限 Mach 球形内爆。
- `--problem=uniform`：均匀静止混合物保持检查。
- `--problem=smooth-mixture`：平滑径向组分/温度梯度，用于独立检查导热、扩散和扩散焓。

平滑输运验证初值为 `Y=Y0+A_Y*exp(-(r/L)²)`、`T=T0*(1+A_T*exp(-(r/L)²))`，压力均匀、速度为零。只有这个模式使用两个 amplitude 参数；它是输运验证场，不是下一阶段的球泡构型。

## 默认参数与本批变更

| 参数 | 默认值 |
|---|---|
| 空气 gamma / R | 1.399 / 287.032230405 J/(kg K) |
| 氦 gamma / R | 1.667 / 2077.05786114 J/(kg K) |
| 初始 Y_He | 0，当前背景为纯空气；混合物参考可运行时配置 |
| 未激波 p / T / rho_air | 101300 Pa / 293 K / 1.20451207834 kg/m³ |
| 初始激波半径 / Mach | 0.0762 m / 1.68 |
| 初始激波速度 / 后方 u_r | −576.25841718 / −310.200271073 m/s（纯空气默认） |
| 默认物理输运 | Chapman–Enskog |
| 常系数对照 mu / kappa / D | 0.0000185 Pa s / 0.03 W/(m K) / 0.0000714 m²/s |
| 径向域 / 粗细参考球壳数 | [0, 0.4064] m / 2048、4096 |
| 参考终止时间 / 输出区间数 | 0.0002 s / 400，即0.5 μs间隔 |
| 三维域 / 网格 / 阶数 | [−0.1016,0.1016]³ m / 32³ / N=3 |
| 三维默认参考起始时刻 | min(0.00001,0.1*t_end) s，完整默认为10 μs |
| 固定中心统计半径 | 0.0127 m |
| 参考 CFL h/p | 0.25 / 0.1 |
| 三维 CFL h/p | 0.08 / 0.1 |

与旧版相比，参考默认从无黏改为物理 NS、径向外端从0.3048扩大至0.4064 m、终止时间从60延长至200 μs，以覆盖汇聚和反射。三维默认从参考预演化状态启动；RH 初场仍可用于对照。上述时间窗口以当前初值为准，改变 Mach 或几何尺度后应重新确认。

混合物 RH 条件使用初始质量分数对应的 `gamma_mix=1+R_mix/cv_mix`，而不是固定空气 gamma。theta 初值取热力学值，此后独立演化。

## 三维耦合与时间约定

三维复用 HG DG/FV（rho*p、alpha_max=1、alpha_min=0.001、MPI 平滑）、pressure-equilibrium split DG、一阶 FV 子单元、HLLC、正性及整步重试。物理 NS 时启用完整 BR1，时间步取全局双 CFL 的较小值；`--volume-mode=full-fv` 只切换双曲体积分，物理 NS 仍保留。当前背景不启用组分均值修复。

六面均按节点半径和 **RK 阶段物理时间**查询径向参考，再映射径向速度。特征远场与 BR1 边界配对，沿用现有开放边界实现；它是近似特征边界，非精确无反射边界。无黏模式不构造 BR1。

`--reference-start` 和 `--t-end` 都是**参考文件中的绝对物理时间**。例如从10 μs的参考场开始，算到200 μs，三维实际推进190 μs；history 的 `time` 为绝对时刻，`elapsed_time` 从零开始。初值、边界、误差和 VTK 时间均使用同一物理时钟，不会把预演化后的初场配上零时刻边界。日志中的 Mach 和 R0 明确对应参考 t=0，另列三维启动时刻的参考前沿半径。

`--initialization=rh --reference-start=0` 可重现尖锐 RH 初场对照。默认 `--initialization=reference` 将 rho、u_r、p、Y、theta 全部从同一时刻映射，保留参考独立 theta。原点映射速度为零。

## 构建和超算运行

```bash
cmake -S . -B build_mpi -DDGSEM_ENABLE_MPI=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build_mpi --target dgsem3d_spherical_implosion_reference_1d dgsem3d_spherical_implosion_mpi -j 8
```

先用一个进程计算参考：

```bash
yhrun -n 1 ./build_mpi/dgsem3d_spherical_implosion_reference_1d --transport=chapman-enskog --cells=2048 --intervals=400 --t-end=0.0002 --reference-radius=0.4064 --output-dir=RESULT/reference_ns
```

再运行三维背景。先32³，之后再决定是否运行64³：

```bash
yhrun -n 512 ./build_mpi/dgsem3d_spherical_implosion_mpi --reference=RESULT/reference_ns/reference_1d.csv --reference-start=0.00001 --t-end=0.0002 --degree=3 --meshes=32 --snapshot-intervals=16 --log-interval=50 --vtk=true --output-dir=RESULT/background_ns
```

`--meshes=32,64` 可依次运行两档。改变组分、gamma/R、mu/kappa/D、输运模式和初值时，应在**参考程序**上修改并重新生成文件；三维继承全部物理元数据，避免使用不同 PDE 的参考。做无黏对照时需要单独生成 `--transport=inviscid` 的参考，再运行三维。

无需重新生成提交脚本。每个 MPI 进程直接生成本地网格，无全局三维状态聚集；参考仅在 rank 0 读取，之后广播径向时空表。默认4096×401个五变量状态约66 MB/进程，广播打包时额外需要相近大小的临时缓冲；参考文件还有文本与通量诊断开销。旧 v1 纯空气 Euler 表仍可读取，但会明确作为无黏参考；NS 功能和完整组分/theta 数据需要重新生成 v2 表。

## 输出与评估

参考输出：

- `reference_1d.csv`：v2 完整物理元数据、细网格 rho/u_r/p/T/Y/theta/偏密度、粗网格插值、主压缩前沿及向内/向外前沿代理、闭合偏差。
- `reference_history.csv`：双网格 RMS 差、波半径、两组分和能量的 RK 同步累计通量余额、固定中心球内的平均压力/总能量/内能、中心温度和压力峰值时刻估计。
- `reference_fluxes.csv`：各球壳面的 tau_rr/tau_tt、导热、氦扩散、扩散焓和总黏性能量通量；列名中的 `in_Fv` 明确表示其采用 `+div(Fv)` 符号。物理 Fourier 热流和物理扩散通量分别取相应列的负号。

三维每档写入 `k32/` 等目录：运行参数、history、各快照的26方向 ray CSV和球壳 shell CSV，可选按进程 VTU+PVTU。默认 VTK 关闭；启用后默认保存初始/最终，`--vtk-snapshots=true` 再保存中间。快照保存**实际绝对物理时间**，初始可为10 μs。

日志及 history 包括：degree、MPI ranks、Kx/Ky/Kz、七变量 DOFs、h、时间/步数/双 CFL 步长、拒绝次数、rho/p/T 范围、HG 活跃性、正性/HLLC回退、闭合偏差；另有主前沿和参考半径、26方向跨度、向内/向外前沿、rho/u_r/p/T/Y/theta RMS 误差、切向速度、两组分/能量变化与瞬时开放收支、中心区平均压力和能量、峰值时刻估计。终端物理时间按普通小数显示，没有自动收敛合格判断。

应重点比较：

1. **参考自身网格差**：2048/4096，再按需要4096/8192；必须同时检查输出时间间隔。数值参考的空间和线性时间插值误差应小于要比较的三维误差。
2. **向内传播阶段**：R_s(t)、速度、压力增强，坐标轴/面对角线/体对角线剖面和球面形状。
3. **汇聚与反射阶段**：中心固定半径内平均压力和能量的变化、峰值时刻、反射前沿向外传播。单点最高压力对网格很敏感，不能单凭其大小验收。
4. **收支与闭合**：一维两组分/能量有累计通量余额；三维报告 `∫RHS+∮(F-Fv)·n` 瞬时余额，原始质量/能量变化不等同于守恒误差。theta 不是守恒密度，不要求其全域积分守恒。
5. **方向误差与输运**：切向速度、Y/theta/T剖面、温度极值、热和组分通量，以及加密后差异是否减小。

半径是压力梯度的分辨率相关代理；向内/向外分类另加 RH 速度符号和上游超声速筛选。0 表示未分辨出相应前沿，尤其在球心附近不能把0当作精确聚焦位置。复杂反射波后仍可能存在多个压缩结构，代理不替代剖面检查。速度是相邻报告间的割线斜率，受离散位置和采样量化影响。

三维中心统计采用物理半径内 LGL 节点的 J 加权积分；同时写出 `core_quadrature_volume`、`core_nodes`，参考中心量在**同一批三维积分点**计算以便直接比较。若没有中心积分点，则体积/节点数为0，中心均值0是未分辨标志。粗网格球形截断的积分体积可能偏差明显，需与 `4*pi*core_radius^3/3` 对照。一维 history 另给出球壳体积意义下的中心统计。一维分别记录中心单元压力及固定中心球平均压力的峰值时刻，三维和参考的中心平均压力峰值则按同一批报告时刻记录。峰值时刻只在输出/报告时刻采样，不等于解析聚焦时刻。`dt_parabolic=0` 表示没有有限的黏性步长限制，不表示实际使用零步长。

射线为单单元守恒量分段三线性插值，DG 面用确定正侧迹。球壳标准差包含有限壳厚内的径向变化，不能全部归为角向不对称。误差是有量纲的体积 RMS，不再除以参考幅值；激波整体误差不按 N+1 光滑理论阶判断。

## 本机验证范围

仅执行小规模测试：本构张量与三维对照；球坐标应力曲率项二阶一致性；二次温度/组分剖面的精确球坐标 Laplace 算子；扩散焓符号；常theta与变theta对流；纯空气/混合物收支；64/128球壳的汇聚反射路径；串行/MPI完整NS RHS和RK一致性；预演化时钟、CSV及PVTU。

本机还可用32/64球壳、4³三维网格检查中心压缩/反射的运行路径。这是小网格 smoke，不代表默认32³/64³的生产精度已通过。完整径向参考和三维网格对比放在超算运行，通过后再进入同心球泡。
