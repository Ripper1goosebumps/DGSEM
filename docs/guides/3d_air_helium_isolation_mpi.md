# 空气–氦气 NS：材料层与单激波的两项隔离检查

复用入口 `dgsem3d_air_helium_shock_interface_mpi`，用于定位 80×8×8、160×8×8 激波–材料层计算中的压力闭合差、组分过冲和约 4.1 mm 的温度尖峰。不改变七变量方程、theta 方程、BR1 本构或 HG 配方。

## 1. 两项检查的定义

| 模式 | 保留的初始结构 | 要隔离的问题 |
|---|---|---|
| `--problem=contact` | 原来 0.02/0.98 的静止材料层，常压 101325 Pa、常温 300 K，无入射激波 | 未受激波撞击时，扩散、扩散焓及独立 theta 如何产生压力闭合差、温度/速度变化 |
| `--problem=shock-mixture` | 原入射激波，但全域固定初始 Y_He=0.02，无材料层 | 相同混合气中的激波启动、传播、温度尖峰及声学/熵扰动 |

`shock-mixture` 使用 `y-left` 作为全域组分，`y-right` 不参与初值；其 Mach、激波速度及两端 rho/u/p/T/theta 与 `shock-interface` 的入射激波一致。原 `--problem=shock` 仍为纯空气，不可用来声称与本次 2% 氦混合气完全一致。

两项检查均保持法向低端固定储库、高端自然外推、横向周期，使用完整三维 DGSEM/BR1 和 MPI。各输出子目录包含 problem/transport/direction，不会把两个模式的数据混在一起。完整模型没有已知的相互作用后精确解，不输出误差阶或自动物理合格判断。

## 2. 与原计算一致的参数

两项主检查均使用：N=3，160×8×8（另可用 80×8×8 作对照），[0,0.01]^3 m，法向 x，终止时间 0.000008 s，Chapman–Enskog 应力/导热/组分扩散/扩散焓，split DG + HG rho*p + 一阶 FV，HLLC/HLLC，SSPRK3，双曲/抛物 CFL=0.08/0.1，均值修复容差 0.0000001。

材料层仍位于 5 mm、半宽 0.2 mm；单激波仍从 2 mm 出发、Mach=1.5。单激波的速度约 556.575 m/s，8 μs 时按入射 RH 速度估计的波前约 6.453 mm，不应拿原相互作用后约 8.43 mm 的透射激波位置比较。

单激波初始不连续跳跃不是平滑黏性行波的精确剖面。若其温度尖峰/小扰动与相互作用算例早期一致，这支持启动扰动解释，但仍需结合加密与短时剖面判断。

## 3. 超算运行命令

仅提供命令，不新增调度脚本。程序默认仍为原来的 shock-interface/80×8×8；下面显式指定隔离模式和细网格。

```bash
cmake --build build_mpi --target dgsem3d_air_helium_shock_interface_mpi -j

mpiexec -n 512 build_mpi/dgsem3d_air_helium_shock_interface_mpi \
  --problem=contact --degree=3 --normal-elements=160 --transverse-elements=8 \
  --transport=chapman-enskog --t-end=0.000008 \
  --profile-times=0.0000002,0.000001,0.000004,0.0000048,0.0000054,0.000006,0.000007 \
  --vtk=true --output-dir=docs/results/3d/navier_stokes/air_he_isolation_contact_k160

mpiexec -n 512 build_mpi/dgsem3d_air_helium_shock_interface_mpi \
  --problem=shock-mixture --y-left=0.02 --degree=3 --normal-elements=160 --transverse-elements=8 \
  --transport=chapman-enskog --t-end=0.000008 \
  --profile-times=0.0000002,0.000001,0.000004,0.0000048,0.0000054,0.000006,0.000007 \
  --vtk=true --output-dir=docs/results/3d/navier_stokes/air_he_isolation_shock_k160
```

对照粗网格时，只把 `normal-elements` 改成 80，并使用另一个 output-dir。超算使用 yhrun 时替换 MPI 启动命令，程序参数相同。

另建议为每项保留一组零物理输运基线：把 `--transport=chapman-enskog` 换成 `--transport=inviscid`，其余参数保持相同。此时应力、导热、组分扩散和扩散焓一起置零，不能解释成只关闭组分扩散的单因素试验。由于抛物限制解除，实际步长也可能变化；严格排查时间误差时再单独降低 CFL 比较。

inviscid 的 `dt_parabolic=inf` 表示没有黏性步长限制，实际接受的 dt 仍由双曲 CFL 和目标输出时间限制；它不表示状态或物性出现非有限值。

本机仅运行回归和小网格 smoke。未在本机执行上面的完整生产计算。

## 4. 日志与新增诊断

沿用已有三维算例的 Initial/Progress/Final 日志：degree、MPI ranks、网格、DOFs、十进制物理时间、rho/p/T/Y/theta 范围、速度、HG、三类输运通量、六个守恒分量瞬时收支、阶段正性/重试/均值修复、时间步及耗时。

新增下列日志和 CSV 指标（全部全局 MPI 归约）：

| 字段 | 定义与单位 |
|---|---|
| `closure_relative_mean_abs` | 体积平均 `abs((p_EOS-p_theta)/p_theta)` |
| `closure_relative_rms` | `sqrt(volume_average(((p_EOS-p_theta)/p_theta)^2))` |
| `closure_peak_position` | 最大绝对相对闭合差的法向坐标，m |
| `temperature_peak_position` | 全域最高温度的法向坐标，m |
| `temperature_initial_max` | 初始化公式给出的最高温度，K；CSV 和日志头 |
| `temperature_excess_above_initial_max` | `max(0,T_max-temperature_initial_max)`，K |
| `pressure_ambient_deviation_linf` | 全域 `max(abs(p_theta-p_ambient))`，Pa |
| `Y_He_initial_range_violation_linf` | 超出初始组分最小/最大值的最大幅度；单激波中就是偏离常组分的最大幅度 |
| `profile_index` | 指定时刻剖面的编号；其他历史行取 0 |

RMS/均值用 LGL×物理 Jacobian 求积，不是未加权节点平均。极值坐标从实际拥有全局最大值的节点选取，多节点并列时选最小法向坐标。相对量按比例输出，画百分比时乘 100。

温度超出初始最大值、压力偏离环境值都只是诊断，不是精确解误差或通用失败阈值。特别是有激波时，压力偏离环境值本来就应非零；完整输运的材料层也不应预设永远保持常温、静止。闭合差在当前独立 theta/组分扩散模型中可能有非零极限。

## 5. 指定时刻剖面

`--profile-times` 接受逗号分隔的物理时间（s）。程序按时间排序，拒绝重复、非有限值及不严格处于 `(0,t-end)` 的时刻。初始和最终剖面自动保存，不需放进此列表。

每个时刻会缩短当前候选步，使实际接受的时间步恰好到达该时刻，再写一行 `Profile` 历史及：

```text
shock_interface_sample_0001_profile.csv
shock_interface_sample_0002_profile.csv
...
```

文件第一行含实际物理时间，格式与初末剖面一致，保留同一单元面两侧 DG 迹。profile_index 按排序后的时间从 1 开始。重试若缩小了时间步，会继续推进到目标后才输出，不用插值伪造该时刻状态。

额外时刻只保存较小的剖面 CSV，VTK 仍只按原有 `vtk`/`vtk-initial` 保存最终或初末快照。若 Profile 与每步日志时刻重合，只写一行 Profile，避免重复物理时间。未指定 profile-times 时，时间推进及初末输出时机沿用原行为。

旧激波–材料层作图脚本默认绘制碰撞时间线和材料层厚度，不能把这些标注用于无材料层的单激波。隔离检查应直接按下面的量比较剖面/历史；中间剖面格式相同，不要跨单元样条平滑。

## 6. 如何判断来源

### 材料层

比较完整 NS 与 inviscid：

- inviscid 基线应保持常压、静止、组分分布不变（允许舍入误差）。
- 完整 NS 的扩散/扩散焓通量应非零；跟踪闭合差的峰值、RMS、位置及 p/T/u/Y/theta 随时间的变化。
- 如果未撞击的材料层就出现与原算例相似的闭合差，应先研究材料扩散/独立 theta 的耦合，而不是把它全部归因于激波捕捉。
- 若 inviscid 基线已产生明显压力或速度扰动，则先排查双曲压力平衡离散；这不是物理扩散可以解释的结果。

### 相同组分单激波

- 检查 Y_He 是否保持 0.02、组分扩散及扩散焓是否接近舍入量级；当前 Fick 模型没有 Soret 等跨效应。
- 在常组分、常 theta 条件下，p_EOS 与 p_theta 应一致到离散/舍入误差；应力和 Fourier 导热仍启用。
- 比较 0.2、1、4、8 μs 的温度剖面。若早期已出现同样的尖峰，且其位置随流动输运，则支持激波启动扰动来源。
- `x_s0+D*t` 是入射 RH 波速估计；`x_s0+u_post*t` 是启动熵扰动输运的定位线索，不是黏性尖峰位置的精确解。
- 若完整 NS 与 inviscid 都有相似尖峰，先研究激波初始化/双曲捕捉；若仅完整 NS 明显，再检查 BR1 梯度、热流与时间步。两种对照的差异本身不等于已经证明某个算子有错误。

本地回归覆盖匹配混合气 RH、原纯空气模式保留、两模式 NS/Euler 的串行/MPI 单步一致性、物理加权闭合范数、远端极值位置、指定时刻 CSV、时间排序和非法输入。生产网格的最终物理结论由超算结果评估。

## 7. 本次本地验证

- Release/MPI：激波相关回归和 smoke 25/25 通过，包含新增两项检查的 Chapman–Enskog/inviscid 输出检查。
- UBSan/MPI OFF：3/3 通过；UBSan/MPI ON：2/2 通过。
- 新增隔离输出 smoke 仅用 N=3、10×2×2、终止时间 0.00000002 s，保存 0.000000002/0.000000007 s 剖面；不是 160×8×8 的物理验证。
- MPI 单步对照包含 4 进程；输出 smoke 包含 2 进程。原有纯组分、不同方向/通量/RK 与初末 VTK 回归保留。
- 未在本机运行 80×8×8 或 160×8×8 到 8 μs，也尚未据此认定温度尖峰或压力闭合差的来源。
