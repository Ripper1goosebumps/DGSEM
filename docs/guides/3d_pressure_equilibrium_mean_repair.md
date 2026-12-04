# 三维二元组分守恒均值修复

本步将二维压力平衡 NS 中的二元组分均值修复思路接入 `PressureEquilibriumPositivityHook3D`，用于处理 BR1 组分扩散在纯介质平台上产生的小幅负分密度均值。应力、导热、组分扩散、扩散焓及独立 theta 方程保持原有定义；没有改写 BR1 通量，也没有引入痕量初值。

## 1. 接口与启用范围

```cpp
PressureEquilibriumPositivityHook3D(
    partialDensityFloor, pressureFloor, thetaFloor, densityFloor,
    conservativeBinaryMeanRepairRelativeTolerance);
```

新增的第五个参数默认 0，保留已有调用的严格拒绝行为。正容差只支持两个组分，所有 MPI 进程必须使用同一值；非有限值、负值及非二元系统的误用会被拒绝。

`dgsem3d_air_helium_shock_interface_mpi` 默认启用 `--species-mean-repair-tol=0.0000001`，与二维的起始容差一致；设置 0 可关闭。该入口的默认材料比例仍为 0.02/0.98，其余现有算例未被静默改成启用修复。需要其他 NS 驱动使用时，可通过上述通用 hook 构造参数显式启用。

## 2. 修复顺序及守恒性质

1. 使用三维 LGL 权重与真实几何 Jacobian 计算单元体积及均值：`V_e=sum(w_i*w_j*w_k*J)`。不假设笛卡尔等体积网格，曲线几何同样使用实际 J。
2. 对低于分密度下限的均值，计算把它提升到下限加舍入余量所需的改变量。只有改变量不超过 `tol*max(1,abs(rho_air_bar)+abs(rho_He_bar))` 且另一组分有足够余量时才允许修复；能量、总密度、压力或 theta 的不合法均值不由该机制修补。
3. 将两种分密度作等量反向调整。原始目标改变量先保存在本地计划数组中，不立即修改节点。
4. 按全局氦质量净改变量的符号，从相应组分的正值单元按体积加权容量比例扣回。MPI 只归约标量质量、容量及状态，不汇集全局解；不借回刚修复组分的舍入余量。
5. 全部进程确认阈值、补偿容量及补偿后均值均合法，才提交节点改变量。超阈值或容量不足时同步抛出 `PressureEquilibriumPositivityFailure3D`，修复计划未提交，候选步可由现有 NS solver 缩步重试。
6. 最后执行原有完整七变量节点凸限制。该步骤调整高阶分布，但保持修复后的单元均值。

均值转移本身保持逐节点 `rho_air+rho_He`，不更改三动量、总能量和 theta。因此它保持内部能和 `p_theta=I/theta` 到舍入精度；温度由修复后组分比热重新计算，不强制温度不变，也不重置 theta。后续节点凸限制仍可能调整动量/能量/theta 的高阶分布。

补偿使两组分各自的全局质量积分保持到浮点求和/更新的舍入精度。它属于**全局守恒的非局部组分重新分配**，不是每个单元只经共享面交换组分的局部保守通量限制。局部组分收支含这部分数值转移；全局质量收支则不获得净源项。

该处理不改变 BR1 不具备单调性/非负性保证的事实。不能仅凭开启修复后跑通，就认定纯介质扩散的空间离散已具有非负性证明，也不能不断放大容差来接受大幅欠冲。

## 3. 统计和日志

`PressureEquilibriumPositivityStatistics3D` 增加：

| C++ 字段 | 意义 |
|---|---|
| meanRepairedElements | 因均值低于下限而被修复的累计单元阶段数 |
| meanCompensatedElements | 参与全局补偿的累计单元阶段数 |
| maximumMeanRepair | 最大最终分密度均值改变量绝对值，包含目标与补偿单元 |
| maximumRelativeMeanRepair | 上述改变量除以修复后 `max(1,abs(rho_air_bar)+abs(rho_He_bar))` 的最大值 |
| redistributedSpeciesMass | 每次提交修复的 `0.5*sum(V_e*abs(delta_rho_He_bar))` 的累计值 |

最后一项表示累计重新分配的组分质量，SI 三维算例中单位为 kg；不是全局质量损失。计数按 MPI 求和，幅度按最大值归约。重新分配质量包括随后整个候选步被拒绝之前已经完成的 hook 阶段，口径与原有累计限制次数相同，不能把它当作只统计最终接受轨迹的物理扩散质量。

阈值只约束原始问题均值的提升量，并非把所有全局补偿单元的改变量都截断在同一数值上；实际最大值包含补偿和两相转移的净效应。若修复量显著，应检查空间分辨率、时间步和界面误差。

激波–材料层入口控制台增加 `species_mean_repaired`、`species_mean_compensated`、`species_mean_repair_max`、`species_mean_repair_relative_max`、`species_mass_redistributed`。历史 CSV 增加对应字段及配置值：

```text
species_mean_repair_tol
species_mean_repaired_elements
species_mean_compensated_elements
species_mean_repair_max
species_mean_repair_relative_max
species_mass_redistributed
```

原有十进制时间、rho/p/T/Y/速度、HG、限制/拒绝、输运通量与开放边界收支继续输出。零修复且状态合法时不修改数据。

## 4. 运行与验证范围

```bash
cmake --build build_mpi --target dgsem3d_air_helium_shock_interface_mpi -j

# 极小网格短时 smoke，严格纯组分平台，保留默认有限宽度材料层
mpiexec -n 4 build_mpi/dgsem3d_air_helium_shock_interface_mpi \
  --degree=2 --normal-elements=6 --transverse-elements=2 \
  --y-left=0 --y-right=1 --t-end=0.00000002 --log-interval=0 \
  --species-mean-repair-tol=0.0000001 \
  --output-dir=docs/results/3d/navier_stokes/air_he_repaired_smoke

# 超算生产入口示例：N=3，默认 80x8x8，可选尖锐材料面
mpiexec -n 512 build_mpi/dgsem3d_air_helium_shock_interface_mpi \
  --y-left=0 --y-right=1 --interface-width=0 \
  --species-mean-repair-tol=0.0000001 --vtk=true \
  --output-dir=docs/results/3d/navier_stokes/air_he_pure_shock
```

本机只执行小网格短时测试，不推进默认生产网格；生产参数的全时段稳定性和修复量的网格加密趋势仍需超算验证。

专门回归 `dgsem_test_pressure_equilibrium_mean_repair_3d` 和四进程 `_mpi_3d` 检查笛卡尔/曲线权重、仅远端有补偿容量、两种组分分别欠冲和相反转移、串行/MPI 一致性、全局六守恒量、逐节点总密度与压力/独立 theta、统计归约与清零、关闭修复、超阈值、全局容量不足及 MPI 配置不一致的拒绝。真实 BR1 纯介质回归同时保留关闭时失败/不提交，并验证启用后的 RK4、SSPRK3、2N54 和 MPI/串行推进。

最终 Release 相关回归 31/31 通过（修复、激波/材料层及原有多组分 Euler/NS、混合层），MPI OFF UBSan 3/3、MPI ON UBSan 3/3 通过。6x2x2、N=2、纯组分平台的 1/2/4 进程 smoke 均用 2 个接受步到达 0.00000002 s，拒绝过大的候选步一次；累计修复 36 个单元阶段，最大绝对均值改变量约 7.56890e-8 kg/m³，累计重新分配质量约 4.83466e-14 kg。三种进程数的统计一致到浮点求和精度，质量分数保持在 [0,1]。另有 N=3、10x2x2 及尖锐材料面短时检查；以上结果只验证修复和推进路径，不代替超算的全时段物理验证。
