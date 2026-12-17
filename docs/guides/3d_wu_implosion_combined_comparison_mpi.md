# Wu 空气–SF6 内爆：中心赋值与拉伸外层组合对照

入口仍为 `dgsem3d_wu_air_sf6_implosion_octant_amr_mpi`。本轮将已有中心赋值和拉伸外层接在同一个算例中，比较反射波、再冲击、固定物理半径内平均压力和中心赋值改变量。组合模式现已默认开启原有界面扰动；显式 `--interface-perturbation=false` 可恢复此前的无扰动对照。**本机只验证小网格程序连接；完整内爆对照在超算运行。**

## 本轮带扰动的粗网格完整演化

先单独运行一组最细等效 **64³** 的算例，而不是一次运行八组：

```sh
mpiexec -n 512 ./build_mpi/dgsem3d_wu_air_sf6_implosion_octant_amr_mpi \
  --comparison=fine-nearest-geometric \
  --interface-perturbation=true \
  --perturbation-amplitude=0.03 --perturbation-wavenumber=32 \
  --t-end=0.0007104 --vtk=true --vtk-initial=true \
  --output-dir=RESULTS/wu_perturbed_64
```

将启动器替换成超算现有的 MPI/yhrun 配置即可；不需要先运行一维参考。先重新编译该 target，以移除旧版组合模式对扰动的禁止。`fine` 只是八组矩阵中的相对名称；64³ 对这项三维演化仍属于粗网格。若先选最细等效 32³，将 case ID 换为 `coarse-nearest-geometric`。这里都不是固定均匀全域网格。

设置保持 N=3、主体 8³ 根网格、64³ 对应 max_level=3、中心赋值开启/Rc=0.005 m、几何递增外层 12 层/1.8 m、无阻尼、特征远场及配套 BR1。默认扰动 a0/R0=0.03、k=32，即 a0=0.003 m，沿用现有 Wu 角向余弦构型及镜像延拓，不是随机扰动，也未改成球谐模式。

初始、0.0000814、0.0002、0.000259、0.00037、0.0005291、0.000629 s 和最终 0.0007104 s 保留稀疏 VTK 快照。日志继续列出 degree/MPI/叶数、密度压力温度范围、组分和闭合偏差、中心赋值收支、波系候选及固定半径平均压力，时间保持十进制。`comparison_plan.csv` 和 `comparison_summary.csv` 现记录扰动开关、幅值与波数；事件文件另记录 `interface_perturbed`、`event_scope`。

外层范围较大，展示气泡时应裁剪到主体区域附近；界面形变看 Y_SF6=0.5 等值面，压力切面主要用于查看波系。

本轮使用独立的新输出目录，避免覆盖此前无扰动结果。粗网格先用于评估主要波系、界面形变与运行成本，不能据此判断 k=32 的晚期小尺度结构已经收敛。

## 固定条件与八组配置

启用 `--comparison=all` 后，程序依次执行八个彼此独立的计算；也可以指定一个 case ID 分别提交。每组重新建立物理对象、网格、AMR 控制器、限制器统计及审计，不读取旧算例数据。

| case ID | 主体最细等效分辨率 | 中心赋值 | 外层宽度分布 |
|---|---|---|---|
| `coarse-none-geometric` | 32³ | 关闭 | 几何递增 |
| `coarse-none-linear` | 32³ | 关闭 | 线性递增 |
| `coarse-nearest-geometric` | 32³ | 开启 | 几何递增 |
| `coarse-nearest-linear` | 32³ | 开启 | 线性递增 |
| `fine-none-geometric` | 64³ | 关闭 | 几何递增 |
| `fine-none-linear` | 64³ | 关闭 | 线性递增 |
| `fine-nearest-geometric` | 64³ | 开启 | 几何递增 |
| `fine-nearest-linear` | 64³ | 开启 | 线性递增 |

这里的 32³/64³ 是 **AMR 最细等效分辨率**，不是全域固定均匀网格：两档主体根网格均为 8³，最大额外层级分别为 2、3。主体长度 0.157 m，最细 h 分别为 0.00490625、0.002453125 m。中心赋值半径均为 0.005 m，中心保护半径均至少 0.02 m，避免把开关差异与中心加密差异混在一起。无赋值时球心仍是流体，三个坐标面仍为镜面对称边界。

共同设置：N=3，空气–SF6 压力平衡七变量 NS，Chapman–Enskog 输运，SSPRK3，PE split DG/HG DG–FV、HLLC 与现有正性处理；R0=0.1 m、Rs0=0.14 m、初始 Mach=1.5、p0=23000 Pa、T0=298 K。界面与激波过渡宽度均为 0.005 m。默认扰动开启，a0/R0=0.03、k=32；显式设为 false 可做原无扰动对照。六个守恒量及独立 theta 的原有定义不变。

三条正坐标方向各有 12 个外层根单元，总长度 1.8 m，外边界在 1.957 m。第一层宽度始终与相邻主体**根单元**相同；两档分辨率具有相同根网格，所以外层初始坐标完全相同。外层可因 2:1 平衡或指标被 AMR 调整，实际叶数、h 和重分区由已有历史记录。

* `geometric`：宽度 Δ_j=h q^(j−1)，由总长度求 q。
* `linear`：宽度 Δ_j=h+(j−1)a，a=2(L_b−Bh)/(B(B−1))。这里“线性”指**单元宽度**线性增长，节点坐标为二次分布。

两者保持起点、总长、层数和首层宽度相同，比较分布造成的差异。没有阻尼源项，远端使用已有特征/Riemann 远场与配套 BR1。这是笛卡尔张量积外层，不是精确球壳，也不声称恢复作者未提供的原始拉伸坐标。

默认终止时间 0.0007104 s。应实际检查是否观察到再冲击；未观察到时输出 nan，不把终止时间当成事件时间。旧的 `--comparison=none` 默认运行方式保留。

## 运行方式

以下保留此前无扰动对照的命令（均显式关闭扰动）。只生成八组参数清单，**不构造计算网格、不推进**：

```sh
./build_mpi/dgsem3d_wu_air_sf6_implosion_octant_amr_mpi \
  --comparison=plan --interface-perturbation=false --output-dir=RESULTS/wu_combined
```

完整八组依次运行（把 MPI 启动方式换成超算要求即可；不是本机运行命令建议）：

```sh
mpiexec -n 512 ./build_mpi/dgsem3d_wu_air_sf6_implosion_octant_amr_mpi \
  --comparison=all --interface-perturbation=false --vtk=false --output-dir=RESULTS/wu_combined
```

单独运行一组，以便分开安排资源：

```sh
mpiexec -n 512 ./build_mpi/dgsem3d_wu_air_sf6_implosion_octant_amr_mpi \
  --comparison=fine-nearest-linear --interface-perturbation=false --vtk=false \
  --output-dir=RESULTS/wu_fine_nearest_linear
```

每次运行写入该输出目录下的 case 子目录。**分别提交时使用不同的 output-dir**，避免 `comparison_plan.csv`、`comparison_summary.csv` 被并发覆盖。all 模式每完成一组就刷新汇总；某组失败时不写该组完成行，之前的完成行和各组诊断保留。重新运行相同目录会覆盖同名文件，不提供续算。

如需 64³/128³：`--comparison-levels=3,4`，并按内存容量提高 `--amr-max-global-leaves`。本轮默认仍为 32³/64³。普通物性、终止时刻、输出、AMR 和诊断参数可覆盖，且同时作用于全部配置。comparison 模式拒绝单独的 `--levels`、`--center-assignment`、`--buffer-distribution`，这三项由 case ID 控制；拒绝开启阻尼或关闭诊断；扰动开关、幅值和波数现在可以正常设置，且在整个矩阵中保持一致。

只验证连接的快速版本：

```sh
mpiexec -n 3 ./build_mpi/dgsem3d_wu_air_sf6_implosion_octant_amr_mpi \
  --comparison=all --interface-perturbation=false --comparison-smoke=true --vtk=false \
  --output-dir=RESULTS/wu_combined_smoke
```

smoke 会明确覆盖为 N=2、主体根网格 2³、最大层级 0/1、外层 3 根单元/0.4 m、t_end=0.000000008 s、诊断间隔 0.000000002 s。它不能检验真实中心反射或再冲击，不得作为物理对照结果。

## 新增诊断与日志

所有球面、球体积分都只是对笛卡尔 DGSEM 解的后处理采样；未向控制方程加入球坐标几何源项，也未改变已有双曲/黏性/非守恒算子。

采样缓存按网格 revision 重建，按稳定叶单元编号确定唯一所有者，并检查每个点的全局覆盖数恰为 1。共享根面、粗细面、棱和角采用正侧迹；只交换固定采样数组，不收集全域解。先在 LGL 节点计算原始变量，再用凸三线性插值采样，避免把跨激波的守恒变量插值再代入 EOS 所产生的额外温度/压力伪峰。它是有意采用的稳健采样重构，不是高阶 L2 误差分析重构。

| 文件 | 内容 |
|---|---|
| `comparison_plan.csv` | 八组配置、最细等效分辨率、半径、外层分布、物性、终止时刻及输出目录 |
| `comparison_summary.csv` | 每个完成算例的事件估计、压力均值/峰值/时刻、全域与主体初始质量能量、中心赋值带符号/绝对/原始绝对改变量和单独的正性改变量 |
| `wave_tracks.csv` | 角向加权平均及 x/y/z/xy/xz/yz/xyz 七条射线的入射、出射压缩波半径代理、界面半径、检测状态及再冲击时间括区间 |
| `wave_candidates.csv` | 所有候选的传播方向、半径、相对压力跳跃、压缩量、簇宽及是否被选中，便于审计误判 |
| `wave_events.csv` | 八个通道的首次撞击括区间、中心门控时刻、首次观测到出射压缩波的时刻、再冲击括区间 |
| `fixed_radius_pressure.csv` | 固定半径 0.01/0.02/0.04 m 内的平均压力、八分球体积、压力积分、积分权重和、截至当前采样的峰值及其时刻 |
| `*_probe_profiles.csv` | 初始/快照/最终的固定半径射线和角向平均 rho/p/T/Y_SF6/u_r，以及压力角向 RMS |
| `center_assignment_audit.csv` | 保留原中心赋值审计：目标节点/单元、供体距离、每次接受的改变量、绝对量与正性处理改变量 |
| `root_axis_coordinates.csv` | 实际根节点坐标与每一层宽度，用于直接核对两种拉伸分布 |

原有体积分历史、旧的 LGL 加权径向分箱、AMR 历史及 VTK 输出仍保留。控制台在原统计基础上增加角向平均通道的入射/出射半径、再冲击估计和最内固定球体的平均压力；时间继续输出十进制数字。所有文件只报告，不作物理正确性或收敛 PASS/FAIL 判断。

诊断默认每 0.000001 s 一次，另在日志/快照/最终输出时观测；时间步会对齐诊断时刻。纳秒 smoke 的时间间隔更短。大规模比较可以先关闭 VTK，**不影响上述 CSV 轨迹与压力诊断**。确需核查空间结构时，开启现有稀疏快照，不必每次诊断写 VTK。

单组旧入口也能显式启用：`--implosion-diagnostics=true`，支持扰动开启或关闭。相关选项：

```text
--diagnostic-interval=0.000001
--probe-radial-points=257 --probe-angular-degree=5
--pressure-quadrature-degree=3 --fixed-pressure-radii=0.01,0.02,0.04
--track-min-radius=0.0075 --track-focus-radius=0.02
--track-pressure-jump=0.005 --track-compression=0.00000001
```

## 扰动开启后的事件含义

径向采样、固定半径压力平均和逐射线跟踪仍然有效，但扰动界面不具有唯一的球形半径。mean 通道的 `event_scope=angular_mean_proxy`，表示角向平均场上的交叉估计；七条射线为 `directional_ray_proxy`，仅表示对应采样方向上的交叉估计。不得将均值通道的时刻解释为整个扰动界面同时发生再冲击，或将七条射线的最早值认作全界面首次撞击。扰动关闭时标记为 `unperturbed_radial_proxy`。局部候选歧义或缺失仍输出 nan，应结合组分等值面及波系剖面分析。

## 事件识别的含义与限制

对相邻径向采样点的压力跳跃分簇，结合负的径向速度差筛选压缩波；压力向外增加标记为向内候选，向外减小标记为向外候选。t=0 的初始高压驱动静止，因此初次允许仅由压力播种入射候选；后续要求压缩量。跟踪用最大局部声速加径向速度限制允许移动范围，连续性与强度共同排序。

只有入射候选进入 r<=0.02 m 后，才允许从中心附近启动出射候选；默认忽略 r<0.0075 m，避免直接把 r=0.005 m 赋值区边缘认作反射波。状态 1=找到单一优势候选，0=缺失，2=两个候选得分接近而无法可靠选择，−1=出射跟踪尚未启用；缺失和歧义输出 nan。中心门控和“首次观测到出射波”均**不是精确反射发生时刻**。

界面代理取最外侧 Y_SF6=0.5 交点。首次撞击由入射波与界面间隙正转负判定，再冲击由出射波与界面间隙负转正判定，输出相邻有效观测时刻以及线性插值得到的估计。没有括住交叉时输出 nan。时间括区间仅表示采样不确定性，不包含波宽、空间离散和候选误判误差；因此必须用候选及径向剖面核对，不能将代理轨迹当成解析激波位置。气泡若变成多层壳，最外 Y=0.5 交点也需人工确认仍是目标界面。

压力均值为 `1/V_octant ∫ p dV`，V_octant=πR³/6；对称扩展为完整球体时均值相同。采用 μ=cos(theta)、phi 的 LGL 角积分和按 probe_dr 分段的径向 LGL 积分，包含 r² 权重。它不是单节点峰压，也不是旧分箱中“节点落在球内”的近似。激波穿过球体时积分仍有有限采样误差，可单独提高角积分阶数、径向点数和积分阶数核查；不能将积分误差全部归于中心处理。压力峰值是**采样到的平均压力峰值**。

## 如何比较

1. 固定网格、固定分布，比 none/nearest：叠加反射波 R(t)、材料界面 R(t)，核对再冲击括区间和三个半径的平均压力曲线。若差异随加密明显缩小，说明中心处理影响在减小；若差异持续，则应作为中心模型敏感性报告。
2. 固定中心开关、固定分布，比 32³/64³：看波轨迹、再冲击时刻和体平均峰压是否稳定，同时对照轴向/对角线差异。两档只能判断趋势，不能声称已做严格网格收敛。
3. 固定主体网格和中心开关，比 geometric/linear：看变化是否在主要分析窗口可辨识，核查远端/接缝影响和外层实际 AMR 分布。
4. 审计赋值量：优先将中心累计带符号质量/能量改变量除以 `main_baseline_mass`/`main_baseline_energy`（初始主体立方体积分，复制前）；全域 `baseline_mass`/`baseline_energy` 也保留，但长外层的巨大体积可能掩盖中心修改的相对影响；同时比较累计绝对改变量，避免正负抵消。`raw_absolute` 是每次投影绝对改变量的原始累计；`absolute` 含 SSPRK3 有效权重。theta 非守恒，仅报告变化，不要求守恒。正性修复单独列出，不计入中心赋值本身。开启中心复制时，先运行已有阶段正性处理以保证供体可用，复制后再处理目标单元；两次正性处理的积分改变量都计入 positivity。关闭中心复制仍保留原来的一次阶段正性处理。
5. 先看固定物理半径平均压力，再看单点峰压；粗网格中心附近高峰很敏感。没有检出再冲击不等于物理上没有，应先排查时间窗口、候选歧义、r/dr 和阈值。

## 本机验证范围

专项回归包含两种分布的长度/首层闭合、球体常压力积分、真正粗细面与重分区后的唯一采样归属、非均匀根网格上的线性原始变量重构、入/出射门控、候选歧义、事件括区间，以及八组无扰动 nanosecond smoke 的输出完整性，以及原生 N=3 扰动初场、配套诊断、开关/幅值/波数清单和初末 VTK 的连接检查。另保留中心赋值、BR1/远端边界和波包穿越外层的既有回归。它们验证实现与数据契约，不替代完整内爆的物理验证。
