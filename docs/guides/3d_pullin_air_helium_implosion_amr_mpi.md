# Pullin 空气–氦气内爆：动态 AMR MPI

独立入口：`dgsem3d_pullin_air_helium_implosion_amr_mpi`。
沿用[原独立 Pullin 算例](3d_pullin_air_helium_implosion_mpi.md)的物理模型、背景和扰动参数，接入原生三维八叉树、动态细化/粗化、2:1 平衡、MPI 迁移和 BR1 重建。旧固定网格入口继续保留。
三维主体仍求解笛卡尔坐标七变量压力平衡多组分 Euler/NS；没有增加球坐标几何源项，没有读取旧内爆结果、一维参考 CSV 或旧背景文件。

## 默认物理与离散参数

| 项目 | 默认设置 |
|---|---|
| 文献构型 | Lombardini, Pullin & Meiron，JFM 748 (2014)，85–112，流场构型及扰动的空气–氦 NS 扩展 |
| 计算域 | 完整笛卡尔立方体 `[-0.0508,0.0508]³ m`，球心为原点，中心是流体而非内壁 |
| 氦泡半径 | `R0=0.0254 m` |
| 初始内爆激波 | `Rs=1.1R0=0.02794 m`，向球心传播 |
| 名义强度 | 纯空气背景在 `Rs=R0` 时 Mach=1.222；实际材料相互作用后的强度另作诊断 |
| 激波前状态 | 101300 Pa、293 K，静止、等压等温的空气/氦混合界面 |
| gamma：空气/氦 | 1.4 / 5/3 |
| 摩尔质量：空气/氦 | 28.967 / 4.003 g/mol |
| 背景 | 默认 `ponchaut`，有限强度特征预计算，每个准备阶段使用有限 Mach 精确 RH；旧 `chisnell` 可选 |
| 背景离散 | 准备区间 2048，径向表区间 512，时间表区间 128；launch Mach=1.005、xi_max=32、CFL=.3 |
| 界面扰动 | 开启；`l0=40`、相对幅度 `.03`、seed=42、`unit-power` 归一化，沿用 `R=R0-a0*abs(f)` |
| 界面厚度 | 质量分数 tanh 参数 `L/R0=.002`，即 L=50.8 μm |
| 初值拟合 | conservative-nodal；独立递归求积 depth=3；未激波单元使用有界摩尔分数拟合 |
| 输运 | 默认 `chapman-enskog`，应力、导热、组分扩散和扩散焓；可选 `inviscid` |
| 外边界 | 六面径向参考态的特征远场 + 配套 BR1，每个 RK 阶段按实际位置和时间求值 |
| 体积分/通量 | 压力平衡 split + HG DG/FV，HLLC 面/FV 通量、一阶 FV 重构；alpha_max=1、alpha_min=.001、MPI 平滑 |
| 时间推进 | SSPRK3、每阶段正性、类型化失败后整步重试；CFL H/V=.08/.1，默认最多 8 次重试、步长减半 |
| 组分均值修复 | 既有全局守恒补偿，容差 `1e-7`；theta 独立输运，不按组分重置 |
| 根网格/N/附加层级 | `8×8×8` / `N=3` / `levels=2`，名义最细等效均匀 `32³` |
| 终止时间 | 40 μs，即 `--t-end=0.00004` |
| 物理输出间隔 | CSV 每 1 μs，VTK/球谐谱每 10 μs；初始、最终另行输出 |
| 角向/径向诊断 | 128×256 角向射线，26 个轴/面对角/体对角方向各 513 个径向点 |

Ponchaut 背景在本次启动时按**完整终止时间**独立生成，rank 0 准备后在内存中广播；初始状态和六面边界共用该背景。
它是纯空气无黏背景，不能当作双组分 NS 的精确参考解。原背景的弱启动、表格和热力学验证范围见旧文档；AMR 接通没有扩大这些物理结论。
Chisnell 模式保留原有强激波形状/弱强度缩放的适用限制，且终止时间必须早于其背景汇聚时间；没有反射背景延拓。

## 网格路径、初始加密与动态适应

- `--mesh-path=dynamic`：默认。初始局部加密后，在成功接受的完整步后按指标调整网格。
- `--mesh-path=fixed`：保持相同初始局部非共形网格，演化中不再适应。
- `--mesh-path=uniform`：所有根单元统一细化到 levels，不执行局部初始化细化和运行时适应。

每增加一级，名义最细单元边长减半；默认 levels=2 等效 32³，3 等效 64³，4 等效 128³。
实际动态叶数取决于指标、缓冲、平衡和演化，不能按最细全域网格直接估计内存或收益。

初始几何打标覆盖扰动界面的保守半径包络、两侧各 6L 的过渡带及激波球面，加一层面邻接缓冲；并与数值指标合并。
每轮只细化，随后在 t=0 重新拟合解析初值。新增可选初始化 sampler 回调，使本算例保留旧 Pullin 的有界摩尔分数拟合：各七分量用相同求积目标，完全未激波单元内的节点保持共同 p/T，激波切割单元采用保正的共同涨落缩放。
`legacy-dual` 仅留在旧固定网格入口，新入口不接受该初始化方式。

初始重采样的积分变化与守恒转移的积分变化分开记录；在最终初场通过阶段正性处理后建立收支基准。
时间推进期间只作守恒转移，禁止重新采样解析 t=0 初场。

运行时使用[激波–气泡组合指标](3d_shock_bubble_amr_initial_mpi.md)：材料、压力、压缩、涡量、HG 取最大值，密度默认仅作诊断；尺度为 .1/.1/.1/.1/.25，密度 .2。
默认一层面邻接缓冲，衰减 .5。eta>.25、eta>1 分别触发中间/最高目标，粗化迟滞 .125/.5，连续两次请求才粗化。
eta 不是 HG 混合系数 alpha。

调度复用[平面球泡 AMR](3d_planar_shock_bubble_amr_mpi.md)：累计当前离散特征运动预算 `dt / min(h_min/(|u|+c))`，默认达到 .5 个单元尺度后适应；`--amr-time-interval` 正值还可指定物理时间上限。
拒绝步不累计时间、运动预算或边界通量；细化/粗化后重建双曲、BR1 及相关缓存，并迁移粗化延迟状态。
默认允许重分区，全局叶预算 1000000、单进程预算 0（不限）；超过预算会明确失败，不静默放弃标记。

仍采用全局显式时间步。AMR 可减少待更新的单元数，最细单元的 CFL、物理扩散或正性重试仍可能限制全局步长；不能预先保证某个加速比。

## 界面和波系诊断

界面使用**实际叶单元的张量积 DG 多项式**求 `Y_He=.5` 的射线根，分段括根/二分，记录最外侧交点。
在 owned 叶祖先组成的稀疏树中遍历射线，不汇集全局叶表，也不对每条射线扫描全部叶单元。拓扑/迁移 revision 变化后，在下一次报告时重建射线段；全局检查每条射线对 `[0,halfWidth]` 的覆盖没有缺失或重复。
轴向及恰落在根面/子面上的射线采用一致的正侧半开归属，包含空进程。

径向剖面对守恒状态作叶内凸三线性插值，再转换原始变量；用于压力/速度梯度波前代理。
空气、氦中的压缩波半径、向外压缩波半径和相邻采样时刻的 Mach 割线均是诊断代理，不是精确的激波追踪。
界面卷曲或多次相交后，最外侧半径及球谐谱不能完整代表三维折叠结构，应同时看真实组分等值面。

默认最细 h=3.175 mm，`l0=40` 名义波长约 3.99 mm，仅 1.26 个最细单元；64³ 对应 2.51 个，128³ 对应 5.03 个。
这组默认值用于粗网格流程/主要形态评估，不能据此认定高频扰动或 50.8 μm 界面厚度已经解析。
初始应重点比较 prescribed、DG、trilinear 三套界面半径，以及改变层级和 projection-depth 后的初始组分质量与界面谱。

## 日志及输出文件

终端和 `run_parameters.txt` 给出物理参数、背景准备、扰动、N、ranks、根网格/层级、CFL、指标/缓冲/迟滞/预算、重试和输出设置。
初始、每 50 个接受步、物理快照及最终报告包含：

- 普通十进制 time、步数、实际叶数、mesh_revision。
- 背景激波半径、材料界面平均半径/RMS。
- rho/p/T 范围、闭合偏差、质量与能量累计收支残差。
- 拒绝步、实际 dt、墙钟耗时；网格变化时追加细化/粗化/迁移统计。

`pullin_air_helium_implosion_amr_3d_mpi_history.csv` 进一步记录：

- 实际 DOFs=`7(N+1)^3*leaves`、h_min/h_max、各层叶数、双曲/黏性/接受 dt 及最小/最大 dt。
- 背景/测量波前代理、材料界面均值/RMS/极值/有效射线和权重。
- 20 个原 Pullin 派生量的节点范围、闭合偏差 RMS、alpha 体积均值、活跃叶比例、氦质心、`∫X_He dV`、R0/4 核心平均压力/积分体积和最高温位置。
- 六个守恒分量各自的积分、变化、瞬时变化率/净流出/收支，以及按**实际接受的 SSPRK3 阶段权重**累计的边界收支误差。
- AMR 事件/细化/粗化/平衡/迁移、转移积分变化、正性/组分修复、HLLC 回退及各部分耗时。计数可包含拒绝尝试或诊断访问，不是唯一物理事件计数。

没有有效核心节点、波前或界面射线时，相关 history 单元格留空；初场/界面专用 CSV 沿用旧输出的 NaN/valid 标志约定。
theta 不属于六个物理守恒预算；`amr_history.csv` 仍记录全部七分量转移积分差，以核对转移本身。

| 文件 | 内容 |
|---|---|
| `initial_amr_history.csv` | 逐轮初始细化、独立重采样、均值残差和氦质量 |
| `amr_history.csv` | 每次事件的实际操作、eta、运动预算、转移限制和七分量积分差 |
| `initialization_audit.csv` | 未激波单元 p/T/闭合差、节点摩尔分数修正、初值求积/节点积分、几何误差 |
| `initial_interface_audit.csv` | prescribed / DG / trilinear 的逐方向半径与有效标志 |
| `initial_interface_surface.csv` / `initial_spherical_harmonics.csv` | 理论扰动几何和原始球谐系数，沿用旧构型 |
| `initial_ponchaut_background.csv` 等 | 本次新生成背景的剖面、轨迹与热力学范围 |
| `pullin_initial` / `pullin_sample_0001` / `pullin_final` | 同名 `_interface.csv`、`_rays.csv`；在 VTK 时隙另外写 `_spectrum.csv` |
| 同名 `.pvtu` + rank `.vtu` | 实际节点场；是否写出由 VTK 开关及物理时隙控制 |
| `pullin.pvd` / `pullin_samples.csv` | 已成功写出的时间序列和文件清单、revision、叶数 |
| `timing_summary.csv` | 最终输出完成后的初始化/推进/AMR/输出/总耗时，取各进程最大值 |

history 中 output_wall_time 在当前报告开始时采样；最终准确的输出耗时查看 timing_summary。不同耗时列的进程最大值不必来自同一进程，不要求严格相加。
`--amr-diagnostics=true` 增加转移前/后同一物理时刻的完整报告，定位 AMR 的瞬时影响；默认关闭。

VTU 复用上一批的自适应节点后端：20 个物理场 + 8 个 eta 场，默认每叶 `(N+1)^3` 个真实 LGL 点、`N^3` 个显示六面体，保留 DG 断裂。
稳定叶标识为 `root_id,morton_path,level`，另外保存 owner_rank、local_element_id、TimeValue、mesh_revision。每进程只写 owned 叶，空进程合法，不把自适应叶伪装成旧固定网格编号。
支持 binary/ASCII、可选 zlib、`--vtk-variables` 筛选及显示重采样；`--vtk-subcells=0` 为原节点，正值的高阶显示插值可能额外过冲。
物理字段名称和界面/径向/谱 CSV 的基本列沿用旧 Pullin 输出，既有脚本仍需核对其默认目录、history 文件名和是否依赖旧网格编号。新输出的 PVD 可直接在 ParaView 打开。

## 编译与运行

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DDGSEM_ENABLE_MPI=ON
cmake --build build --target dgsem3d_pullin_air_helium_implosion_amr_mpi -j8
mpiexec -n 32 build/dgsem3d_pullin_air_helium_implosion_amr_mpi --output-dir=results/pullin_amr
```

本入口的 `--base-elements` 是根网格数量；不接受容易与旧固定网格 `--elements` 混淆的写法。
常用对照为 `--mesh-path=uniform`、`--mesh-path=fixed`、`--transport=inviscid`、`--interface-perturbation=false`。单独检查初场用 `--initial-only=true`，仅输出初场和审计，不推进 40 μs。
预算和层级提高前先检查初始叶数及层级覆盖。完整参数见 `--help`，没有新增超算作业脚本。

```bash
# 同最细尺寸的全域均匀网格对照
mpiexec -n 32 build/dgsem3d_pullin_air_helium_implosion_amr_mpi --mesh-path=uniform --output-dir=results/pullin_uniform
# 先只导出局部加密后的初场
mpiexec -n 32 build/dgsem3d_pullin_air_helium_implosion_amr_mpi --initial-only=true --output-dir=results/pullin_amr_initial
```

## 本机验证范围

只做小网格短时检查，完整 40 μs 演化留给超算：

- 新旧 conservative-nodal 初始化的七变量逐节点对照；完整终止时刻/立方体角点背景覆盖。
- 真正 NS 的接受阶段边界预算。
- 已知二次多项式球面，在粗细面/MPI 分区上精确提取半径；真实细化、粗化、迁移后重建缓存，再核对半径、覆盖、七变量积分及独立非均匀 theta。
- Ponchaut NS/无黏、旧 Chisnell、dynamic/fixed/uniform、空进程、initial-only 和中间/最终节点场输出。
- 原平面 AMR、初始加密及固定 Pullin 回归，UBSan 和 GCC C++17 语法检查。

实际通过 14 项串行/MPI 回归和 2 项 UBSan 检查。额外 N=3、l0=40、三进程 NS smoke 仅推进 8 ns：8 个接受步、6 次运动预算 AMR 检查、零拒绝步；该短时状态仍保留 512 叶，不能把检查次数当作实际细化次数。
物理驱动的另一项检查实际细化 8→64 叶并迁移 9 叶；专用多项式测试还覆盖了同时细化/粗化后的界面半径、射线覆盖及独立 theta。
独立解码核对了 75 个 owned VTU piece 的 ASCII/binary/zlib、28 个节点场、稳定 ID、唯一叶数、正值、时间和 PVD 清单；N=3 小测试最终能量累计预算约 `3.2e-13 J`，相对初始总能量约 `9.4e-16`。

这些检查验证模块接通及数值操作，不代替完整内爆、界面失稳、后期混合、温度尖峰或 AMR 性能的物理评估。
