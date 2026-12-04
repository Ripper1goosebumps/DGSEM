# 平面激波–球形氦气泡：动态 AMR MPI

独立入口为 `dgsem3d_planar_shock_bubble_amr_mpi`。本批接通平面激波–球泡的初始加密、实际时间演化、运行时细化/粗化、MPI 迁移、BR1 重建、边界收支和真实节点场输出。
原固定网格入口 `dgsem3d_planar_shock_bubble_mpi` 保留。Pullin 内爆另有[独立动态 AMR 入口](3d_pullin_air_helium_implosion_amr_mpi.md)，共享推进、预算和点定位工具；没有新增 checkpoint 或超算作业脚本。

## 物理模型和默认参数

继续采用 [原平面激波–球泡算例](3d_planar_shock_bubble_mpi.md) 的 Niederhaus 等 JFM 594 (2008) 空气–氦气设置。使用笛卡尔坐标控制方程，完整球泡，无额外界面扰动。

| 项目 | 默认值 |
|---|---|
| 计算域 | `[0, 0.4064] × [-0.1016, 0.1016]² m` |
| 气泡中心、半径 | `(0.075, 0, 0) m`，`0.0254 m` |
| 初始激波 | `x=0.02 m`，沿 +x 传播，空气中 Mach 1.68，后激波状态由精确 RH 关系计算 |
| 激波前状态 | 静止，101300 Pa，293 K；纯空气与纯氦初始等压、等温 |
| gamma：空气/氦 | 1.399 / 1.667 |
| 摩尔质量：空气/氦 | 28.967 / 4.003 g/mol |
| 守恒量和独立变量 | `(rho*u, rho*v, rho*w, rho*E, rho_air, rho_He, theta)`；theta 独立非守恒输运 |
| 物理输运 | `--transport=inviscid`；可切换 `chapman-enskog`，接入应力、导热、二元扩散和扩散焓 |
| 六面外边界 | 特征远场 + 配套 BR1，参考态为随时间传播的纯空气平面激波背景 |
| 多项式、时间推进 | `N=3`，SSPRK3，每阶段正性处理；失败全步重试，默认步长减半，最多 8 次 |
| 数值通量和体积分 | HLLC 面通量 + split DG/FV，FV 子单元 HLLC、一阶重构；HG alpha_max=1、alpha_min=.001，开启邻居平滑 |
| 双曲/黏性 CFL | .08 / .1；无黏模式不施加黏性时间步限制 |
| 组分均值修复容差 | `1e-7`，延用已有全局守恒补偿机制 |
| 根网格、额外层级 | `16×8×8`，`--levels=2`；最细全域等效 `64×32×32` |
| 终止时刻 | `tau=25`，物理时间约 `0.000523836082 s` |
| 默认中间采样 | tau=`1.4,2.6,5.2,9.9,15,24.9`；初始和最终另行保存 |

时间定义为 `tau=(t-t_impact)/(R/1344 m/s)`；`t_impact` 是未受干扰的入射激波首次接触初始球泡的时间。1344 m/s 仅用于文献归一化，并非气体背景速度。
`--t-end` 给物理终止时间；`--tau-end` 给该定义下的终止 tau，二者不能同时传入。显式缩短终止时间时，超出范围的默认快照会被删去；显式指定的快照必须严格位于 `(0,t_end)`。

`--boundary=extrapolate`、`--surface-flux=rusanov`、`--fv-flux=rusanov`、`--mode=dg|full-fv`、`--volume-form=standard` 也可作隔离对照。当前驱动仅提供 SSPRK3。无黏模式的零输运 BR1 对象用于报告时计算派生梯度，不向推进方程添加黏性项。

## 三条网格路径

| `--mesh-path` | 行为 |
|---|---|
| `dynamic`（默认） | 初始局部加密，演化中按组合指标细化/粗化，支持迁移和平衡 |
| `fixed` | 使用同一套初始局部加密，然后固定非共形网格 |
| `uniform` | 所有根单元统一细化到 levels，无运行时适应；默认等效 64×32×32 |

三条路径使用同一个点值与独立单元均值初始化器；这有利于用相同最细尺寸进行对照。各网格的几何体积分数误差仍会不同。
新初始化器的节点均值拟合与旧固定网格入口不完全相同，严格比较应使用本入口的 uniform 路径，不能把旧结果的全部差异直接归因于 AMR。

初始几何包络识别球面和激波平面，反复 only-refine、守恒转移、重采样直到网格稳定；仅 t=0 允许重采样。
初始加密的转移积分变化和重采样积分变化分别记入 `initial_amr_history.csv`。最终初场通过正性处理之后才建立收支基准，避免把细化后重新描述初值造成的变化记成时间推进误差。
可用 `--initial-refine=false` 隔离运行时打标，但粗网格可能尚未解析球泡，不建议据此做物理结论。

初始加密若报 `Initial shock-bubble AMR did not settle within maximumPasses`，先检查 `initial_amr_history.csv` 中 old/new_leaves。
已修复 N=3、几何目标层级 3/5/6 等在 MPI 缓冲中经加权均值传递产生微小正舍入误差的问题：例如目标 3 到达邻居后成为 `3.000000000000001`，已在第 3 级的单元仍被标记细化，底层因最高级限制未改变网格，最终空转至 24 轮。
缓冲字段在单元内为常数，现直接传递其精确面值；初始化另外只统计最高级以内可执行的细化请求，且对有请求但网格未变的情况立即报告异常，避免重复重采样。
此问题应更新 `src/indicators/3d/shock_bubble_amr_indicator_3d.cpp` 和 `src/core/3d/amr/shock_bubble_initialization_3d.cpp` 后重新编译该入口；增加 maximumPasses、降低 CFL 或增加 MPI ranks 均不针对根因。
两根单元、N=3、levels=3 的三进程 t=0 回归在旧实现中重复 `464 -> 464` 至报错；修复后用于检查正常结束和无无效加密轮次。

## 运行时指标和适应时机

复用 [组合指标与初始加密模块](3d_shock_bubble_amr_initial_mpi.md)：材料、压力、压缩、涡量、HG 取最大值，密度默认只作诊断。
归一化尺度分别为 `.1,.1,.1,.1,.25`；密度尺度 `.2`。默认一层真实面邻接缓冲，每跳衰减 .5，支持 MPI 和粗细面。
eta 不限于 `[0,1]`，不能替代 DG/FV 混合系数 alpha。

ThreeLevel 目标为基础层 0、中间层 `levels-1`（levels=1 时为 0）、最高层 levels：eta>.25 进入中间目标，eta>1 进入最高目标；粗化采用 .125/.5 迟滞，默认连续两次请求才执行。
运行时不强制保留 t=0 几何包络，以便激波和界面离开后的区域能够粗化。细化与粗化逐级执行，并满足 2:1 平衡。

适应发生在**成功接受的完整时间步后**。每步由当前节点状态计算

`t_cross = min_owned_nodes(h_min / (|u| + c))`，

累计 `travel += dt_accepted / t_cross`；达到 `--amr-motion-cfl=.5` 后触发适应。下一步会截断到该预算对应的时刻，拒绝步不累计。该预算是离散采样的运动尺度，不能宣称严格约束步内持续变化的全部特征速度；实际稳定性继续由每步重新估算的 CFL 和阶段正性重试控制。
`--amr-time-interval=0` 表示只使用运动预算；正值另外给出物理时间间隔上限，取先到者。输出物理时刻和终止时刻同样精确截断步长。

事件依次执行指标/缓冲、迟滞/延迟、分布式细化/粗化、平衡、正性转移、重分区、双曲及 BR1 算子重建和延迟状态迁移。缓存只保存值，网格变化后重新建立，避免引用已经被重建的通信器或旧叶索引。
实际叶数预算为全局 1000000、单进程不限（0）；预算不足明确失败，不静默漏掉加密请求。可分别通过 `--amr-max-leaves`、`--amr-max-local-leaves` 修改。

组织方式继续对应 [Trixi AMR callback](https://github.com/trixi-framework/Trixi.jl/blob/main/src/callbacks_step/amr.jl) 的初始 only-refine/重采样和成功时间步后适应；组合指标、独立 theta 与原生八叉树继续采用本仓库实现。

## 日志与定量诊断

配置打印到终端及 `run_parameters.txt`，包括物理参数、根网格/层级、体积分和通量、时间推进、CFL、指标尺度、缓冲、粗化延迟、预算、正性/重试和输出设置。
初始、每 100 个接受步、指定物理快照及最终时刻打印：

- 普通十进制 time、tau、步数、实际叶数、mesh_revision。
- rho/p/T 范围、闭合偏差、氦质心、加权体积比、alpha_max。
- 质量/能量累计收支残差、拒绝次数、实际 dt 和墙钟时间。
- 网格发生变化时额外打印旧/新叶数、实际细化/粗化数量及迁移数量。

详细表为 `planar_shock_bubble_amr_3d_mpi_history.csv`，另含：

- N、ranks、三方向根网格、网格路径、输运模式、DOFs=`7(N+1)^3*leaves`、h_min/h_max、每层叶数。
- 双曲/黏性/接受时间步及历史最小/最大值；无黏 dt_parabolic 留空。
- 22 个物理派生量的节点范围、闭合偏差体积 RMS、alpha 体积均值和活跃叶比例。
- 氦质量加权质心/标准差、`∫X_He dV` 及其相对初始比值/逆比；后者是混合状态的诊断体积，不能简单当作锐界面几何体积。
- `X_He>=.5` 节点的包围盒及有效标志；这是分辨率相关的节点估计，不是精确提取的等值面边界。没有有效节点时范围留空。
- 全局真实最高节点温度的位置；解析初始球泡氦质量及最终初场质量的相对积分误差。
- 六个守恒分量各自的积分、相对基准变化、瞬时积分变化率、净流出通量、瞬时收支及累计收支误差。
- AMR 累计数量/迁移数、转移积分变化、阶段限制/失败、组分均值修复/补偿统计和 HLLC 回退计数。后两类计数包含拒绝尝试或诊断访问，应作为算子活跃统计解释。
- 推进、AMR、输出及总耗时；history 中的 output_wall_time 在当前报告开始时采样，不含正在写出的这一轮。

`timing_summary.csv` 在最终输出完成后给出初始化/推进/AMR/输出/总时间；各列取进程最大值，不能要求不同列最大值严格相加等于总时间。
`amr_history.csv` 每个适应事件记录 eta_max、运动预算、转移限制缩放、实际细化/粗化/平衡/迁移及**全部七分量**的转移积分差。
`--amr-diagnostics=true` 还将转移前后的物理诊断加入 history，便于定位 AMR 引入的瞬时扰动；默认关闭以控制开销。

### 开放边界收支约定

物理收支使用 `ΔI + ∫F_out dt`。SSPRK3 三个实际 RHS 阶段的边界通量权重为 `dt*(1/6,1/6,2/3)`，其中净流出为数值对流通量减去配套 BR1 黏性通量。
新增可选 `afterRHS` 观察回调，直接取得该阶段 RHS 计算的 BR1 边界统计；对流边界通量独立重算，避免重复完整 RHS 或 BR1 梯度求解。拒绝尝试的通量不会进入累计预算。
原有 hook 的默认观察回调为空，不改变原时间积分公式。
无源情况下，瞬时 `rate + net_outward_flux` 应接近舍入误差；累计残差还包含时间推进、转移和数值修复的影响。
theta 的非守恒方程不使用上述物理守恒判据；转移表中的 theta 积分差仅用于核对网格转移本身。

## 解场、剖面和切片

- `shock_bubble_initial.pvtu`、`shock_bubble_final.pvtu`：默认写出；`--vtk-initial=false` 可跳过初始。
- `--vtk-snapshots=true` 后，指定物理时刻写 `shock_bubble_sample_0001.pvtu` 等。默认中间时刻只采样 CSV，不写 VTK。
- `shock_bubble.pvd`：可直接在 ParaView 打开，含实际已成功输出的时间序列。
- `shock_bubble_samples.csv`：物理时间/tau、文件 stem、各类输出标志、revision 和叶数，可直接用于安排绘图。
- 同名 `_axis.csv`：通过球心的 x 轴线，默认 2001 点。
- 同名 `_slice_0.csv`、`_slice_45.csv`、`_slice_90.csv`、`_slice_135.csv`：四个子午半平面，默认 x/r 为 257×129 点。

VTU 使用自适应叶上的**真实 LGL 节点派生场**，每叶有 `(N+1)^3` 个点、`N^3` 个线性显示子单元，跨叶保留 DG 不连续性；不是每叶一个均值的网格图。
默认 appended binary，支持 ASCII、可选 zlib、变量筛选和统一显示子网格。`--vtk-subcells=0` 保留原 LGL 节点；正值使用已有张量积多项式重采样，派生量在节点间可能发生额外插值过冲，不能把该显示过冲直接视为求解器节点的非正值。

PointData 含原算例的 22 个物理名字（density、velocity_x/y/z、pressure_theta、temperature、Y_He、X_He、theta、组分密度、pressure_eos、闭合偏差、alpha、涡量、密度梯度和输运系数），另有 eta_material/pressure/density/compression/vorticity/hg/combined/buffered。
CellData 保存 `root_id,morton_path,level,local_element_id,owner_rank`；FieldData 保存实际 TimeValue 和 mesh_revision。稳定叶 ID 是 `(root_id,morton_path,level)`，不能仅用本地索引识别迁移前后同一单元。
每个进程只输出 owned 叶，空进程可写合法空 piece；全部 piece 成功后才发布 PVTU。不汇集全局三维解。

CSV 在每个请求点找到唯一半开区间所属叶，用该叶派生 LGL 数据作分段三线性插值；在粗细面、根单元面和计算域最外边界均明确归属。
仅按块归约请求的采样值和 uint64 稳定 ID，不汇集全局叶表。CSV 含上述稳定 ID、owner、revision 和物理字段，旧固定网格绘图脚本若依赖 `global_element` 列，需要适配新列；本批未伪造固定网格编号来掩盖拓扑变化。
原每叶均值 VTU 写出接口继续保留，供初始网格审查入口使用。

## 编译和超算命令

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DDGSEM_ENABLE_MPI=ON
cmake --build build --target dgsem3d_planar_shock_bubble_amr_mpi -j8
mpiexec -n 32 build/dgsem3d_planar_shock_bubble_amr_mpi --mesh-path=dynamic --output-dir=results/planar_amr
```

完整 NS 对照可将最后一条命令增加 `--transport=chapman-enskog`；实际进程数和启动器按超算环境配置。开始时建议保留 N=3、默认根网格和两层细化，通过 history 观察真实叶数、dt、重试和 AMR/输出耗时后再提高规模。

```bash
# 同最细尺寸的固定均匀网格对照
mpiexec -n 32 build/dgsem3d_planar_shock_bubble_amr_mpi --mesh-path=uniform --output-dir=results/planar_uniform
# 原初始非共形网格上固定推进
mpiexec -n 32 build/dgsem3d_planar_shock_bubble_amr_mpi --mesh-path=fixed --output-dir=results/planar_fixed
```

常用成本开关：`--vtk=false`、`--vtk-initial=false`、`--vtk-snapshots=false`、`--vtk-variables=density,pressure_theta,temperature,Y_He,X_He`、`--profiles=false`、`--slices=false`、`--log-interval=100`。level 等 CellData 自动保存，不参与 PointData 变量筛选。
完整参数通过 `--help` 和源码 parse 查看；物理参数沿用旧入口名称。不同网格路径比较时保持输运、通量、CFL、终止时间和实际采样时刻一致。

## 本机验证范围

本批只运行短时小网格 smoke test：无黏/Chapman–Enskog、动态细化和粗化、固定/均匀路径、MPI 迁移与空进程、实际边界收支、节点 ASCII/binary/zlib 输出，以及原 AMR 穿越/求解器/VTK 回归。
另以 UBSan 检查新驱动和耦合测试，并检查 GCC 的 C++17 语法兼容性。
实际通过 13 项串行/MPI 回归、2 项 UBSan 检查及 N=3 的无黏/NS 三进程短时运行。后两项均只推进 8 ns、4 个接受步，发生 3 次适应事件，叶数 100→72，迁移 6 叶；没有拒绝步。
另独立解码核对了 ASCII/binary/zlib 的节点值、连接、稳定 ID、字段长度、PVD 时刻及空 piece；N=3 小测试累计能量收支误差约 `1e-12 J`，相对初始总能量约 `1e-16` 量级。关闭物理时间间隔上限时，运动预算单独触发适应的短时检查也通过。
这验证了控制流和模块接通，不能替代超算上的完整激波折射、涡环形成、温度尖峰和网格敏感性评估。建议先对照同最细尺寸 uniform/fixed/dynamic 三条路径，再决定 AMR 对当前物理问题的收益。
