# 三维原生 AMR 第六批：运行时网格适应

第六批在第五批实际 MPI 求解基础上，接通运行时细化/粗化、跨进程面 2∶1 平衡、
守恒父子转移、压力平衡正性、负载迁移和算子重建。继续使用原生八叉树，没有外部网格库依赖。
控制方程、独立 theta 非守恒方程、物性及 BR1 数值通量未改动。

## 适应事务

`adaptDistributedField3D()` 是集体调用，输入为已平衡的旧 forest、owned 场和逐 owned 单元决策。
每轮至多细化一级或将八个叶兄弟合并一级，任意多层变化通过多轮完成。

1. 核对 rank 间参数、场形状、旧区间覆盖、变量有限性及 PE 节点可容许性。
2. 将粗化请求发送到父单元 Morton 起点所在的 rank。只有八个实际叶兄弟全部请求粗化才组成候选族；
   兄弟可分布在不同 rank。不完整族保持原状。
3. 在旧网格面邻接上交换候选层级，迭代补充粗侧细化或撤销粗化。
   任意一个兄弟被平衡约束否决时，全族撤销粗化；必要时继续触发细化闭包。
4. 所有 rank 达到相同的无变化状态后，检查全局/本地叶数预算，再分配候选节点场。
5. 对保持的单元精确复制节点值；细化使用 tensor LGL 插值，粗化使用已有 Gauss/L2 回投影。
   转移对象为 `8^level * J * Q`，随后除以新几何对应因子；包括独立 theta 在内的所有变量采用相同转移。
6. PE 细化族围绕旧父单元物理均值使用共同缩放系数，允许修复原始插值产生的负子均值；
   粗化父单元围绕其物理均值缩放。不可容许均值拒绝整个候选，不做均值裁剪或 theta 重置。
7. 可选等叶数 Morton 重分区，精确迁移节点值，然后重新发现邻居并验证最终连接。

粗化父单元归起点所有者后，rank-Morton 连续区间仍成立，其他 rank 可能变空。
只有请求族、邻域信息及 O(P) 分区/归约元数据参与交换；不建立全局叶目录或全局高阶解数组。
稳定 ID 和消息长度保持 64 位；支持 21 层、63 位 Morton 路径及分块发送。
平衡是**面邻接**的 2∶1 约束，包含周期及跨根排列；不额外要求仅在棱/角接触的单元也满足 2∶1。

`DistributedAMROptions3D` 包含最低/最高层级、是否重分区、全局/本地叶数上限、消息分块和 PE floors。
预算为零表示该项不限；本地预算同时约束转移前的候选归属与重分区后的归属。
超预算整体报错，保留旧网格，不悄悄丢弃一部分细化请求。叶数预算不是内存字节预算。
转移阶段仅构造所需的 Jacobian 数组，不复制完整新旧坐标/面度量缓存；无网格变化时跳过几何与投影。

## 发布、时间推进和控制器

`DistributedAdaptiveRuntime3D` 保存一个已发布的场/双曲/BR1/组合 NS 快照。
初始化配置 `DistributedAdaptiveDiscretization3D` 固定 reference、根网格、方程、通量、边界、源项和可选扩散模型。
根网格与共享模型对象须保持有效且不可在已有快照使用期间修改。

- `acceptState()` 接收同网格上的已接受时间步结果。
- `adapt()` 构造候选、重建双曲和 BR1 两阶段缓存，全部成功后通过 move 发布并增加 `meshRevision()`。
- 投影、正性、参数、预算或候选重建失败时，旧状态、算子和 revision 均保留；旧算子可以继续使用。
- 不在 RK 阶段中改变网格。适应后重新估计双曲/抛物全局 dt；当前仍为全局时间步，无局部时间子循环。
- API 不吞掉拒绝异常；应用决定报错退出或调整细化预算后再次请求。

`ThreeLevelAMRController3D` 与二维控制器一致：指标严格大于 maximumThreshold 时指向 maximumLevel，
否则严格大于 mediumThreshold 时指向 mediumLevel，其余指向 baseLevel；mediumLevel<=0 表示当前层级。
本仓库补充可选下降阈值迟滞带及 `ConsecutiveAMRCoarseningDelay3D` 连续多轮粗化延迟。
指标必须有限、非负，并按 owned layout 排列；可由应用构造激波、材料界面或组合指标。
延迟历史绑定稳定 ID，可通过 `redistribute()` 将仍存在的叶历史送到新所有者，删除已消失父/子 ID 的历史。
它不是全局历史副本，重分区也不强制将所有计数清零。

参考 [Trixi AMRCallback 与 ControllerThreeLevel](https://github.com/trixi-framework/Trixi.jl/blob/main/src/callbacks_step/amr.jl)
的接受步调度、目标层级及适应后限制/缓存更新流程。迟滞、延迟和 owner-local 分布式事务沿用/扩展本仓库二维组织；
没有照搬 Trixi TreeMesh 路径中的全局 indicator 收集方式。

## 独立动态 MPI 验证入口

新增 `dgsem3d_dynamic_amr_mpi`，与第五批入口共享物理算例和输出代码。
默认 N=3、基础 K=2,4、周期单位立方体、t_end=0.001；初始低 x/y/z 八分之一区域预细化一级。
可选 `advection`、`contact`、`ns-mms`、`ns-diffusion`，物理参数沿用第五批。
默认 contact、HG、RK4、CFL=.04、黏性 CFL=.2。

| 参数 | 默认值/含义 |
|---|---|
| `--amr-interval` | 2；每两个接受步执行一次，终止步后不再适应；0 关闭 |
| `--amr-extra-levels` | 2；最高层为 log2(K)+2，范围 1–4 |
| `--amr-refine-threshold` | .15；控制器最高目标层阈值 |
| `--amr-coarsen-threshold` | .05；低目标层阈值，中间目标层为 log2(K)+1 |
| `--amr-coarsening-delay` | 2 个连续请求轮次 |
| `--amr-indicator` | `variation`；可选 `hg`、`cycle` |
| `--amr-repartition` | 1；每轮适应后等叶数重分区，0 关闭 |
| `--amr-max-leaves` | 1000000，全局叶数上限 |
| `--amr-max-local-leaves` | 0，本地叶数上限；0 不限 |
| `--vtk` | 0；1 保存初始/最终 PVTU + owned pieces |
| `--amr-vtk` | 0；与 vtk 同时为 1 时，额外保存每次适应后的快照 |

迟滞下降阈值在此演示中取对应阈值的 .8 倍。每轮只走一级，并不直接跳到目标层。
variation 使用 owned 单元节点上的相对极差：标量 q，PE 模式使用密度；它不直接度量真实误差。
hg 复用已实现的混合权重，需选择支持 HG 的 Euler/PE 模型与体积分；DG 模式的权重为零。
cycle 是交替选择高/低坐标八分之一区域的**人工回归驱动**，用于稳定触发细化与粗化，不是物理指标。
advection 要求 mode=dg 或 fv，不能使用只支持 Euler 状态的 HG 指示器。
动态入口启用 AMR 时不另执行第五批的单次 repartition-step；演示只支持等叶数自动重分区。
第五批的通用迁移函数继续支持任意正整数权重。

```bash
cmake -S . -B build_mpi -DDGSEM_ENABLE_MPI=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build_mpi --target dgsem3d_dynamic_amr_mpi -j 4
mpiexec -n 4 ./build_mpi/dgsem3d_dynamic_amr_mpi \
  --problem=contact --mode=hybrid --meshes=2,4 --t-end=0.0002 \
  --cfl=0.005 --amr-interval=1 --amr-indicator=cycle \
  --amr-extra-levels=1 --amr-coarsening-delay=1 \
  --vtk=1 --amr-vtk=1 --output=build_mpi/dynamic_contact_smoke
```

此命令是本机/超算均可调用的微型验证命令，没有新增调度脚本。
第五批 `dgsem3d_amr_mpi` 默认仍为固定叶集合；可显式指定 amr-interval 开启动态路径。
本机不做生产规模网格运行。

## 日志、CSV 与快照

沿用既有三维日志，输出 N、MPI ranks、基础 Kx/Ky/Kz、实际叶数、mortar 数、DOFs、
组合保守状态 RMS L2、采样 L∞、观测阶和理论目标阶、质量/能量变化、黏性收支残差、
密度/压力/温度范围、负载、步数和耗时。时间使用普通小数。
mesh_size 和 h_min 是当前网格最大/最小尺寸；观测阶使用相邻两档当前 h_max 比值，
h_max 相同则观测阶留空。非均匀网格的单一阶数仅为诊断，不等同于规则网格渐近精度证明。

每轮额外打印 `Adapted time`、叶数前后、请求细化数、平衡细化数、粗化数、revision 和转移积分变化。
`convergence.csv` 在原 33 列后增加 amr_cycles、mesh_revision、refined_parents、balance_refined_parents、
coarsened_parents、amr_integral_change_max，共 39 列。最后一项只统计每次网格事务前后的全变量积分差，
不把 theta 的物理非守恒演化误当作转移误差，也不把 MMS 源项引起的质量变化当作不守恒。

`amr_history.csv` 逐轮记录普通小数时间、步数、旧/新叶数、请求/平衡细化数、粗化数、
不完整/被平衡否决的族数、闭包轮次、受限族数、最小缩放、迁移数、revision 和转移积分差。
不自动给出精度 PASS/FAIL。人工 cycle 及短时小网格误差不能用于声明正式收敛阶。

中间快照名为 adapt_1.pvtu 等；每个快照保存自己的稳定 ID、owner、层级、TimeValue 与 revision，
节点/单元数量可以变化。仍是单元均值诊断输出，无 ghost 重复，不是高阶重构或 checkpoint。
即使初末叶数相同，叶位置也可能已经变化，不能只靠单元总数判断是否发生 AMR。

## 验证范围和后续边界

新增回归覆盖三层阈值/迟滞、迁移后的延迟历史、跨 rank 完整/不完整兄弟族、
跨根/周期平衡闭包与粗化否决、串行 L2 转移对照、21 层高位 ID、
细化族和粗化父单元正性、全部变量积分与独立 theta、空 rank 和子通信域。
还检查适应后 HG 激波与 BR1/NS 继续推进、多轮细化/粗化/重分区、真实等温壁面，
预算超限/单 rank 无效决策/不同 rank 参数时的同步拒绝和旧状态可继续计算。

真实壁面测试区分非多项式稳态的投影误差与边界算子误差：
先比较投影后串行/MPI 残差，再重新采样精确稳态检查壁面/BR1 残差。
输出 smoke 使用四种物理模式、K=2,4、t=0.0002 和中间 VTK，仅做短时小规模运行。

2026-11-26 本机验证：

- Release 22/22，UBSan 7/7，MPI 构建 11/11，包含真实 2、3、4 rank 回归。
- 补齐大数组分配的同步异常保护后，定向复跑 Release 2/2、UBSan 2/2、MPI 5/5，全部通过。
- 独立解析四模式共 79 个 PVTU、237 个 VTU piece：owned ID 无重复，Morton 几何、owner、
  时间和 revision 一致；39 列汇总和 18 列适应历史完整，实际叶位置发生变化。
- K=2,4 两档的适应轮次数分别为：advection 3/8，contact 6/16，ns-mms 6/14，ns-diffusion 3/7。
  每轮转移的全变量最大积分差为 1e-16–4e-15 量级，串行与三进程的物理诊断及适应次数一致。
- 另以 variation 指标运行 K=2 的短时增长检查：15 个叶单元细化为 64 个，
  初始、适应后和最终 VTK 的单元数分别为 15、64、64；后续 keep 轮次不增加 revision。

上述结果验证程序耦合与数据转移，不替代动态 AMR 的正式精度或大规模性能验证。

```bash
ctest --test-dir build_mpi \
  -R 'dgsem_test_(distributed_amr_adaptation_3d(_mpi_[234])?|dynamic_amr_output_3d_mpi_smoke)$' \
  --output-on-failure
```

当前仍限制为仿射根六面体、固定多项式阶数和全局时间步。
既有 Pullin/平面激波–气泡生产入口尚未改为 AMR；也没有加入 checkpoint。
下一步应做正式的粗细面穿越/动态精度与资源比较，再接入实际激波–气泡算例及适配诊断输出。
正式光滑精度驱动已补充，见[三维动态 AMR 光滑精度验证 MPI](3d_amr_smooth_convergence_mpi.md)；
本机仍只做 smoke，完整研究由超算运行。
大规模扩展、通信/计算重叠和峰值内存仍须在超算测量，不能由本机 smoke 结果推断。
