# 三维原生 AMR 第五批：MPI 面交换、迁移与负载划分

本批将前四批的非共形 DG/FV、独立 theta 和 BR1 接入实际 MPI。
继续使用本仓库自维护的原生八叉树；没有新增 p4est/p8est/t8code 网格后端依赖。
控制方程、压力平衡模型、物性、扩散焓与面通量定义未改变。

## 完成范围与下一批边界

本批已完成：

- 按 rank-Morton 区间直接生成本地初始叶单元。
- 用稳定编号发现面邻居与必要的 mortar 兄弟拓扑 halo；仅为 owned 和 face ghosts 建高阶几何。
- 编译并复用 MPI 面请求缓存；共形面、四细面 mortar、周期跨根面和八种排列均支持跨进程。
- 压力平衡非守恒面项、远端粗单元均值与面迹保护、跨进程 HG 一跳平滑。
- BR1 梯度所需远端节点状态与修正后真实黏性通量的两阶段交换。
- 全局积分、误差、步长约束、空进程、子通信域和同步异常传播。
- MPI 阶段正性、RK4、SSPRK3、统一步长重试与失败回滚。
- 正权重 Morton 划分、全变量节点数据迁移、迁移后几何/连接/缓存重建并继续推进。
- 只包含 owned 单元的分进程 VTU 和 PVTU 索引。

**当前叶集合在时间推进中固定。** 本批的 repartition 改变所有权，不改变网格分辨率。
演示初始粗细网格由本地 ID 预细化建立；任意外部输入须已满足 2:1 平衡，否则邻居构建会拒绝。
分布式细化/粗化的平衡闭包、跨 rank 父子族转移、运行时适应事务和误差控制器属于下一批。
既有 Pullin/激波–气泡生产入口尚未切换到这个 AMR 后端。

运行时细化/粗化及控制器现已在[第六批](3d_amr_sixth_batch.md)接入；
本文仍描述第五批固定叶集合入口的默认行为。

## 本地存储与拓扑发现

`uniformDistributedLeaves3D()` 用全局均匀 Morton 序号直接计算本进程区间，不生成全局树后再切片。
输入根网格必须在通信域内具有相同的粗根编号、物理几何和面连接；根元数据可共享，叶几何本地生成。

`distributedMortonPartition3D()` 只收集每个 rank 的单元数和区间端点，验证：

- 本地叶区间有序、连续，无重复或覆盖重叠。
- 非空 rank 的区间按 rank-Morton 顺序完整覆盖所有根。
- 空 rank 可以出现在任意位置，其分区端点重复。

每个 owned 面枚举至多六个精确叶候选：同级、可能的一级粗邻居和四个一级细邻居。
跨根时使用既有拓扑排列和周期映射。候选通过紧凑 Morton 分区定位查询进程，
只向潜在所有者询问该稳定 ID 是否为实际叶单元。
第二轮补齐 fine-owner 所需的粗面四兄弟元数据。

`DistributedLocalLeafForest3D` 区分 owned、face ghost 和 topology-only halo。
通信路径不建立全局叶目录或全局高阶解数组；每进程保留 O(P) 分区信息和本地邻域数据。
全局计数、Morton 路径及通信长度使用 64 位整数；ID 不经过 double 转换。

## 面缓存与两次 BR1 交换

`AdaptiveMPITraceExchange3D` 在网格建立/重分区后交换一次请求列表，固定每个 peer 的发送/接收顺序。
阶段通信不使用 Alltoall：只向已有 peer 发送请求过的面。
消息按可配置块切开，每个 MPI count 均在 int 范围；分块长度在通信域内必须一致。

第一阶段发送原始面节点状态 Q、物理 J*w 单元均值和 raw HG alpha。
由接收到的原始面节点 Q 逐点计算 W，再投影 W，等价于发送对应 W 的节点迹；
不会把先投影的 Q 再非线性变换冒充 W 的投影。
远端均值用于与串行一致的粗面迹正性保护，raw alpha 用于同一轮的一跳平滑。

第二阶段由各所有者使用完整 BR1 修正梯度计算真实体节点黏性通量，交换其三个笛卡尔分量的面节点值。
不能用接收状态临时猜出的远端梯度代替这些通量。
随后沿用第四批的中心黏性通量、方向排列与 -4 面积回投影。
独立 theta 仍不随黏性通量输运。

本地装配复用前四批内核，通过所有权掩码只向 owned RHS 提升、只计算 owned 源项和物理边界。
内部会建立一层 owned+face-ghost 工作场；ghost 内部填充值不是完整远端解，只有接收的迹/均值有物理意义。
为复用现有体积核，当前仍对部分 halo 工作列执行额外体积计算，结果被丢弃。
这一冗余和计算/通信重叠仍是性能优化项；不能把本批视为已经完成大规模强扩展优化。

## 步长、正性与失败处理

`DistributedAdaptiveDGSpatialOperator3D` 和组合 NS 算子的计算、分析接口都是通信域上的集体调用。
公共 `AdaptiveField3D` 只包含 owned 单元。空进程保持 nvars/nodes 的合法零列形状，参与所有通信与归约。

- 双曲步长考虑真实节点与受保护的远端 mortar 迹；抛物步长仅统计 owned 节点。
- 组合约束共享一次状态交换后计算两个限制，最后取全局最小值。
- RK4/SSPRK3 在真实阶段时间计算边界和源项；源项只加入一次。
- 复用压力平衡正性核心，用 owned Jacobian 和 MPI 归约处理合法均值、节点缩放及可选守恒小量均值修复。
- 阶段算术/钩子和各通信前后的本地工作都有集体失败检查。
- 正性失败跨进程保留 `HyperbolicPositivityFailure3D` 类型，所有 rank 同步从原场重试；默认 dt 减半、最多 8 次、下限 1e-14。
- 一般程序/参数/源项错误保持一般异常，直接传播，不转换为反复减半步长。
- 所有 rank 必须采用相同时间与 dt；不一致会集体拒绝。

这些机制处理能够抛出异常的本地失败，不能恢复被系统 kill 的进程或损坏的 MPI 通信。
没有恢复 checkpoint 功能。

## 带权分区与迁移

`weightedMortonPartition3D(ownedLayout, positiveIntegerWeights, comm)` 归约全局权重、定位分位切点。
只交换 O(P) 权重/切点元数据，不收集全部叶 ID；单元不可拆分，最重单元会限制可达到的负载平衡。

`migrateAdaptiveField3D()` 分别发送稳定 ID 和全部变量的节点值，迁移本身不做插值、限制或 theta 重置。
先构造并验证候选；失败保留旧场。迁移后重新发现邻居、生成本地几何、构建面缓存，才能继续计算。
通信缓存绑定当前叶布局，不跨重分区复用。

本批公开的主要入口：

- `distributed_oct_forest_3d.hpp`：初始化、邻居发现、Morton 分区和迁移。
- `DistributedAdaptiveDGSpatialOperator3D`：标量/Euler/压力平衡双曲算子。
- `DistributedAdaptiveBR1ParabolicOperator3D`、`DistributedAdaptiveHyperbolicParabolicOperator3D`：MPI BR1 与 NS 组合。
- `DistributedAdaptiveRK4Integrator3D`、`DistributedAdaptiveSSPRK3Integrator3D` 和定向重试。
- `DistributedAdaptivePressureEquilibriumPositivityHook3D`：多组分阶段正性。

## 独立 MPI 验证入口

```bash
cmake -S . -B build_mpi -DDGSEM_ENABLE_MPI=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build_mpi --target dgsem3d_amr_mpi -j 4
mpiexec -n 4 ./build_mpi/dgsem3d_amr_mpi \
  --problem=contact --degree=3 --meshes=2,4 --t-end=0.001 \
  --mode=hybrid --integrator=rk4 --repartition-step=1 \
  --vtk=1 --output=build_mpi/native_amr_contact
```

这只是直接运行命令，没有提供超算调度脚本。MPI 关闭构建可做单进程基准，不能用它启动真实多进程求解。
默认 N=3，基础网格 K=2,4，单位立方体、全周期、低 x/y/z 八分之一区域再细化一级。
两档实际叶数 15、120，mortar 数 6、24，h_max=1/K、h_min=1/(2K)。网格分辨率在运行期间固定。

| 参数 | 默认/选项 |
|---|---|
| problem | `contact`；可选 `advection`、`ns-mms`、`ns-diffusion` |
| degree | 3，允许 1–6 |
| meshes | 2,4，允许递增的 2 的幂，范围 2–128；不是建议在本机运行到 128 |
| mode | `hybrid`；可选 `dg`、`fv`；FV 为一级子单元 |
| integrator | `rk4`；可选 `ssprk3`，后者使用同步正性重试 |
| t-end | .001，归一化时间 |
| cfl / cfl-viscous | .04 / .2；双曲 CFL 使用第四批的时间误差缩放 |
| repartition-step | 1，在第一次接受步后重分区一次；0 关闭 |
| partition-weight | `uniform` 权重 1；`indicator` 对活跃 HG 单元使用权重 2，仅为工作量启发式 |
| max-steps | 100000 |
| vtk | 0；设为 1 保存初始/最终 VTU pieces + PVTU |

四个物理模式：

- advection：速度 (.4,-.3,.2)，q=1+.1*sin(2*pi*(x+y+z-.3t))，标量 Standard/Rusanov。
- contact：gamma=(1.4,5/3)、R=(1,2077/287)，速度同上；phi=.5+.4*sin(2*pi*(x+y+z-.3t))，
  部分密度=(1-phi,phi/R_He)，p=T=1，独立 theta；配套 split FD/HLLC。
- ns-mms：复用第四批不同气体 NS 制造解与解析源项，mu=.01、kappa=.02、D_i=.005。
- ns-diffusion：复用第四批相同热力学标签的无源独立组分扩散精确解。

后两个模式使用两阶段 BR1 通信。重新划分前后的节点数据通过迁移精确复制；接受步结束后才迁移，不在 RK 阶段中修改网格。

## 日志和输出

沿用二维/其余三维收敛算例的头部配置、`Starting degree ...` 和每档结果行。

屏幕和 `convergence.csv` 包含：N、MPI ranks、Kx/Ky/Kz、实际叶数、唯一 coarse-owner mortar 数、DOFs、
网格尺度、过积分组合保守状态 RMS L2、采样 L∞、观测阶与理论阶、普通小数时间、步数与耗时。
DG 目标阶 N+1；HG 光滑区目标 N+1；全一级 FV 理论阶 1。没有自动收敛 PASS/FAIL。

还报告质量/能量变化、NS 黏性积分收支残差、物理模式的密度/压力/温度范围，
最大本地叶数、空 rank 数、叶数 max/mean 负载比、接收面消息数之和、受限次数、重试数和重分区次数。
标量 advection 不把 q 错称密度，其物理范围列留空。
制造解的质量/能量变化含源项作用，不能直接当作守恒误差。
第一档观测阶留空；所有误差与变化采用双精度输出。

PVTU 只引用 owned VTU pieces，无 ghost 重复单元，包括空 rank piece。
每个 piece 保存 TimeValue、mesh_revision、level、root_id、UInt64 morton_path、owner_rank、mesh_size 和 q*_average。
这是网格/单元均值诊断输出，不是高阶节点流场重构，也不是重启文件。
输出前逐 rank 写 piece 并同步检查，全部成功后由 rank 0 发布 PVTU；不收集全局解。

## 回归与参考来源

`dgsem_test_distributed_adaptive_solver_3d` 覆盖：

- 与串行逐单元比较双曲 RHS、HG 权重、BR1 梯度/黏性 RHS、组合 NS 和 RK4。
- DG/HG/FV、远端粗均值正性、独立 theta 零黏性输运、全局积分与步长。
- 八种跨根排列、两种粗侧角色、非正交仿射映射、真实等温壁面。
- 空 rank、只有一个 rank 拥有全域、子通信域。
- 63 位 Morton 编号、强制小块通信、全部变量精确迁移、迁移重建和继续求 RHS。
- 单叶向另一 rank 迁移、2:1 非平衡拒绝、单 rank 正性/源项/一般错误、不同 dt 的同步拒绝和失败不改初值。

输出 smoke 使用 3 rank，四个模式各运行 K=2,4、t=.0002，均在接受步后重新划分一次，检查 CSV 和初末 PVTU/VTU。
本机只做这些小规模测试，不运行完整精度或生产激波–气泡算例。

2026-11-25 本机验证结果：

- Release：20/20，通过原生 AMR、压力平衡、BR1、NS 组合与相关既有三维回归。
- UBSan：5/5，通过分布式求解、输出 smoke 和前三批非共形算子回归；未发现未定义行为报告。
- MPI Release：6/6，包括 2、3、4 rank 求解回归，以及四种物理模式的 3 rank 输出 smoke。
- 独立解析 16 个 PVTU、48 个 VTU piece 和四份 CSV，确认 owned ID 无重复、
  所有者正确、迁移前后叶集合相同、单元数组长度及初末时间一致。
- K=4 的 3 rank 等权重分区均为每 rank 40 个单元，叶数 max/mean 从初始不均衡状态降至 1。

其中 N=3、K=4、t=0.0002 的短时 smoke 诊断为：

| 模式 | 组合 RMS L2 | K=2→4 观测阶 | 质量变化 | 黏性积分收支残差 |
|---|---:|---:|---:|---:|
| advection / DG | 2.259450e-4 | 3.90838 | 2.220446e-16 | 0 |
| contact / HG | 6.594969e-4 | 3.86841 | -1.387779e-17 | 0 |
| ns-mms / DG | 1.075861e-2 | 3.51011 | -1.534147e-10 | 6.938894e-18 |
| ns-diffusion / FV | 1.261135e-4 | 3.85263 | 0 | 2.711709e-31 |

这些短时小网格结果用于检验实际 MPI 耦合、迁移及诊断完整性，不能替代完整精度验证。
特别是全 FV 的短时误差仍受初始高阶插值主导，表中观测阶不代表 FV 获得四阶精度；
其理论目标仍为一阶。MMS 的质量变化含解析源项贡献。

```bash
ctest --test-dir build_mpi \
  -R 'dgsem_test_(distributed_adaptive_solver_3d_mpi_[234]|native_amr_output_3d_mpi_smoke)$' \
  --output-on-failure
```

实现主要参考本仓库二维的面迹缓存、owner-local BR1 和网格迁移流程，并核对：

- [Trixi 三维 MPI 接口/mortar 交换组织](https://github.com/trixi-framework/Trixi.jl/blob/main/src/solvers/dgsem_p4est/dg_3d_parallel.jl)。
- [Trixi 三维抛物 mortar 的梯度/散度投影区分](https://github.com/trixi-framework/Trixi.jl/blob/main/src/solvers/dgsem_p4est/dg_3d_parabolic.jl)。

这里参考数值迹、方向和通信缓存的组织方式，未采用这些文件所属的外部网格后端。
当前也未宣称实现 Trixi 的全部通信/计算重叠优化。
