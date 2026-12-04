# 三维原生 AMR 第一批：网格基础与守恒转移

本批沿用二维原生四叉树的接口组织，建立三维原生八叉树，不引入 p4est/p8est。
控制方程、物性、通量、边界和已有固定网格求解器保持原有物理定义。
本批完成网格及转移基础；尚未接入自适应流场 RHS、mortar 数值通量、BR1 或 MPI 动态通信/迁移。

## 模块与约定

- `CellId3D`：根编号、Morton 路径、层级；`child = x_bit + 2*y_bit + 4*z_bit`。
  每层三位，64 位路径最多 21 层，未使用的最高位必须为零。稳定 ID 不随分区和数组列号改变。
- `OctForest3D`：完整八子单元族、原子批量细化/粗化、均匀细化及树不变量检查。
  串行完整森林用于基础算法和参考测试；后续 MPI 路径使用本地叶集合。
- `AdaptiveLeafLayout3D` / `AdaptiveField3D`：Morton 顺序、稳定 ID 到 `Field3D` 列号的映射。
  布局支持不完整本地集合和空进程；串行连接和全域转移显式要求完整根覆盖。
- `AdaptiveLeafGeometry3D`：按给定叶 ID 直接生成坐标、Jacobian、逆映射、逆变度量及六面几何。
  首批支持正向仿射根六面体（含笛卡尔盒）；非仿射根节点或度量会被拒绝，避免丢弃曲率。
  可以使用与叶参考阶数不同的仿射根参考阶数。
- `OctForestConnectivityBuilder3D`：整数 dyadic 面矩形匹配、根间/周期连接、四细面 mortar、八种方形参数排列。
  `fineFaces[u_bit+2*v_bit]` 按粗面参数方向编号，`finePermutations` 从粗面子区参数映射到对应细面。
  面平衡为相邻层级差不超过一；粗化导致失衡时跳过该父单元。
- `DGSEMAMRTransfer3D`：三方向张量插值和 Gauss 节点离散 L2 限制投影；转移
  `8^level * J_leaf * Q` 后除以新权重。全域转移需要完整旧叶布局和新森林，局部 MPI 迁移应在后续使用局部父子族原语。
- `DistributedLocalLeafForest3D`：owned / face ghost / topology halo，64 位全局叶计数。
  `DistributedAdaptiveMeshStorage3D` 只生成 owned 和 face ghost 几何，halo 只保存拓扑。
- `MortonPartition3D`：每进程一个连续 Morton 区间的所有权查询，允许重复边界表示空进程；
  跨越多个进程区间的父单元不能直接视为某个进程所有。这里尚不执行 MPI 交换或自动分区。
- `Field3D::emptyWithShape`：为零 owned 单元保留变量数、节点数和零列数组；
  原有 `Field3D(vars,nodes,elements)` 仍要求正单元数，`zerosLike` 和算术保留空进程形状。

串行完整连接满足 `2*interfaces + boundaries + 5*mortars = 6*leaves`。
`buildLocal` 接收 owned + face ghost + 必要 mortar sibling halo 的局部布局；仅检查 owned 面覆盖，
不会要求无关远程单元所有面都有邻居。缺少相关 mortar 的第四块细面会报告错误。

根拓扑应保持粗且小，例如单个立方体根均匀细化六层代表 64³，八层代表 256³。
MPI 接口不保存全局叶目录；本批尚未实现分布式邻域发现、2:1 协调或迁移。

## 独立网格示例

```bash
cmake -S . -B build_3d_release -DDGSEM_ENABLE_MPI=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build build_3d_release --target dgsem3d_amr_mesh_example dgsem_test_amr_foundation_3d -j 4
./build_3d_release/dgsem3d_amr_mesh_example --degree=3 --base-level=2 --max-level=3 --output=build_3d_release/amr_mesh_smoke
```

默认区域 `[-1,1]^3`，单根、N=3、绝对层级 2～3，按球面带选择细化单元。
示例只做网格适应和多项式转移，没有物理时间推进；不是流场 MPI 程序，不应通过多进程启动。
`--periodic=1` 可检查三个方向的周期连接。示例限制层级不超过 5，避免误触大规模本机计算；底层编码上限仍为 21。

输出 `initial.vtu`、`refined.vtu`、`coarsened.vtu`，可在 ParaView 中按 `level` 着色并显示边线。
默认叶数 64 → 288 → 64，细化网格有 48 个 mortar。
每个 VTU 叶单元用一个八顶点 VTK hexahedron 表示，包含 `level`、`root_id`、`morton_path`、
`owner_rank`、`mesh_size`、`mesh_revision` 和 `q0_average`。
`root_id + morton_path + level` 共同标识一个叶单元；仅 Morton 路径本身不唯一。
输出支持局部/空布局；本批没有 PVTU 汇总、高阶流场显示或 restart 数据。

日志包括 degree、叶单元数、最小/最大层级、标量自由度、共形面/边界面/mortar 数、网格版本、
体积、多项式积分变化、节点 Linf 误差及 VTU 路径。转移验证量不是流场的物理质量误差。

## 验证

```bash
ctest --test-dir build_3d_release -R 'dgsem_test_amr_(foundation_3d|mesh_output_3d_smoke)' --output-on-failure
```

基础测试覆盖最高 Morton 位、八子单元族、操作失败不发布、周期连接、平衡传播和粗化否决；
八种根面排列的粗/细两种角色、六个面方向的节点位置/法向/面积；N=1～4 张量转移及非连续子数据限制守恒；
物理 Jacobian 加权转移、七变量重复适应、独立 theta 保持、常压常速常温异组分接触；
本地 mortar halo 完整性、空进程、64 位全局计数及所有权区间。
输出 smoke test 分别运行物理与周期边界，检查三份快照、网格数量、积分和多项式误差。

本次本机验证：Release 下新增基础/输出测试及既有 Field3D、参考单元、网格缓存、二维 AMR 事务共 6 项通过；
UBSan 单独构建的基础/输出 2 项通过；启用 MPI 的构建下同样 2 项串行基础测试通过，不能据此声称完成多进程通信验证。
另对 6 份 VTU 独立解析，检查 XML、连接编号、唯一单元 ID、体积和解析单元均值。
ASan/UBSan 组合在当前执行环境初始化超时；最小独立 ASan 程序也在进入 main 前超时，日志停在 libc interceptors 初始化。
ASan 未取得有效检查结果，不计为通过；这也不构成对本批代码存在或不存在内存错误的判断。

压力/温度保持测试只验证本批重映射的影响，不代表已有 NS 输运或未来自适应 RHS 已得到验证。
没有新建超算脚本，没有接入 checkpoint，也没有运行完整物理算例。

## 参考与下一批

- 本仓库二维 `core/2d/amr` 的稳定 ID、森林、保守转移、连接和分布式本地存储。
- [Trixi SerialTree](https://github.com/trixi-framework/Trixi.jl/blob/main/src/meshes/serial_tree.jl)。
- [Trixi 三维转移](https://github.com/trixi-framework/Trixi.jl/blob/main/src/callbacks_step/amr_dg3d.jl)。
- [Trixi 原生树三维 mortar](https://github.com/trixi-framework/Trixi.jl/blob/main/src/solvers/dgsem_tree/dg_3d.jl)。

下一批在这些固定非共形连接上接入标量和单组分 Euler 的 mortar 通量与空间残差，
先检查自由流、跨粗细面守恒和光滑精度，再接压力平衡非守恒项与 BR1。
