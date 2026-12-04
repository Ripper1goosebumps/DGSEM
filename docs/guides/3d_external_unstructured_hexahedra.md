# 三维外部共形非结构六面体网格

本阶段把三维 DGSEM 从逻辑笛卡尔拓扑扩展到外部共形六面体拓扑。第一版只接受六面体；四面体、三棱柱、混合单元、非共形面和 AMR 不属于本接口。

## 数据流

外部文件由 `readExternalHexMesh3D` 读取，MPI 程序使用 `readExternalHexMeshDistributed3D`。MPI 版本只由 rank 0 读取一次文件，然后广播文本并在各 rank 上执行同一套严格校验，避免所有 rank 同时访问文件系统。初始化时拓扑仍会复制到各 rank；求解阶段只保留本 rank 的高阶几何和解列。

导入后依次执行：

1. 将任意持久化节点、单元和面 ID 映射为内部连续的零基索引；
2. 校验每个六面体的 8 个角点和每个单元的 6 个面是否完整；
3. 从相邻面四个共享角点自动推断 `FacePermutation3D`；
4. 校验高阶共形面节点坐标，以及周期面的平移关系；
5. 在解节点上重建 invariant-curl 度量并同步公共面缩放法向量；
6. 根据单元邻接图生成确定性的平衡分区；
7. 复用现有 MPI trace、DGSEM 空间算子和 PVTU。

原始持久化 ID 保存在 `MeshTopology3D::globalNodeIds`、`globalElementIds` 和 `globalFaceIds` 中。PVTU 的 `global_element_id` 优先输出外部持久化单元 ID。

## 角点、局部面与高阶节点顺序

六面体角点使用参考坐标顺序：

| 角点 | \((r,s,t)\) |
|---:|:---:|
| 0 | \((-1,-1,-1)\) |
| 1 | \(( 1,-1,-1)\) |
| 2 | \(( 1, 1,-1)\) |
| 3 | \((-1, 1,-1)\) |
| 4 | \((-1,-1, 1)\) |
| 5 | \(( 1,-1, 1)\) |
| 6 | \(( 1, 1, 1)\) |
| 7 | \((-1, 1, 1)\) |

局部面编号为：0=`left`，1=`right`，2=`bottom`，3=`top`，4=`back`，5=`front`。每个面的四角点均按面张量坐标 `(00,10,11,01)` 排列。相邻单元可以使用不同的局部坐标方向；导入器会由角点集合自动推断交换 `u/v` 和两个翻转，共八种面排列，不要求网格生成器额外写方向符号。

几何阶数为 \(N_g\) 时，每个单元必须给出 \((N_g+1)^3\) 个 LGL 几何节点，顺序为

\[
i+(N_g+1)\bigl(j+(N_g+1)k\bigr),
\qquad i,j,k=0,\ldots,N_g.
\]

也就是说 `i`/`r` 方向最快。若外部网格工具使用等距节点、Gauss 节点或其他节点顺序，应在转换程序中先插值并重排到上述 LGL 顺序。

## `DGSEM_HEX_MESH_V1` 文件格式

文件是空白符分隔的文本，段落顺序固定：

```text
DGSEM_HEX_MESH_V1
geometry_degree Ng
nodes number_of_nodes
node_id x y z
...
elements number_of_elements
element_id node0 node1 node2 node3 node4 node5 node6 node7
...
faces number_of_faces
face_id primary_element primary_local_face secondary_element secondary_local_face boundary_name
...
geometry_nodes number_of_elements
element_id
x y z
... exactly (Ng+1)^3 rows
periodic_pairs number_of_pairs
pair_id primary_face_id secondary_face_id translation_x translation_y translation_z
...
end
```

内部面使用 `boundary_name=---`。物理边界面使用 `secondary_element=-1`、`secondary_local_face=-1` 并给出非空边界名。周期面仍各自保留为边界面，再在 `periodic_pairs` 段中显式配对。示例文件见 `tests/data/3d/two_rotated_hexes.mesh`，其中第二个单元的局部坐标绕 x 轴旋转了 90 度，用于检查非平凡面排列。

## 网格质量检查

`analyzeHexMeshQuality3D` 和验证程序输出：

- 单元、内部面、边界面和周期面对数；
- Jacobian 最小值与最大值；
- 非正 Jacobian 节点和单元；
- 最小物理尺度；
- 最大局部长宽比（几何 Jacobian 奇异值之比）；
- 共形面高阶坐标最大不匹配；
- 周期面平移后的最大不匹配；
- 离散度量恒等式残差。

高阶几何构造遇到非正 Jacobian 时会立即报告内部单元号、节点号和 Jacobian 值。共形高阶节点不一致、周期面不匹配、重复面、未覆盖单元面、非流形面以及重复持久化 ID 都会在进入求解器前被拒绝。

## 图分区与 MPI

`buildBalancedGraphElementOwners3D` 从普通内部面和周期面对建立邻接图，使用确定性的递归 BFS 切分。每个 rank 的单元数相差不超过 1，并尽量让图上相邻单元保持在同一分区。日志同时给出：

- 每个 rank 的最小/最大单元数；
- 被切开的普通内部面数；
- 被切开的周期面对数；
- 实际通信 rank 对数。

`StaticElementPartition3D` 的图分区模式支持非连续全局单元索引；已有 `buildStaticLocalMesh3D`、MPI 面状态交换、公共面度量交换和 PVTU 均直接复用该所有权表。

## 运行验证程序

串行或单 rank：

```bash
./build_3d_release/dgsem3d_imported_hex_mesh_mpi_example \
  tests/data/3d/two_rotated_hexes.mesh 3
```

MPI：

```bash
mpirun -n 2 ./build_mpi/dgsem3d_imported_hex_mesh_mpi_example \
  tests/data/3d/two_rotated_hexes.mesh 3
```

第二个参数是解多项式阶数，默认 `N=3`。这个程序只做网格与常数自由流验证，不推进大型物理算例。

运行日志包括：网格路径与格式、几何阶数、解阶数、MPI ranks、分区负载范围、跨进程面统计、完整网格质量指标，以及线性对流常数自由流残差。它不输出误差收敛阶，因为这不是收敛性算例；自动测试中另有 `N=2` 的周期线性对流网格加密，观测阶数趋近理论三阶。

## 当前边界

- 导入接口只支持共形六面体；
- 几何节点必须已经转换到张量 LGL 顺序；
- 初始化阶段的完整拓扑目前在各 rank 复制，局部解和高阶几何才按图分区保存；
- 图分区是仓库内置的确定性算法，不依赖 METIS/ParMETIS。超大外部网格后续可增加并行二进制读取和 ParMETIS/PT-Scotch 后端，但不会改变求解器侧接口。
