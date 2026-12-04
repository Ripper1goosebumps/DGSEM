# 三维 Navier–Stokes：第三批——BR1 MPI 与并行制造解

后续更新：[第四批](3d_navier_stokes_fourth_batch.md)已补曲线共形六面体 NS、自由流验证及曲线 MPI 制造解选项。下文保留第三批交付时的仿射范围记录。

## 已完成与边界

三维单组分常黏度 NS 现在支持 **Cartesian／仿射共形六面体 MPI 显式求解**，包含：

- 梯度变量迹与黏性法向通量的两阶段交换。
- 公共面的八种节点排列、周期面及规范公共尺度法向。
- 完整 Euler＋黏性＋源项 MPI RHS，源项每阶段只加一次。
- RK4、SSPRK3、Carpenter–Kennedy 2N54 的 MPI 推进。
- 全局对流／黏性 CFL、统一时间步、终止时刻截断及失败状态回滚。
- 单 rank 普通数值异常的集体报错；可复用 Euler 正性 hook 和顺序 hook。
- 独立 NS 制造解 MPI 收敛性入口，直接生成本地 Cartesian 拓扑和几何，不复制全局高阶解／网格。

当前 NS MPI 体积分只开放 **Standard 和 flux differencing（本算例为 EulerRanochaFlux3D）**。DG/FV 混合、一般曲线 NS、真实无滑移／热壁面、隐式积分仍未开放；不能把已有 Euler 的相关能力直接视为已完成 NS 验证。本批无 checkpoint、无调度脚本，也不新增 VTU/PVTU 输出。

保留前两批串行 API 与算例，未修改既有 Euler 的数值公式或算例参数。共享 MPI 缓存增加面数据交换入口；原守恒变量交换语义不变。

## Trixi 对应与实际通信

参考固定版本 `7412b4ecc69250bd50463a4b387fa80b8fb3f0c9` 的 [dg_3d_parabolic_parallel.jl](https://github.com/trixi-framework/Trixi.jl/blob/7412b4ecc69250bd50463a4b387fa80b8fb3f0c9/src/solvers/dgsem_p4est/dg_3d_parabolic_parallel.jl)：梯度迹与散度通量分别通信，第二阶段投影为公共面法向通量，注意副侧方向。本批没有复制其曲线／非共形 mortar 实现。

一次完整 RK RHS 的通信顺序是：

1. Euler 守恒变量 `U` 面交换，计算对流数值通量。
2. 黏性阶段一：交换 `W=(rho,u,v,w,T)`，用 `W*=(W_L+W_R)/2` 完成 BR1 物理梯度。
3. 黏性阶段二：本地用完整梯度计算三方向黏性通量，但**只发送面上的五分量 `Fv·nJ`**，不发送整块体积梯度或十五分量通量。

第二阶段每侧发送相对自己规范外法向的通量；接收后取 `0.5*(local_flux-remote_flux)`，先反向再平均。节点接收数据已经按本地面顺序排列，两侧得到相反的数值通量。提升时扣除本地内部尺度法向通量，保证离散守恒。

`MPIInterfaceExchangeCache3D::exchangeFaceData` 复用原邻居表、排列、通信缓冲和 ghost 存储。缓存构造时一次交换公共几何，之后每个 RK 阶段复用；一次只能有一个活动交换。返回的 ghost 引用会在下次交换时覆盖，不能跨阶段保存引用。

当前各通信阶段同步完成后再进入下一个阶段，未宣称已经实现 NS 通信／计算重叠。错误同步也增加了一定归约开销；本批重点是分布式正确性，不是强扩展性能结论。

## API 与安全约定

MPI BR1 必须用包含分区面元数据的构造函数：

```cpp
dgsem::StaticElementPartition3D partition(Kx, Ky, Kz, rank, ranks);
auto local = dgsem::buildStaticLocalCartesianMesh3D(
    0, 1, 0, 1, 0, 1, Kx, Ky, Kz, reference, partition,
    dgsem::CartesianPeriodicFaces3D{true, true, true});
dgsem::MPIInterfaceExchangeCache3D exchange(local, reference, communicator);
auto br1 = std::make_shared<dgsem::BR1ParabolicOperator3D>(
    reference, local, diffusion);
// Euler spatial operator must use local.meshPtr(), the identical Mesh3D object.
dgsem::DGHyperbolicParabolicOperator3D ns(euler, br1);
dgsem::DGHyperbolicParabolicSolver3D solver(ns, rk);
double dt = solver.estimateGlobalHyperbolicParabolicDt(
    state, cfl, cflParabolic, communicator);
solver.advanceOneStepWithMPIInterfaceFaces(state, time, dt, local, exchange);
```

也可使用 `solveWithMPIInterfaceFaces`（固定 dt）或 `solveWithGlobalCflAndMPIInterfaceFaces`。这两种完整求解接口内部各构造一次通信缓存。单步接口使用调用者保存的缓存，不要每个阶段重新构建它。

空间接口同时保留 MPI 的完整 RHS、独立 Euler RHS、独立黏性 RHS；BR1 另有独立 MPI 梯度接口，便于定位问题。缓存会检查网格对象、参考阶数、分区 rank／size 和活动交换状态。

仍禁止用仅接收 `meshPtr()` 的串行 BR1 构造函数处理带 MPI 边界名的网格；带分区面的对象也不能调用串行梯度／RHS。MPI 面不是物理边界，不经过物理边界 registry。暂不支持空 rank，请确保分区后每个 rank 至少有一个单元。

所有 MPI 方法须在同一 communicator 上由全部 ranks 按相同顺序调用。时间与步长必须一致，CFL 约束取全局最小值，误差与守恒量取全局归约。

梯度转换、局部体积／边界／源项计算、黏性通量准备和阶段 hook 分段同步错误。单个 rank 抛出普通异常时，所有 ranks 报告首个失败 rank 及阶段上下文；不会让其他 ranks 直接进入下一阶段交换。求解器失败后所有 ranks 的调用者状态回滚；直接调用低存储积分器无回滚保证。

NS MPI 对 `SequentialHyperbolicStageHook3D` 逐个子 hook 同步错误，防止前一个局部 hook 失败后其他 ranks 已进入正性限制器的 collective。自定义 `applyWithMPI` 本身仍须符合 collective-safe 契约。**不保证恢复进程被杀、OOM、硬件或 MPI 传输故障**；也不保证任意错误的外部拓扑构造都能集体恢复。网格／通信计划须先合法建立。

## 独立 MPI 制造解算例

入口：`examples/3d/navier_stokes/convergence_study_3d_navier_stokes_mms_mpi.cpp`；复用第二批 `manufactured_solution_3d.hpp`，密度、三个速度、温度均变化，压力为 `rho*T`，解析源项包含黏性应力和热传导。

默认参数：`N=3`，`K=10,20,40`，周期域 `[0,1]^3`，`t_end=0.2`，`gamma=1.4`，`mu=0.01`，`Pr=0.72`，双 CFL 均 `0.15`，RK4，Ranocha flux differencing，Rusanov 面通量，BR1 黏性项。黏性 CFL 继续使用第二批的保守 `(N+1)^4` 缩放，未因 MPI 改动数值方法。

默认 CSV：`docs/results/3d/navier_stokes/mms_mpi/ns_mms_3d_mpi_convergence.csv`，由 rank 0 写；可用 `--csv=path` 指定，或 `--csv=` 关闭。建议每次超算运行使用独立结果路径，避免覆盖以前的数据。

超算编译／运行命令示例（不是作业脚本）：

```sh
cmake -S . -B build_ns_mpi -DCMAKE_BUILD_TYPE=Release \
  -DDGSEM_ENABLE_MPI=ON -DCMAKE_CXX_COMPILER=mpicxx
cmake --build build_ns_mpi --target dgsem3d_navier_stokes_mms_convergence_mpi -j 8
yhrun -n 512 ./build_ns_mpi/dgsem3d_navier_stokes_mms_convergence_mpi \
  --degree=3 --meshes=10,20,40 --t-end=0.2 \
  --mu=0.01 --prandtl=0.72 --cfl=0.15 --cfl-parabolic=0.15 \
  --integrator=rk4 --volume-form=ranocha \
  --csv=docs/results/3d/navier_stokes/mms_mpi/my_run/convergence.csv
```

使用已分配的资源运行；其他平台可用相应 MPI launcher。默认最粗网格仅 `10^3=1000` 单元，不能用 1024 ranks；512 ranks 虽可用，但最粗网格每 rank 单元很少，通信开销可能占主导。实际核数还应考虑分区形状与性能，不是越多越快。

支持 `--integrator=ssprk3|ck2n54`、`--volume-form=standard` 和其他阶数／递增网格列表。本机没有执行默认完整 `10^3→40^3,t=0.2` 研究。

### 日志／误差归约

仅 rank 0 打印和写 CSV，沿用第二批及原三维收敛日志：

- `degree, mpi_ranks, Kx/Ky/Kz, dofs, mesh_size, time`，DOFs 包括五个守恒变量，时间用固定小数。
- 各变量 RMS L2／Linf、综合 RMS L2、最大 Linf、综合和各变量的 L2／Linf 观测阶及理论空间阶 `N+1`。
- 密度／压力的全局范围、全局质量变化、全局对流／黏性时间步、实际 dt 范围、步数、各 rank 最大耗时。

RMS L2 按各 rank 的局部体积加权归约后除以全域体积；**不是直接平均各 rank 的 RMS**。Linf 是全局分析节点的最大绝对误差，不是 RMS。误差分析阶数仍为 `2N+3`。首层观测阶为 CSV `nan`，只报告阶数，不自动判断通过／失败。

`mass_change` 是带制造源项时的原始离散积分变化，不是扣除源项后的守恒误差，解释同第二批。

## 本机验证

```sh
cmake --build build_mpi --target dgsem_test_navier_stokes_mpi_3d dgsem3d_navier_stokes_mms_convergence_mpi -j 4
ctest --test-dir build_mpi \
  -R '^dgsem_test_navier_stokes_(mpi_3d|mms_mpi_3d_.*_smoke)$' --output-on-failure
```

新增四进程底层测试覆盖串行／MPI 梯度和 RHS 对照、周期守恒、五分量／单分量面数据切换、两类体积分、三种 RK、正性 hook、顺序 hook 单 rank 失败、状态回滚、全局双 CFL、固定／CFL 完整求解和末步截断、零黏度精确退化为已有 Euler MPI RHS，以及全部八种面排列（双进程子 communicator）。参考全局网格只用于这些极小测试，生产例子不复制全局网格。

七项制造解 smoke 覆盖 RK4 的 1／2／4 ranks、SSPRK3、2N54、Standard 体积分和 `3^3→6^3` 的不均匀分区；其余使用 `2^3→4^3`，均仅到 `t=0.002`。

同一 RK4 smoke 的 `K=4` 综合 RMS L2：1 rank 为 `9.3021081450276e-4`，2／4 ranks 只在约 `1e-16` 的绝对量级上不同；观测阶约 `3.581944`。这是并行一致性与短时通路验证，不是正式 NS 空间精度认证，也不是超算强扩展测试。

2026-10-16 本机检查：Release 构建中相关串行／MPI 回归合计 32 项通过；MPI-enabled UBSan 构建中新增八项 MPI 测试加既有三维对流 MPI 回归合计九项通过；MPI-disabled UBSan 的六项相关串行测试也通过。UBSan MPI 首次被沙箱套接字权限阻止启动，获得本地进程间通信权限后上述测试全部完成。未重复运行已知在本机初始化阶段自旋的 ASan，不声称通过 ASan 检查。

后续再独立推进曲线 NS 度量／边界验证和真实黏性壁面，并用正式 NS 收敛性、黏性 TGV 等算例验证；不要把本批 MPI 接通等同于这些能力都已完成。
