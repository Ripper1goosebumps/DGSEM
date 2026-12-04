# 单组分三维 NS 的 DG/FV 激波捕捉

本批将已有 Euler 的 Hennemann–Gassner（HG）混合体积分接入完整三维 NS，覆盖串行、MPI、BR1、三个显式 RK 方法和阶段正性限制。新增独立可执行文件：

```text
dgsem3d_navier_stokes_shock_capturing_mpi
```

已有导热、Couette、Poiseuille、MMS、TGV 等算例的默认数值设置保持原样。新功能可在组合算子中直接使用，不依赖这个驱动。

## 离散方法与 Trixi 对应

参考 Trixi 的两个接口思想：

- [Hyperbolic–parabolic semidiscretization](https://trixi-framework.org/TrixiDocumentation/stable/tutorials/parabolic_terms/)：分别构造对流和物理扩散，在每个 RK 阶段相加；边界也分别配套。
- [VolumeIntegralShockCapturingHG](https://trixi-framework.org/TrixiDocumentation/stable/reference-trixi/#Trixi.VolumeIntegralShockCapturingHG)：用 HG 指示器在高阶 DG 与子单元 FV 对流体积分之间混合，面通量保持公共守恒通量。

本仓库继续使用已有实现：指示变量为 `rho*p`，可做一次邻居 `max(alpha_local, 0.5*alpha_neighbor)` 平滑；邻居包括跨 MPI 面的单元。默认高阶体通量为 `EulerRanochaFlux3D`，子单元通量和单元面通量分别可选 Rusanov/HLLC。

组合关系为

\[
R_{NS}=R_{h,\mathrm{surface}}+
 (1-\alpha)R_{h,\mathrm{DG,volume}}+
 \alpha R_{h,\mathrm{FV,volume}}+R_{v,\mathrm{BR1}}+S.
\]

此式针对默认高阶体积分与 HG 高阶体积分相同的设置。使用 HG 的独立 `defaultVolumeIntegral` 时，`alpha=0` 单元采用该默认体积分。**BR1 应力和热传导始终完整保留，不乘 `1-alpha`。** `full-fv` 也只是将对流体积分全部切为 FV，物理黏性仍为 BR1；它不是低阶 FV 黏性求解器。

当前物理模型：单组分理想气体，五个守恒量，常动力黏度、常 Prandtl 数、Stokes 假设，气体常数 `R=1`。三种子单元重构复用 Euler 路径：

| 参数 | 含义 |
|---|---|
| `first-order` | 分片常数子单元状态，默认 |
| `muscl-minmod` | 原始变量 MUSCL，minmod 斜率 |
| `muscl-mc` | 原始变量 MUSCL，MC 斜率 |

MUSCL 只重构单元内部子单元界面，单元外层子单元延续已有分片常数边界处理。这里的 FV 是 LGL 权重对应的子单元通量差分，不能将每个 DG 自由度解释为等体积笛卡尔 FV 单元。

## RK、正性和失败处理

- `rk4`、`ssprk3`、`ck2n54` 均在各自阶段重新计算 HG 对流项、BR1 梯度、物理黏性散度及源项。
- 阶段正性限制器复用 `EulerPositivityPreservingHook3D`：先密度、后压力，向实际 `J` 加权单元均值缩放整个守恒向量，保持五个单元守恒积分；不做逐点密度/压力裁剪。
- 单步时间步取 `min(dt_hyperbolic, dt_parabolic, t_end-time)`，两个 CFL 分别可配置，末步截断。
- 新增 `advanceOneStepWithRetry` / `advanceOneStepWithMPIInterfaceFacesAndRetry`。只有阶段限制器报告 `EulerPositivityFailure3D` 才回滚并缩步，重新计算整个 NS 时间步。
- MPI 会在所有进程保留该异常分类；一般输入错误、通量/边界回调错误、非有限阶段等直接同步失败，不被无条件重试掩盖。重试参数须在所有进程一致。
- 耗尽次数或下一步长低于下限时，输入状态仍保持失败前的值。调用方必须用返回的 `acceptedTimeStep` 增加时间。
- 常规 `advanceOneStep` 和已有 `solve*` 不自动启用重试。新的激波驱动显式调用重试接口。

MPI HG 指示器的局部计算、邻居交换前准备和交换后处理，以及 FV 局部计算现在均有阶段错误同步。这样可以避免某个进程因坏状态先抛异常、其余进程继续等待下一次通信。自定义带内部通信的体积分/钩子仍须自行遵循相同通信顺序与错误同步约定；无法恢复进程被操作系统杀死、OOM 或 MPI 传输故障。

阶段正性限制与双 CFL 是当前的稳定化组合，不构成对任意黏度、任意网格、任意大步长的完整 NS 正性或熵稳定数学保证。

## 新增驱动中的三个模式

统一区域为 `[0,1]^3`，Cartesian 六面体，默认 `N=3`，`32^3` 单元。

| 模式 | 初始原始变量 | 边界 | 默认终止时间 |
|---|---|---|---|
| `sod` | `x<0.5`: `(rho,u,v,w,p)=(1,0,0,0,1)`；其余 `(0.125,0,0,0,0.1)` | x 两端分别匹配左右静止状态的特征远场及外推黏性处理；y,z 周期 | `0.15` |
| `blast` | 中心 `(0.5,0.5,0.5)`，半径 `0.2` 球内 `rho=1,p=10`，球外 `rho=1,p=1`，速度均为零 | 六面周期 | `0.05` |
| `uniform` | `(rho,u,v,w,p)=(1,0.2,-0.1,0.05,1)` | 六面周期 | `0.15` |

`sod` 是三维网格上的一维黏性激波管退化测试；`blast` 使三个方向的激波/黏性项同时工作，用于检查实现和加密趋势，未将其命名为某篇论文的物理基准。球形爆破若延长时间，必须考虑波进入周期边界后的相互作用。

**当 `mu>0` 时 Euler Sod 的分段解析解不是此 NS 激波内部结构的精确解。** 驱动不输出伪造的 NS 解析误差、收敛阶或自动合格判断。先做方法对照和网格加密，精确黏性激波剖面基准可另行建立。`mu=0` 提供 Euler 退化对照。

主要默认参数：`gamma=1.4`、`mu=0.001`、`Pr=0.72`，HG `alpha_max=0.5, alpha_min=0.001`、邻居平滑开启，Ranocha DG + 一阶 Rusanov FV，面 Rusanov，SSPRK3，`CFL_h=0.08, CFL_v=0.1`，密度/压力阈值均 `1e-12`，最多 8 次尝试，每次步长乘 `0.5`，重试步长下限 `1e-14`。默认不输出文件；显式设置 `--output-dir` 开启 CSV，`--vtk=true` 开启最终快照。

## 日志与文件

日志头列出物理模型、网格、阶数、MPI 进程数、五变量 DOF 总数、体积分、表面/子单元通量、重构、指示器、正性阈值、重试策略、边界、时间范围和双 CFL。

初始/进度/最终行包括：

- 普通十进制 `time`、步数、墙钟时间。
- 全局密度、压力、温度最小值和最大值。
- 当前 `alpha_max`、`alpha_mean`、`active_fraction`。
- `dt_hyperbolic`、`dt_parabolic`、实际接受的 `dt_accepted`；`mu=0` 时抛物步长为 `inf`，表示不施加扩散约束。
- 累计限制的单元阶段次数、累计被拒绝的时间步尝试数。
- 质量/总能量相对初始的变化，以及五个守恒量的瞬时数值收支残差。

`ns_shock_capturing_3d_mpi_history.csv` 同时保存五个守恒量的原始变化、各面净流出通量、瞬时收支、密度/压力各自限制次数、失败次数及物理/方法参数。限制统计包含初始检查和失败尝试，是单元阶段累计数，并非不同单元的去重数量。

这里的 `rate_balance = integral(RHS) + net_outward_numerical_flux`（当前驱动无源项），是**瞬时半离散守恒检查**，不是时间积分后的守恒误差。`sod` 开放边界的质量/动量/能量原始变化允许包含边界输运；周期 `blast`/`uniform` 则可直接考察总守恒量漂移。

可选最终二进制 VTU/PVTU 保存 `density, velocity_x, velocity_y, velocity_z, pressure, temperature, alpha`，包含时间元数据与分区信息；相邻单元独立保存点，不人为抹平 DG 间断。仅保存最终时刻，不产生初始或中间快照，也不写 checkpoint。

## 构建与运行命令

```bash
cmake -S . -B build_mpi -DDGSEM_ENABLE_MPI=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build_mpi --target dgsem3d_navier_stokes_shock_capturing_mpi -j

# 小规模接通检查；不是完整精度/激波分辨率验证
mpirun -n 4 build_mpi/dgsem3d_navier_stokes_shock_capturing_mpi \
  --problem=blast --elements=4 --t-end=0.003 --log-interval=1 \
  --output-dir=docs/results/3d/navier_stokes/ns_shock_smoke --vtk=true

# 超算上的三维球形高压区：调度系统的启动命令可替换 mpirun
mpirun -n 1024 build_mpi/dgsem3d_navier_stokes_shock_capturing_mpi \
  --problem=blast --degree=3 --elements=64 --mu=0.001 --prandtl=0.72 \
  --t-end=0.05 --volume-form=hybrid --reconstruction=first-order \
  --cfl=0.08 --cfl-parabolic=0.1 --log-interval=100 \
  --output-dir=docs/results/3d/navier_stokes/blast_hg --vtk=true

# 黏性激波管；横向可用较少单元，但全局单元数必须不少于进程数
mpirun -n 64 build_mpi/dgsem3d_navier_stokes_shock_capturing_mpi \
  --problem=sod --elements-x=64 --elements-y=8 --elements-z=8 \
  --t-end=0.15 --mu=0.001 --output-dir=docs/results/3d/navier_stokes/sod_hg
```

完整参数见 `--help`。可将 `--volume-form=full-fv` 作为更耗散对照；在保持物理参数与网格相同的前提下，比较 `muscl-minmod`、`muscl-mc`、HLLC 和加密结果。`ranocha`/`standard` 不含 DG/FV 激波稳定化，主要供光滑/退化对照，不建议直接用作强激波默认配置。

## 验证覆盖

- 单进程、四进程，Cartesian 和周期曲线网格。
- HG 跨进程平滑与串行一致；有激活单元与被平滑的远端邻居。
- Rusanov/HLLC × 三种重构 × HG/full-FV，完整 NS RHS 的 MPI/串行一致性、五变量周期守恒、源项只加一次。
- `mu=0` 的 RHS 和 RK4/SSPRK3/2N54 阶段推进与 Euler 路径完全一致；`alpha=0` 恢复原 NS 离散。
- 非零黏性下，切换对流混合不会缩放或移除 BR1 项。
- 六面真实无滑移绝热壁面下，HG 激活时的串行/MPI RHS 与三个 RK 方法一致，封闭静止绝热盒保持质量和总能量收支。
- 实际压力欠冲的正性缩放保守性；实际坏单元均值引发正性失败后的全步回滚、缩步重算、重试耗尽/步长下限、一般异常不重试、MPI 参数不一致同步失败。
- 指示器坏状态、FV 通量的单进程异常同步退出，交换缓存可以继续使用。
- 新驱动小网格 1/2/4 进程 smoke，CSV 字段与十进制时间、正状态、HG 激活、瞬时守恒收支、最终 PVTU/二进制 pieces 和错误参数检查。

本机只执行这些小规模回归与 smoke；生产网格与较长物理时间由超算验证。
