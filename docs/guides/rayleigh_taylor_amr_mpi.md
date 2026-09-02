# Rayleigh--Taylor Instability：MPI + AMR 超算算例

本算例对照 Doehring 等人《Volume Term Adaptivity for Discontinuous
Galerkin Schemes》5.2.1 节及作者公开的 `paper-2026-vta` 复现仓库，并结合
本仓库已有的二维 Euler、分布式 quad-forest AMR、2:1 mortar、Morton
负载均衡和逐 RK stage 限正接口实现。程序只提供源码、输出和续算接口；应在
超算的编译/计算环境中执行，本仓库不生成 Slurm 文件。

## 方程、初值与重力源

区域为

\[
(x,y)\in[0,0.25]\times[0,1],
\]

x 方向周期，y 方向非周期。初始压力为静水平衡分段函数

\[
p(y)=\begin{cases}
3-2y,&y\ge 0.5,\\
2.5-y,&y<0.5,
\end{cases}
\]

密度在下层为 1、上层为 2。默认按照作者 Trixi 脚本用
`tanh(1000(y-0.5))` 平滑界面，避免界面恰好落在单元边界时的取值歧义；
`--sharp-interface` 可切换到论文式分段密度。速度为

\[
v_x=0,\qquad
v_y=k\sqrt{\gamma p/\rho}\cos(8\pi x)\sin^6(\pi y).
\]

重力源在每个 Runge--Kutta stage、每个 GLL 节点上计算：

\[
s(U)=(0,0,g\rho,g\rho v_y)^T,\qquad g=-1.
\]

这不是整步之后的算子分裂修正；源项和对流 RHS 使用同一个 stage 状态与
stage 时间。

## 论文、Trixi 与本仓库的比较

| 项目 | 论文正文 | 作者 Trixi v0.15.8 复现脚本 | 本仓库默认 |
|---|---:|---:|---:|
| 区域 | `[0,0.25] x [0,1]` | 相同 | 相同 |
| 根网格 | 2 x 8 | `trees_per_dimension=(2,8)` | 2 x 8 |
| 最细层 | 5 | 5 | forest level 5，等效 64 x 256 |
| 多项式次数 | p=3 | p=3 | p=3 |
| 比热比 | **5/3** | **1.4** | **1.4**；`--gamma 1.6666666666666667` 可用论文值 |
| 扰动系数 k | **-0.025** | **+0.025** | **+0.025**；`--perturbation -0.025` 可用论文值 |
| 密度界面 | 分段跳跃 | `tanh`，slope=1000 | 默认 `tanh`；可选 sharp |
| 表面通量 | HLL | HLL | `HLLFlux2D` |
| 无冲击单元体积项 | weak form | weak form | `StandardVolumeIntegral2D` |
| 受扰高阶体积项 | Ranocha FD | Ranocha FD | 相同 |
| 低阶子单元项 | 二阶 FV + MC limiter | `PureLGLFiniteVolumeO2` + MC | 默认一阶 LGL FV + HLL；`--subcell-fv-order 2` 选择 O2-inner + MC + primitive + HLL |
| HG 指示器 | density，alpha 0.001--0.5 | 相同，不跨面平滑 | 相同 |
| AMR 指示器 | Löhner density | base=0、max=5、threshold=0.1 | 相同，wave filter=0.2 |
| AMR 间隔 | 20 steps | 20 steps | 20 steps |
| 时间推进 | 自适应 9-stage RK | RDPK3SpFSAL49，tol=1e-6 | 相同方法和容差，另加 CFL=0.9 安全上限 |
| y 边界 | 弱施加 Dirichlet | 下边界 Dirichlet；上边界固定静水压力、其余量取内部值 | 按 Trixi 实现 |
| 并行方式 | 线程算例 | 线程 + P4est | MPI 分布式 AMR + 动态重分区 |

正文与公开复现脚本在 `gamma`、扰动符号和密度平滑上并不一致。默认参数选择
可直接执行的作者复现脚本，因为它还包含正文未给出的稳健上边界处理；所有正文
差异都保留为命令行选项。仓库现在同时提供一阶常值子单元 FV 和与 Trixi
复现脚本一致的 `O2-inner` MUSCL--MC 重构。后者在 Euler 原始变量
`(rho,vx,vy,p)` 上重构，使用非均匀 GLL 子单元几何，并且只重构单元
内部的子单元界面；靠近 DG 单元边界的子单元仍为常值。因此 Trixi 将该实现
称为 O2，但 `inner` 边界处的常值回退意味着整体形式阶不一定严格达到二阶。
若某个重构界面出现非有限值或非正密度/压力，本实现仅在该界面局部回退到
一阶左右状态，防止无效状态进入 HLL 求解器；正常的正性 RTI 状态下不应触发。
一阶分支更耗散、通常更稳健，可能把细尺度卷吸抹得更平；MC 分支预期
保留更多混合层结构，但每次低阶体积项计算需要额外的变量转换、斜率限制和重构。

Trixi 的 `ControllerThreeLevel` 在这个脚本中没有显式指定中间层，实际默认
`med_level=base_level=0`、`med_threshold=0`：Löhner 值大于 0.1 时逐级细化到
L5；值处于 `(0,0.1]` 时保留当前层；只有回到 0 才请求粗化。本仓库使用相同
严格大于判定，并保持全局 2:1 平衡。

## 超算编译

在超算登录/编译节点加载平台提供的 C++、CMake 和 MPI 环境后执行：

```bash
cmake -S . -B build_hpc \
  -DDGSEM_ENABLE_MPI=ON \
  -DCMAKE_BUILD_TYPE=Release
cmake --build build_hpc \
  --target dgsem2d_euler_rayleigh_taylor_amr_mpi_example \
  -j
```

没有在本地替你编译或运行本算例。

## 超算运行命令

下面仅给 MPI 程序命令，不包含任何调度脚本：

```bash
mpiexec -n 32 \
  build_hpc/dgsem2d_euler_rayleigh_taylor_amr_mpi_example \
  --root-nx 2 --root-ny 8 \
  --degree 3 --max-level 5 \
  --amr-interval 20 \
  --gamma 1.4 --perturbation 0.025 \
  --subcell-fv-order 1 \
  --cfl 0.9 --abs-tol 1e-6 --rel-tol 1e-6 \
  --t-end 3 \
  --output-dir /scratch/$USER/dgsem_runs/rti_amr_mpi \
  --checkpoint /scratch/$USER/dgsem_runs/rti_amr_mpi/final.restart \
  --require-amr
```

若要严格采用论文正文的三个差异参数：

```bash
mpiexec -n 32 \
  build_hpc/dgsem2d_euler_rayleigh_taylor_amr_mpi_example \
  --gamma 1.6666666666666667 \
  --perturbation -0.025 \
  --sharp-interface \
  --subcell-fv-order 2 \
  --t-end 3 \
  --output-dir /scratch/$USER/dgsem_runs/rti_paper_parameters \
  --checkpoint /scratch/$USER/dgsem_runs/rti_paper_parameters/final.restart
```

最细均匀网格等效为 64 x 256 个单元，每单元 16 个 GLL 节点、4 个守恒量。
建议先用 16--32 个 MPI rank；只有通过强缩放测试确认通信仍能摊薄时再增加
rank。MPI 启动器名称、进程绑定和环境变量以具体超算的 MPI 文档为准。

## 一阶与 MC 子单元重构对比

已有 `batch_001` 是一阶基线时，不要覆盖它。在同一个可执行文件上只改变
`--subcell-fv-order` 和输出目录，即可运行 MC 对照组：

```bash
mpiexec -n 64 \
  build_hpc/dgsem2d_euler_rayleigh_taylor_amr_mpi_example \
  --root-nx 2 --root-ny 8 \
  --degree 3 --max-level 5 \
  --amr-interval 20 \
  --gamma 1.4 --perturbation 0.025 \
  --subcell-fv-order 2 \
  --cfl 0.9 --abs-tol 1e-6 --rel-tol 1e-6 \
  --t-end 3 \
  --output-dir /scratch/$USER/dgsem_runs/rayleigh_taylor_amr_mpi/batch_002 \
  --checkpoint /scratch/$USER/dgsem_runs/rayleigh_taylor_amr_mpi/batch_002/final.restart \
  --require-amr
```

若要重新生成可严格比较的一阶基线，使用完全相同的命令，只把阶数改为
`--subcell-fv-order 1`、目录改为 `batch_001_repeat`。不建议从一阶 checkpoint
续算二阶组，因为这样前半段演化仍来自一阶离散；两组都应从 `t=0`
独立起算。比较时重点看中央下落尖峰长度、两侧 Kelvin--Helmholtz 卷吸层数量与
清晰度、AMR 叶单元数、HG 活跃区域以及总运行时。

## 续算

checkpoint 采用 MPI-IO；相同网格和离散参数下，可用不同 rank 数读取并重新
分区。`--t-end` 是绝对终止时间：

```bash
mpiexec -n 64 \
  build_hpc/dgsem2d_euler_rayleigh_taylor_amr_mpi_example \
  --restart /scratch/$USER/dgsem_runs/rti_amr_mpi/final.restart \
  --t-end 4 \
  --output-dir /scratch/$USER/dgsem_runs/rti_amr_mpi_t4 \
  --checkpoint /scratch/$USER/dgsem_runs/rti_amr_mpi_t4/final.restart
```

续算时必须继续传入与原计算一致的 `--gamma`、`--gravity`、`--perturbation`、
以及 `--subcell-fv-order`、
多项式次数、根网格和最大层级；checkpoint 只保存场、网格和时间推进进度，不
替代算例配置。

## 输出与判断标准

最终目录包含：

- `rayleigh_taylor_amr_solution_rankXXXX.csv`：各 rank 的全部叶单元/GLL
  节点，含坐标、密度、速度、压力、HG 混合系数和稳定 Cell ID；
- `rayleigh_taylor_amr_solution_manifest.csv`：rank 文件清单及全局参数；
- 可选 `final.restart`：分布式续算文件；
- 标准输出：接受/拒绝步数、RHS 次数、AMR/迁移统计、最小密度/压力和净质量变化。

首先检查所有 rank 正常结束，`rho_min`、`p_min` 为正，运行期存在 AMR changed
cycles。上下边界不是严格无穿透壁面，输出的净质量变化只作为诊断量，不能单独
当作守恒误差。到 `t=3` 时，密度界面应形成
关于 `x=0.125` 对称的中央下落重流体尖峰与两侧上升轻流体卷吸；最细网格应
主要跟随混合层，而非持续堆积在上下边界。若顶/底边界出现大面积无物理细化，
优先核对是否误改了专用上边界或初值平滑设置。

## 对照来源

- 论文：<https://arxiv.org/abs/2603.24189>
- 作者复现仓库：<https://github.com/DanielDoehring/paper-2026-vta>
- 对照脚本：`5_NumericalExamples/5_2_WF-FD-FV/5_2_1_RTI/elixir_euler_RTI_AMR_AVI.jl`
- 锁定版本：Trixi.jl 0.15.8，Manifest tree SHA
  `8b9e993cdcd1e6c2a874b3c43d22152258ba6104`
