# KPP 非凸标量守恒律：MPI + AMR 复现设置

本算例对应 Doehring 等人《Volume Term Adaptivity for Discontinuous
Galerkin Schemes》的 Kurganov--Petrova--Popov (KPP) 验证问题，并逐项对照
作者的 `paper-2026-vta` 复现仓库（锁定 Trixi.jl 0.15.8）。本仓库的实现使用
C++17、分布式 quad-forest、2:1 mortar、MPI Morton 重分区和固定步长
SSPRK(5,4)；不会依赖 Julia/Trixi 才能运行。

## 方程与初值

求解

\[
\partial_t u + \partial_x\sin u + \partial_y\cos u = 0,
\qquad (x,y)\in[-2,2]^2,
\]

四周为周期边界，初值为

\[
u_0(x,y)=
\begin{cases}
3.5\pi, & x^2+y^2<1,\\
0.25\pi, & x^2+y^2\ge 1.
\end{cases}
\]

平方熵为 \(S(u)=u^2/2\)。受扰单元的高阶体积项使用论文式 (4.11)

\[
f_x^{EC}(u_L,u_R)=\frac{\cos u_L-\cos u_R}{u_R-u_L},\qquad
f_y^{EC}(u_L,u_R)=\frac{\sin u_R-\sin u_L}{u_R-u_L}.
\]

当 \(|u_R-u_L|\le10^{-12}\) 时退化为物理通量的算术平均。

## 论文、Trixi 与本仓库的对应关系

| 项目 | 论文/官方复现脚本 | 本仓库 |
|---|---:|---:|
| 区域与边界 | \([-2,2]^2\)，周期 | 相同 |
| 多项式次数 | \(p=4\) | `--degree 4` |
| 表面通量 | LLF/Rusanov | `RusanovFlux2D`，KPP 全局波速 1 |
| 未受扰体积项 | weak form | `StandardVolumeIntegral2D` |
| 受扰高阶体积项 | EC flux differencing | `KPPEntropyConservativeFlux2D` |
| 低阶稳定化 | 一阶 LGL 子单元 FV | Rusanov 子单元 FV |
| 冲击 HG 指示器 | \(\alpha_{max}=0.6\)，\(\alpha_{min}=10^{-3}\)，平滑 | 相同 |
| AMR 主指示器 | HG，\(\alpha_{max}=1\)，\(\alpha_{min}=10^{-4}\)，不平滑 | 相同 |
| AMR 阈值 | \(3\times10^{-4}\)、\(3\times10^{-3}\) | 相同 |
| AMR 次指示器 | 冲击 \(\alpha\ge0.6\) 直接到最细层 | 相同 |
| AMR 间隔 | 25 步 | `--amr-interval 25` |
| 时间推进 | SSPRK(5,4)，固定 \(\Delta t=10^{-3}\) | 相同 |
| 终止时间 | \(t_f=1\) | `--t-end 1` |
| 并行 | 原脚本为 Trixi TreeMesh 运行 | 分布式 MPI + 动态负载均衡 |

论文把网格描述为 4×4 基网格上的 6 个层级，即 Trixi 全局 tree level
2--7，最细 \(\Delta x=4/128=0.03125\)。作者脚本实际用
`initial_refinement_level = 6` 初始化，再允许运行期降到 base level 2、升到
max level 7。本仓库显式建立 4×4 根网格，因此层级整体减 2：forest level
0--5；默认 `--initial-level 4` 正好等价于 Trixi 初始 level 6（64×64），
`--max-level 5` 等价于 Trixi level 7（128×128）。输出同时记录
`forest_level` 与 `trixi_level`，避免混淆。

三级组合控制器完全复现 Trixi 的判定顺序：主指示器大于 0.003 时目标为
最细层；位于 0.0003 与 0.003 之间时保持当前层；否则回到基准层。如果
平滑后的冲击指示器达到 0.6，则无条件把目标设为最细层。阈值比较分别使用
严格的 `>` 与次指示器的 `>=`。

## 超算编译与运行

在超算登录/编译节点配置 MPI 版本：

```bash
cmake -S . -B build_hpc \
  -DDGSEM_ENABLE_MPI=ON \
  -DCMAKE_BUILD_TYPE=Release
cmake --build build_hpc \
  --target dgsem2d_kpp_amr_mpi_example \
  -j
```

编译完成后，使用超算环境提供的 MPI 启动器运行。例如：

```bash
mpirun -np 32 build_hpc/dgsem2d_kpp_amr_mpi_example \
  --root-nx 4 --root-ny 4 \
  --degree 4 \
  --initial-level 4 --max-level 5 \
  --amr-interval 25 \
  --dt 1e-3 --t-end 1 \
  --output-dir /scratch/$USER/dgsem_runs/kpp_amr_mpi \
  --checkpoint /scratch/$USER/dgsem_runs/kpp_amr_mpi/final.restart \
  --require-amr
```

全局最细网格只有 16384 个叶单元、每单元 25 个节点，建议先用 16--32 rank；
过多 rank 会让通信和 AMR 重分区成本占主导。具体的作业调度脚本应按超算平台
的分区、模块和 MPI 启动器要求自行配置，本仓库不提供 Slurm 模板。

续算时把 checkpoint 作为绝对路径传入：

```bash
mpirun -np 32 build_hpc/dgsem2d_kpp_amr_mpi_example \
  --restart /scratch/$USER/dgsem_runs/kpp_amr_mpi/final.restart \
  --t-end 2 \
  --output-dir /scratch/$USER/dgsem_runs/kpp_amr_mpi/restart \
  --checkpoint /scratch/$USER/dgsem_runs/kpp_amr_mpi/restart/final.restart
```

`--t-end` 是绝对终止时间；从已经到达 \(t=1\) 的 checkpoint 续算时，需要把
终止时间设得更大。checkpoint 使用 MPI-IO，可以在同一构建和
网格参数下用不同 rank 数读取并重新分区。

## 输出与绘图

最终输出包含：

- `kpp_amr_solution_rankXXXX.csv`：各 rank 拥有叶单元的全部 GLL 节点、\(u\)、
  HG 混合系数和两套层级编号；
- `kpp_amr_solution_manifest.csv`：rank 文件清单与全局元数据；
- `final.restart`：分布式 AMR checkpoint；
- 程序标准输出中的质量守恒漂移、熵变化、叶单元/mortar 数和迁移统计。

绘制解、混合系数与 AMR 网格三联图：

```bash
python3 scripts/2d/scalar/plot_2d_kpp_amr_mpi.py \
  --input-dir /scratch/$USER/dgsem_runs/kpp_amr_mpi/JOB_ID
```

脚本直接读取 manifest 和全部 rank 分片，不需要先合并大 CSV；默认输出
`kpp_amr_mpi.png`。正确结果应呈现论文 Fig. 7b 的旋转双界面结构，且最细
网格和非零 \(\alpha\) 主要沿两条传播界面分布。质量漂移应接近舍入误差，
总平方熵应在 LLF/FV 稳定化作用下不增加。

## 来源

- 论文：<https://arxiv.org/abs/2603.24189>
- 官方复现仓库：<https://github.com/DanielDoehring/paper-2026-vta>
- 对照脚本：`4_Verification/4_3_Maintaining_Entropy_Solutions/4_3_3_KPP/elixir_kpp_adaptive_vol_int_AVI_Flux_EC.jl`
- 锁定版本：Trixi.jl 0.15.8，Manifest tree SHA `8b9e993cdcd1e6c2a874b3c43d22152258ba6104`
