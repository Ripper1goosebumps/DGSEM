# NACA0012 层流超声速 \(M=2,\ Re_c=10000,\ \alpha=2^\circ\) AMR MPI

本算例求解二维可压缩 Navier--Stokes 方程。正式计算设计为在超算上使用
MPI 运行；仓库内只准备程序、网格和 Slurm 脚本。该算例拥有完整的独立主程序，
不包含、也不依赖 `main_2d_navier_stokes_naca0012_laminar_re5000_amr_mpi.cpp`。

## 物理参数和边界条件

| 参数 | 数值 |
|---|---:|
| \(\gamma\) | 1.4 |
| \(Pr\) | 0.72 |
| \(\rho_\infty,p_\infty\) | 1, 1 |
| \(M_\infty\) | 2 |
| \(\alpha\) | \(2^\circ\) |
| \(Re_c\) | 10000 |
| \(a_\infty\) | 1.18321595662 |
| \((u_\infty,v_\infty)\) | (2.36499034686, 0.08258728275) |
| 常黏度 \(\mu=\rho_\infty U_\infty c/Re_c\) | 2.36643191324e-4 |

- 翼面双曲部分使用不可穿透滑移通量，黏性部分使用无滑移绝热壁面。
- 圆形远场不能整体标成单一的“左入口/右出口”。程序在每个远场面节点上
  计算法向马赫数：局部超声速流入给完整来流状态，局部超声速流出外推内部
  状态；圆周顶部和底部这类局部法向亚声速区域，则组合来流的入射声学特征
  与内部的出射声学特征。这样攻角和 O 型远场方向都被纳入边界判定。
- 黏性远场给定来流速度并采用绝热处理。
- 初值为全场均匀来流。

## 空间离散和网格

- DG 多项式次数：P3；曲边几何次数：3。
- 对流面通量：Rusanov。
- 高阶体积通量：Euler Ranocha flux differencing。
- 激波捕捉：Hennemann--Gassner，
  `alpha_max=0.5`、`alpha_min=0.001`、平滑开启、变量为
  `density_pressure`。
- 黏性离散：BR1。

根网格为闭合尾缘 NACA0012 的 O 型边界层网格：

| 网格量 | 数值 |
|---|---:|
| 周向单元 | 192 |
| 法向单元 | 64 |
| 根单元总数 | 12288 |
| 远场半径 | \(20c\) |
| 首层高度 | \(1.5\times10^{-3}c\) |
| 法向增长率 | 1.12204874256 |

网格文件：
`examples/2d/mesh/data/naca0012_laminar_mach2_re10000_alpha2_boundary_layer.mesh`。
对应质量摘要为同目录下的
`naca0012_laminar_mach2_re10000_alpha2_mesh_quality.csv`。

动态 AMR 默认采用 Lohner `density-pressure` 指标：逻辑层级 0/1/2，阈值
0.01/0.05，每 500 个稳态迭代检查一次，粗化延迟为 5。翼面相邻根单元最多
细化到 level 1，避免贴壁各向异性根网格被无条件反复四分；激波和尾迹区域可
达到 level 2。

## SSPRK3 + LTS 稳态推进

该入口复用 `naca0012_fixed_ssprk3_lts` 已验证的逐单元局部伪时间步实现，
并在 AMR 改变拓扑后把 CFL 恢复到初始值。默认设置为：

- 初始/最小/最大 CFL：0.005 / 1e-4 / 0.1；
- SER 单次最大增长：1.2；
- 一个迭代最多回退 20 次；
- 每 500 次计算全 Navier--Stokes 残差和气动力；
- 只有最大缩放残差低于 1e-8、\(C_D\) 与 \(C_L\) 的相对变化均低于
  1e-4、并且网格连续 5 个 AMR 周期不再变化，连续满足 5 次后才早停；
- 上限 2000 万次迭代，`t-end=1e9` 只是伪时间保险上限，不要求推进到该值。

发生负密度或负压力时，SSPRK3 的整阶段会被拒绝并降低 CFL，而不是接受非物理解。

## 超算构建与提交

```bash
cmake -S . -B build_hpc -DDGSEM_ENABLE_MPI=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build_hpc --target \
  dgsem2d_navier_stokes_naca0012_laminar_mach2_re10000_alpha2_amr_mpi_example \
  -j 16

sbatch scripts/2d/navier_stokes/\
run_2d_navier_stokes_naca0012_laminar_mach2_re10000_alpha2_amr_mpi.slurm
```

Slurm 文件默认 4 节点、每节点 64 个 MPI rank、24 小时。应按超算队列规则修改
节点数、每节点任务数、分区和账户。常用覆盖参数：

```bash
DGSEM_BUILD_DIR=/path/to/build_hpc \
DGSEM_RUN_ROOT=/path/to/results \
DGSEM_MAX_ITERATIONS=20000000 \
DGSEM_LTS_INITIAL_CFL=0.005 \
sbatch scripts/2d/navier_stokes/\
run_2d_navier_stokes_naca0012_laminar_mach2_re10000_alpha2_amr_mpi.slurm
```

续算时设置 `DGSEM_RESTART=/path/to/previous/final.restart`。最终只写一次分片流场
CSV、翼面 CSV、历史 CSV 和 MPI checkpoint；日志每 500 次仍会输出一次。

## 与 Trixi 设置的关系

Trixi 当前没有完全相同的“黏性 NACA0012、M=2、Re=10000、2 度”现成算例。
本算例组合参考了两个官方例子：黏性 NACA0012 中的 P3、Rusanov、BR1、
绝热无滑移壁和 \(Pr=0.72\)，以及 Mach 2 翼型例子中的显式超声速边界和
Hennemann--Gassner 激波捕捉。Trixi 的 CFL 数归一化与本仓库不同，因此没有
照搬其 CFL=4。

- <https://github.com/trixi-framework/Trixi.jl/blob/main/examples/p4est_2d_dgsem/elixir_navierstokes_NACA0012airfoil_mach08.jl>
- <https://github.com/trixi-framework/Trixi.jl/blob/main/examples/p4est_2d_dgsem/elixir_euler_NACA6412airfoil_mach2.jl>
