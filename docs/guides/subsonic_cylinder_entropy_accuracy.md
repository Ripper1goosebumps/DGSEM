# 无粘亚声速圆柱绕流的等熵精度测试

## 1. 误差定义

无粘、光滑的圆柱绕流满足等熵关系

\[
s=\frac{p}{\rho^\gamma}=s_\infty,
\qquad
s_\infty=\frac{p_\infty}{\rho_\infty^\gamma}.
\]

论文式 (3-76) 使用无量纲熵误差

\[
\varepsilon_{\mathrm{ent}}
=\frac{p/p_\infty}{(\rho/\rho_\infty)^\gamma}-1
=\frac{s}{s_\infty}-1.
\]

导师提供的 `entropy_norm.f90` 先求每个有限体积单元内
`p/rho**gamma` 的平均值，再对单元平均误差计算算术平均 `L1` 和均方根
`L2`。这种统计可用于复现有限体积表格，但不是 DGSEM 的正式离散范数。
DGSEM 的精度与收敛阶必须采用下面带 GLL 积分权重和物理 Jacobian 的全域范数。

### DGSEM 权重范数（正式精度结果）

\[
L_{1,h}=\frac{\sum_K\sum_q w_qJ_{Kq}
|\varepsilon_{\mathrm{ent},Kq}|}{\sum_K\sum_q w_qJ_{Kq}},
\]

\[
L_{2,h}=\sqrt{\frac{\sum_K\sum_q w_qJ_{Kq}
\varepsilon_{\mathrm{ent},Kq}^2}{\sum_K\sum_q w_qJ_{Kq}}},
\qquad
L_{\infty,h}=\max_{K,q}|\varepsilon_{\mathrm{ent},Kq}|.
\]

程序先把守恒量和几何映射插值到 `2*N+3` 次 GLL 后处理网格，再使用
`w_qJ_{Kq}` 对非线性熵误差积分。CSV 中对应列为 `area_mean_l1_error`、
`area_rms_l2_error` 和 `area_linf_error`。

### 单元平均统计（仅用于与 Fortran 有限体积结果对照）

\[
\bar\varepsilon_K=\frac{1}{|K|}\int_K\varepsilon_{\mathrm{ent}}\,\mathrm d\Omega,
\]

\[
L_{1,\mathrm{cell}}=\frac{1}{N_e}\sum_K|\bar\varepsilon_K|,
\qquad
L_{2,\mathrm{cell}}=
\sqrt{\frac{1}{N_e}\sum_K\bar\varepsilon_K^2},
\qquad
L_{\infty,\mathrm{cell}}=\max_K|\bar\varepsilon_K|.
\]

CSV 中的 `raw_cell_*` 列为上述范数乘以 `s_inf`，即导师代码中直接对
`p/rho**gamma-s_inf` 求范数的有量纲版本。当 `p_inf/rho_inf**gamma` 不等于
1 时，应使用无量纲的 `cell_*` 列与论文式 (3-76) 对应。

## 2. 单次计算

### 曲线度量与逆变两点通量

圆柱和远场的 DG 节点仍由解析极坐标映射生成，因此圆柱表面节点严格满足
`x*x + y*y = R*R`。空间算子不直接使用解析映射导数，而是用同一套 DG
微分矩阵从节点坐标重建

\[
x_r=D_r x,\quad x_s=D_s x,\quad
y_r=D_r y,\quad y_s=D_s y.
\]

相应的缩放逆变基向量为

\[
J\boldsymbol a^1=(y_s,-x_s),\qquad
J\boldsymbol a^2=(-y_r,x_r).
\]

这样可以利用张量积微分矩阵的交换性，使离散度量恒等式

\[
D_r(J\boldsymbol a^1)+D_s(J\boldsymbol a^2)=0
\]

在舍入误差范围内成立。高阶通量差分对每个节点对使用

\[
\widetilde{\boldsymbol f}^{\#,1}_{ij}
=\frac{(J\boldsymbol a^1)_i+(J\boldsymbol a^1)_j}{2}
\mathbin{\cdot}(\boldsymbol f_x^\#,\boldsymbol f_y^\#),
\]

第二参考方向同理。程序启动日志会打印 `metric scheme` 和
`metric identity max`；后者必须不大于 `1e-10`，否则拒绝开始计算。元数据
CSV 同时记录 `metric_scheme` 和 `metric_identity_residual`。

编译并运行圆柱算例。例如：

```bash
cmake --build build_mpi \
  --target dgsem2d_euler_subsonic_cylinder_annulus_mpi_example -j

mpirun -np 8 \
  build_mpi/dgsem2d_euler_subsonic_cylinder_annulus_mpi_example \
  --degree 3 --nr 32 --ntheta 64 \
  --final-time 1000 --cfl 0.2 --residual-drop 1e-8 \
  --output-dir /path/to/cylinder_N3_nr32_nt64
```

熵精度主程序默认使用点块 LU-SGS 求稳态解。建议先在 `16x9` 网格采用保守的
CFL 递增参数：

```bash
mpirun -np 16 \
  build_mpi/dgsem2d_euler_subsonic_cylinder_entropy_accuracy_mpi_example \
  --degree 3 --nr 8 --ntheta 16 \
  --solver lusgs \
  --lusgs-initial-cfl 0.2 --lusgs-max-cfl 2.0 \
  --lusgs-min-cfl 0.05 \
  --lusgs-ramp-steps 500 --lusgs-relaxation 0.8 \
  --final-time 1000 --max-steps 5000000 \
  --residual-drop 1e-10 --residual-check-interval 100 \
  --progress-interval 100 \
  --output-dir /path/to/cylinder_N3_16x9_lusgs
```

`--solver explicit` 可切回原来的 RK4 伪时间推进。LU-SGS 的累计伪时间不具有
物理时间意义，因此程序拒绝同时使用 `--solver lusgs --fixed-time`。比较两种
求解器时应保持同一空间离散和残差阈值，并比较达到阈值所需的壁钟时间及最终熵
误差，而不是比较相同伪时间下的流场。

高 CFL 在深度收敛阶段可能使慢模态停滞。默认自适应控制每 20 次残差
检查评估一次改善幅度；若未改善 5%，就把当前 CFL 上限减半，最低
降到 `--lusgs-min-cfl`。每次实际 CFL 都写入残差历史 CSV。只在做固定
CFL 算法对比时才使用 `--lusgs-fixed-cfl` 关闭该控制。

MPI LU-SGS 在每个进程内部执行前后扫掠，跨进程采用块 Jacobi 分裂。为了保留
更多单元间的 SGS 耦合，性能测试不建议让每个 MPI 进程只持有一个单元；例如
`16x9` 网格共有 128 个单元，可先用 8 或 16 个进程测试。

计算结束后，根进程会写出：

```text
dgsem2d_euler_subsonic_cylinder_annulus_mpi_entropy_norms.csv
```

其中 `area_mean_l1_error`、`area_rms_l2_error` 和 `area_linf_error` 是
DGSEM 正式使用的权重范数；`cell_*` 列仅保留作有限体积统计方式的辅助对照。

绘图脚本还会生成无量纲熵误差等值图：

```bash
python scripts/2d/euler/plot_2d_euler_subsonic_cylinder_annulus_mpi.py \
  --input-dir /path/to/cylinder_N3_nr32_nt64
```

## 3. 远场边界 A/B 验证

同一个可执行程序保留两种远场边界：

- `--farfield legacy`：原来的分段亚声速入口/压力出口；
- `--farfield characteristic`：等熵特征远场，也是默认选项。

第一阶段只切换远场边界，保持多项式次数、网格、Rusanov 通量、CFL 和终止时间
完全相同。例如在 256 个 MPI 进程上运行 `N=3, 16x16, t=100`：

```bash
mpirun -np 256 \
  build_mpi/dgsem2d_euler_subsonic_cylinder_annulus_mpi_example \
  --degree 3 --nr 16 --ntheta 16 \
  --cfl 0.2 --final-time 100 --progress-interval 100 \
  --fixed-time \
  --farfield legacy \
  --output-dir /path/to/cylinder_N3_16x16_t100_legacy

mpirun -np 256 \
  build_mpi/dgsem2d_euler_subsonic_cylinder_annulus_mpi_example \
  --degree 3 --nr 16 --ntheta 16 \
  --cfl 0.2 --final-time 100 --progress-interval 100 \
  --fixed-time \
  --farfield characteristic \
  --output-dir /path/to/cylinder_N3_16x16_t100_characteristic
```

Slurm 系统可将每条命令开头的 `mpirun -np 256` 换成 `srun -n 256`。两次计算
必须使用相同的 MPI 进程数，并使用不同输出目录。

生成全域 A/B 图时，把另一组结果作为色标参考，使密度、压力、马赫数和熵误差
采用完全相同的色标：

```bash
python scripts/2d/euler/plot_2d_euler_subsonic_cylinder_annulus_mpi.py \
  --input-dir /path/to/cylinder_N3_16x16_t100_legacy \
  --range-reference-dir /path/to/cylinder_N3_16x16_t100_characteristic \
  --plot-radius 50 \
  --output-dir /path/to/cylinder_N3_16x16_t100_legacy/plots_full

python scripts/2d/euler/plot_2d_euler_subsonic_cylinder_annulus_mpi.py \
  --input-dir /path/to/cylinder_N3_16x16_t100_characteristic \
  --range-reference-dir /path/to/cylinder_N3_16x16_t100_legacy \
  --plot-radius 50 \
  --output-dir /path/to/cylinder_N3_16x16_t100_characteristic/plots_full
```

绘图脚本还会在终端打印远场入流侧和出流侧的熵误差均值、均方根和最大值。
首先比较 `farfield_inflow_entropy_mean_abs`、`farfield_inflow_entropy_rms` 和
`farfield_inflow_entropy_linf`。只有确认 characteristic 结果显著降低入流侧熵误差
后，才进入残差停止条件的实现和多网格收敛测试。

## 4. 稳态残差停止与三网格计算

圆柱算例使用面积归一化的全局密度方程残差

\[
R_\rho=\left(\frac{1}{|\Omega|}
\int_\Omega\left(\frac{\partial\rho}{\partial t}\right)^2
\,\mathrm d\Omega\right)^{1/2}
\]

并在

\[
\frac{R_\rho}{R_{\rho,0}}\le 10^{-8}
\]

时停止。`--final-time` 现在是最大伪时间保险，而不是所有网格共同的固定终止
时间。默认每 100 步检查一次残差，最大伪时间为 1000，最大步数为 5000000。

以下三组计算保持 `N=3`、Rusanov、CFL=0.2、characteristic 远场和残差阈值
完全一致：

```bash
mpirun -np 256 \
  build_mpi/dgsem2d_euler_subsonic_cylinder_annulus_mpi_example \
  --degree 3 --nr 16 --ntheta 16 \
  --cfl 0.2 --final-time 1000 --max-steps 5000000 \
  --residual-drop 1e-8 --residual-check-interval 100 \
  --progress-interval 1000 --farfield characteristic \
  --output-dir dgsem_runs/subsonic_cylinder_annulus_mpi/N3_16x16_res1e-8

mpirun -np 256 \
  build_mpi/dgsem2d_euler_subsonic_cylinder_annulus_mpi_example \
  --degree 3 --nr 32 --ntheta 32 \
  --cfl 0.2 --final-time 1000 --max-steps 5000000 \
  --residual-drop 1e-8 --residual-check-interval 100 \
  --progress-interval 1000 --farfield characteristic \
  --output-dir dgsem_runs/subsonic_cylinder_annulus_mpi/N3_32x32_res1e-8

mpirun -np 256 \
  build_mpi/dgsem2d_euler_subsonic_cylinder_annulus_mpi_example \
  --degree 3 --nr 64 --ntheta 64 \
  --cfl 0.2 --final-time 1000 --max-steps 5000000 \
  --residual-drop 1e-8 --residual-check-interval 100 \
  --progress-interval 1000 --farfield characteristic \
  --output-dir dgsem_runs/subsonic_cylinder_annulus_mpi/N3_64x64_res1e-8
```

Slurm 系统可将 `mpirun -np 256` 换为 `srun -n 256`。程序会额外写出

```text
dgsem2d_euler_subsonic_cylinder_annulus_mpi_residual_history.csv
```

必须确认元数据满足

```text
stop_reason=density_residual_drop
reached_residual_tolerance=1
density_residual_ratio<=1e-8
```

如果达到 `max_time` 或 `max_steps`，程序仍会保存解、熵范数和残差历史，但返回
非零状态；此时结果不能用于正式空间收敛阶，应先检查残差历史再增大上限。

## 5. 多网格收敛阶

保持多项式次数、远场半径、来流状态、CFL 和残差终止判据一致，对径向与周向网格
作同比例加密。例如依次运行 `nr x ntheta = 8x16, 16x32, 32x64, 64x128`。
这里 `--nr` 和 `--ntheta` 都是单元数，不是网格点数。

汇总多个结果目录：

```bash
python scripts/2d/euler/analyze_2d_euler_subsonic_cylinder_entropy.py \
  /path/to/cylinder_N3_nr8_nt16 \
  /path/to/cylinder_N3_nr16_nt32 \
  /path/to/cylinder_N3_nr32_nt64 \
  /path/to/cylinder_N3_nr64_nt128 \
  --output /path/to/cylinder_N3_entropy_convergence.csv
```

脚本按

\[
q=\frac{\log(E_{\mathrm{coarse}}/E_{\mathrm{fine}})}
{\log(R_{\mathrm{fine}}/R_{\mathrm{coarse}})},
\qquad R=\sqrt{N_rN_\theta}
\]

计算观测阶。当两个方向都加密两倍时，分母就是 `log(2)`。

旧结果目录没有在线熵范数 CSV 时，脚本会读取全部 MPI solution CSV，重构守恒
量和几何 Jacobian 后得到同一组范数。加 `--recompute` 可强制执行这种离线复核。

## 6. 解释收敛结果时的注意事项

- 比较空间精度前，应确认各网格已达到相同的稳态收敛水平。可先在代表性网格上
  增大 `--final-time`，确认熵范数不再明显变化。
- 所有网格应使用相同的圆柱和远场半径；否则外边界截断误差也在变化。
- 论文的 `16x9` 等标签通常是网格点数，而本算例命令行参数是单元数，不能直接
  把两者当作同一个分辨率标签。
- `cell_*` 用于复现有限体积式的单元统计，`area_*` 用于评价 DG 多项式场；报告时
  应注明采用了哪一种范数，避免把两组数混在同一张收敛表中。
