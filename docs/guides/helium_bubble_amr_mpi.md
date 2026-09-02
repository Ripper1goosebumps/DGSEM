# 氦气泡激波作用：多组分 DGSEM + AMR + MPI

本算例采用 Peyvan 等人 JCP 2022 的完整域几何和 Lv & Ihme JCP 2014 的
等价物理状态，求解空气中左行 (M_s=1.22) 激波与圆形氦气泡的相互作用。
实现位于
`examples/2d/euler/main_2d_multicomponent_helium_bubble_amr_mpi.cpp`，使用
分布式四叉树 AMR、2:1 非共形 mortar、Morton 动态负载均衡和 MPI-IO
checkpoint。本仓库不为该算例生成 Slurm 文件。

## 几何和初始状态

程序全部使用 SI 单位：

\[
\Omega=[0,0.325]\times[0,0.089]\ \mathrm{m},\qquad
(x_b,y_b)=(0.175,0.0445)\ \mathrm{m},\qquad R_b=0.025\ \mathrm{m},
\]

\[
x_s=0.225\ \mathrm{m}.
\]

激波向左传播。(x>x_s) 为激波后空气，气泡内部为氦气，其余区域为激波前
空气。

| 区域 | \(\rho\) kg/m³ | \(u\) m/s | \(v\) m/s | \(p\) Pa | \(\gamma\) |
|---|---:|---:|---:|---:|---:|
| 激波前空气 | 1.2900 | 0 | 0 | 100000 | 1.4 |
| 激波后空气 | 1.7756 | -110.62 | 0 | 156980 | 1.4 |
| 氦气泡 | 0.2347 | 0 | 0 | 100000 | 1.648 |

两组分守恒变量顺序与 Trixi 相同：

\[
U=(\rho u,\rho v,\rho E,\rho_{air},\rho_{He})^T.
\]

混合物满足

\[
\rho e=T\sum_k\rho_kc_{v,k},\qquad
p=T\sum_k\rho_kR_k.
\]

程序使用 (R_{air}=287\ \mathrm{J/(kg\,K)}) 和
(R_{He}=1578\ \mathrm{J/(kg\,K)})。后者是与给定
\(\rho_{He}=0.2347\) 及 (p=100000\) Pa 匹配的实验气泡有效气体常数，
对应受空气污染的氦气泡；若直接改成纯氦的约 2077，必须同时重新计算氦气
密度，不能只改单个参数。

缺失组分以 (10^{-10}\ \mathrm{kg/m^3}) 的微量示踪密度代替严格零值，既保持
目标总密度，又使熵守恒对数平均通量有定义。默认气泡界面采用

\[
H=\frac12\left[1-\tanh\left(\frac{r-R_b}{\epsilon}\right)\right],
\qquad \epsilon=2.5\times10^{-4}\ \mathrm{m}.
\]

`--sharp-interface` 可关闭平滑，但不建议作为第一次生产计算。

## 空间、时间和 AMR 离散

默认设置如下：

- DGSEM (p=3)，即单元内四阶空间精度；
- 表面通量为 LLF/Rusanov；
- 平滑区使用多组分 Ranocha 熵守恒 split-form flux differencing；
- Hennemann--Gassner 指示器采用 `density_pressure`、
  \(\alpha_{max}=0.5\)、\(\alpha_{min}=10^{-3}\)，并跨相邻叶单元平滑；
- 受扰部分混入一阶 LGL 子单元 FV/Rusanov；
- SSPRK(3,3)，默认 CFL=0.3；
- 每个 RK stage 之后同时限制所有
  \(\rho_k\ge10^{-12}\ \mathrm{kg/m^3}\) 和
  (p\ge10^{-8}\ \mathrm{Pa})；
- 粗细网格 mortar 也在计算通量前使用同一个系数限制完整守恒状态；
- AMR 指示器取压力 Löhner 值与氦质量分数 Löhner 值的最大值；
- 初始激波恰好落在根网格面时，初始 AMR 额外标记接触该面的叶单元，否则
  单元内部 Löhner 指示器看不到严格面间跃变；激波运动后由压力指示器跟踪；
- 运行期每 5 步自适应，连续 3 次粗化请求后才执行粗化，并在每次网格变化后
  动态重分区。
- 左边界采用多组分特征非反射远场：出射声学特征取自内部，入射声学特征取自
  激波前静止空气参考态；亚声速流出时组分、熵和切向速度从内部外推，若发生
  回流则切换为参考态组分、熵和切向速度。局部超声速流出直接使用内部状态。

默认根网格为 (156\times44)，激波位于第 108 个 x 向根单元面。默认 AMR 为
L0/L1，阈值分别为 0.02 和 0.10，粗化阈值分别为 0.01 和 0.05。最细局部
网格间距等效于均匀 (312\times88) 网格，气泡直径方向约有
(D/h_x=48)、(D/h_y=49.4) 个最细单元。

| 档位 | 根网格 | AMR 层级 | 最细局部等效网格 | 根网格约 \(D/h\) |
|---|---:|---:|---:|---:|
| 标准/默认 | 156 x 44 | L0/L1 | 312 x 88 | 24--25 |
| 细网格对照 | 312 x 88 | L0/L1 | 624 x 176 | 48--49 |

上下边界为滑移绝热壁面，右边界固定为激波后空气状态，左边界为以
激波前空气为参考态的特征非反射边界。

### 156 x 44 和 312 x 88 根网格

这两档都是四叉树 L0 根网格，可以继续在激波和气泡界面附近做运行时 AMR。
当前完整域上两档网格的单元均接近正方形，初始激波也与根网格面严格对齐：

| 根网格 | L0 单元尺寸 (mm) | L0 气泡直径单元数 (x/y) | 激波根网格面 |
|---:|---:|---:|---:|
| 156 x 44 | 2.083 x 2.023 | 24.0 / 24.7 | 第 108 个 x 向面 |
| 312 x 88 | 1.042 x 1.011 | 48.0 / 49.4 | 第 216 个 x 向面 |

对应运行方式为：

```bash
# 默认档：156 x 44 根网格，局部加密一层后等效 312 x 88
mpiexec -n 64 \
  build_hpc/dgsem2d_multicomponent_helium_bubble_amr_mpi_example \
  --root-nx 156 --root-ny 44 \
  --initial-level 0 --medium-level 1 --max-level 1 \
  --amr-interval 5 --coarsening-delay 3 \
  --cfl 0.3 --t-end 674e-6 --require-amr

# 细网格档：312 x 88 根网格，局部加密一层后等效 624 x 176
mpiexec -n 128 \
  build_hpc/dgsem2d_multicomponent_helium_bubble_amr_mpi_example \
  --root-nx 312 --root-ny 88 \
  --initial-level 0 --medium-level 1 --max-level 1 \
  --amr-interval 5 --coarsening-delay 3 \
  --cfl 0.3 --t-end 674e-6 --require-amr
```

若要让两档计算具有相同的最细网格间距，可将 `156 x 44` 档改为
`--medium-level 1 --max-level 2`；这样它的 L2 最细区域也等效于
`624 x 176`。不过这会明显提高细化区域的叶单元数，建议先使用默认 L0/L1
完成基准计算。

## 编译

在超算登录或编译节点加载 C++17、CMake、Eigen 和平台 MPI 后执行：

```bash
cmake -S . -B build_hpc \
  -DDGSEM_ENABLE_MPI=ON \
  -DCMAKE_BUILD_TYPE=Release
cmake --build build_hpc \
  --target dgsem2d_multicomponent_helium_bubble_amr_mpi_example \
  -j
```

## MPI 运行

先用默认 `156 x 44` 根网格检查边界、正性和输出：

```bash
mpiexec -n 16 \
  build_hpc/dgsem2d_multicomponent_helium_bubble_amr_mpi_example \
  --root-nx 156 --root-ny 44 \
  --degree 3 \
  --medium-level 1 --max-level 1 \
  --amr-interval 5 --coarsening-delay 3 \
  --cfl 0.3 --t-end 102e-6 \
  --save-times-us 32,62,102 \
  --output-dir /scratch/$USER/dgsem_runs/helium_bubble/debug \
  --checkpoint /scratch/$USER/dgsem_runs/helium_bubble/debug/final.restart \
  --require-amr
```

细网格对照使用 `312 x 88` 根网格和一层局部 AMR：

```bash
mpiexec -n 64 \
  build_hpc/dgsem2d_multicomponent_helium_bubble_amr_mpi_example \
  --root-nx 312 --root-ny 88 \
  --degree 3 \
  --medium-level 1 --max-level 1 \
  --medium-threshold 0.02 --max-threshold 0.10 \
  --medium-coarsen 0.01 --max-coarsen 0.05 \
  --amr-interval 5 --coarsening-delay 3 \
  --cfl 0.3 --t-end 674e-6 \
  --save-times-us 32,62,102,240,427,674 \
  --output-dir /scratch/$USER/dgsem_runs/helium_bubble/fine \
  --checkpoint /scratch/$USER/dgsem_runs/helium_bubble/fine/final.restart \
  --require-amr
```

进程数应依据超算节点核心数和实际 AMR 叶单元数做强缩放测试。标准工况建议先
从 32--64 rank 起步；若每个 rank 只剩很少叶单元，继续增加进程通常只会增加
trace exchange 和重分区成本。`mpiexec`、`mpirun`、`srun` 中应选平台 MPI
文档要求的启动器；这里有意不提供 Slurm 脚本。

## 保存时刻、输出和续算

程序把一次计算切成多个严格终止的时间段，因此默认 CSV 会落在
(32,62,102,240,427,674\ \mu s)，而不是落在这些时刻附近的普通时间步。
每个时刻生成：

- `helium_bubble_tXXXXXXus_rankXXXXX.csv`：该 rank 所有叶单元的全部 GLL
  点，含稳定 Cell ID、坐标、总密度、速度、压力、两组分密度、氦质量分数、
  混合
  \(\gamma\)、温度、AMR 指示器和 HG 混合系数；
- `helium_bubble_tXXXXXXus_manifest.csv`：全局叶单元/mortar 数、网格版本、
  各 rank 文件名和叶单元数；
- 可选单文件 MPI-IO checkpoint。

续算时保持根网格、阶数、气体参数、AMR 和界面参数一致；`--t-end` 是绝对
终止时间。checkpoint 可以用不同 MPI rank 数读取，读取后按 Morton 顺序重新
分区：

```bash
mpiexec -n 96 \
  build_hpc/dgsem2d_multicomponent_helium_bubble_amr_mpi_example \
  --restart /scratch/$USER/dgsem_runs/helium_bubble/fine/final.restart \
  --root-nx 312 --root-ny 88 --degree 3 \
  --medium-level 1 --max-level 1 \
  --t-end 800e-6 --save-times-us 750,800 \
  --output-dir /scratch/$USER/dgsem_runs/helium_bubble/restart_800us \
  --checkpoint /scratch/$USER/dgsem_runs/helium_bubble/restart_800us/final.restart
```

## 首次验收建议

先确认每个保存时刻所有组分密度和压力为正，AMR 最细区域同时跟随激波和气泡
界面，且上下壁面对称。随后比较密度梯度或数值纹影中的入射激波、透射激波、
反射波、气泡上下游特征点和涡环形态。建议完成调试与标准两档网格后再把氦气
替换成 SF₆；这样更容易区分算法问题与重气泡激波聚焦带来的额外刚性。

## 参数来源

- Peyvan et al., JCP 2022：<https://www.sciencedirect.com/science/article/abs/pii/S0021999121008160>
- Lv & Ihme, JCP 2014：<https://www.sciencedirect.com/science/article/pii/S0021999114002101>
