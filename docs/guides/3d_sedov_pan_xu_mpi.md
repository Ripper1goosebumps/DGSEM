# Pan-Xu (JSC 2021, §4.4) 三维 Sedov MPI 算例

本算例独立于已有 `main_3d_euler_sedov_blast_wave_mpi.cpp`，不改变其参数、
输出文件或行为。新源文件为 `examples/3d/euler/main_3d_euler_sedov_pan_xu_mpi.cpp`，
构建目标为 `dgsem3d_euler_sedov_pan_xu_mpi_example`。

## 论文依据与实现范围

Pan and Xu, *An Arbitrary-Lagrangian-Eulerian High-Order Gas-Kinetic Scheme for
Three-Dimensional Computations*, Journal of Scientific Computing **88:8** (2021)，
§4.4 Sedov Problem，Fig. 9-12。
[作者公开的论文全文](https://www.math.hkust.edu.hk/~makxu/PAPER/ALE-GKS-3D.pdf)。

实现论文的三维物理初值、正八分之一球域的边界设置、网格默认值、终止时间
和两阶段 CFL。求解方法仍是本仓库的**固定网格 DGSEM**；没有实现论文的
ALE/Lagrangian 网格运动及每 20 步的网格平滑。论文 Fig. 12 也比较了固定网格结果，
但这里并不声称复现其 HGKS 数值方法。

## 默认设置及与已有 Sedov 的区别

| 参数 | 新 Pan-Xu Sedov | 已有 Sedov blast wave 默认值 |
|---|---|---|
| 区域 | `[0,1.2]^3` | `[-2,2]^3` |
| 爆心 | 原点，位于三个对称面的交点 | 原点，位于区域内部 |
| 初始密度、速度 | `rho=1`，速度全零 | 相同 |
| 比热比 | `gamma=1.4` | 相同 |
| 背景压力 | `1e-6` | `1e-5` |
| 热源支持区域 | 唯一的原点六面体单元 | 半径 `0.21875` 的热球 |
| 热源压力 | `(gamma-1)*0.106384/V_cell`，替换背景值 | 背景压力加球内热源压力 |
| 热源能量 | 原点单元内总内能 `0.106384` | 热球的指定增量能量 `1` |
| 默认网格 | `20^3` | `64^3` |
| 默认 DG 多项式次数 | `N=3`，本仓库选择，不是论文给定的 DG 参数 | `N=3` |
| 终止时间 | `t=1` | `t=0.5` |
| 边界 | 原点三个面：对称；外侧三个面：特征远场 | 六个面：滑移壁面 |
| CFL | 前 10 个成功步 `0.01`，随后 `0.35` | 固定 `0.10` |

默认 `V_cell=(1.2/20)^3=0.000216`，热源单元压力约 `197.0074074074`。
能量赋值以全局单元编号 0 为依据，每个该单元的 LGL 节点取相同状态。
**不能按节点是否位于闭合热源盒内分类**：单元共享面的坐标重合，但热/冷单元的
DG 单侧迹必须分别保持热源压力与背景压力，防止邻居端点也被加热。

网格加密时保持热源单元总内能不变，支持区域随网格缩小，压力按 `1/V_cell` 增大。
程序启动时检查离散初始总能量：

\[
E_{\mathrm{octant},0}=0.106384+
\frac{10^{-6}}{1.4-1}\left(1.2^3-V_{\mathrm{cell}}\right).
\]

将八分之一域镜像为全空间时，热源内能为 `8*0.106384=0.851072`，
不是把 `0.106384` 再除以八。背景内能计入运行的总能量，但不计入热源内能。

## 数值方法

- 本地直接生成 Cartesian 六面体，三维笛卡尔块分区及 MPI 面迹交换，不复制全局网格。
- 表面通量 Rusanov；高阶体积分 Ranocha flux differencing。
- HG 指示量 `rho*p`，默认 `alpha_max=0.5`、`alpha_min=0.001`，包含 MPI 邻面的平滑。
- 低阶体积分默认 Rusanov / first-order；可切换 HLLC、MUSCL-minmod/MC。
- 默认 DG/FV hybrid；可切换 full-fv 作耗散基线对照。
- SSPRK54、逐阶段正性保持、所有进程一致的时间步拒绝/缩步重试。
- CFL 采用本仓库的 DG 时间步估计，包含阶数/节点间距影响；同一个 CFL 数字不意味着
  与论文 HGKS 的实际 `dt` 相同。启动阶段只计算成功步，重试和 RK 阶段不计入 10 步。
- 不包含 checkpoint/restart。

## 构建与运行（不提供超算脚本）

```bash
cmake -S . -B build_mpi -DCMAKE_BUILD_TYPE=Release -DDGSEM_ENABLE_MPI=ON
cmake --build build_mpi --target dgsem3d_euler_sedov_pan_xu_mpi_example -j 4
mpiexec -n 64 ./build_mpi/dgsem3d_euler_sedov_pan_xu_mpi_example \
  --elements 20 --degree 3 --t-end 1 \
  --output-dir docs/results/3d/euler/sedov_pan_xu_mpi/run_001
```

在超算上将 MPI 启动器替换成平台要求的启动器即可。加密时可将 `--elements` 改为
40、80；论文的固定网格对照也包含这些网格。MPI 笛卡尔进程网格的每个方向都必须
有足够单元，不能仅凭总单元数判断进程数是否可用。

运行选项以 `--help` 为准，重要选项包括：

- `--elements K` 或 `--elements-x/y/z K`、`--degree N`、`--t-end T`。
- `--startup-cfl X`、`--startup-steps N`、`--cfl X`。
- `--volume-mode hybrid|full-fv`、`--low-order-flux rusanov|hllc`。
- `--reconstruction first-order|muscl-minmod|muscl-mc`、`--alpha-max/min`。
- `--analysis-interval N`、`--csv PATH`、`--profile-bins N`、`--no-radial-profile`。
- `--vtk-interval N`、`--vtk-format binary|ascii`、`--vtk-compression none|zlib`。
- `--vtk-fields LIST`、`--vtk-subcells N`、`--no-initial-vtk`、`--no-final-vtk`、`--no-vtk`。
- `--density-floor X`、`--pressure-floor X`、`--max-retries N`、`--retry-factor X`。

物理参数固定为上述论文参数，不接受已有 Sedov 的 `--blast-radius` 或 `--blast-energy`，
避免把热球初始化误用于单单元爆炸。

## 日志和 CSV 包括哪些内容

日志风格延续二维和现有三维激波算例，`time` 使用普通小数格式。

启动日志：论文出处及固定网格方法声明、通量/体积分、边界、MPI 进程数与分区拓扑、
N、Kx/Ky/Kz、五个守恒变量总 DOFs、gamma、热源单元体积/压力/能量、初始总量、
CFL 启动策略、正性阈值、Jacobian 与度量残差、文件路径及输出时刻安排。

每个分析时刻（默认每 25 步，另加初始/终止）：

- `step,time,dt,effective_cfl,wall_time_seconds`。
- 全局密度/压力范围，速度/Mach 最大值。
- 径向速度范围，切向速度最大值和体积归一化 RMS。
- 激波半径代理值、理想 Sedov 相似半径、二者的绝对/相对差异。
- HG alpha 范围/均值、激活混合的单元数/占比。
- 正性阶段调用数、实际限制单元数、失败计数、阶段最小密度/压力和拒绝步数。
- 质量、三个方向动量、总能量及相对初始状态的**绝对变化量**。

历史 CSV：`sedov_pan_xu_3d_mpi_history.csv`。

半径代理值定义为压力超过瞬时峰值超压 10% 的最外侧节点半径，不是精确的激波位置。
理想冷背景点源的三维相似律采用论文归一化 `R(t)=t^(2/5)`，因而 `R(1)=1`；
强激波理论压缩比为 `(gamma+1)/(gamma-1)=6`。
有限热源单元、非零背景压力、代理值阈值均会影响比较，尤其是早期启动阶段。
半径差异**不是密度或压力 L2 误差**。`t=0` 时相对差异无定义，CSV 以零占位，
同时 `similarity_radius_defined=0`；不要把该行当作零误差。
求解器日志仅输出相似半径，不计算完整 Sedov 密度/压力参考剖面。
完整剖面可用下面的独立后处理工具生成；不输出光滑解理论 `N+1` 阶或自动 PASS/FAIL。

在八分之一域内，动量会受到对称面的压力作用，不应要求总动量恒定。
外侧边界是特征远场，质量/能量原则上允许流出；在激波尚未接近外边界时，
可用质量/能量漂移检查守恒表现。

## 径向 CSV 与可视化

默认保存初始及最终的 `sedov_pan_xu_3d_radial_step_XXXXXXXX.csv`：
全域 LGL 节点按半径分箱，输出积分权重、密度/压力/径向速度均值及标准差、
切向速度 RMS 和 alpha 均值。有限宽度壳层的标准差同时包含径向梯度和角向差异，
不是纯粹球对称误差。

VTK 默认保存初始和最终时刻，`--vtk-interval` 可增加中间快照：
`sedov_pan_xu_3d_step_XXXXXXXX_rankXXXX.vtu` 与同名 `.pvtu`。
字段包括 rho、三个速度、p、Mach、alpha、radius、p/rho^gamma、径向速度、切向速度。
默认 native LGL (`--vtk-subcells 0`)；降采样到 1 时仅保留角点，不宜用来完整评价
N=3 单元内部振荡。CSV 与 VTK 可同时输出，也可分别关闭。

## 完整 Sedov 解析参考与作图比对

`scripts/3d/euler/sedov_pan_xu_reference.py` 按论文参考文献 [23] 实现
Kamm–Timmes, *On Efficient Generation of Numerically Robust Sedov Solutions*,
LA-UR-07-2849 (2007) 的球面均匀背景相似解。
[报告全文](https://cococubed.com/papers/la-ur-07-2849.pdf)；
[作者公开的参考程序入口](https://cococubed.com/research_pages/sedov.shtml)。
这是该参考方法的独立实现，不是从论文图像提取的数据；Pan-Xu 未注明曲线生成程序版本。
它不会修改数值求解器、初始条件、MPI 通信或已有结果。

范围固定为 `gamma=1.4`、球面几何 `j=3`、均匀背景 `omega=0`。
默认 `rho0=1`、八分之一区域能量 `0.106384`，参考解使用全空间能量
`E_full=8*0.106384=0.851072`。时间可配置，但必须大于零。

相似函数使用报告式 (34)–(38) 及附录 B，能量系数通过式 (54) 的
Gauss-Legendre 积分计算，激波位置、跳跃值按式 (12)–(18) 恢复。
压力表达式采用附录 B 的 `x1^(a0*j)` 因子，并通过表 3、球面 Euler 相似
微分方程及总能量/扫掠质量恒等式交叉检查。采用 `log(y)`，其中 `y=21*V-6`，
进行单调求根，避免中心附近直接计算 `V-2/7` 的有效数字损失。

默认 `t=1` 时生成的参考值约为：

- 能量系数 `alpha_ST=0.851071854758`（独立积分值，不直接使用报告表 4 的有限位数常数）。
- 激波半径 `R=1.00000003413`，与论文 `R(1)=1` 的取值精度一致。
- 激波后 `rho=6`、`p=0.1333333424`、径向速度 `u_r=0.3333333447`。
- 中心 `rho=0`、`u_r=0`，压力为有限值；不要计算中心的比内能 `p/(rho*(gamma-1))`。

只生成参考曲线（依赖 NumPy，不需要 MPI、VTU 或 Matplotlib）：

```bash
python3 scripts/3d/euler/sedov_pan_xu_reference.py \
  --time 1 --r-max 1.2 --points 2401 \
  --output-dir docs/results/3d/euler/sedov_pan_xu_mpi/reference_t1
```

加上已有径向结果及对比图（可选 PNG 需要 Matplotlib）：

```bash
python3 scripts/3d/euler/sedov_pan_xu_reference.py \
  --time 1 \
  --radial-csv /absolute/path/to/sedov_pan_xu_3d_radial_step_00003123.csv \
  --output-dir docs/results/3d/euler/sedov_pan_xu_mpi/reference_t1 \
  --plot
```

默认不覆盖已生成的文件；重新生成需指定新目录或显式添加 `--force`。
`--density`、`--octant-energy` 可改变对应背景密度及释放能量，但没有实现其他 gamma
或背景密度梯度。必须与数值结果的时间和物理参数一致；时间不符会拒绝比对。

输出：

- `sedov_pan_xu_exact_profile.csv`：`time,radius,density_exact,radial_velocity_exact,pressure_exact,region`。
  激波半径处有连续两行，先内侧再外侧，保留真正的跃变供 TikZ/PGFPlots、Matplotlib 等读取。
- `sedov_pan_xu_exact_metadata.json`：出处、参数、积分检查、激波状态及参考模型说明。
- 提供径向 CSV 时，`sedov_pan_xu_shell_point_reference.csv` 保留原始列，并追加同一
  `r_weighted_mean` 位置的三个参考值。原始文件不变。
- 使用 `--plot` 时，`sedov_pan_xu_exact_comparison.png` 显示密度、压力、径向速度，
  黑线是真正的相似解，蓝线是数值球壳均值。

参考压力在激波外严格为零，数值算例的背景压力为 `1e-6`；有限热单元与理想点源
也不同，因此相似解不是该离散初值问题的严格精确解。比对 CSV 中的解析列是
球壳加权平均半径处的**点值**，不是解析球壳积分均值，也不应据此声称计算了完整 DG
误差范数或光滑解四阶收敛率。

后处理测试（仅计算相似解，无三维时间推进）：

```bash
python3 tests/postprocessing/test_sedov_pan_xu_reference.py
```

## 本机验证范围

只进行小网格、小终止时间的 smoke test，不在本机运行论文的完整 `20^3,t=1` 算例。
回归测试覆盖 N=2/3、均匀/不等向网格与单进程/四进程下的唯一热源单元、
离散能量、边界、CFL 切换及 hybrid/full-fv 的串并行 RHS/SSPRK 一致性。
输出测试检查初始/中间/最终 PVTU、变量筛选、两份径向 CSV，并确认旧 checkpoint 参数被拒绝。
