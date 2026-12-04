# 二维笛卡尔内爆激波–扰动氦气泡 MPI

独立入口 `dgsem2d_imploding_shock_bubble_mpi`，用于观察向内传播的圆形激波与带单模扰动的空气–氦气材料界面相互作用。计算完整正方形区域，使用已有二维笛卡尔压力平衡 Euler/NS、独立 theta、HG DG/FV、HLLC、BR1、阶段正性和 MPI；固定网格，AMR 层级锁定为 0。半径和角度只定义初值及诊断，不给笛卡尔控制方程添加圆柱/球坐标源项，也不读取三维球对称参考文件。

二维物理解释是圆柱构型的横截面。它与三维球形内爆具有不同的几何汇聚，不要求定量复现三维的聚焦时刻、压力和温度峰值。

## 依据与范围

采用“规定单模气体界面 + 柱面汇聚激波 + 再次冲击”的数值研究构型，参考：

- Zhang & Graham, *A numerical study of Richtmyer–Meshkov instability driven by cylindrical shocks*, Physics of Fluids 10, 974–992 (1998), [DOI](https://doi.org/10.1063/1.869624)。
- Wu, Liu & Xiao, *Refined modelling of the single-mode cylindrical Richtmyer–Meshkov instability*, Journal of Fluid Mechanics 908, A9 (2021), [DOI](https://doi.org/10.1017/jfm.2020.723)。该研究还讨论预混合界面厚度的影响。

**以下数值是一组本仓库定义的开发工况，不声称复现上述论文的某组完整参数。**其目的首先是获得可分析的扰动压缩、相位反转及后续增长。完整的定量物理验证需要同工况网格比较、外域比较，并在选定文献后对齐模型和初边值条件。

## 默认参数

| 项目 | 默认值 / 命令行选项 |
|---|---|
| 坐标与网格 | Cartesian x-y，完整正方形，固定均匀四边形 |
| 域 | `--half-width=0.15`：`[-0.15,0.15]^2` m |
| 网格、次数 | `--nx=128 --ny=128 --degree=3` |
| 单元尺寸 | 0.00234375 m；泡径跨 25.6 个 DG 单元 |
| 活动自由度 | 128×128×16×6 = 1,572,864 |
| 共同中心 | (0,0) |
| 气泡平均半径 | `--bubble-radius=0.03` m |
| 激波初始半径 | `--shock-radius=0.045` m |
| 初始激波 Mach 数 | `--mach=1.3`，位于初始激波半径处；不是首次撞击时的 Mach |
| 界面模态 | `--mode=8 --amplitude=0.0015 --phase=0`；振幅为半径的 5% |
| 界面宽度参数 | `--interface-width=0.001` m，固定物理厚度 |
| 界面 XHe=0.9→0.1 厚度 | `2*atanh(0.8)*width` = 0.00219722458 m |
| 未激波压力、温度 | `--pressure=101300` Pa、`--temperature=293` K |
| 空气 gamma、R | 1.4、287 J/(kg K) |
| 氦 gamma、R | 5/3、2077 J/(kg K) |
| 未激波空气、氦密度 | 1.20464734633、0.166458251515 kg/m³ |
| 初始密度 Atwood 数 | `(rho_He-rho_air)/(rho_He+rho_air)` 约 −0.757 |
| 初始激波速度 | −446.048546685 m/s |
| 激波后空气 rho、p、ur | 1.82587804062 kg/m³、182846.5 Pa、−151.762079493 m/s |
| 物理输运 | `--transport=chapman-enskog`；另可选 `inviscid`、`constant` |
| 双曲/抛物 CFL | `--cfl=0.08 --cfl-parabolic=0.1` |
| 终止时间 | `--t-end=0.00012` s，即 120 μs |
| 快照区间数 | `--snapshots=12`，默认初始及每 10 μs 一帧，共 13 帧 |
| 进度间隔 | `--log-interval=100` 个接受步；快照时也记录日志 |
| 圆形分析区 | `--analysis-radius=0.065` m |
| 径向采样 | `--angles=128 --radial-samples=384` |
| 正性均值修复容限 | `--species-mean-repair-tol=0.0000001`，仅 Chapman–Enskog 模式启用；0 可关闭 |
| 全场 CSV / VTK | `--csv=true --vtk=false` |

半径、振幅、厚度、相位、Mach、域和网格等均可运行时设置。相位单位为弧度。要求模态至少为 2、角向采样数至少为模态数的四倍；不使用代表整体偏移的 1 模。`--amplitude=0` 可作为无扰动对照；`--mach=1 --transport=inviscid` 可作为静止材料界面对照。当前开放边界要求实验室系的激波后参考速度小于其声速，过大的 Mach 会明确报错。

## 初场与模型

界面由

\[
R(\phi)=R_b+a_0\cos(m\phi+\phi_0),\qquad
X_{He}=\tfrac12[1-\tanh((r-R(\phi))/\delta)]
\]

定义。过渡区外 8δ 截断为精确纯组分平台；中心取纯氦，避免角度在原点处不定。初始材料界面不是锐界面追踪：XHe 是初始理想气体体积/摩尔比例的参数，随后由偏密度恢复摩尔分数。

未激波区设置

\[
\rho_{air}=(1-X_{He})\frac{p_0}{R_{air}T_0},\quad
\rho_{He}=X_{He}\frac{p_0}{R_{He}T_0},\quad u=v=0.
\]

初始 theta 按相同组成和热力学状态构造，初始 p、T 平衡。激波之外是满足空气 RH 关系的均匀 rho、p 及向心速度，其 x/y 分量随位置变化。初场直接在 LGL 节点采样，初始测得的模态振幅和氦质量随离散分辨率有误差，必须查看第零帧。

状态为 `(rho*u,rho*v,total_energy_density,rho_air,rho_He,theta)`。theta 保留非守恒对流、HLLC 接触面速度及 split 体积项；不按当前质量分数重新覆盖它。HG 使用 density×pressure 指示量、alpha_max=1、alpha_min=0.001 和 MPI 邻居平滑，一阶 FV 子单元重构。复用分布式求解器但关闭网格适配。

Chapman–Enskog 模式包含黏性、导热、二元组分扩散及扩散焓，theta 黏性通量严格为零。空气的 Lennard–Jones ε/k、σ、Pr 为 78.6 K、3.711 Å、0.71；氦为 10.2 K、2.551 Å、2/3，摩尔质量由 `Ru/R` 确定。`constant` 模式采用 `--mu=0.000018 --prandtl=0.72`，没有组分扩散。`inviscid` 完全不建立 BR1。

时间推进为 SSPRK3，各阶段应用现有二维正性处理；阶段失败时恢复整步初态并将 dt 减半，最多缩步 12 次。MPI 核数不得超过 `nx*ny`，保证当前二维正性 hook 没有空进程。

## 外边界及物理解读

四边采用特征远场，其参考是按坐标投影的径向激波后空气储库，BR1 使用配套的参考梯度变量 Dirichlet 迹。边界参考不是“三维球对称参考”，也不是无限域柱面内爆的精确时变解。这定义了有限外域的受驱动工况。

默认外边界距离主要分析区较远。由初始激波后声速与速度估计的边界到分析圆的传播尺度约为 161.5 μs，大于默认 120 μs，但它**只是初始声学估计，不是完整非线性 NS 边界无影响的证明**。关注早期界面演化，完整计算后应至少比较一次扩大域：

```bash
# 与默认128²具有相同h和中心网格位置，只将外域扩大1.5倍
yhrun -n 64 ./build_mpi/dgsem2d_imploding_shock_bubble_mpi --half-width=0.225 --nx=192 --ny=192 --output-dir=RESULT/outer_domain
```

初始法向激波速度粗估名义界面首次接触约在 30～37 μs，汇聚增强、界面过渡厚度及扰动会改变实际接触过程。不要把这一区间当成精确参考时刻。默认终止时间用于覆盖首次作用、压缩及可能的中心反射；是否形成清楚的后期结构由实际结果判断。

## 构建与运行

本机只做小规模 smoke test，完整默认算例在超算运行，不附调度脚本。

```bash
cmake -S . -B build_mpi -DDGSEM_ENABLE_MPI=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build_mpi --target dgsem2d_imploding_shock_bubble_mpi -j 8

# 完整粗网格 NS；64是示例进程数，可按资源调整
yhrun -n 64 ./build_mpi/dgsem2d_imploding_shock_bubble_mpi --nx=128 --ny=128 --vtk=true --output-dir=RESULT/implosion_ns

# 相同网格、界面及初值的无黏对照
yhrun -n 64 ./build_mpi/dgsem2d_imploding_shock_bubble_mpi --nx=128 --ny=128 --transport=inviscid --output-dir=RESULT/implosion_inviscid

# 本机仅短时smoke，不使用这一分辨率评价不稳定性
mpiexec -n 4 ./build_mpi/dgsem2d_imploding_shock_bubble_mpi --nx=12 --ny=12 --t-end=0.00000002 --snapshots=1 --angles=32 --radial-samples=64 --vtk=true --output-dir=/tmp/implosion_2d_smoke
```

默认域128²只是起点。建议根据首轮费用和形态再对比192²或256²；加密时保持物理界面厚度不变。扩大外域和加密网格分别检查，避免将两种影响混在一起。

## 日志、诊断与输出

头部列出模型、MPI 核数、N、网格、自由度、域、半径、扰动、初始物性/RH 状态、输运、外边界、方法、CFL 和时间。进度行输出普通十进制秒及微秒、步数、rho/p/T 范围、界面半径、带符号模态系数、模态幅值、有效/多重交点射线数、氦质量变化、闭合差、HG、正性处理、均值重分配、HLLC 回退、重试和耗时。没有自动收敛 PASS/FAIL。

`imploding_shock_bubble_2d_mpi_history.csv` 保留相同诊断，并增加：

- 氦质心、`integral(XHe)` 面积代理与 `sqrt(area/pi)` 等效半径。
- `integral(4*XHe*(1-XHe))` 混合面积代理，不能解释为网格无关的物理混合质量。
- 全域总质量、总能量变化。边界有空气流入，变化本身不是守恒误差；氦质量单位 kg/m、能量单位 J/m，均对应单位轴向长度。
- 指定模态的有符号 cosine、sine 系数及其模长，同时记录 `cosine/a0` 和 `amplitude/mean_radius`。有符号系数过零用于识别相位反转；绝对模长不包含相位信息。相对振幅可辅助区分几何压缩与扰动相对增强。
- 分析圆内 `integral(abs(omega_z))`、`0.5*integral(omega_z^2)`；vorticity 是单元内 DG 导数，不包括面跳跃分布项，也不是已证明网格无关的湍流统计。
- 正性改变单元的累计阶段次数（同一单元可重复计数，包含舍入修复）、氦单元均值正向变化累计量。后者监测重分配，也包含舍入量；这些统计包含被拒绝阶段，不等于最后接受解的净变化。

从每条射线的 DG 插值摩尔分数寻找**最外侧从高到低穿越 XHe=0.5 的交点**，对完整角向集合计算 Fourier 系数。存在多个交点时单列数量；界面卷起、碎裂后这里只代表径向外包络，不能再当成完整材料轮廓或单模线性振幅。缺失射线时模态量输出 NaN，不伪造零振幅；同时查看二维组分场。

每个快照写：

- `imploding_bubble_0000_interface.csv`：角度、初始/当前界面半径、交点数及x/y。
- `imploding_bubble_0000_rays.csv`：全部角向径向 rho/p/T/ur/YHe/XHe/theta，供检查波系和温度峰值。
- `--csv=true`：每进程的完整 LGL 节点场和 manifest，包含 rho/u/v/p/T/YHe/XHe/theta、闭合差、径向/切向速度、涡量、密度梯度、偏密度和 HG alpha。
- `--vtk=true`：每进程 VTU、PVTU 和带物理时间的 `imploding_bubble.pvd`。VTK 用 LGL 邻节点组成可视化四边形，保留单元间独立点和迹。

默认包括初始和最终，也包括中间快照。`--snapshots=1` 只保存初末；`--t-end=0` 只保存初始。`--csv=false` 只关闭全场 CSV，history、interface 和 rays 仍保留。全场文本快照较大，若主要用 ParaView，可用 `--vtk=true --csv=false`。

```bash
python3 scripts/2d/navier_stokes/plot_2d_imploding_shock_bubble_mpi.py RESULT/implosion_ns --frames=0,3,6,9,12
```

脚本需要 numpy、matplotlib，默认输出到结果目录的 `plots`，生成模态/半径/收支/温度历史、界面演化及所选全场图。全场图分别在各 DG 单元内插值，不合并重复面节点或跨面三角剖分，避免绘图额外平滑激波。仅有 VTK 和诊断 CSV 时仍可绘制历史及界面；全场用 ParaView 打开 PVD。

重点依次评估：初始振幅是否被当前网格正确表示；首次激波作用和扰动相位反转；相对振幅、涡量及卷起形态；温度/闭合差与修复量；同物理厚度网格比较和固定 h 外域比较。不要只凭出现小尺度结构或中心单点峰值判断正确。

## 开发验证

```bash
cmake --build build_mpi --target dgsem2d_imploding_shock_bubble_mpi dgsem_test_imploding_shock_bubble_2d dgsem_test_imploding_shock_bubble_mpi_2d -j 8
ctest --test-dir build_mpi -R '^dgsem_test_imploding_shock_bubble' --output-on-failure
```

覆盖初始压力/温度平衡、空气 RH 质量/动量/能量关系、向心速度、边界匹配态、无激波时的静止扰动材料界面、串行/四进程 Euler 和完整 NS RHS 一致性、阶段正性、氦质量及质心、失败整步恢复、模态诊断与缺失交点处理，以及两种输运模式的初末 CSV/VTU/PVTU smoke test。它们是实现检查，不能替代超算上的完整演化和分辨率验证。

本次本机还执行了四进程24²、N=3、Chapman–Enskog 的0～45 μs短时接触检查：685步、0次拒绝重试，氦质量相对变化约1.85×10⁻¹¹。该网格只用于流程检查。默认128²仅检查初场，测得模态振幅约1.500927 mm（设定1.5 mm）、平均半径30.00121 mm，128条射线均有效；没有在本机运行默认完整120 μs工况。
