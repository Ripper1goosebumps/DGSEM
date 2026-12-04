# 三维平面激波–球形氦气泡 MPI 粗网格算例

独立入口 `dgsem3d_planar_shock_bubble_mpi`，物理参数参考 Niederhaus et al., *A computational parameter study for the three-dimensional shock–bubble interaction*, **JFM 594 (2008), 85–124**, DOI [10.1017/S0022112007008749](https://doi.org/10.1017/S0022112007008749)，表 1 的第 3 组 Air/He、§4 和 Figure 7。

源码：

- `examples/3d/navier_stokes/main_3d_planar_shock_bubble_mpi.cpp`：参数、MPI 推进、历史及快照调度。
- `examples/3d/navier_stokes/planar_shock_bubble_3d.hpp`：物性、球面初始化、算子及六面开放收支。
- `examples/3d/navier_stokes/planar_shock_bubble_output_3d.hpp`：派生场、分块归约的剖面/切片 CSV、VTU/PVTU。

既有平面材料层、隔离检查与其他球形算例均保留。本入口默认计算完整球体，使用压力平衡七变量模型、固定笛卡尔 DGSEM 和 HG DG/FV。论文采用四分之一球体、多流体 Euler 和 AMR，因此这是同一物理工况的 DGSEM 粗网格对照，不等同于论文原离散及最细分辨率。

## 1. 默认物理参数

全部使用 SI 单位。论文 §4.3 正文指定初温 293 K，而表 2 表注写 300 K；这里采用正文 **293 K**，密度和声速由 EOS 一致推算，不硬编码舍入后的密度。

| 参数 | 默认值 |
|---|---|
| 空气/氦气 gamma | 1.399 / 1.667，固定比热 |
| 空气/氦气摩尔质量 | 28.967 / 4.003 g/mol |
| 通用气体常数 | 8.31446261815324 J/(mol K) |
| 未受激波 p/T | 101300 Pa / 293 K，空气和氦相同 |
| 未受激波速度 | 两种气体均静止 |
| 初始空气/氦气密度 | 约 1.20451208 / 0.16645361 kg/m³ |
| 激波马赫数 | 1.68，以未受激波空气声速归一化 |
| 激波方向/速度 | +x / 约 576.258417 m/s |
| 激波后空气 rho/p/T/u | 约 2.60886665 kg/m³ / 316613.17956 Pa / 422.81116 K / 310.20027 m/s |
| 初始激波位置 | x=0.02 m |
| 球心/半径 | (0.075,0,0) m / 0.0254 m |
| 计算区域 | [0,0.4064] × [-0.1016,0.1016]² m³ |
| 重力、表面张力、反应、外部源项 | 关闭 |
| 人为球面随机扰动 | 不添加 |
| 默认物理输运 | inviscid：黏性、导热、组分扩散均为零 |

图 6 的入口至初始激波为 2 cm，初始激波至球心为 5.5 cm，因此入口设为 0 时球心是 7.5 cm。论文的轴向方向为 +y，这里改记为 +x；轴向长度取 16R，完整横截面取 8R×8R。论文轴向长度随需要选择，本入口的 0.4064 m 是公开的计算区域选择。

激波后状态由空气的 Rankine–Hugoniot 关系计算。马赫数是激波马赫数，激波后的实验室系流动仍为亚声速，不能据此把入口称为超声速入口。

## 2. 模型、球面和数值设置

```text
Q=(rho*u,rho*v,rho*w,rho*E,rho_air,rho_He,theta)
rho=rho_air+rho_He
p_theta=(rho*E-0.5*rho*|u|²)/theta
theta_t+u·grad(theta)=0, Fv_theta=0
T=I/(rho_air*cv_air+rho_He*cv_He)
```

theta 独立推进，阶段后不按组分重置。每个切割的 LGL 权重 FV 子单元用 10³ 个子采样估计球内体积分数 f；完全在球内/外的子单元直接分类。对应初值为：

```text
rho_air=(1-f)*rho_air0
rho_He=f*rho_He0
theta=(1-f)/(gamma_air-1)+f/(gamma_He-1)
rho*E=p0*theta, velocity=0
```

这样混合区初始 p/T 平衡，纯气体平台保持严格零缺席组分。f 不是氦质量分数；在初始共同 p/T 下，f 等于氦摩尔分数 X_He。子采样只是几何积分，不是额外物理网格。入射激波按节点两侧状态初始化；若恰与单元面重合，面上节点使用各自单元内部迹。

| 数值参数 | 默认值 |
|---|---|
| N / 网格 | **3 / 64×32×32** |
| 单元尺寸 | hx=hy=hz=0.00635 m |
| 气泡直径跨越单元数 | 8 |
| 单元/节点/七变量自由度数 | 65536 / 4194304 / 29360128 |
| 节点/积分 | LGL，4³ 点/单元 |
| 体积形式 | split / pressure-equilibrium flux differencing |
| 表面/FV 通量 | 压力平衡 HLLC；无效星区回退 Rusanov |
| FV 重构 | 一阶分片常数 |
| HG | rho*p，alpha_max=1，alpha_min=0.001，MPI 邻居平滑 |
| theta 界面速度 | HLLC 接触速度 |
| 积分器 | SSPRK3 |
| 双曲/抛物 CFL | 0.08 / 0.1，后者仅在 NS 模式生效 |
| 阶段限制 | 七变量正性；分密度下限 0，rho/p/theta 下限均 1e-12（各自 SI 单位） |
| 二元守恒均值修复 | 相对容差 1e-7，MPI 全局质量补偿 |
| 正性失败重试 | 每步最多 8 次尝试，dt 每次乘 0.5，最小 dt=1e-14 s |
| 最大步数 | 1000000；未到最终时间便耗尽时非零退出 |

默认 inviscid **直接使用双曲时间推进，不执行每阶段 BR1 零系数通量计算**。BR1 梯度只在历史诊断/快照时计算，用于涡量、密度梯度等。

`--transport=chapman-enskog` 是可选 NS 扩展：沿用既有双曲/BR1 耦合、应力、Fourier 导热、组分扩散和扩散焓。空气的 epsilon/k=78.6 K、sigma=3.711 Å、Pr=0.71；氦为 10.2 K、2.551 Å、2/3。输运闭合与 EOS 使用同一组运行时摩尔质量。该模式不是论文无黏模型。

## 3. 边界和时间

默认 `--boundary=characteristic`，六面使用多组分特征远场及匹配的 BR1 边界。外部参考是随入射激波移动的纯空气背景：x < x_shock + Wi*t 为激波后空气，另一侧为激波前空气。边界按传播方向使用内部和外部信息，遇到超声速回流时用外部参考状态。

`--boundary=extrapolate` 可复现原始批次使用的六面零阶外推，双曲外态等于内态，NS 黏性部分采用自然外推。该设置会把内侧扰动也用作入流数据，适合与特征远场做边界对照。计算域没有周期、固壁和对称面，论文四分之一计算域的两个内侧对称面由完整球体区域替代。

时间明确分两种：

```text
t = 从程序初值起算的仿真时间 [s]
t_hit=(x_center-R-x_shock)/Wi ≈ 0.00005136584406843 s
tau=(t-t_hit)*Wt/R
Wt=1344 m/s，采用论文表 1 的透射激波速度作归一化
```

该接触时刻由未扰动球面和入射激波推算，不使用随网格改变的数值探测时刻。程序初始 tau 约 -2.71794。默认最终 tau=25，对应 t 约 **0.00052383608216367 s**。Wt 只用于时标，不用于设置气体速度；更改 Mach/物性后，需显式选择合适的 `--reference-speed` 才能继续作对应文献时标比较。

| Figure 7 的 tau | 本入口仿真时间 s |
|---:|---:|
| 1.4 | 0.00007782417740176 |
| 2.6 | 0.00010050274883033 |
| 5.2 | 0.00014963965359224 |
| 9.9 | 0.00023846405835414 |
| 15 | 0.00033484798692557 |
| 24.9 | 0.00052194620121128 |

这六个时刻默认导出切片/剖面 CSV。步长精确停在快照与终止时刻；发生重试后按实际接受步长推进。

- `--tau-end=...` 与 `--t-end=...` 互斥。
- `--snapshot-taus=...` 与 `--snapshot-times=...` 互斥；`none` 关闭中间快照，初始/最终仍自动处理。
- 缩短 t_end 的 smoke test 自动跳过超出时间段的默认论文快照；显式给出的快照必须互不重复且严格位于 (0,t_end)。

## 4. MPI 编译和运行

```bash
cmake -S . -B build_mpi -DDGSEM_ENABLE_MPI=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build_mpi --target dgsem3d_planar_shock_bubble_mpi -j 4

# 本机仅 smoke：16×8×8，1 微秒；不是完整工况
mpiexec -n 4 build_mpi/dgsem3d_planar_shock_bubble_mpi \
  --elements-x=16 --elements-y=8 --elements-z=8 --t-end=0.000001 \
  --slice-nx=17 --slice-nr=9 --line-points=33 --log-interval=0 \
  --output-dir=docs/results/3d/navier_stokes/planar_shock_bubble_smoke

# 超算完整粗网格：默认 N=3、64×32×32、tau=25
mpiexec -n 128 build_mpi/dgsem3d_planar_shock_bubble_mpi \
  --output-dir=docs/results/3d/navier_stokes/planar_shock_bubble_mpi/batch_001

# 若希望六个论文时刻也保存完整三维快照
mpiexec -n 128 build_mpi/dgsem3d_planar_shock_bubble_mpi \
  --vtk-snapshots=true \
  --output-dir=docs/results/3d/navier_stokes/planar_shock_bubble_mpi/batch_002
```

进程数可按资源调整；程序直接生成各进程本地笛卡尔网格，不能超过总单元数。一个七变量双精度状态场总计 224 MiB，不包含 RK/RHS、几何、梯度和输出缓存。仅线/切片的固定大小数据块归约到根进程，不收集完整三维场。这里不提供调度脚本，不加入 checkpoint。本机未运行默认生产网格或完整 tau=25 演化。

## 5. 日志和文件

日志首部及 `run_parameters.txt` 记录完整物理与数值设置。每 100 步及 Initial/Snapshot/Final 输出 time（普通十进制）、tau、步数、rho/p/T/Y_He 范围、theta 下限、最大速度/涡量、氦质量及变化、氦质量中心、体积比、HG 激活比例、压力闭合差、开放收支、限制/均值修复、通量回退和拒绝步。所有模式仅输出观测量，无自动收敛判定，也不对激波问题输出光滑解的 N+1 收敛阶。

同一行的 `hot_*` 字段取自全局最高温的同一个 LGL 节点，包括坐标、全局单元和单元内节点编号、速度、密度、压力、氦质量分数、HG 权重，以及由当时空间 RHS 求得的瞬时温度变化率 `hot_temperature_rhs`（K/s）。该变化率不包含 RK 阶段限幅引起的变化。可减小 `--log-interval` 观察短时尖峰。

| 文件 | 内容 |
|---|---|
| `planar_shock_bubble_3d_mpi_history.csv` | 全局历史，含网格/自由度、变量范围、六个守恒量的积分、变化、瞬时 RHS/边界通量及收支 |
| `shock_bubble_samples.csv` | 快照索引、t、t-t_hit、tau、文件 stem、VTK/CSV 开关 |
| `shock_bubble_initial/final*.pvtu` 及每 rank VTU | 默认初始和最终的完整三维派生场，二进制 appended raw |
| `shock_bubble_*_axis.csv` | 沿初始球心轴线的 x 剖面，默认 2001 点 |
| `shock_bubble_*_xy.csv` | z=center_z，默认 513×257 点 |
| `shock_bubble_*_xz.csv` | y=center_y，默认 513×257 点 |
| `shock_bubble_*_rotated30.csv` | 绕 +x 的 30° 过轴切片，默认 513×257 点 |

切片径向方向为 (0,cos(phi),sin(phi))，法向为 (0,-sin(phi),cos(phi))，phi 从 +y 向 +z 量取。`vorticity_normal` 为有符号投影，不能用涡量模代替它比较正负涡量结构。切片是在固定实验室坐标中，不随氦质量中心移动。

字段包括 rho、三方向速度、p_theta、T、Y_He、X_He、theta、两组分分密度、p_EOS、相对压力闭合差、alpha、三方向涡量/涡量模、密度梯度模，以及 mu/kappa/D_He。压力闭合差定义为 (p_EOS-p_theta)/p_theta。涡量由 BR1 速度梯度计算。

线/切片采用同一单元内相邻 LGL 节点派生量的分段三线性插值，避免高阶穿越间断产生新的作图过冲；不跨 DG 面混合左右迹。采样点落在单元面时固定取正侧单元迹，最外边界取最后一个单元迹。CSV 写出全局单元编号和采样约定。这些采样量与高阶多项式点值误差范数不同。

气泡质量中心按 rho_He 加权。`weighted_species_volume=integral(X_He)` 是组成推算的体积分数代理，不是独立 VOF 变量；体积比和压缩比以本次离散初始积分为基准。初始日志另给解析球体体积及差异。`X_He>=0.5` 的节点包络用于粗略尺寸，`has_XHe_half_contour=0` 时包络置零并明确标记缺失。不得把它当精确等值面重建。开放域的原始质量/能量变化应结合边界通量解释；`rate_balance` 是瞬时 RHS+向外数值通量，不是累计时间积分误差。

`hllc_fallbacks` 及正性/修复计数为累计调用统计，包含诊断调用或被拒绝步所做的工作。它们用于观察算法活动，不能直接当作独立单元数。

可用 `--vtk=false` 关闭全部三维文件，`--vtk-initial=false` 仅省略初始三维快照；`--vtk-snapshots=true` 添加中间三维文件。CSV 各自由 `--slices`、`--profiles` 控制。`--vtk-subcells=0` 保留原 LGL 节点，`--vtk-compression=zlib` 需要编译时找到 zlib。所有参数见 `--help`。

## 6. 首轮评估与测试范围

粗网格重点作密度/组分切片、有符号涡量切片、压力或密度梯度图、轴线 rho/p/T/Y_He 剖面，以及氦质量、中心和体积比随 tau 曲线。检查透射波领先、外部波系、气泡压缩和平移、主涡环与整体变形；论文的最细 AMR 结构不应要求这套 8 单元/直径的固定网格逐点复现。

补充密度和波面诊断可复用原绘图模块的 CSV/清单读取器，不需要重新求解或重采样三维 VTK：

```bash
python scripts/3d/navier_stokes/plot_3d_planar_shock_bubble_density.py \
  --input-dir=/path/to/batch_002 \
  --output-dir=/path/to/batch_002/plots/density_wave_diagnostics --dpi=220
```

输出仅为 PNG：三种切面的密度演化、入射激波参考系中的密度/压力放大、空气区密度相对外侧条带的差、最终三切面对照及压力等值线位置。差值图的外侧条带为 `2.5Rb≤|r|≤3.5Rb`，并遮罩 `XHe≥0.01`；该条带是同帧数据内部的对照，不能当作精确未扰解。高对比差值图固定色标±0.15 kg/m³，饱和范围由色条箭头标明。

压力候选位置使用 `(p0+p2)/2` 从高到低的最下游交点，搜索范围为未扰入射位置±2Rb，并记录交点组分。在折射、多波阶段它可能对应不同分支，不能当作严格的唯一激波追踪器。切片采样间距也不等于 DG 网格分辨率；波面弯曲及其后期减小不构成失稳或收敛证明。

回归只使用小网格：物性/RH、切割球体初始 p/T、体积积分、串行/4-rank RHS 与 SSPRK 阶段一致性、六面开放收支、CSV 和二进制 VTU/PVTU、输出时刻，以及少量步的 NS/特征边界组合。另有 128 个 N=2 单元推进到 tau=0.2 的小型接触后 smoke；这不是完整工况验证。完整 tau=25 与网格依赖由超算结果评估。

```bash
cmake --build build_mpi --target dgsem_test_planar_shock_bubble_3d dgsem_test_planar_shock_bubble_mpi_3d -j 4
ctest --test-dir build_mpi -R planar_shock_bubble --output-on-failure
```
