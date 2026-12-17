# 三维空气–SF₆ 整球随机扰动内爆 MPI 算例

独立入口为 [main_3d_wu_air_sf6_implosion_full_mpi.cpp](../../examples/3d/navier_stokes/main_3d_wu_air_sf6_implosion_full_mpi.cpp)，目标名为 `dgsem3d_wu_air_sf6_implosion_full_mpi`。沿用 Wu 等的静止空气驱动初态和仓库八分域固定网格算例的气体、输运和离散配置。整球随机界面、均匀立方体外层和中心诊断为本算例选择。无需预先生成一维参考解，也不读八分域数据。

## 默认设置

| 项目 | 设置 |
|---|---|
| 物理区域 | 笛卡尔立方体 $[-0.2,0.2]^3$ m，六个外表面使用特征远场和配套 BR1 条件 |
| 网格 | 每方向 12 个根单元，统一细化 3 层，固定 $96^3$ 单元，$h=4.16667$ mm |
| 空间自由度 | $N=3$，每单元 64 个 LGL 节点，884736 个单元，56623104 个含重复迹的节点，396361728 个标量自由度 |
| 未受激波作用区 | 23000 Pa，298 K。内侧 SF₆，外侧空气。初始速度处处为零 |
| 驱动 | $R_0=0.1$ m，$R_{s,0}=0.14$ m，初始马赫数参数为 1.5。静止高压空气约 125682.64 Pa、494.285 K。激波与组分界面的 tanh 宽度参数均为 5 mm |
| 气体 | 空气和 SF₆ 的 $\gamma$ 分别为 1.4 和 1.094，摩尔质量分别为 28.967 和 146.055 g/mol |
| 离散 | 压力平衡双组分 NS，独立 $\theta$，Chapman–Enskog 输运，BR1，分裂形式 DG，Hennemann–Gassner 指标，HLLC 面通量和一阶子单元 FV |
| 海绵层 | 各坐标绝对值超过 0.18 m 后按三次分布松弛到外侧驱动态。强度参数 4，角落叠加，仅对六个守恒变量加源项 |
| 时间推进 | SSPRK3，双曲、黏性和海绵层 CFL 为 0.08、0.1、0.5。正性失败重试最多 8 次，每次步长减半 |
| 终止时间 | $710.4\,\mu s$，中间输出时刻为 81.4、200、259、370、529.1、629 μs，另存初始和最终时刻 |
| 中心 | `--center-assignment=none`，原点处于流体内部。`--center-assignment=nearest` 开启最近外侧节点赋值，默认半径 5 mm |

原点在八个单元的公共顶点上，三个坐标面都是普通内部面。界面通量通过左右迹计算，不设置原点镜像、壁面、空腔或速度投影。径向速度仅用于分析，原点按零输出，实际笛卡尔速度和动量照常演化。每个方向的最终单元数须为偶数，以便单独提取原点八个迹。

## 随机扰动

球面代码见 [wu_full_sphere_interface_3d.hpp](../../examples/3d/navier_stokes/wu_full_sphere_interface_3d.hpp)。扰动只改变组分界面。半径用有符号的实球谐展开

$$
R(\hat x)=b+\eta(\hat x),\qquad
\eta=\sum_{\ell=36}^{52}\sum_{j=0}^{2\ell}a_{\ell j}Y_{\ell j}(\hat x).
$$

每个次数的总功率满足 $P_\ell\propto\exp[-(\ell-44)^2/(2\cdot2^2)]$。同一 $\ell$ 内产生独立标准正态样本后统一缩放，使 $\sum_j a_{\ell j}^2=4\pi \sigma_R^2 P_\ell/\sum_kP_k$。球谐按 $\int Y_{\ell j}^2\,d\Omega=1$ 归一化。包含奇偶次数及全部正弦、余弦分量，不强制任何坐标面的镜像对称。根进程生成并广播系数。

| 运行参数 | 默认值及含义 |
|---|---|
| `--interface-perturbation=true` | 设为 `false` 得到无扰动整球 |
| `--perturbation-seed=42` | 更换种子可做随机相位对照 |
| `--perturbation-rms=0.0015004` | 整球去均值的半径 RMS，单位 m，与八分域 batch003 的 RMS 近似匹配 |
| `--perturbation-ell-min=36`、`--perturbation-ell-max=52` | 频带两端，允许 2 至 128 |
| `--perturbation-ell-peak=44`、`--perturbation-sigma=2` | 每个次数的功率峰和带宽，保持与旧扰动相近的主导尺度 |

求解 $\langle(b+\eta)^3\rangle_\Omega=R_0^3$ 只调整常数半径，保持锐界面几何体积。弥散界面上的两种气体质量由初场投影另行审计。`interface_perturbation_*.csv` 保存实际系数、分次数功率、角向采样几何与体积核验。`initialization_audit.csv` 给出初始单元均值残差、缩放和组分目标质量。

## 中心专项诊断

[wu_full_center_diagnostics_3d.hpp](../../examples/3d/navier_stokes/wu_full_center_diagnostics_3d.hpp) 只读求解状态。每个接受步检查半径 20 mm 球内的 LGL 压力最大值，保留全过程的最高值、时间和三维位置，重试失败的状态不参与统计。相同峰值优先保留首次出现的时间，同一时刻优先选半径更小的点，再按坐标字典序打破平局。

`center_diagnostics.csv` 默认每 1 μs 以及每次进度报告、快照和终止时输出。`--diagnostic-interval` 的单位为秒，积分步长会对齐时间事件。`center_peak_summary.csv` 汇总该计算时段的压力峰。表中的 `focus_time` 是球内采样压力峰的时刻，需结合峰值半径、平均压力与波系判断几何汇聚时刻。初场和短时测试无法检验回弹或再冲击。

| 字段 | 定义 |
|---|---|
| `center_pressure_max`、`center_temperature_max`、`center_density_max` | 半径 20 mm 内的节点最大值，单位 Pa、K、kg/m³。三个极值可位于不同节点 |
| `pmax_x/y/z/r` | 当前采样压力最大节点的坐标及距原点距离，单位 m |
| `peak_pressure_to_date`、`focus_time`、`focus_x/y/z/r` | 截至当前的全部接受步中球内压力最大值及对应时空位置 |
| `center_pressure_mean_r10/r20/r40` | 三个固定物理球内的体积平均压力，半径分别为 10、20 和 40 mm |
| `center_energy_r20` | 20 mm 球内总能量积分，单位 J |
| `vertex_pressure_0` 至 `vertex_pressure_7` | 原点八个独立压力迹。编号为 $1_{x_c>0}+2\,1_{y_c>0}+4\,1_{z_c>0}$，下标 c 表示单元中心 |
| `center_vertex_pressure_spread` | 八迹的极差除以算术均值 |
| `center_hg_alpha_max`、`rejected_attempts` | 20 mm 球内节点所属单元的最大混合系数、全域累计拒步数 |

固定球积分采用物理空间的球积点，角向取 20 个 Gauss–Legendre 纬度节点和 40 个等间隔方位角。径向每段不超过 1 mm，每段 4 点高斯积分。球积点按所在单元的 LGL 子区间三线性插值，预先汇总到节点权重并核验全局权重和。该诊断属于数值近似，计算方程和网格保持笛卡尔形式。

打开中心赋值时，$r<0.005$ m 的每个目标节点复制最近的外侧 LGL 状态，包含全部七个变量，允许跨 MPI 进程查找。初始场和 SSPRK3 的基态、三个阶段均执行。赋值会改变守恒量，`center_assignment_audit.csv` 单独列出有符号改变量、绝对改变量和正性处理改变量。总收支的赋值修正权重依次为 $1,1/6,2/3,1$。关闭时实际赋值次数和赋值改变量均为零。

## 构建与运行

```bash
cmake -S . -B build_mpi -DCMAKE_BUILD_TYPE=Release -DDGSEM_ENABLE_MPI=ON
cmake --build build_mpi --target dgsem3d_wu_air_sf6_implosion_full_mpi -j 4
```

超算已分配 1024 进程时可使用下面的命令。程序默认运行完整演化。

```bash
yhrun -n 1024 ./build_mpi/dgsem3d_wu_air_sf6_implosion_full_mpi \
  --base-elements=12,12,12 --levels=3 --degree=3 \
  --center-assignment=none --perturbation-seed=42 \
  --output-dir=docs/results/3d/navier_stokes/wu_air_sf6_implosion_full_mpi/batch001
```

单独导出初场时加 `--initial-only=true`。对照组使用不同输出目录，其他参数不动，仅设置 `--center-assignment=nearest --center-assignment-radius=0.005`。如只检查无扰动基线，保持中心赋值关闭并设置 `--interface-perturbation=false`。

本机 smoke test 只覆盖短时流程。

```bash
mpirun -np 3 ./build_mpi/dgsem3d_wu_air_sf6_implosion_full_mpi \
  --base-elements=2,2,2 --levels=2 --projection-depth=0 \
  --t-end=0.000000008 --diagnostic-interval=0.000000002 \
  --csv-interval=0.000000004 --snapshots=0.000000004 \
  --output-dir=build_mpi/wu_full_smoke
```

## 输出与比较

- 控制台默认每 50 步或 5 μs 以及各快照时刻报告十进制物理时间、步数、网格量、密度压力温度范围、界面半径、混合宽度、闭合偏差、质量和能量收支、海绵层 SF₆、步长、拒步、中心赋值影响、球内统计与耗时。
- `wu_air_sf6_implosion_full_3d_mpi_history.csv` 另含自由度、各项时间步限制、各组分质量、动量、边界通量、松弛源、正性修复、HLLC 回退和原始及校正收支。独立 $\theta$ 不按守恒量判断。径向 CSV 保留球壳平均量、角向波动和球壳体积。
- `wu_air_sf6_implosion_full.pvd` 关联各时刻的 PVTU。默认写 11 个字段，开启赋值后额外保存掩码与供值距离。`--vtk-variables=all` 写全部字段。`--vtk-variables=rho,pressure,temperature,Y_SF6,alpha` 可减少输出。支持 zlib 的构建可使用 `--vtk-compression=zlib`。`--vtk=false` 保留表格和日志。
- 默认关闭中心赋值、二进制无压缩、原始 LGL 节点时，按小网格实测的输出规模估算，每个完整快照约 8.9 GB。8 个时刻合计约 71 GB。应给表格、日志及已有文件留出额外空间。调小 `--vtk-subcells` 会改变单元内显示分辨率，保留原始节点时用默认值 0。
- 八分域 $64^3$ 的单元边长为 3.125 mm。整球 $96^3$ 的单元边长为 4.167 mm，对应八分域 $48^3$。此次改变了分辨率、扰动实现和内部对称约束，单组结果只能检查长指是否仍沿坐标方向集中。更严格的比较需要固定分辨率与初值，并改变单个条件。
