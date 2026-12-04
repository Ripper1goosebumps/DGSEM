# Wu 空气–SF₆ 八分之一内爆：独立 DGSEM/NS/AMR MPI 算例

独立入口：`dgsem3d_wu_air_sf6_implosion_octant_amr_mpi`。
独立源码、输出目录及 `wu_sf6_*` 文件前缀与已有 Pullin 空气–氦、同心球泡、球形内爆算例分开。
不读取旧初场、一维参考、Chisnell/Ponchaut 背景或已有计算结果；静止高压驱动层直接按本文公式初始化。
求解器仍使用笛卡尔坐标七变量压力平衡 NS，未添加球坐标控制方程或几何源项。

## 文献依据与适配范围

- Wu, Liu & Xiao, *A Numerical Investigation of Richtmyer-Meshkov Instability in Spherical Geometry*, AAMM 11 (2019), 583–597，[DOI](https://doi.org/10.4208/aamm.2018.s03)：气体、界面/驱动初场、Mach、尺度和诊断时刻。
- Bhagatwala, *Shock-Turbulence Interaction and Richtmyer-Meshkov Instability in Spherical Geometry* (Stanford, 2011)，[永久记录](https://purl.stanford.edu/fr407rm7881)：p.13 三个内侧对称面、附录 A 的镜像奇偶、附录 B pp.165–168 的特征边界与三次海绵。其 A=4、n=3、每方向 10% 厚度来自附录，不是声称从 Wu 文中恢复了相同海绵参数。
- [NIST JPCRD 16 (1987), p.508](https://srd.nist.gov/JPCRD/jpcrd329.pdf)：有效空气及 SF₆ 的 Lennard–Jones 参数。
- [NIST SF₆ 低密度物性表](https://www.nist.gov/pml/sensor-science/fluid-metrology/database-thermophysical-properties-gases-used-semiconductor-21)：300 K 的黏度/比热/导热对应 Pr 约 .90。SF₆ 的常比热 gamma=1.094 是室温近似，不能当作高温变比热模型。

这是采用文献流场参数的**本仓库压力平衡 DGSEM/NS 实现**，不等于原文算法复现。原文是高阶紧致差分、滤波和 LAD；这里使用独立 theta、HG DG/FV、BR1 和正性处理。物性默认值有公开出处，但尚未确认逐项等于 Wu 引用的输运表。

原文表 1 给出 `R_int=.005 m, R_ext=.157 m, L_sp=1.8 m`，没有完整说明中心有限球面数值边界及球壳/笛卡尔网格细节。本实现明确使用 `[0,.2]^3 m`，原点保持流体，三个坐标面对称，不创建小球固壁或球形截断面；外海绵为三条笛卡尔条带，宽度 .02 m。中心反射与外边界受此适配影响，不能宣称与论文中心处理完全相同。

## 默认参数

| 类别 | 设置 |
|---|---|
| 计算域 | `[0,0.2]³ m`，物理球心 `(0,0,0)`，仅计算正八分体 |
| 气体 | 外部空气，内部 SF₆，均为理想气体；非空气–氦 |
| 守恒/独立变量 | `(rho*u,rho*v,rho*w,rho*E,rho_air,rho_SF6,theta)`，theta 独立输运 |
| gamma | 空气 1.4；SF₆ 1.094，常比热近似 |
| 摩尔质量 | 28.967 / 146.055 g/mol，`R_i=8314.46261815324/M_i` |
| 未激波状态 | p=23000 Pa，T=298 K，速度全部为零 |
| 界面基准半径 | `R0=.1 m` |
| 扰动 | 开启，`a0/R0=.03, k=32`，下述 egg-carton 形式 |
| 材料层 tanh 厚度参数 | `L_rho=.05R0=.005 m`，不是 1%–99% 全宽 |
| 初始驱动跳跃半径 | `Rs=1.4R0=.14 m` |
| 初始名义 Mach | 1.5，可改为 1.2 或 1.8；不是到达材料界面时的 Mach |
| 驱动层 tanh 厚度 | `epsilon=.05R0=.005 m` |
| 高压空气驱动态 | rho≈.885864242479 kg/m³，p≈125682.644819 Pa，T≈494.285048275 K，u=0 |
| 输运 | Chapman–Enskog 黏度/导热/二元扩散及扩散焓，可切换 inviscid |
| LJ epsilon/kB、sigma、Pr：空气 | 78.6 K、3.711 Å、.71 |
| LJ epsilon/kB、sigma、Pr：SF₆ | 222.1 K、5.128 Å、.90 |
| 内侧边界 | x=0/y=0/z=0：Euler 镜像 + 黏性对称迹 |
| 外侧边界 | x=.2/y=.2/z=.2：高压空气参考态特征远场 + 配套 BR1 |
| 海绵 | 开启，每方向最后 10%，三次，A=4，参考 `L_ref=R0, a_ref≈346.048908 m/s` |
| 面/FV 通量 | HLLC，使用已有不可容许状态回退；theta 用 HLLC 接触速度 |
| 体积项 | 压力平衡 split + HG DG/FV，alpha_min=.001、alpha_max=1、邻居平滑，一阶 FV 重构 |
| 时间推进 | SSPRK3，每阶段正性；失败整步缩半，最多 8 次重试，minimum_dt=1e-14 s |
| CFL | 双曲 .08、黏性 .1、海绵 .5；全局显式时间步 |
| 负组分均值 | 沿用全局守恒补偿，最大相对阈值 1e-7；不按组分重置 theta |
| 网格 | 根 `8×8×8`，N=3，最大附加层级 3，dynamic 路径 |
| 最细 h | .003125 m，正八分体内等效 64³，全镜像后跨整个立方体等效 128³ |
| 叶数上限 | 300000；超过则明确失败，不静默丢弃加密请求 |
| 中心保护 | r<.02 m 的相交单元保护到最高层级 |
| 海绵网格保护 | 交叠条带的单元至少 `min(3,max_level)`，避免厚度被一个粗单元吞掉 |
| 终止时刻 | .0007104 s，即 710.4 μs |
| 物理 CSV 间隔 | 5 μs；此外每 50 个接受步报告一次，快照/初末另行报告 |
| 中间快照 | 81.4、200、259、370、529.1、629 μs；初始和最终自动添加 |
| 诊断径向区间 | 0≤r<.157 m，64 个 LGL 体积加权球壳 |
| VTK | 默认初始/中间/最终，binary appended raw，原 LGL 节点；可选 ASCII/zlib/变量筛选 |

这些论文时刻是方便对照的输出采样点。本模型、网格和中心处理下的实际碰撞、汇聚及再次撞击时间应从本次解场测量，不能将采样时刻直接当作已验证事件。
默认最细 h 虽小于材料层 tanh 参数，仍不能据此认定 k=32 的扰动、压缩后的材料层及后期混合已经解析。

## 初场与驱动公式

正八分域内令 theta 为相对 z 轴的极角，phi 为 x–y 平面方位角：

```
zeta = R0 * (1 + amplitude * cos(k*theta) * cos(k*sin(theta)*phi))
Y_air = 0.5*(1+tanh((r-zeta)/L_rho))
Y_SF6 = 1-Y_air
```

关闭扰动：`--interface-perturbation=false`。论文的角名文字存在歧义，这里按照公式在 theta=0 无极点奇异的解释实现。完整球面需要对正八分体作坐标镜像；原连续角函数在所有对称面上**不一定有光滑的偶对称导数**，不能把本镜像延拓说成无缝的全域单模函数。VTK 反射时速度分量须按奇偶翻转。

设 g=gamma_air，m=Mach：

```
c = (g+1)*m²/((g-1)*m²+2)
d = 1+2*g/(g+1)*(m²-1)
kappa = (g-1)*(m²-1)/((g+1)*m)
z = 1+kappa*sqrt(c/d)
A_rho = c*z^(2/(g-1))
A_p = d*z^(2*g/(g-1))
S(r) = 0.5*(1+tanh((r-Rs)/epsilon))
```

此为论文 2.7c,d 的代数解。不能将 A_rho/A_p 换成普通激波 RH 的 c/d，因为这里所有初始速度均为零，是静止高压层产生内向激波的启动构型。
先用 Y、p0、T0 计算混合物 rho 和 theta，再将两种部分密度乘 `1+S*(A_rho-1)`，设置内部能量为 `p0*(1+S*(A_p-1))*theta`。

初场按独立递归 Gauss4 求积取得每个叶单元的七变量均值，`projection-depth=3`；节点涨落用共同系数缩放以保正并限制初场 p/T 范围。所有七变量的均值共同拟合，theta 不事后重构。粗单元的混合平均与非线性 EOS 不可交换，因此初始节点可有闭合偏差；`initialization_audit.csv` 和 history 的初始 closure 必须随网格检查。均值守恒与初场点值热力学精确不能混为一谈。

## 对称边界与海绵

黏性对称边界为本次新增的可复用 `PressureEquilibriumSymmetryParabolicBoundary3D`：

- 梯度迹速度只保留切向分量，标量外推。
- scalar 的法向导数为零；保留 `du_n/dn`，去除混合奇偶不相容项。
- 法向黏性动量通量保留 `tau_nn*n`，切向牵引、热流、组分扩散、能量通量及 theta 通量为零。

不能用“全部黏性通量等于零”代替对称面，也不能用无滑移壁面阻断切向流动。原点是三个对称面的交点；不存在额外球形反射体。

每方向海绵因子和源项：

```
eta_i = clamp((x_i-0.18)/0.02,0,1)
sigma = (A*a_ref/R0) * (eta_x³+eta_y³+eta_z³)
S_Q[0:6] = -sigma*(Q[0:6]-Q_driver[0:6])
S_theta = 0
```

角点 sigma_max≈41525.868925 s^-1，海绵时间步上限 `.5/sigma_max≈12.04 μs`。
单方向无量纲 A=4 的有量纲映射在此明确选用 R0/a_ref；不是将无量纲的 4 直接当作 4 s^-1。
角点相加、固定高压空气目标和 S_theta=0 是本实现的明确选择，未在论文中逐项得到指定。
材料进入海绵会影响组分/能量；history 记录 `sponge_Y_SF6_max`，明显升高时应扩大域或调整分析窗口，不能继续把海绵当成不影响物理的装置。

每个**接受步**按 SSPRK3 权重 `(1/6,1/6,2/3)` 分别积算双曲净流出、黏性净流出和海绵体积源，核对：

`balance = I(t)-I(0) + integral(boundary_hyperbolic-boundary_viscous) - integral(sponge)`。

前三个动量、总能量、两种部分质量各自记账。对称面压力/法向应力也计入动量边界收支，不能预期八分域动量守恒。theta 不是此六变量守恒收支的成员。失败尝试的边界/源积分不累计；限制器/HLLC 计数可能包含失败尝试或诊断调用。

## AMR 流程与参数

`--mesh-path=dynamic` 为默认；`fixed` 只作初始局部加密；`uniform` 全域细化到最高层级后固定。
初始反复细化，几何包络覆盖扰动界面与激波各两侧 3 个 tanh 厚度；每轮在 t=0 重采样。最终正性处理后定义收支基准。演化中的细化/粗化只做守恒转移，不重采样初场。

组合指标包含材料、压力、压缩、涡量、HG，尺度依次 .1/.1/.1/.1/.25，面邻居缓冲 1 层、衰减 .5。
三层目标为 `0,max(0,levels-1),levels`；细化阈值 .25/1，粗化迟滞 .125/.5，连续两次粗化请求才允许粗化。中心/海绵保护优先。
累计 `dt / min(h/(|u|+c))` 达到 .5 后触发适应；可用 `--amr-time-interval` 增加物理时间上限。
迁移后重建双曲/BR1/边界缓存及粗化延迟状态；实际 `revision`、局部叶数范围和各级叶数均记录。
AMR 减少更新单元数，但不能消除最细单元对全局显式 dt 的限制，也不能保证避免正性重试。

## 日志、CSV 与作图

运行头完整列出气体/流场/输运、坐标边界、海绵单位与目标、N/MPI/层级、CFL、输出及论文适配说明。
进度行输出普通十进制 time、步数、实际叶数、rho/p/T 范围、Yair=.5 平均半径、混合宽度、闭合偏差、质量/能量收支、海绵中 SF₆、拒绝步、dt 和 wall_time；实际适应时另报细化/粗化/迁移。

| 文件 | 内容 |
|---|---|
| `parameters.txt` | 本次实际参数及文献/适配说明 |
| `wu_air_sf6_implosion_octant_amr_3d_mpi_history.csv` | time/N/ranks/DOFs/叶数/层级/局部负载、dt_H/dt_V/dt_sponge/接受dt、重试、rho/p/T/Y_SF6 范围、闭合 Linf/RMS、对称面法向速度、均匀流误差、界面/混合诊断、限制器/修复/HLLC、六变量积分/变化/边界/源/残差、分项耗时 |
| `initialization_audit.csv` | 初始各轮叶数、均值拟合残差、最小缩放和限制单元、目标部分质量 |
| `amr_history.csv` | 物理时刻、revision、旧/新叶数、细化/粗化/平衡/迁移、七变量转移最大积分差、耗时 |
| `snapshot_manifest.csv` | 初/中/末快照的真实时间、stem、是否写 VTK、revision 和叶数 |
| `wu_sf6_initial/sample_*/final_radial.csv` | 体积加权球壳 rho/p/T/Y_air/Y_SF6/u_r，rho/p 壳内 RMS、壳体积 |
| 同 stem 的 `.pvtu` 与 rank `.vtu` | 19 个节点字段及实际自适应元数据 |
| `wu_air_sf6_implosion_octant.pvd` | 仅列已成功发布的 VTK 时间序列 |
| `timing_summary.csv` | 初始之后推进/AMR/输出及启动至结束总耗时，逐项取进程最大值 |

19 个 VTK 节点字段为：七变量、rho、pressure、temperature、Y_air、Y_SF6、velocity_x/y/z、radial_velocity、closure_relative、alpha、sponge_sigma。
另有 `root_id,morton_path,level,owner_rank,local_element_id`、TimeValue、mesh_revision 等元数据；实际 owned 叶按进程输出，空进程合法。
`--vtk-variables` 筛选字段，`--vtk-subcells=0` 保留真实 LGL 点；正值为显示插值，可能额外产生过冲。VTK/PVTU 与 CSV 同时输出不冲突。

诊断定义与限制：

- `r_Yair_001/050/099` 从径向球壳平均的相邻有效点线性求最外侧交点；用于界面位置代理，不是逐方向精确界面射线。
- `mixing_width=∫<Y_air>(1-<Y_air>)dr` 在 `[0,radial-max)` 内有效球壳上计算，输出覆盖率。不能把论文 W0=1.53 mm 强行作为本初场结果。
- 等效体积半径由八分域内积分 SF₆ 摩尔/理想体积分数后镜像得到；部分质量及其他 I 默认仍是八分域量。
- `pressure_gradient_radius_proxy` 是径向平均压力最大梯度位置，可能切换到反射/透射波，不能当作唯一入射激波轨迹。
- 节点 LGL 加权落入球壳是诊断采样，不是精确角向积分；粗网格窄壳会缺采样，相关量输出 NaN，并记录 coverage。不要把缺采样导致的 NaN 当作状态求解失败；应调整 bins 或后处理重采样。
- `rho_angular_rms/pressure_angular_rms` 实为有限壳厚中的加权散布，含径向变化贡献，并非固定半径的纯角向球对称误差。
- uniform_relative_error 仅在 `--problem=uniform` 对均匀保持有意义；implosion 模式不是与解析解的误差收敛测试。

作图优先顺序：`Y_SF6=.5` 三维等值面及三个坐标切面；径向 Y/p/rho/u_r/T 随时间；r001/r050/r099 和 W；节点温度峰值/闭合偏差/alpha；AMR 层级叠加材料面/激波；六变量净收支及海绵中材料含量。压力切面只能展示波系，不能替代材料等值面判断失稳。
只输出诊断，不输出物理正确性或收敛性的自动 PASS/FAIL。

## 编译与运行

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DDGSEM_ENABLE_MPI=ON
cmake --build build --target dgsem3d_wu_air_sf6_implosion_octant_amr_mpi -j8

# 先审查初场；不推进。
mpiexec -n 32 build/dgsem3d_wu_air_sf6_implosion_octant_amr_mpi \
  --initial-only=true --output-dir=results/wu_sf6_initial

# 完整算例留给超算。可将 mpiexec 换成平台已有的 yhrun。
mpiexec -n 32 build/dgsem3d_wu_air_sf6_implosion_octant_amr_mpi \
  --output-dir=results/wu_sf6_dynamic
```

配置对照用 `--transport=inviscid`、`--interface-perturbation=false`、`--mesh-path=fixed|uniform`；均匀保持用 `--problem=uniform`。
`--levels=4` 对应八分域最细等效 128³；若 uniform，至少有 2097152 叶，必须显式提高预算并评估内存，不能直接套用默认 300000。
只保留最终 VTK 可用 `--snapshots= --vtk-initial=false`；仍保留 CSV/初场审计。
全部运行时参数及默认值见 `--help`，没有新增超算作业脚本、checkpoint 或外部数据生成步骤。

## 本机验证范围

仅运行小网格、纳秒级 smoke 及回归，不在本机执行默认 710.4 μs 物理计算：

- 驱动比值、静止初场、纯空气/纯 SF₆/混合气的 EOS 与正输运系数。
- 镜像扰动、极点有限性、三次海绵单位/系数、S_theta=0。
- 任意法向的黏性对称迹、非零法向应力、通量反向与零热/组分泄漏。
- 均匀 NS 与三进程空 owned 进程；细化/粗化/迁移后保留独立非均匀 theta 及积分。
- 运行时重建后，非零海绵源和 NS 接受阶段边界收支闭合。
- 串行/三进程下 NS、无黏、dynamic/fixed/uniform、运行时实际细化、空进程、initial-only、变量筛选、ASCII/binary、初中末 PVTU 和十进制物理时间。

这些检查验证模块组合和文件链路。完整碰撞/汇聚/再激波、镜面对形态的约束、外海绵反射、初场/网格敏感性和晚期混合仍须用超算结果评估。

本次 Release 的 4 项新串行/MPI 检查、相同 4 项 UBSan 检查，以及 4 项既有 NS/开放边界/Pullin 回归均通过。
N=3 三进程 NS smoke 仅推进 8 ns：4 个接受步、零拒绝；另一路运行时实际细化 8→64 叶并迁移 9 叶。
专门的粗细面测试为 15 叶非共形网格，包含真正 NS 和非零海绵体积源；单根网格测试覆盖三进程中的空进程、细化/粗化和独立 theta。
额外独立解码了 66 个 ASCII/binary owned VTU piece，核对字段有限性、守恒量到派生量的一致性、时间、稳定叶 ID 及体积求积；VTU 重算积分与 history 的最大相对差约 `4.1e-16`。
