# 同心球形内爆激波–氦气泡 MPI 粗网格算例

这是独立于平面激波–球泡和无气泡球形内爆背景的新入口。使用相同球心的向内激波与球形材料界面；先用球对称数值参考评估三维固定粗网格，再推进 AMR。默认严格同心、无扰动，用于检验径向波系、压缩和球对称性；可开启规定的球面界面扰动，观察三维 RM 形变。扰动版本与径向参考的差异含真实物理变化，不能当成精度误差。

## 工况与默认参数

沿用已建立的有限 Mach 内爆背景，以及平面算例的空气/氦热力学参数。本工况是本仓库定义的验证初值，**不是声称复现某篇论文的同心内爆参数组**。内爆背景的文献和完整径向方程见[球形内爆背景指南](3d_spherical_implosion_mpi.md)。一维程序是独立球壳 FV 数值参考，不能称为解析解。

| 参数 | 默认值 |
|---|---|
| 共同球心 | `(0,0,0)` |
| 初始气泡半径 `--bubble-radius` | 0.0254 m |
| 初始激波半径 `--shock-radius` | 0.0762 m |
| 激波方向、初始 Mach | 向球心、1.68；Mach 对应参考 t=0，不是撞击时刻 |
| 材料分布 | `r<Rb` 纯氦；`r>Rb` 纯空气 |
| 未激波初始压力、温度 | 101300 Pa、293 K |
| 未激波空气、氦密度 | 1.20451207834、0.166453614444 kg/m³ |
| 空气 γ、R | 1.399、287.032230405 J/(kg K) |
| 氦 γ、R | 1.667、2077.05786114 J/(kg K) |
| 空气激波速度、激波后速度 | −576.25841718、−310.200271073 m/s |
| 激波后空气密度、压力 | 2.60886664774 kg/m³、316613.179558 Pa |
| 输运模型 | Chapman–Enskog；可在参考端切换 `constant`、`inviscid` |
| 径向域、粗/细球壳数 | `[0,0.4064]` m、2048/4096 |
| 参考时间范围、输出间隔 | 0～0.0002 s、0.5 μs（400区间） |
| 三维区域 | `[−0.1016,0.1016]³` m |
| 三维阶数、默认网格 | N=3、32³ |
| 三维实际启动时刻 | 默认 `min(0.00001,0.1*t_end)` s，完整时段为10 μs |
| 三维终止时刻 | 继承参考，默认200 μs |
| 中心体积诊断半径 | 0.0127 m |
| CFL（双曲/抛物） | 参考0.25/0.1，三维0.08/0.1 |
| 时间积分 | SSPRK3，完整七变量阶段正性限制与整步重试 |
| 二元组分均值修复容限 | `--species-mean-repair-tol=0.0000001`，可设0关闭 |
| 快照区间数 | 16，初始和最终计入共17帧 CSV |
| VTK | 默认关闭；可单独开启初始、中间和最终输出 |
| 界面扰动开关 | `--interface-perturbation=false`，默认关闭 |
| 扰动球谐次数 | `--perturbation-degree=4`，支持2～64的偶数 |
| 扰动相对角向 RMS | `--perturbation-amplitude=0.03`，即角向平均半径的3% |
| 随机种子 | `--perturbation-seed=42`，固定种子可复现形状 |
| 扰动切割投影深度 | `--perturbation-projection-depth=3`，支持0～6 |

32³时 `h=0.00635 m`，初始泡径跨8个DG单元；每单元64个LGL节点，七个活动变量合计14,680,064个自由度。它用于粗网格检查。压缩后泡径方向的单元数更少，中心温度、峰值和界面厚度尚不能据此认定网格无关。

## 模型、初场与边界

三维状态为 `(rho*u,rho*v,rho*w,E,rho_air,rho_He,theta)`，压力按独立 theta 计算，theta 满足非守恒对流方程。保留完整黏性应力、导热、修正组分扩散和扩散焓，theta 无黏性通量。沿用现有 pressure-equilibrium split DG、HG DG/FV、HLLC、一阶FV子单元、MPI平滑和BR1。

参考初值在气泡和激波处分别用**精确球壳体积比例**平均守恒量及独立theta。纯氦和未激波空气初始具有相同 p、T 和零速度。组分体积比例不等于氦质量分数。

三维t=0采用LGL权重对应的子单元体积投影：完整内外子单元精确分类，切割子单元采用球–长方体体积积分；三个坐标方向做对称平均，降低选定积分方向带来的偏差。切割积分为数值近似，始终输出初始化氦质量与解析几何质量。其后是弥散材料分布的压力平衡模型，不是跟踪锐界面的独立界面方法。

从非零参考时刻启动时，使用**含球泡的新参考**，对完整七变量做3×3×3子单元积分。参考v3在空间与时间上插值径向动量、总能量、两种偏密度和独立theta，再恢复原始量。这可避免独立插值rho、Y、p在静止接触处引入虚假温度扰动。投影后不按Y覆盖theta。运动状态投影的动能方差和有限积分精度仍会产生初始离散误差，需通过日志量化。

六个立方体边界按边界节点半径及RK阶段的**绝对物理时间**查询同一份含泡参考，以径向速度映射特征远场，并与BR1边界配对。无黏模式不建立BR1。`--reference-start` 和 `--t-end` 都使用参考的绝对时间，不将预演化初场重新计时为零。

参考使用v3元数据，包含 `problem=concentric-bubble` 与气泡半径。新三维入口拒绝纯空气背景参考；旧背景入口也拒绝球泡参考。原有v1/v2背景参考保持兼容。改变Rb、激波强度、热力学参数或物理输运时，必须重新生成相应参考；三维从文件继承这些参数。

## 构建与超算运行

仅给出程序运行命令，不提供调度脚本。本机只做下述小网格smoke test。

```bash
cmake -S . -B build_mpi -DDGSEM_ENABLE_MPI=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build_mpi --target dgsem3d_concentric_shock_bubble_reference_1d dgsem3d_concentric_shock_bubble_mpi -j 8
```

先在超算用一个进程生成**新的含泡参考**：

```bash
yhrun -n 1 ./build_mpi/dgsem3d_concentric_shock_bubble_reference_1d --cells=2048 --intervals=400 --t-end=0.0002 --transport=chapman-enskog --bubble-radius=0.0254 --output-dir=RESULT/reference_ns
```

再计算32³三维粗网格：

```bash
yhrun -n 512 ./build_mpi/dgsem3d_concentric_shock_bubble_mpi --reference=RESULT/reference_ns/reference_1d.csv --degree=3 --meshes=32 --reference-start=0.00001 --t-end=0.0002 --snapshot-intervals=16 --log-interval=50 --vtk=true --vtk-initial=true --vtk-snapshots=true --output-dir=RESULT/concentric_ns
```

可先将三维 `--t-end` 缩短至0.0001 s，检查首次作用和早期压缩；以后延长到0.0002 s查看汇聚反射。具体撞击、汇聚时刻应从含泡参考确定，不能照搬无气泡背景的时刻。初始Mach也不能当作撞击Mach；`incident_mach` 是输出时刻空气侧候选激波的局部RH估计。

`--vtk=true --vtk-initial=true --vtk-snapshots=false` 只输出初始和最终VTK；需要中间三维场时应显式设置 `--vtk-snapshots=true`。CSV快照不受VTK开关影响。4096×401的五变量参考表约66 MB/进程，MPI广播打包时还有近似同等的临时内存。没有checkpoint。

无黏对照需要另生成 `--transport=inviscid` 的含泡参考，再让同一个三维入口读取；不能仅在三维端关闭输运并继续使用NS参考。

## 可开关的三维界面扰动

关闭开关时保留原先球形初场及预演化参考路径。开启示例：

```bash
yhrun -n 512 ./build_mpi/dgsem3d_concentric_shock_bubble_mpi --reference=RESULT/reference_ns/reference_1d.csv --degree=3 --meshes=32 --interface-perturbation=true --perturbation-degree=4 --perturbation-amplitude=0.03 --perturbation-seed=42 --initialization=rh --reference-start=0 --t-end=0.0002 --snapshot-intervals=16 --vtk=true --vtk-initial=true --vtk-snapshots=true --output-dir=RESULT/concentric_perturbed
```

**开启后必须从物理 t=0 的三维扰动初场启动。**单独加 `--interface-perturbation=true` 会自动把默认初始化改为 `rh`、启动时间改为0。若旧命令显式保留 `--reference-start=0.00001` 或 `--initialization=reference`，程序会拒绝运行并说明原因；请删除这些旧设置或改成上例。不能把球对称预演化状态直接映射为有扰动界面的三维状态。

扰动定义为

\[
R(\boldsymbol n)=s R_b[1+\epsilon F_\ell(\boldsymbol n)],\qquad
\langle F_\ell\rangle_\Omega=0,\quad\langle F_\ell^2\rangle_\Omega=1,
\]

其中 \(F_\ell\) 是同一球谐次数下全部实球谐基的随机线性组合，含不同m及其cosine/sine分量；不是只有极角变化的轴对称起伏。系数采用固定种子并归一化。球谐定义与正交归一依据见 [NIST DLMF §14.30](https://dlmf.nist.gov/14.30)。球面角仅用于构造初值和诊断，控制方程及网格仍为笛卡尔形式。

标量 \(s=\langle(1+\epsilon F_\ell)^3\rangle_\Omega^{-1/3}\) 保持解析气泡体积为 \(4\pi R_b^3/3\)。因此 Rb 仍是体积等效初始半径，角向平均半径为sRb，相对平均半径的径向RMS扰动为epsilon。参数0.03表示RMS比例，不是最大偏移；半径的严格保守界为 \(sR_b[1\pm\epsilon\sqrt{2\ell+1}]\)。取偶数次数使 \(R(-\boldsymbol n)=R(\boldsymbol n)\)，保持共同中心及解析质心，不引入整体偏移的l=1模。程序检查半径正性和与初始激波的分离。

默认l=4是针对粗网格选择的开发扰动。它借鉴球谐种子的研究思路，**不是严格复现 Pullin 等 JFM 2014 的 l0=40、高斯窄带及绝对值扰动公式**。`--perturbation-degree=40` 可以设置，但不建议直接用32³/64³研究这一高波数；必须先检查初始界面实际分辨率。以后改变种子、次数或RMS比例应使用独立输出目录。

三维初场在原LGL子单元上计算扰动星形区域的体积分数，切割区使用带保守半径/梯度界的递归八分与终端2×2×2求积；激波仍使用原先的球面投影。两个偏密度、能量和独立theta按相同几何权重初始化，保持静止材料界面的p/T平衡。体积归一化针对连续几何，实际离散氦质量仍受切割积分和网格影响，应检查初始质量；必要时增加投影深度并比较初始几何。幅度为0时恢复原球面投影。

原有含泡径向参考仍用于提供物性、时间覆盖与六面外边界的径向背景。开启扰动时它是**无扰动驱动/背景对照**，不再是三维扰动流的正确答案。非球对称波到达边界及返回后，边界也可能影响扰动，应结合关注时段检查外域影响。

日志新增开关、有效状态、次数、相对RMS、种子、体积缩放、半径界和投影深度，并说明参考角色。初始/后续26方向界面范围和半范围反映真实形变与离散误差的共同作用，不能继续解释成球对称性误差。当前26方向的半范围不是完整球面RMS或球谐模态系数。

输出新增：

- `interface_perturbation_initial_surface.csv`：球面求积方向、归一化权重、初始几何半径、相对角向均值的位移、x/y/z和F。它是目标几何，不是求解后提取的界面。
- `interface_perturbation_coefficients.csv`：次数、m、实基类型和系数，可复查/重建随机形状。
- history保留旧列；开启扰动时 `radius_error` 和六种 `*_rms_error` 明确输出NaN。另有 `*_background_rms_difference`、`shock_radius_background_difference` 和 `interface_perturbation`，记录与径向背景的差异。这里NaN是主动禁用不适用的精度指标，不代表求解失败；rho/p/T及收支仍必须有效。
- bubble diagnostics增加开关、26方向界面半范围和相对范围；rays增加初始几何半径与开关。
- 开启VTK时新增 `initial_interface_radius`、`initial_interface_signed_distance` 和 `initial_perturbation_field`。这些描述固定的初始几何；当前材料界面仍通过XHe或YHe等值面观察，建议初始、中间、最终快照全部开启。

现有球对称绘图脚本的径向参考、球对称误差解释只适用于关闭扰动的基准。开启后应优先看初始界面是否被网格表示、等值面形变/卷起、相对界面范围、切向速度以及温度、收支、修复统计；径向图只能作背景比较。

## 日志与输出

运行头部列出工况、参考路径、球心/Rb/Rs/Mach、空气/氦物性、输运、边界、投影方式、N、MPI核数、网格、自由度、时间、CFL及修复容限。进度行包括时间和步数，时间用普通十进制。

基础history保留背景算例的误差、rho/p/T范围、切向速度、中心平均压力与能量、闭合偏差、指示器、正性、回退、重试及耗时。另有 `Bubble:` 进度行和独立 `concentric_bubble_diagnostics.csv`：

- XHe=0.5界面半径、26条射线的范围和有效数量，XHe=0.9～0.1厚度，与参考对比。
- 空气侧入射、氦侧透射和向外压缩激波候选位置；入射Mach估计、候选有效射线数。
- 氦质量、初始氦质量、t=0解析几何质量、参考球壳积分质量；另列同三维求积点的参考质量以识别粗求积误差。
- 氦质量变化、空气/氦各自的瞬时 `integral(RHS)+outward(F−Fv)` 收支残差；这些是**瞬时离散收支**，不是时间累计通量误差。
- 氦质心、质量加权径向RMS、体积代理 `integral(XHe)` 及等效半径；等效半径不是质量半径，也不是独立VOF体积。
- Y和theta范围，最高温度位置及该节点的rho/p/Y/theta/alpha。
- 组分均值修复与补偿次数、最大相对修复量、累计重分配质量。此累计量包含后来整步被拒绝的阶段，与现有限制器统计定义一致。

波候选要求压力跃变、速度压缩和超声速RH速度估计，并避开X=0.1～0.9的材料梯度区。`radius=0`表示没有候选，不能画成“激波已经到达球心”。透射/入射候选会在粗网格、靠近界面或汇聚中心时暂缺；向外候选可能来自中心反射或其他压缩波。**不将稀疏波标成反射激波，也不保证某条候选在所有时刻是同一条波。**基础history中旧 `shock_radius` 仍是最大压力梯度代理，多波阶段应优先看新诊断和完整剖面。

参考额外输出 `reference_bubble_history.csv`：界面及波候选、局部Mach、粗细界面半径、He质量及累计边界通量收支、He质量10/50/90%半径、中心平均压力和T峰值位置。基础 `reference_history.csv`、`reference_fluxes.csv` 保留。

三维每个网格输出：

- `concentric_shock_bubble_3d_mpi_history.csv`、`concentric_bubble_diagnostics.csv`、`run_parameters.txt`。
- `concentric_bubble_0000_rays.csv`等：26方向rho/ur/p/T/Y/theta及对应参考，附XHe与闭合偏差。
- `concentric_bubble_0000_shells.csv`等：J加权球壳均值/标准差；标准差包含有限壳宽内的径向变化。
- 可选分进程VTU/PVTU，包含rho、ur、p、T、切向速度、半径、alpha、theta、压力差、YHe、两个偏密度、XHe及闭合偏差。

## 验证与后续评估

先检查无激波、无黏静止接触面：在参考端设 `--mach=1 --transport=inviscid`，三维用 `--initialization=rh --reference-start=0`。这时要求压力/温度/速度保持及氦质量正确。开启物理输运后不要求材料界面保持静止不变，应与同模型径向NS参考对照。

本机测试覆盖非对齐球壳的几何质量、初始p/T平衡、静止材料界面、参考插值热力学一致性、波候选分类、串行/四进程完整NS RHS、阶段正性、质量与开放收支、独立theta预演化投影，以及CSV/VTK/参考错配拒绝。

扰动新增检查覆盖l=2/4/8/40/64的角向零均值、单位RMS、体积归一化与中心反演对称性；固定种子复现；关闭开关恢复原球面初场；扰动切割投影的初始p/T和He质量；静止扰动材料界面；串行/四进程Euler及完整NS RHS一致性；阶段正性与He质量；不兼容预演化初始化的拒绝；以及扰动CSV、背景差异指标和初始几何VTK字段。相关两项回归与两项输出smoke共4项检查通过。开启扰动的MPI输出smoke只使用4³网格、0～2 μs，不用于评价RM形态或完整演化精度。

```bash
cmake --build build_mpi --target dgsem_test_concentric_shock_bubble_3d dgsem_test_concentric_shock_bubble_mpi_3d dgsem3d_spherical_implosion_mpi -j 8
ctest --test-dir build_mpi -R concentric_shock_bubble --output-on-failure
```

32³完整结果在超算评估：首次作用的波系与到达时刻、界面压缩、He收支、中心有限体积响应、方向剖面差别、T峰值位置及修复质量占比。中心单点温度/密度和强汇聚阶段仍有分辨率敏感性；不能只用压力曲线判断已验证。粗网格通过后，按已约定的同心方案推进AMR，覆盖激波球面、材料界面及中心区域。
