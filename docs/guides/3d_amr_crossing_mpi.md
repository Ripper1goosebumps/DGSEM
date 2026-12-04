# 三维材料界面与激波穿越粗细面专项 MPI 验证

目标：`dgsem3d_amr_crossing_mpi`。
入口为 `examples/3d/amr/main_3d_amr_crossing_mpi.cpp`，专用解析问题、初场投影、边界通量积分和剖面工具位于同目录 `coarse_fine_crossing_3d.hpp`。

本算例接在动态 AMR 光滑精度测试之后，检查不连续状态跨越真实四子面 mortar，以及运动期间细化、粗化和 MPI 迁移的影响。
沿用本仓库笛卡尔控制方程、原生分布式八叉树和已有求解器；没有修改多组分热力学或增加轴对称几何源项。

这里先关闭物理输运，使用压力平衡双组分 **Euler 极限** 隔离双曲项、独立 theta 的非守恒项及 AMR 转移。
它不能代替带 BR1 扩散的非光滑 NS 验证；真实黏性激波的剖面也不能用下面的无黏间断解析解判断。
已有 NS 光滑制造解、扩散验证仍保留。

## 1. 两个有独立解析参考的问题

所有量均为无量纲，空气和氦气参数为

\[
\gamma_a=1.4,\quad \gamma_h=5/3,\quad R_a=1,\quad R_h=2077/287.
\]

七个变量仍为 `(rho*u,rho*v,rho*w,rhoE,rho_air,rho_He,theta)`。
theta 独立推进，运行时不按质量分数重新赋值。
初始 theta 根据热力学一致的两侧状态设置。

记法向坐标为 s，传播方向 d=+1 或 -1，波的位置为 `s_w(t)=s_0+V_s*t`。
`d*(s-s_w)<0` 是波后，正值是波前。

### contact：恒压恒温材料接触面平移

| 状态 | 波后 | 波前 |
|---|---|---|
| 气体 | 纯空气 | 纯氦 |
| 压力/温度 | p=T=1 | p=T=1 |
| 部分密度 | (1,0) | (0,1/R_h) |
| 法向速度 | d*contact_speed | d*contact_speed |
| 横向速度 | 0 | 0 |

默认接触速度的绝对值为 1，初始为 sharp contact。
可设置 `--interface-width=w>0` 使用平滑标记
`f=.5*(1+tanh(d*(s-s_w)/w))`，再对两侧守恒状态进行凸组合。
这也是恒压、恒温、恒速的精确平移解。w 是 tanh 参数，不是 10%–90% 总厚度。

重点检查 p/T/u 偏差、闭合偏差、组分范围、接触面位置和厚度，以及跨面/转移前后的额外扰动。

### shock：均匀空气–氦混合物中的行进正激波

波前静止，p_0=T_0=1，默认氦质量分数 Y_h=.5，激波 Mach 数 M_s=1.5。
令 `R_mix=(1-Y_h)*R_a+Y_h*R_h`，则 rho_0=1/R_mix；gamma 由同一混合物热力学计算。
精确有限强度跳跃关系为

\[
C=\frac{(\gamma+1)M_s^2}{(\gamma-1)M_s^2+2},\qquad
\frac{p_1}{p_0}=1+\frac{2\gamma}{\gamma+1}(M_s^2-1),
\]
\[
V_s=dM_s\sqrt{\gamma p_0/\rho_0},\qquad
\rho_1=C\rho_0,\quad u_1=V_s(1-1/C).
\]

两种部分密度都乘 C，质量分数和 theta 在激波两侧相同；能量由波后原始变量一致构造。
默认约 `gamma_mix=1.61675`、`V_s=±3.87062`、`p_1=2.54462`、`T_1=1.46413`。
代码回归还直接检查全部六个守恒分量满足 `F(Q_1)-F(Q_0)=V_s*(Q_1-Q_0)`，不只检查上述标量公式。
关系可参阅 [NASA 正激波公式](https://www.grc.nasa.gov/www/k-12/airplane/normal.html)。

这里先让激波跨越**数值网格接口**，没有叠加材料接触，避免把两种物理相互作用混在一起。
主要看激波位置、波后/波前误差、附加压力扰动、温度范围、横向不对称和收支。

## 2. 三类网格和穿越方式

法向长度为 1，两个横向长度均为 .25；基准根网格是法向 K、横向各 2 个六面体。
例如 x 方向时区域为 `[0,1]×[0,.25]×[0,.25]`，根网格为 `K×2×2`。
y/z 方向会同时置换区域和网格，不只是置换速度。
法向两端采用随时间提供精确状态的解析边界，横向周期。

| `--mesh-path` | 网格路径 | 目的 |
|---|---|---|
| uniform | 所有根单元保持 level 0 | 相同基础 K 的规则网格基线 |
| fixed | 初始将中间加密带的根单元分成八个子单元，然后固定 | 固定四子面 mortar 的影响 |
| dynamic | 初始同 fixed；推进中移动加密带并执行真实 AMR 事务 | 追加细化、粗化、转移、重分区和重建影响 |
| uniform-fine | 所有根单元都细化一级 | 与 fixed/dynamic 相同最细三向尺寸的参考 |
| all | 依次运行 uniform、fixed、dynamic | 三条路径独立建场和推进 |

默认加密带为 `[.375,.625)`，通过根单元中心打标，目标层级为 1，其余为 0。
固定路径中，波从 .2 走到 .8，先跨越粗到细，再跨越细到粗。
反向运行则从 .8 走到 .2。K=16/32/64 时两条粗细界面精确位于 .375 和 .625。
自定义边界不与根网格对齐时，实际加密带会吸附到根单元面；`events.csv` 记录实际 mortar 坐标。

动态加密带的位移为

`shift(t)=amr_amplitude*sin(2*pi*t/t_end)`，默认振幅 .0625，适应事件数为 2*K。

所有后代沿用其根单元的目标层级，使粗化请求构成完整兄弟族。
只在成功的完整 SSPRK3 步后适应，步长截短到下一输出、适应或解析穿越时刻；拒绝步不会移动网格。
事务沿用已有跨进程平衡、守恒正性转移、预算、迁移和算子重建。
与 [Trixi AMR callback](https://github.com/trixi-framework/Trixi.jl/blob/main/src/callbacks_step/amr.jl) 的借鉴点是接受步后的 AMR/限制器组织；本算例继续使用本仓库原生网格后端。

同一 K 的三种网格不是相同 DOFs 的比较。默认基础叶数为 4K，固定路径叶数为 11K，均匀细网格叶数为 32K。
N=3 时每叶有 64 个体节点、7 个变量，DOFs 按全部七个变量计数。
这是薄盒子中的完整三维算子测试，适合较少 MPI ranks；无需沿用大型三维气泡的 512/1024 核配置。
例如 K=16 的规则路径只有 64 叶，先用 4 或 8 ranks 即可。

## 3. 初场投影与空间/时间离散

切过单元的间断不直接用节点采样代替单元平均值。
初场先计算标记的精确单元平均，再平移节点标记使 LGL 加权平均与其一致，最后围绕均值作共同缩放，保持标记在 [0,1]。
由标记凸组合两侧状态，全部守恒分量及 theta 的初始单元积分都与解析平均一致。
纯组分平台保留严格纯组分状态，不人为掺入小比例另一组分。
运行中的细化、粗化只用已有保守转移，不重新采样或重置解析解。

默认 N=3、HLLC 表面通量、split flux-differencing 高阶体积分、HG DG/FV 混合、一阶 Rusanov 子单元通量，独立 theta 使用配套 split/面涨落。
HG 参数沿用 `.5,.001,true`，包含邻居平滑。
`--mode=dg|hybrid|fv` 和 `--flux=hllc|rusanov` 可用于隔离耗散与混合体积分。
时间推进为 SSPRK3，每阶段正性；仅对既有正性失败类型重试，每次 dt 减半，最多 8 次，最小重试步长 1e-14。
默认 CFL=.08，没有光滑精度例的阶数相关 CFL 缩放。可将 CFL 减半作时间步对照。

## 4. 默认及可配置参数

| 参数 | 默认/范围 |
|---|---|
| `--problem` | contact；可选 shock |
| `--degree` | 3，支持 1–6 |
| `--meshes` | 16,32,64；支持递增的 2 的幂 4–128 |
| `--mesh-path` | all |
| `--axis` / `--direction` | x / forward；可选 y、z / reverse |
| `--wave-start` / `--wave-finish` | forward 为 .2/.8；reverse 为 .8/.2 |
| `--t-end` | 0，按目标位置和精确波速计算；正值覆盖自动时间 |
| `--contact-speed` / `--interface-width` | 1 / 0；后者仅 contact 可为正 |
| `--mach` / `--helium-fraction` | 1.5 / .5；激波 M>1，0<Y<1 |
| `--fine-low` / `--fine-high` | .375 / .625 |
| `--amr-amplitude` / `--amr-events` | .0625 / 0；0 表示每档 2*K 个事件间隔 |
| `--transverse-elements` / `--transverse-length` | 2 / .25；横向元素 1–4 |
| `--profile-points` | 0，自动 max(1024,64*K)；显式支持 32–65536 |
| `--profile-sampling` | subcell；可选 polynomial |
| `--exclude-width` | 0，自动取 2/K；用于波前/后远场误差排除带 |
| `--outputs` | 20 个等时间输出间隔；另有初始、穿越和 AMR 输出 |
| `--max-steps` / `--max-leaves` | 1000000 / 1000000 |
| `--repartition` / `--vtk` | 1 / 0 |
| `--output` | amr_crossing_3d_mpi |

固定/动态路径只有一级细化；不是任意层数的生产 AMR 控制器。
若指定更短终止时间，波可能尚未跨越两条面，需按事件数与剖面位置确认。

## 5. 日志和文件

每档输出路径为 `output/problem/path/kK/`。
配置日志列出物性、两侧状态、波速、Mach、N、MPI ranks、网格、加密带、数值通量、CFL 和终止时间。
进度日志按普通小数输出 time，主要包括位置/解析位置、积分位置误差、rho/Y 剖面 L1、p/T 范围、质量和能量收支、叶数、revision、HG 权重、拒绝步数。
contact 另外直接输出 p/T/u 最大偏差。
不对间断强行要求 N+1 阶，不给自动收敛 PASS/FAIL 结论。

`history.csv` 包括：

- time、step、phase、dt、degree、mpi_ranks、基础法向 K、叶数、DOFs、revision。
- 解析位置、0.5 阈值数值位置、位置误差、积分推算位置、10%–90% 过渡宽度。
- 横截面平均 rho/Y 剖面的采样 L1；contact 的节点 p/T/u 最大偏差。
- rho、部分密度、p/T、theta 范围或下界，闭合偏差，横向速度和截面 p/Y 跨度。
- 波前/后远离波面的压力偏差，后向声学扰动指标及有效样本数。
- 总质量、两种组分质量、三个动量和总能量的变化及开放边界收支残差。
- 每次转移积分变化的历史最大绝对值、HG 权重、限制次数、拒绝次数、细化/粗化/平衡/迁移累计统计和解析穿越计数。

`stage_limited_elements` 是累计阶段限制访问次数，包含初场和失败重试中的访问，不是互不重复的单元数。

phase 为 initial、scheduled、reference-crossing、pre-adapt、post-adapt 或 final。
动态事务前后分别报告，允许同一 time 有多条记录；比较时同时使用 phase 和 revision。
如果一次适应没有实际改网格，可能只有 pre-adapt 记录，`events.csv` 仍记录该事件。

`profiles.csv` 包括 time、phase、revision、s，数值 rho/p/T/u_normal/Y_He/theta、HG 权重和层级，以及六个原始变量的精确参考、横向 p/Y 跨度及无效采样比例。
先在每个横向积分点取 Q，再转换原始变量并对截面积分；不把全局三维场收集到 root。
默认 **subcell** 沿法向按 LGL 权重定义控制体，对应体节点状态作分片常数显示，以避免绘图的高阶多项式过冲被误读成求解器节点尖峰。
**polynomial** 则保留原始 DG 多项式插值；间断附近可能在正节点之间过冲，原始样本不做截断美化，另记无效采样比例。出现非有限值会明确报错。
两种采样结果不能混用作同一网格误差对照。profile L1 是截面平均剖面的采样误差，不是三维体积分 L1 或过积分 RMS L2。

contact 的阈值采用空气体积分数 `1-rho_He*R_He/(rho_air*R_air+rho_He*R_He)`，shock 采用归一化压力跳跃。
若有多次阈值交叉，取最靠近解析波位置的一次。找不到阈值时位置/宽度留空，不补零。
积分位置根据两侧密度和全域质量推算：contact 用氦部分密度，shock 用总密度。
它主要反映整体质量相位，不能单独证明激波形状正确；平滑 contact 的有限域尾部也会影响它。

`events.csv` 记录解析波到达**当前实际 mortar** 的时刻、面坐标、传播方向两侧层级，以及每次 AMR 的新旧叶数和转移积分变化。
`reference_crossing` 是精确解的穿越事件，不冒充数值波的实际到达时刻；数值波轨迹由 history/profiles 单独判断。
动态重建瞬间新出现的接口不会倒算成此前已经发生的穿越。

开启 `--vtk=1` 后输出初始、末态及实际网格变化/解析穿越事件后的分进程 VTU/PVTU。
中间快照可由 events/history 对应时刻和 revision；默认关闭以减少输出。

### 开放边界收支的定义

对前六个守恒分量检查

\[
\varepsilon_Q=I_Q(t)-I_Q(0)+\int_0^t\int_{\partial\Omega}\widehat F_n\,dS\,dt.
\]

边界项独立遍历物理边界、用实际数值通量和面几何积分，不从体 RHS 的总和反推。
采用 SSPRK3 的三个 RHS 状态和时间，权重 dt*(1/6,1/6,2/3)；只累计接受步的通量。
所有 MPI ranks 的局部边界积分归约后累加，转移误差自然留在收支残差中。
这里有净流入/流出，不能要求原始 mass_change 或 energy_change 恒为零。
theta 是非守恒对流变量，不把它按上述物理守恒量解释。

远区诊断排除波面前后默认 2/K；无可用采样点时留空。
激波后向声学指标为
`.5*abs(delta_p-rho_behind*c_behind*delta_u_along_propagation)/abs(p_behind-p_ahead)`。
它是波后近似线性声学的分离指标，**不是**严格非线性反射系数，需同 uniform/fixed/dynamic 剖面一起看。

## 6. 超算运行命令

构建目标，不提供作业脚本：

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DDGSEM_ENABLE_MPI=ON
cmake --build build --target dgsem3d_amr_crossing_mpi -j8
```

先做两个默认三路径研究；下列 `mpiexec -n 8` 可替换为平台对应的 yhrun：

```bash
mpiexec -n 8 build/dgsem3d_amr_crossing_mpi --problem=contact --mesh-path=all --meshes=16,32,64 --output=results/contact_x
mpiexec -n 8 build/dgsem3d_amr_crossing_mpi --problem=shock --mesh-path=all --meshes=16,32,64 --output=results/shock_x
```

补反向/方向置换，以及相同最细尺寸的均匀网格参考：

```bash
mpiexec -n 8 build/dgsem3d_amr_crossing_mpi --problem=contact --axis=z --direction=reverse --meshes=16,32,64 --output=results/contact_z_reverse
mpiexec -n 8 build/dgsem3d_amr_crossing_mpi --problem=shock --axis=y --direction=reverse --meshes=16,32,64 --output=results/shock_y_reverse
mpiexec -n 8 build/dgsem3d_amr_crossing_mpi --problem=shock --mesh-path=uniform-fine --meshes=16,32,64 --output=results/shock_uniform_fine
```

如需剖析额外波动来源，可在单档 K 分别用 `--mode=fv`、`--flux=rusanov`、`--cfl=0.04` 对照；输出目录保持不同。
也可用 `--interface-width=0.01` 对照材料间断与平滑界面。

## 7. 评估与作图重点

1. 在相同物理时刻叠加 uniform/fixed/dynamic 的 rho、p、T、u、Y、theta 剖面和解析曲线；用阴影标出实际粗细接口。
2. 分别放大粗到细和细到粗附近的穿越前、中、后时刻，比较附加波动、界面宽度和波速偏差；动态事务用 pre/post 配对。
3. 画位置误差随时间曲线，区分阈值位置与积分位置；细网格目标是主要偏差稳定减小，而非假定间断达到 N+1 阶。
4. 材料接触重点画 p-1、T-1、u-u_0、闭合偏差与 Y，避免只看密度就声称压力平衡得到验证。
5. 激波重点画远区压力扰动、后向声学指标、p/T 峰值与宽度；温度在真实波后会上升，应与精确两侧状态比较。
6. 将收支残差和转移积分变化对时间作图，并与 AMR 事件、限制器和拒绝步叠加；同时看横向速度及 p/Y 截面跨度是否被放大。
7. 若固定 mortar 正常而动态变差，优先定位解转移/粗化/重建；若均匀网格也有同样尖峰，先检查基础 DG/FV 或时间步。

本机只执行 K=4、横向各 1 个根单元、短时间的小规模 smoke test；正式 16/32/64 结果由超算产生后再判断。
自动回归验证解析跳跃、切单元平均、x/y/z 双方向、真实粗细面收支、SSPRK3 边界权重、间断状态细化/粗化/迁移、横向一致性，以及 CSV 和初末/事件 PVTU。

## 8. 本机检查记录

本次已通过非 MPI Release 回归、三进程 MPI 回归及 UBSan 回归；另通过 GCC 16 的 C++17 语法检查。
四组 N=3、K=4、横向各 1 个根单元、t_end=.005 的 smoke test 覆盖两种物理问题各自的粗到细/细到粗穿越，逐组执行三条网格路径。
还检查了平滑 contact 的 polynomial 采样、均匀细网格的 FV/Rusanov 模式，以及初始叶数预算拒绝。

这组短时测试中，三进程与串行的主要物理诊断最大绝对差约 2.12e-16；
材料接触 p/T/u 最大偏差约 3.17e-15；前六个守恒分量的边界收支残差最大约 3.10e-16。
动态路径实际发生了细化、粗化和 MPI 迁移。另行解析了 CSV 列数/有限值、前后转移配对和 PVTU/VTU XML。
这些结果说明小网格耦合和诊断已跑通，不代替默认 16/32/64 的完整穿越、误差与反射评估。

构建两个目标后可复现：

```bash
cmake --build build --target dgsem3d_amr_crossing_mpi dgsem_test_amr_crossing_3d -j8
ctest --test-dir build -R '^dgsem_test_amr_crossing_3d' --output-on-failure
```
