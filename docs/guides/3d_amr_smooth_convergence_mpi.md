# 三维动态 AMR 光滑精度验证 MPI

本入口复用已有四种光滑算例的初值、解析解、解析源项、物性和 MPI 求解器，补齐正式收敛测试配置。
目标为 `dgsem3d_amr_smooth_convergence_mpi`，与第五/六批入口共用源文件，原有入口保留其默认行为。
只增加误差分析接口及验证驱动，不修改笛卡尔控制方程或多组分热力学模型。

## 三类网格对照

`--mesh-path=all` 顺次执行以下三条路径，各自独立建立初场、推进和计算阶数：

| 路径 | 网格 | 用途 |
|---|---|---|
| uniform | K³ 个同级叶单元 | 规则网格基线 |
| fixed | 低 x/y/z 八分之一区域预细化，随后保持分辨率 | 隔离固定粗细面影响 |
| dynamic | 初始与 fixed 相同，随后随时间移动加密区域 | 增加细化、粗化、转移、重分区和重建的影响 |

默认额外细化一级，fixed 初始叶数为 15K³/8，最大尺寸 1/K，最小尺寸 1/(2K)。
动态路径通过 base 单元中心对周期移动盒打标；盒子每个方向宽度 .5，初始为 [0,.5)³。
中心为 `(.25,.25,.25)+(1,-1,1)*t/motion_period`，按周期绕回单位立方体。
同一 base 单元的后代共享目标标记，避免兄弟族因分别取中心而无法完整请求粗化。
默认一级细化时移动前后叶数可以相同，稳定 ID 和位置仍然会变化。

这是**受控移动网格精度验证**，未使用数值误差驱动的生产指标。
它替代了第六批人工 cycle 回归中按适应次数切换位置的做法，使网格运动有固定的物理时间表。
跨进程 2:1 闭包、守恒转移、PE 正性、迁移和重建仍由真实 AMR 事务执行。

初始预细化可重复到指定额外层数，期间执行平衡。初始网格确定后从解析初值重新采样，
不把粗网格插值误差继承为更细初场。运行期间仅使用守恒转移，不重新采样解析解。

三路径都从同一基础 K 出发。若要比较相同最细尺寸，dynamic/fixed 的 K 应与 uniform 的 2K 对照；
可用统一的多档 meshes 输出匹配这些行，或额外运行 uniform。不能把相同 K 误称为相同 DOFs 或最细尺寸。

## 默认参数

| 参数 | 默认值 |
|---|---|
| `--problem` | advection；可选 contact、ns-mms、ns-diffusion |
| `--mesh-path` | all；可选 uniform、fixed、dynamic |
| `--degree` | 3，支持 1–6 |
| `--meshes` | 8,16,32；支持递增的 2 的幂，范围 2–128 |
| `--t-end` | .5，归一化时间 |
| 区域/边界 | [0,1]³，三向周期，仿射笛卡尔根六面体 |
| `--mode` | dg；PE 可额外考察 hybrid/fv；FV 的目标阶为 1 |
| `--integrator` | rk4；可选 ssprk3，后者使用既有定向正性重试 |
| `--cfl` / `--cfl-viscous` | .04 / .2 |
| `--amr-extra-levels` | 1；支持 1–4 |
| `--amr-motion-period` | 1，移动盒绕域的周期 |
| `--amr-motion-cfl` | .25，每次适应前盒子移动不超过该比例的 base 单元宽度 |
| `--amr-time-interval` | 0；自动取 motion_cfl*motion_period/K，正值可指定固定物理间隔 |
| `--amr-coarsening-delay` | 1 个适应轮次 |
| `--dt-scale` | 1；设为 .5 做时间步加密对照 |
| `--amr-repartition` | 1，适应后等叶数重分区 |
| `--amr-max-leaves` | 1000000；更大计算需显式提高预算 |
| `--amr-max-local-leaves` | 0，不限制本地叶数 |
| `--repartition-step` | 0；uniform/fixed 也可单独开启单次迁移对照 |
| `--vtk` / `--amr-vtk` | 0 / 0 |
| `--max-steps` | 100000；更细网格或时间步加密时可显式提高，例如 1000000 |

每档 degree 使用独立运行命令设置。没有要求在本机运行这些默认完整参数。
最高层级为 log2(K)+extra_levels；DOFs 统计包括全部守恒状态分量。
本入口固定采用 moving-box 标记，`amr-interval=1` 仅保留启用值，实际由物理时间事件调度。
variation/hg/cycle 等第六批指标继续在 `dgsem3d_dynamic_amr_mpi` 使用；这里不按其阈值控制网格。

## 四种光滑问题

1. advection：速度 (.4,-.3,.2)，q=1+.1*sin(2*pi*(x+y+z-.3t))；Standard/Rusanov。
2. contact：相同平移速度与波相位，phi=.5+.4*sin(phase)，部分密度=(1-phi,phi/R_He)，
   p=T=1，gamma=(1.4,5/3)，R=(1,2077/287)，独立 theta；配套 split FD/HLLC。
3. ns-mms：复用既有不同气体 PE NS 制造解；rho/u/v/w/T/Y 均变，包含解析守恒源项和 theta 对流源项。
   mu=.01、kappa=.02、D_i=.005，BR1 同时激发应力、导热、组分扩散和扩散焓。
4. ns-diffusion：相同热力学标签 gamma_i=1.4、R_i=1；rho=p=T=1、速度=(.3,-.2,.1)、theta=2.5，
   Y_He=.4+.1*exp(-12*pi²*D*t)*sin(2*pi*(x+y+z-.2t))，D=.005，无制造源项。

后两者沿用 `pressure_equilibrium_ns_verification_3d.hpp`，未用离散残差反算源项。
这里的 diffusion 用来隔离扩散离散精度，不将相同气体标签解释为真实空气/氦输运验证。
advection/contact 所用正弦波的时间周期为 10/3；如需一个波周期，可设置 t_end=3.333333333333333。
MMS 和衰减扩散不要求采用这一时间，默认 .5 用于非零时间的空间加密研究。

## 时间误差与空间误差分开检查

双曲有效 CFL 沿用既有驱动：令时间阶数为 r，取
`CFL_eff = base_CFL*K^(-max(0,(N+2-r)/r))`。
同时满足抛物约束。默认 RK4、N=3 时，双曲 CFL 随 K^(-1/4) 缩小。

另对三路径统一设置 `dt <= dt_scale*min(AMR_period,t_end)`。
dt_scale 同时缩放双曲/抛物建议步长；动态路径还截短时间步，使其准确落在下一适应时刻。
因此将 dt_scale 改为 .5 可以真正增加时间积分步数，而 AMR 的时间表和目标几何保持相同。
拒绝的 SSP 步不触发适应，终止时间之后也不再适应。

正式空间研究建议先在同一档 K 对比 dt_scale=1 和 .5，检查关键变量误差及实际 dt_min/dt_max。
若差别对待测空间误差仍显著，继续缩小时间步后再解释空间阶数。
不能用“时间积分器同为四阶”直接断言时间误差已经足够小。

## 日志和误差定义

屏幕沿用三维精度例：配置、`Starting degree ...`、每档结果行，并增加逐变量误差行。
输出 degree、MPI ranks、基础 Kx/Ky/Kz、实际叶数/mortar/DOFs、时间、组合保守状态 RMS L2/Linf、
L2/Linf 观测阶和理论目标 N+1；还输出质量/能量变化、黏性收支、rho/p/T 范围和负载。
动态行包含细化、平衡细化、粗化、revision 和转移积分变化。时间使用普通小数。

逐变量输出为 q，或者 rho/u/v/w/p/T/Y_He/theta/rho_air/rho_He。
采用 degree=2N+3 的 LGL 分析网格，先插值数值守恒量 Q，再转换为原始变量；
不先转换体节点原始变量后再插值。数值态与解析态都在同一分析坐标上计算。

RMS L2 为 `sqrt(integral(error²)/domain_volume)`，不再除以解析解幅值；
Linf 为分析点上的最大绝对误差，不称为 RMS。
各变量分别计算误差；组合 RMS L2 是保守分量 RMS 的平方平均，因此不能代替逐变量诊断。

观测阶统一以基础尺寸 1/K 的比值计算，避免动态 h_max 改变造成不一致的加密参数；
同时输出当前实际 h_max/h_min。首档阶数留空；若某变量两档误差均低于 1e-12，则其阶数留空，
原始误差仍照常输出，避免给恒定速度、压力等舍入误差强行拟合阶数。
光滑 DG 的 N+1 是名义目标；采样 Linf 阶同时报告，不自动据此判定通过。

每个网格路径目录包含：

- `convergence.csv`：52 列，保留第六批汇总并增加 problem/path、base_h、初始插值误差、
  时间平均/峰值/最小叶数、适应物理间隔、dt_scale、dt_min/dt_max 和组合 Linf 阶。
- `variable_errors.csv`：19 列，逐变量记录最终/初始 RMS L2、Linf、各自观测阶和目标阶。
- `amr_history.csv`：仅动态路径，保留 18 列逐轮适应记录。
- 可选 `kK/initial.pvtu`、`final.pvtu` 及 owned pieces；amr-vtk=1 时增加中间快照。

MMS 质量/能量变化含源项作用，不直接当作守恒误差；每次转移的积分差单独记录。
theta 的物理非守恒演化也不与其重映射积分差混淆。
VTK 仍为单元均值诊断。完整收敛运行默认关闭 VTK，避免不必要的中间输出。
没有自动收敛 PASS/FAIL，最终由用户判断。

## 超算完整运行命令

构建：

```bash
cmake -S . -B build_mpi -DDGSEM_ENABLE_MPI=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build_mpi --target dgsem3d_amr_smooth_convergence_mpi -j 4
```

以下为程序启动命令；MPI 启动器与进程数按超算环境替换，没有新增调度脚本。
每条命令均顺次完成三类网格对照：

```bash
mpiexec -n 512 ./build_mpi/dgsem3d_amr_smooth_convergence_mpi --problem=advection --degree=3 --meshes=8,16,32 --t-end=0.5 --output=results/amr_smooth/advection_n3
mpiexec -n 512 ./build_mpi/dgsem3d_amr_smooth_convergence_mpi --problem=contact --degree=3 --meshes=8,16,32 --t-end=0.5 --output=results/amr_smooth/contact_n3
mpiexec -n 512 ./build_mpi/dgsem3d_amr_smooth_convergence_mpi --problem=ns-mms --degree=3 --meshes=8,16,32 --t-end=0.5 --output=results/amr_smooth/ns_mms_n3
mpiexec -n 512 ./build_mpi/dgsem3d_amr_smooth_convergence_mpi --problem=ns-diffusion --degree=3 --meshes=8,16,32 --t-end=0.5 --output=results/amr_smooth/ns_diffusion_n3
```

可先做 8,16 两档，再按费用增加 32 或 64；更细网格和 dt_scale=.5 对照可同时设置 `--max-steps=1000000`。
512 rank 只是与最粗 8³ 基础网格相容的启动示例，
不代表已测得最佳核数；程序支持空 rank，但过多 rank 的效率需要实测。
独立运行某一路径使用 `--mesh-path=dynamic` 等。
时间步对照追加 `--dt-scale=0.5`，并使用另一输出目录保存结果；比较时保持其余参数一致。
初期优先考察 advection 的 q、contact 的 rho/Y，以及两种 NS 的逐变量误差和动态/固定差异。

## 本机 smoke 范围

仅运行 N=3、K=2,4、t=0.0002；为在极短时间内触发真实网格变化，motion_period 单独缩短为 .0002。
四个物理模式各跑 uniform/fixed/dynamic，动态 K=2/4 分别执行 7/15 个物理时间事件。
另做 advection 的 dt_scale=.5 对照；测试检查接受步数增加，适应时刻、叶数变化和 revision 序列不变。
这些参数用于流程验证，不能将其初始插值占比较大的误差作为正式收敛结论。

新增解析误差回归使用线性 q 及非线性观测量 q²，验证先插值后转换、体积归一化、Linf、
串行/MPI 对照、空进程和不同 rank 分量数的同步拒绝。

```bash
ctest --test-dir build_mpi \
  -R 'dgsem_test_(adaptive_error_analysis_3d_mpi|amr_smooth_convergence_3d_mpi_smoke)$' \
  --output-on-failure
```

本机没有运行默认 8/16/32、t=.5 的完整研究；正式精度和时间误差结论待超算结果评估。

2026-11-26 记录：Release 相关 7/7、MPI 相关 9/9、UBSan 新增 2/2 通过。
保留原保守误差分析的直接计算路径后，定向复跑 Release 3/3、实际 MPI 2/2、UBSan 2/2，均通过。
独立核对 136 个 PVTU、408 个 VTU piece、52 列汇总与 19 列逐变量误差，确认 owned ID 无重复、
各路径叶数正确、数值有限、观测阶公式和串行/MPI 结果一致。
微型材料接触在三路径上的压力/温度采样 Linf 分别不超过 1.89e-15 / 1.78e-15。
串行/MPI 主要误差与积分变化的最大绝对差为 8.89e-15。
advection 的时间步对照从 8 步增加为 16 步，仍保持相同的 7 次适应时刻和网格变化序列。

动态路径 K=4 的微型诊断如下，仅用于后续核对输出：

| 模式 | 组合保守 RMS L2 | K=2→4 观测阶 | 名义 DG 目标阶 |
|---|---:|---:|---:|
| advection | 2.315729e-4 | 3.90764 | 4 |
| contact | 6.549899e-4 | 3.90764 | 4 |
| ns-mms | 1.102831e-2 | 3.50884 | 4 |
| ns-diffusion | 1.237021e-4 | 3.90798 | 4 |

尤其不能将粗网格 NS MMS 的 3.51 当作正式渐近阶数；更细网格、足够演化时间和时间步对照仍须完成。
