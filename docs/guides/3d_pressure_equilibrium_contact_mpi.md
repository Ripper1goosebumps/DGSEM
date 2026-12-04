# 三维压力平衡多组分 Euler：空间离散与材料界面 MPI 验证

本步接通七变量方程与 DGSEM、子单元 FV、HG 混合、MPI 面和 RK 阶段处理。物理模型沿用 [模型依据](3d_pressure_equilibrium_multicomponent_model.md) 中曾卫刚论文第二章；软件组织沿用三维框架及二维压力平衡代码。均匀材料接触是可解析平移的离散保持验证，不宣称复现某篇论文的激波–气泡结果。

## 1. 已完成功能

- `PressureEquilibriumHLLCFlux3D`、`PressureEquilibriumRusanovFlux3D`：六个守恒分量的面通量，theta 守恒通量严格为零，允许缺席组分恰好为零。HLLC 保留两个切向速度，星区失败时回退到配套 Rusanov。
- `PressureEquilibriumSplitVolumeFlux3D` 与 theta 分裂项，也可选择标准强形式体积分与配套 theta 对流项。该分裂通量未作熵守恒或熵稳定证明，不称作单组分 Ranocha 通量。
- 普通共形面、物理边界、MPI 面的 theta 涨落；每侧按自己的外法向计算，不能直接把另一侧涨落取负。
- 一阶子单元 FV 的 theta 内部涨落，以及 HG 中守恒块和 theta 共用的实际 alpha。HG 支持 rho、rho*p_theta 指示量和跨进程平滑。
- 固定状态、时变解析、外推和滑移壁面边界。滑移壁面只反射法向动量，保留能量、分密度及独立 theta。该多组分模型的特征远场/特征入口出口尚未加入。
- RK4、SSPRK3、Carpenter–Kennedy 2N54 的七变量串行/MPI 推进、阶段正性及失败重试。

公开头文件位于 `include/dgsem/{fluxes,operators,boundaries,limiters}/3d/pressure_equilibrium_*.hpp`，也可通过 `dgsem3d.hpp` 或对应转发头访问。

与 Trixi 的对应关系已按官方源码核对：默认分裂路径参考其 [三维 DGSEM 非守恒体积项、两侧面项与 FV 左右通量组织](https://github.com/trixi-framework/Trixi.jl/blob/main/src/solvers/dgsem_tree/dg_3d.jl)，阶段限制参考 [三维 Zhang–Shu 平均值缩放](https://github.com/trixi-framework/Trixi.jl/blob/main/src/callbacks_stage/positivity_zhang_shu_dg3d.jl)。本仓库的接口返回已经带迎风/半系数的 minus 侧涨落，不再照搬 Trixi 面组装中的 0.5 系数。压力平衡物理闭合与配套 HLLC/theta 公式来自选定模型及本仓库二维实现；standard 路径保留为对照，未宣称其具有 Trixi 分裂形式的熵性质。

## 2. theta 与守恒块配对

记 theta 右值减左值为 delta_theta、单位外法向平均速度为 a。Rusanov 使用

```text
F* = (F_L+F_R)/2 - lambda*(Q_R-Q_L)/2 （仅六个守恒分量）
Phi_minus(theta) = (a-lambda)*delta_theta/2
```

lambda 是同一面的声学最大波速。守恒块使用声学耗散时，theta 不能只用 abs(a) 的标量耗散，否则常压材料接触就会失配。HLLC 正常路径使用迎风 theta 涨落，速度可选算术平均或 HLLC 接触速度；回退时两个块同步使用完整 Rusanov 配对。回退计数表示保守通量的回退求值次数，不表示独立面数。

theta 仍满足 `theta_t+u·grad(theta)=0`，不是 rho*theta 的守恒输运。RHS 对左端非守恒乘积取负号。

曲线六面体上，标准 theta 项采用与 `D(Ja*F)` 一致的度量放置，可写成 `D(Ja*theta)-theta*D(Ja)` 的离散形式；分裂体积分采用两点平均度量。利用离散度量恒等式，避免错误依赖离散乘积法则而破坏常压接触。笛卡尔和 invariant-curl 曲线几何均有完整 RHS 回归。

HG 取得守恒块本次实际使用的 alpha，再加 `(1-alpha)*theta_DG`；`alpha*theta_FV` 已由 FV 块提供。每次 RHS 没有第二次指示器计算或重复 MPI 平滑。独立输出诊断时另行评估当前接受状态的 alpha。

## 3. 正性和失败处理

`PressureEquilibriumPositivityHook3D` 要求各分密度非负、总密度/压力/theta 为正。默认分密度下限为零，其余下限 1e-12。以单元物理 J*w 加权平均值为中心，对整组状态使用同一缩放系数；线性约束和压力约束共同限制该系数。

限制器保留六个守恒量及 theta 的单元平均值。后者不表示 theta 具有全局守恒方程。不逐点裁剪组分，不按组分重置 theta，也不修补不合法的单元平均值。

平均值不合法或缩放失败时抛出专用正性异常。solver retry 从步前备份恢复并缩小 dt，默认最多 8 次尝试、因子 0.5、最小步长 1e-14。其他异常恢复状态后直接报告。MPI 验证和阶段 hook 在下一通信阶段前同步失败，所有进程使用相同 time/dt/retry 选项。

## 4. 独立算例与默认参数

源文件：`examples/3d/euler/main_3d_pressure_equilibrium_contact_mpi.cpp`。

| 参数 | 默认值/含义 |
|---|---|
| `--problem` | sphere；可选 plane、smooth |
| `--degree` | 3 |
| `--elements` | 16，即 16^3；可用 `--elements-x/y/z` 分别覆盖 |
| 域/边界/几何 | [0,1]^3，三方向周期，笛卡尔 LGL 六面体 |
| 空气/氦气 gamma | (1.4,5/3) |
| 无量纲气体常数 R | (1,2077/287)，不是直接采用有量纲 1 K 气体 |
| 初始压力/温度 | p_theta=T=1 |
| 背景速度 | (1,1,1) |
| `--t-end` | 1，一个周期 |
| `--volume-form` | split；可选 standard |
| `--mode` | hybrid；可选 dg、full-fv |
| `--flux` | hllc；可选 rusanov，同时用于面和 FV 子单元 |
| `--theta-speed` | arithmetic；可选 hllc-contact，仅决定 HLLC 正常路径 |
| `--alpha-max/min/smooth` | 0.5/0.001/true，作用于 HG |
| 子单元重构 | 一阶；尚未开放该模型的 MUSCL 重构 |
| `--integrator` | ssprk3；可选 rk4、ck2n54 |
| `--cfl` | 0.15，全局最小双曲步长，无额外网格加密 CFL 缩放 |
| `--log-interval` | 100；0 仅保留初始、最终日志 |
| `--max-steps` | 1000000；未到终止时间就耗尽步数时报告未完成 |
| `--vtk` | false；为 true 时仅输出最终 VTU/PVTU |
| `--output-dir` | docs/results/3d/euler/pressure_equilibrium_contact_mpi；CSV 总会输出 |

令 phi 为氦气体积分数，初始化

```text
rho_air = 1-phi
rho_helium = phi/(2077/287)
theta = 2.5*(1-phi)+1.5*phi
rho*E = theta + 0.5*rho*|u|^2
```

各组分初始 p、T 相同；phi 不等于质量分数 Y_He=rho_helium/rho。

- sphere：球心 (0.35,0.45,0.55)、半径 0.2，内部纯氦、外部纯空气，采用周期最小像距离。
- plane：wrap(x)<0.5 为纯氦，其余纯空气，周期域中有两处平面界面。
- smooth：phi=0.5+0.25*sin(2*pi*(x+y+z))，没有缺席组分。

精确解为初值以 (1,1,1) 平移。sphere/plane 检查保持性、非负性和界面扩散，不输出间断问题的理论 N+1 阶。Y 误差使用 DG 节点求积；间断球面初始体积存在采样误差，这不是精确球体积分的误差基准。

## 5. 编译与运行

```bash
cmake -S . -B build_mpi -DDGSEM_ENABLE_MPI=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build_mpi --target dgsem3d_pressure_equilibrium_contact_mpi -j

# 本机 smoke test：4^3，小步推进至 t=0.002
mpiexec -n 4 build_mpi/dgsem3d_pressure_equilibrium_contact_mpi \
  --degree=2 --elements=4 --t-end=0.002 --log-interval=1 \
  --vtk=true --output-dir=docs/results/3d/euler/pe_contact_smoke

# 超算完整周期示例，进程数按资源调整
mpiexec -n 512 build_mpi/dgsem3d_pressure_equilibrium_contact_mpi \
  --degree=3 --elements=16 --t-end=1 --problem=sphere \
  --volume-form=split --mode=hybrid --flux=hllc \
  --output-dir=docs/results/3d/euler/pe_contact_sphere_p3_k16
```

没有新增调度脚本或 checkpoint。不同配置使用不同目录，避免覆盖历史 CSV 和最终快照。

## 6. 日志与文件

日志沿用已有三维 MPI 算例的参数头、Initial/Progress/Final 结构，物理时间用十进制。

| 内容 | 日志/CSV |
|---|---|
| 配置 | 方程、变量顺序、degree、MPI ranks、三方向网格、七变量 DOFs、物性、时间、通量、体积分、FV 重构、积分器 |
| 保持误差 | pressure_error_linf、temperature_error_linf、velocity_error_linf，相对初始常量 1/1/(1,1,1) |
| 物理范围 | 日志有 p、T、Y_He；CSV 另有 rho、theta、两分密度最小值 |
| 守恒性 | 日志有空气/氦气质量变化；CSV 有两组分质量、三动量、总能量及变化 |
| 闭合差 | closure_mismatch_linf=max(abs(p_EOS-p_theta)) |
| 界面误差 | 日志有 Y_He_rms_l2_error；CSV 另有体积归一化 L1；RMS L2=sqrt(integral(error^2)/volume) |
| HG | alpha 最大值、激活单元数；CSV 另有均值 |
| 稳健性/性能 | 正性限制次数、拒绝尝试、HLLC 回退求值次数、步数、耗时；CSV 另有阶段次数、失败计数、接受 dt |

初始/过程/最终行写入 `pressure_equilibrium_contact_3d_mpi_history.csv`，不输出自动物理收敛 PASS/FAIL。

`--vtk=true` 输出 `pressure_equilibrium_contact_final.pvtu` 及每进程附加二进制 VTU。字段有 density、三速度、pressure_theta、temperature、Y_He、theta、两分密度、pressure_EOS、带符号 closure_mismatch 和 alpha。只保存最终快照，初始统计仍在 CSV/日志中。

## 7. 本机验证范围及后续

串行/四进程回归覆盖：

1. HLLC/Rusanov 法向缩放、反向、旋转、纯零组分、静止材料接触，以及强膨胀触发的配套回退。
2. 笛卡尔和曲线六面体，标准/分裂 DG、一阶 FV、HG，MPI RHS 与串行一致。
3. 常速常压常温接触的 RHS 关系、周期六变量积分守恒、变速场的常数 theta 保持。
4. 三种 RK 的串行/MPI 阶段一致、负分密度全状态缩放、纯球面接触短时演化。
5. 单进程非法 theta/源项/hook、不同步 dt/retry 选项的集体失败、状态恢复及缓存复用。
6. 时变解析/固定/外推/滑移边界；CSV/VTU/PVTU 字段与时间、非法参数和提前步数耗尽。

本机仅做小网格短时验证。完整周期、网格加密、强激波穿过材料界面及三维激波–气泡物理验证需分步完成。后续已接通[多组分 NS 的应力、导热、组分扩散和扩散焓](3d_pressure_equilibrium_navier_stokes_mpi.md)，theta 黏性通量仍为零；本材料界面对流入口保持为无黏 Euler 验证。

本次验证：Release 相关回归 112/112 通过（含上述新增检查与已有 Euler/NS、二维压力平衡回归）；UBSan 的 MPI OFF 检查 2/2、MPI ON 检查 14/14 通过。材料球面短时 smoke test 的 p/T/u 漂移与各组分质量变化约为 1e-15，限制器实际被触发。这些结果验证离散保持及软件路径，不代替超算完整周期和激波–界面计算。
