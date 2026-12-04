# 三维 Navier–Stokes 开放边界与 MPI 验证

本次补齐常黏度、单组分、理想气体三维 NS 的入口、出口和远场；沿用现有 Euler/BR1 分离结构、全局双 CFL、两阶段黏性 MPI 交换和 RK 推进。气体常数使用当前模型的 `R=1`，所以 `T=p/rho`。

核心接口：`include/dgsem/boundaries/3d/navier_stokes_open_boundary_3d.hpp`。也可包含 `dgsem/navier_stokes_open_boundary_3d.hpp` 或 `dgsem3d.hpp`。

## 1. Trixi 参考及本仓库的适配

实际核对的 Trixi 提交为 **`8d0a4421f65436648f3faaff783dbaab1a71f19d`**。参考：

- [Trixi NS3D 边界源码](https://github.com/trixi-framework/Trixi.jl/blob/8d0a4421f65436648f3faaff783dbaab1a71f19d/src/equations/compressible_navier_stokes_3d.jl#L688-L710)：`BoundaryConditionDirichlet` 在 `Gradient` 阶段把边界守恒状态转为 `(rho,u,v,w,T)`；在 `Divergence` 阶段直接返回 `flux_inner`。
- [Trixi 双曲/抛物半离散结构](https://github.com/trixi-framework/Trixi.jl/blob/8d0a4421f65436648f3faaff783dbaab1a71f19d/src/semidiscretization/semidiscretization_hyperbolic_parabolic.jl)：分别配置双曲和抛物算子、边界与缓存。
- [Trixi 抛物项教程](https://trixi-framework.org/TrixiDocumentation/stable/tutorials/parabolic_terms/)：两部分的边界配置应在物理上配套。

本次入口的 BR1 Dirichlet 实现遵循上述梯度/散度约定：梯度迹施加边界值，散度保留**内部状态及内部梯度计算的黏性通量**。不会再次平均梯度迹，也不会在散度阶段用入口速度替换内部速度计算黏性功。

本仓库在此基础上配套已有 Euler 特征边界，增加配对工厂、按局部流向选择远场数据、压力出口回流处理和可选法向梯度投影。这些是对本仓库的适配，不能理解为 Trixi 提供了完全相同的 NS 压力出口或回流工厂。现有黏性壁面的专用通量处理保留。

## 2. 支持的边界

| 工厂名称（均以 `NavierStokesBoundary3D` 结尾） | 双曲部分 | BR1 梯度迹 |
| --- | --- | --- |
| `makeSupersonicInflow…` | 给定全部原始状态，检查法向超声速流入 | 同一边界状态的 `(rho,u,v,w,T)` |
| `makeSupersonicOutflow…` | 内部状态外推，检查法向超声速流出 | 内部梯度变量 |
| `makeSubsonicInflow…` | 复用现有亚声速特征入口 | 特征组合得到的同一边界状态 |
| `makePressureOutflow…` | 亚声速静压出口；局部超声速流出忽略出口压力 | 流出取内部值，回流取特征边界值 |
| `makeCharacteristicFarfield…` | 根据法向特征及局部流向选择内外数据 | 流入取特征边界值，流出取内部值 |
| `makeTotalConditionInflow…` | 总压、总温、流向的亚声速入口 | 同一特征边界状态 |
| `makeDirichlet…` | 完整给定状态，用于解析边界验证等明确场景 | 给定状态的梯度变量 |

给定状态的顺序是 `EulerPrimitiveState3D{rho,u,v,w,p}`，不是温度。状态、压力、总温和方向支持依赖物理坐标与 RK 阶段时间的回调。总条件使用 `R=1`；方向不必预先单位化，但必须有限且非零。

亚声速特征入口不会独立强制密度、压力、温度和全部速度同时等于参考值。BR1 使用特征组合后的状态，避免两部分施加相互矛盾的热力学条件。完整 Dirichlet 是解析验证接口，不作为通用亚声速开放边界。

### 流出黏性处理

`ViscousOpenBoundaryTreatment3D` 有两个选项：

- `kExtrapolate`（默认）：梯度迹 `W*=W_inner`，散度取内部法向黏性通量。
- `kZeroNormalGradient`：梯度迹仍取内部值；仅在计算流出黏性通量时，投影去除速度和温度梯度的法向分量。保留切向导数，所以交叉剪切应力可能非零。这不等于把全部黏性通量设零，也不等于施加完整零牵引边界。

入口和回流均按 Dirichlet 梯度迹处理；上述流出选项不会覆盖入口条件。法向量按物理外法向单位化，曲线面使用各节点自己的法向；面 Jacobian 由空间算子乘一次。

### 回流与使用范围

压力出口在出现有限回流时需要显式的 `backflowReference`，否则报错，避免默默外推缺失的入流信息。参考状态的法向速度必须流入或切向。回流分支按特征远场组合数据，不再把出口静压作为独立约束。远场会按重建后的局部流向选择熵和切向速度，允许名义出口上局部回流。

壁面交线和停滞点处，声速尺度约 `1e-12` 的负法向速度视为舍入噪声。专用超声速入口/出口会检查法向 Mach 数；可能发生流向或声速类型变化的边界应选择特征远场或压力出口。

这些是局部特征与 BR1 开放边界策略。声学、涡流或强回流工况仍需针对边界距离和网格做验证；不将其称为严格无反射边界。当前模型仍为常黏度单组分 NS，支持已有静止共形六面体及 MPI 路径。

## 3. 配对注册示例

```cpp
HyperbolicBoundaryRegistry3D hyperbolic;
ParabolicBoundaryRegistry3D parabolic;
const EulerPrimitiveState3D inlet{1.0,0.3,0.0,0.0,1.0};
makeSubsonicInflowNavierStokesBoundary3D(inlet)
    .registerBoundary("left",hyperbolic,parabolic);

makePressureOutflowNavierStokesBoundary3D(
    1.0,
    [](const Eigen::Vector3d&,double) {
      return EulerPrimitiveState3D{1.0,-0.1,0.0,0.0,1.0};
    },
    ViscousOpenBoundaryTreatment3D::kExtrapolate)
    .registerBoundary("right",hyperbolic,parabolic);
```

两个 registry 分别传给 Euler 空间算子和 BR1 算子。回流参考值应来自实际工况；此处数字只是接口示意。

## 4. 独立 MPI 验证程序

源文件：`examples/3d/navier_stokes/main_3d_navier_stokes_open_boundary_mpi.cpp`。目标：

```sh
cmake -S . -B build_mpi -DDGSEM_ENABLE_MPI=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build_mpi --target dgsem3d_navier_stokes_open_boundary_mpi -j 4
```

同一程序用 `--problem` 选择四类验证。共同使用 `[0,1]^3`、`gamma=1.4`、`Pr=0.72`、Rusanov 面通量、默认 Ranocha 体通量、BR1、经典 RK4、双 CFL 均为 `0.15`。

| 模式 | 初值、边界及物理意义 | 默认时间/黏度 |
| --- | --- | --- |
| `uniform` | `rho=p=1, (u,v,w)=(0.3,0.1,-0.05)`，六面特征远场，无源；检查自由流保持 | `t=0.2, mu=0.01` |
| `mms` | 复用现有全变量 NS 制造解和解析源；六面使用随时间变化的完整 Dirichlet，替代周期边界 | `t=0.2, mu=0.01` |
| `channel`（默认） | 开放 Poiseuille：x 解析特征入口/静压出口，y 无滑移等温壁面，z 周期；从解析稳态开始 | `t=0.2, mu=0.01` |
| `pulse` | x 向微幅高斯声包，左特征远场，右远场或静压出口，y/z 周期，无源 | `t=1.5, mu=0.0001` |

默认 `N=3`、网格 `10,20,40`。前三类是立方网格；pulse 默认网格为 `Kx x 1 x 1`，可增大 `--transverse-elements`，对平面声包不必进行完整立方网格计算。

### 开放通道

通道仍使用完整可压缩 NS 解析解及黏性加热，取 `p=1`、上下壁 `T=1`、恒力密度 `F=0.02`。令 `s=y(1-y), C=F/(2mu), kappa=mu*cp/Pr`：

\[
u=C y(1-y),\quad v=w=0,\quad
T=1+\frac{\mu C^2}{6\kappa}s(1-2s),\quad \rho=1/T.
\]

源项为 `(0,F,0,0,F*u_current)`，能量做功使用当前 RK 阶段速度，不添加制造修正。出口回流参考采用解析密度/压力及负的解析 x 速度；精确稳态下不会发生有限回流。

`N=3` 的温度四次多项式不能完全表示，密度也不是有限次多项式，因此有过积分误差。`N>=4` 可用于检查可表示的速度/温度和节点稳态保持，但密度过积分插值误差仍可能非零。不能单凭极小稳态残差宣称所有变量已验证 `N+1` 收敛。

### 声包与反射相关指标

背景 `rho0=p0=1,u0=0.3,v0=w0=0,c0=sqrt(gamma)`，初始声包：

\[
\delta p=A\exp[-((x-0.25)/0.05)^2],\quad
\delta\rho=\delta p/c_0^2,\quad\delta u=\delta p/(\rho_0c_0),
\qquad A=10^{-5}.
\]

这是线性声学近似初值，**没有把它当作非线性黏性 NS 精确解**。程序报告：

\[
A_-^{\max}=\max_{\mathrm{LGL\ nodes}}\frac{|(p-p_0)-\rho_0c_0(u-u_0)|}{2},
\quad A_+^{\max}=\max_{\mathrm{LGL\ nodes}}\frac{|(p-p_0)+\rho_0c_0(u-u_0)|}{2}.
\]

`incoming_amplitude_ratio=A_-^max/A`；`post_exit_incoming_ratio_max` 从 `t>(1-0.25+3*0.05)/(u0+c0)` 开始，在**实际日志采样时刻**取最大值。`--log-interval=0` 只采样初末时刻，不代表连续时间最大值。该指标包含黏性传播、有限网格和边界影响，不是纯粹的边界反射系数。

`--outlet=pressure` 提供有意反射的固定静压对照；`--outlet=farfield` 为默认特征出口。pulse 不输出伪造的精确误差或收敛阶，对应 CSV 项为 `nan`。

## 5. 超算运行命令

下面是可直接放入现有作业环境的程序调用，不提供调度脚本。所有参数均为 `--key=value`。

```sh
# 1024 ranks：20^3/40^3 单元数均大于进程数。
yhrun -n 1024 ./build_mpi/dgsem3d_navier_stokes_open_boundary_mpi \
  --problem=channel --degree=3 --meshes=20,40 --t-end=0.2 \
  --log-interval=100 --vtk=false \
  --output-dir=docs/results/3d/navier_stokes/open_boundary_mpi/channel

# 非周期制造解：可据误差/阶数判断开放解析边界的精度。
yhrun -n 512 ./build_mpi/dgsem3d_navier_stokes_open_boundary_mpi \
  --problem=mms --degree=3 --meshes=10,20,40 --t-end=0.2 \
  --output-dir=docs/results/3d/navier_stokes/open_boundary_mpi/mms

# 平面声包：分开目录运行相同网格/时间的两个出口，比较反射相关指标。
yhrun -n 512 ./build_mpi/dgsem3d_navier_stokes_open_boundary_mpi \
  --problem=pulse --meshes=32,64 --transverse-elements=8 \
  --outlet=farfield --t-end=1.5 --log-interval=20 \
  --output-dir=docs/results/3d/navier_stokes/open_boundary_mpi/pulse_farfield
```

将最后一条命令改为 `--outlet=pressure` 并使用独立输出目录可获得固定静压对照。通道可用 `--viscous-outflow=zero-normal-gradient` 比较出口黏性策略；默认是 `extrapolate`。

默认 `10^3=1000` 单元不能运行 1024 进程；默认 plane pulse 的横向单元都是 1，进程数不能超过 `Kx`。程序检查空进程并给出错误。显式时间推进在较细黏性网格上可能由抛物 CFL 控制，应查看两个时间步估计。

另可切换：`--integrator=rk4|ssprk3|ck2n54`、`--volume-form=ranocha|standard`、`--mu`、`--prandtl`、`--gamma`、`--force-x`、`--pulse-amplitude`、`--cfl`、`--cfl-parabolic`。`--help` 给出完整列表。制造解时间随物理定义变化，不必运行一个周期来验证边界。

## 6. 日志、CSV 与可视化

日志按 `Initial / Progress / Final` 输出：

- 配置：问题、degree、MPI ranks、网格、黏度、Pr、时间积分、体通量和边界策略。
- 每个样本：普通小数格式 `time`、steps；有解析解时输出综合 RMS L2、`rho/u/v/w/T` 各自 RMS L2、最终相邻网格 `order`、理论 `N+1`、节点状态漂移。
- 密度/压力范围，质量与总能量原始变化；五个守恒方程的瞬时数值通量/源项平衡残差。
- 双曲/抛物时间步估计和 wall time；pulse 改为压力扰动 RMS、入射方向声学指标及流出后的采样最大值。

`N+1` 作为光滑空间离散的参考值。首次网格及误差进入 `1e-11` 阈值以下时不报告不可靠的阶数；通道的可表示稳态/插值特性及时间误差仍需单独判断。程序**不作物理收敛 PASS/FAIL 判断**。

输出目录包含：

- `ns_open_boundary_3d_mpi_history.csv`：初始、中间诊断、最终样本。
- `ns_open_boundary_3d_mpi_summary.csv`：每套网格一条最终记录。
- 可选 `vtk/*_final.pvtu` 及分进程 `.vtu`：仅最终快照，appended binary；包含 `density, velocity_x/y/z, pressure, temperature` 和时间标记。CSV 与 VTK 可同时输出，默认 `--vtk=false`。

误差分析以 `2N+3` 阶 LGL 分析网格过积分**节点梯度变量 W 的插值**，并与解析 `(rho,u,v,w,T)` 比较：

\[
e_{L_2,v}=\sqrt{\frac{\int_\Omega(W_{h,v}-W_v)^2\,dV}{|\Omega|}},\qquad
e_{\mathrm{combined}}=\sqrt{\frac{1}{5}\sum_v e_{L_2,v}^2}.
\]

这是体积归一化的绝对 RMS，未再除以参考解幅值。Linf 是分析节点上最大绝对误差，不称为 RMS。各变量 Linf、温度范围、动量变化、净边界通量等完整数值存入 CSV；综合误差把不同变量按相同数值权重组合，应同时看分变量误差。

开放边界允许质量、动量、能量流入流出，所以 `mass_change` 或 `energy_change` 非零本身不表示不守恒。本次只加了验证程序专用的瞬时诊断：

\[
B=\int_\Omega\mathrm{RHS}_h\,dV
+\int_{\partial\Omega}(F_h^*-F_v^*)\cdot n\,dS
-\int_\Omega S_h\,dV.
\]

边界通量使用实际数值边界对象，体积分与求解器质量矩阵一致，MPI 内部面不计入物理边界。`B` 接近舍入误差用于检查离散接口装配；它不代替跨时间累计的收支验证。本次未扩展被跳过的通用壁面载荷/累计收支框架。

## 7. 本机验证范围

本机只进行单元、回归及小网格 smoke，不运行默认 `10^3/20^3/40^3` 完整研究，也不运行大型声学算例。

新测试覆盖：配对梯度迹/内部黏性通量、特征入口、总条件入口、法向超声速检查、压力出口回流、远场局部流向、旋转/缩放法向及切向剪切、零黏度通量、时空回调、曲线六面体、三种 RK、Standard/Ranocha、MPI 与单进程一致、回调异常时全局失败同步及状态回滚、CSV/最终二进制 PVTU 和参数检查。

本次实际验证：Release 的 82 项相关 Euler/NS 单元与 smoke 全部通过，其中新增开放边界测试 11 项；UBSan 下 MPI 关闭的 2 项、MPI 开启的 11 项新增测试全部通过。MPI smoke 覆盖 1/2/4 进程。这些结果验证接口与短时演化，不代替超算上的完整收敛研究。

微型 `12 x 1 x 1` 声包只作为出口对照 smoke，不能替代生产工况的边界反射验证。完整精度、长时间开放通道和高分辨率声学验证留待超算运行。

```sh
ctest --test-dir build_mpi -R '^dgsem_test_navier_stokes_open_boundary' --output-on-failure
```
