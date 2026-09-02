# 压力平衡多组分 Navier–Stokes 纯氦气泡算例

本算例在新的压力平衡多组分 Euler 模型上直接增加分子输运。默认是第二阶段模型：

- Chapman–Enskog 温度/组分相关黏度；
- 按各组分 Prandtl 数计算的导热系数；
- 空气–氦气二元质量扩散；
- 分密度扩散通量与总能量中的扩散焓通量。

同一求解器可用 `--transport-model constant` 退化到第一阶段常数 `mu/Pr`
无组分扩散模型。两种模型共用 DGSEM、BR1、HG/FV、AMR、MPI、SSPRK3 和
restart 数据路径，没有再写一套 NS 求解器。

## 1. 第二阶段控制方程

保守状态与压力平衡 Euler 一致：

```text
U = (rho*u, rho*v, rho*E, rho_air, rho_He, theta)^T
rho = rho_air + rho_He
theta = 1/(gamma-1)
```

固定 Euler 网格上的方程为

```text
partial_t rho_k + div(rho_k velocity) = div(J_k),   k = air, He

partial_t(rho velocity)
  + div(rho velocity⊗velocity + p I) = div(tau)

partial_t(rho E)
  + div((rho E+p) velocity)
  = div(tau·velocity + kappa grad(T) + sum_k h_k J_k)

partial_t theta + velocity·grad(theta) = 0
```

其中

```text
p = (rho*E - 0.5*rho*(u^2+v^2))/theta
T = (rho*E - 0.5*rho*(u^2+v^2))
    /(rho_air*cv_air + rho_He*cv_He)
Y_k = rho_k/rho
h_k = cp_k*T

tau = mu*(grad(velocity) + grad(velocity)^T
          - 2/3 div(velocity) I)
```

代码中黏性通量符号与右端 `+div(Fv)` 配套。二元扩散通量经质量修正后为

```text
J_k = rho*(D_k grad(Y_k) - Y_k sum_j D_j grad(Y_j))
sum_k J_k = 0
```

对空气/氦气二元混合物，`D_air = D_He = D_air-He`，因此

```text
J_He  =  rho*D_air-He*grad(Y_He)
J_air = -J_He
sum_k h_k J_k = (h_He-h_air)*J_He
```

该写法使总密度方程不获得额外分子扩散通量，同时保留组分扩散对能量的焓输运。

### 1.1 `theta` 的处理

`theta` 严格使用论文式 (2-30) 的非守恒对流方程。它没有 Fick 扩散通量，
没有热力学链式源项，也不在 RK 子步后由质量分数重算。在体节点、普通面、
AMR mortar 和 MPI 面上均有

```text
Fv(theta) = 0
```

因此，组分扩散区内的 `theta` 与由当前质量分数代数混合出的比热比不会被强制为同一个量。
`p_theta-p_EOS` 是必须持续监测的模型闭合误差。

## 2. Chapman–Enskog 输运闭合

纯组分黏度按论文式 (2-12)、(2-13) 计算：

```text
mu_k = 2.6693e-6*sqrt(M_k*T)/(Omega_mu,k*sigma_k^2)

Omega_mu = 1.16145*T*^(-0.14874)
         + 0.52487*exp(-0.7732*T*)
         + 2.16178*exp(-2.43787*T*)
T* = T/(epsilon/k_B)_k
```

单位为 `T[K]`、`M[g/mol]`、`sigma[Angstrom]`、`mu[Pa*s]`。混合物黏度和导热系数按式
(2-14)–(2-16) 计算：

```text
kappa_k = cp_k*mu_k/Pr_k

mu_mix    = sum_k(mu_k*Y_k/sqrt(M_k))/sum_k(Y_k/sqrt(M_k))
kappa_mix = sum_k(kappa_k*Y_k/sqrt(M_k))/sum_k(Y_k/sqrt(M_k))
```

空气–氦气扩散系数按论文式 (2-17)–(2-19) 计算：

```text
D_ij = 0.0266*T^(3/2)/(Omega_D*p*sqrt(M_ij)*sigma_ij^2)
M_ij = 2/(1/M_i + 1/M_j)
sigma_ij = (sigma_i+sigma_j)/2
T*_ij = T/sqrt((epsilon/k_B)_i*(epsilon/k_B)_j)

Omega_D = 1.06036*T*^(-0.1561)
        + 0.19300*exp(-0.47635*T*)
        + 1.03587*exp(-1.52996*T*)
        + 1.76474*exp(-3.89411*T*)
```

这里 `p[Pa]`、`M[g/mol]`、`sigma[Angstrom]` 直接给出 `D[m^2/s]`。不要对 `0.0266`
额外乘 `1e-4` 或把压力换成 atm。

### 2.1 当前空气/氦气参数

| 参数 | 空气 | 氦气 |
|---|---:|---:|
| `gamma` | 1.4 | 5/3 |
| `R [J/(kg K)]` | 287 | 2077 |
| `M [g/mol]` | 28.9702530 | 4.00311152 |
| `epsilon/k_B [K]` | 78.6 | 10.2 |
| `sigma [Angstrom]` | 3.711 | 2.551 |
| `Pr` | 0.71 | 2/3 |

`M` 由代码的 `R` 和普适气体常数一致计算。在激波前
`T=270.1023688 K, p=100000 Pa` 状态下，空气侧约为

```text
mu    = 1.7078273e-5 Pa*s
kappa = 2.4162148e-2 W/(m K)
D     = 6.0737298e-5 m^2/s
```

## 3. BR1 梯度变量和时间步

第一阶段常系数闭合使用 `w=(u,v,T,Y_He)`。第二阶段因 `D(T,p)` 需要当地压力，使用

```text
w = (u,v,T,Y_He,p_constitutive)
```

`p_constitutive` 的值在普通面、边界、AMR mortar 和 MPI ghost 间传递；
`grad(p_constitutive)` 虽由通用 BR1 数据路径形成，但明确不进入任何黏性/扩散通量。

抛物时间步上界使用

```text
alpha_max = max(4*mu/(3*rho), kappa/(rho*cp_mix), max_k(D_k))
dt = min(dt_hyperbolic, dt_parabolic)
```

因此新增质量扩散不会绕过 `--cfl-parabolic`。

## 4. 尖锐初始界面与组分正性

初始气泡仍是尖锐界面：气泡内 `Y_He=1`，外部 `Y_He=0`，没有平滑带或痕量污染。
但第二阶段在 `t>0` 后会由物理分子扩散自然展宽界面。

高阶中心 BR1 对不连续质量分数不是单调格式，纯组分单元的分密度均值可能在 RK 子步后出现很小负值。
节点凸组合限制不能修复已为负的参考均值，因此第二阶段显式启用二元均值修复：

1. 只处理幅值不超过
   `1e-7*max(1,abs(rho_air_bar)+abs(rho_He_bar))` 的负均值；
2. 在问题单元内空气/氦气等量转移，逐节点保持 `rho_air+rho_He` 不变；
3. 用 MPI 全局容量归一从该组分的正值单元等量扣回，保持两个组分各自的全局积分；
4. 再执行原有节点正性凸限制；
5. 超过阈值或全局 donor 容量不足时立即报错。

阈值可用 `--species-mean-repair-tol` 调整，生产计算不应通过不断增大它来强行跑通。
对默认 `156 x 44`、`p=3`、最大 AMR level 1 的尖锐气泡，首个 RK 步会产生约
`-2.74546e-8 kg/m^3` 的缺席组分均值欠冲，因此 `1e-8` 过于严格；`1e-7`
已用该网格的 `1 us` 短时计算验证。

## 5. 数值通量、AMR 和边界

| 项目 | 当前设置 |
|---|---|
| 高阶体积分 | 默认 `standard`；可选 `flux-differencing` |
| 表面/子单元通量 | 压力平衡 HLLC |
| HLLC 失效回退 | 压力平衡 Rusanov |
| 激波捕捉 | Hennemann–Gassner DG/FV，`rho*p` 指示量 |
| HG `alpha_max/alpha_min` | `0.5/0.001` |
| 子单元重构 | 一阶 |
| `theta` 面速度 | 默认算术平均；可选 HLLC 接触速度 |
| 黏性/扩散 | BR1，普通面、AMR mortar、MPI 均启用 |

`standard` 和 `flux-differencing` 只切换双曲高阶体积分，共用相同第二阶段 BR1 通量。

| 边界 | 双曲部分 | 抛物部分 |
|---|---|---|
| 左 | 激波前空气特征远场 | BR1 外推 |
| 右 | 固定激波后空气 | 固定 `(u,v,T,Y_He,p)` |
| 上/下 | 滑移壁 | 自由滑移、绝热、无组分法向通量 |

## 6. 默认氦气泡配置

| 参数 | 默认值 |
|---|---:|
| 计算域 | `[0,0.325] x [0,0.089] m` |
| 气泡圆心/半径 | `(0.175,0.0445) m` / `0.025 m` |
| 初始激波位置 | `x=0.225 m`，向左传播 |
| 激波 Mach 数 | `1.22` |
| 激波前空气 | `rho=1.29 kg/m^3, p=100000 Pa, velocity=0` |
| 纯氦密度 | `0.178252286952 kg/m^3` |
| 根网格 | `156 x 44` |
| DG 次数 | `3`，每方向 4 个 LGL 节点 |
| 初始/中间/最大 AMR level | `0/1/1` |
| AMR 检查间隔/粗化延迟 | `5/3` |
| 加密阈值 | `0.02/0.10` |
| 粗化阈值 | `0.01/0.05` |
| 动态负载均衡 | 默认关闭；可显式开启 |
| 双曲/抛物 CFL | `0.2/0.2` |
| 时间积分 | SSPRK3 |
| 终止时刻 | `674 us` |
| 输出时刻 | `32,62,102,240,427,674 us` |
| 组分均值修复 `max(1,rho)` 尺度阈值 | `1e-7` |

AMR 指示量是压力 Löhner 指示量与 `Y_He` Löhner 指示量的最大值，初始额外标记与激波面相交的单元。

## 7. 编译与运行

```bash
cmake -S . -B build_mpi -DDGSEM_ENABLE_MPI=ON
cmake --build build_mpi -j 8 \
  --target dgsem2d_pressure_equilibrium_navier_stokes_helium_bubble_amr_mpi_example
```

默认第二阶段生产参数：

```bash
mpirun -np 512 \
  build_mpi/dgsem2d_pressure_equilibrium_navier_stokes_helium_bubble_amr_mpi_example \
  --transport-model binary-chapman-enskog \
  --output-dir output/pressure_equilibrium_navier_stokes_stage_two/batch001
```

`flux-differencing` 对照：

```bash
mpirun -np 512 \
  build_mpi/dgsem2d_pressure_equilibrium_navier_stokes_helium_bubble_amr_mpi_example \
  --transport-model binary-chapman-enskog \
  --volume-integral flux-differencing \
  --output-dir output/pressure_equilibrium_navier_stokes_stage_two_fd/batch001
```

第一阶段退化对照：

```bash
mpirun -np 512 \
  build_mpi/dgsem2d_pressure_equilibrium_navier_stokes_helium_bubble_amr_mpi_example \
  --transport-model constant \
  --dynamic-viscosity 1.8e-5 \
  --prandtl 0.72 \
  --output-dir output/pressure_equilibrium_navier_stokes_stage_one/batch001
```

没有 SLURM 脚本。进程绑定、UCX/OFI 配置和作业资源由超算环境控制。

## 8. 输出、续算和绘图

节点 CSV 在原有字段外新增

```text
mu_pa_s
kappa_w_m_k
D_air_he_m2_s
```

`run_config.csv` 和 manifest 记录输运模型、Lennard–Jones 参数、组分 Prandtl 数、
扩散焓、梯度变量和均值修复阈值。restart 侧车文件保存体积分形式、`theta` 面速度和
完整输运物理签名。续算时不允许切换阶段或改变物性参数。旧第一阶段 restart 仍可在显式
`--transport-model constant` 时读取。

```bash
python scripts/2d/navier_stokes/plot_2d_pressure_equilibrium_navier_stokes_helium_bubble_amr_mpi.py \
  --input-dir output/pressure_equilibrium_navier_stokes_stage_two/batch001
```

绘图程序同时兼容第一阶段和第二阶段 manifest。

## 9. 本机验证记录

2026-08-20 完成了物性数值回归、通量与扩散焓单元测试、`sum(J_k)=0`、
`Fv(theta)=0`、压力梯度无效性、抛物 CFL、周期光滑组分 BR1 RHS 网格收敛、
AMR mortar/MPI smoke test、无 AMR 尖锐扩散正性、第一阶段退化、输出和 2-rank restart 验证。
此外，用生产网格 `156 x 44`、`p=3`、flux-differencing、HLLC-contact 和 2-rank
运行到 `1 us`，`1e-7` 均值修复阈值下 66 步通过，HLLC 回退为 0。

`26 x 8`、`p=2`、最大 AMR level 1、`t=5 us` 的短时结果为：

| 体积分 | 步数 | 最终叶单元/mortar | HLLC 回退 | 最小分密度 | 最大 `abs(p_theta-p_EOS)` |
|---|---:|---:|---:|---:|---:|
| `standard` | 42 | `820/8` | 0 | 0 | `9.3540 Pa` |
| `flux-differencing` | 42 | `820/8` | 0 | 0 | `9.4806 Pa` |

这些是软件路径、正性、AMR/MPI 和短时稳定性验证，不代替 `674 us` 超算生产计算、
网格收敛、组分质量守恒历史、界面厚度和涡量/KH 结构对比。

## 10. 与附件论文仍存在的差异

- 当前是固定 Euler 网格，`u_g=0`，没有 ALE 几何守恒律；
- 当前是 DGSEM + BR1 + HG/FV + AMR mortar，不是有限体积 + Green 梯度 + MDCD-WENO；
- 只实现空气/氦气二元质量扩散，不是任意多组分 Maxwell–Stefan 输运；
- 空气是伪组分，没有显式求解 N2/O2 分密度；
- 没有 Soret、Dufour、体黏度、化学反应或温度相关 `cp`；
- 尚未对“非守恒 `theta` + 组分扩散 + HG/FV + 正性修复”的整体离散系统给出广义熵不等式证明。

因此，当前可称为“按论文主要控制方程和分子输运闭合实现的 DGSEM 第二阶段模型”，
不应宣称为论文完整 ALE 方法或已证明熵稳定的多组分 NS 离散。
