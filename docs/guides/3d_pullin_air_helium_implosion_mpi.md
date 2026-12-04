# 独立 Pullin 空气–氦气内爆 MPI 算例

入口是 `dgsem3d_pullin_air_helium_implosion_mpi`。只复用库中的笛卡尔网格、压力平衡 DG/FV、BR1、时间推进、正性和 MPI/VTK 基础设施。算例独立生成有限强度激波背景、初始组分、球谐系数和边界状态；不读取任何旧内爆算例数据，不依赖一维参考程序，不包含旧内爆算例头文件。原有算例保留。

文献：

- Lombardini, Pullin & Meiron, *Turbulent mixing driven by spherical implosions. Part 1*, JFM 748 (2014), 85–112, DOI [10.1017/jfm.2014.161](https://doi.org/10.1017/jfm.2014.161)，第3节、式(3.2)–(3.5)。
- 同作者 *Part 2: Turbulence statistics*, DOI [10.1017/jfm.2014.163](https://doi.org/10.1017/jfm.2014.163)，式(4.4)明确球谐采用单位球面平均功率归一化。
- Ponchaut, Hornung, Pullin & Mouton, *On imploding shock waves in a perfect gas*, JFM 560 (2006), 103–122，DOI [10.1017/S0022112006000590](https://doi.org/10.1017/S0022112006000590)，第2、3.4及4节，表1；[作者公开全文](https://authors.library.caltech.edu/records/3zghb-r4x40)。
- Chisnell, *An analytic description of converging shock waves*, JFM 354 (1998), 357–375, DOI [10.1017/S0022112097007775](https://doi.org/10.1017/S0022112097007775)，第3–4节。

这是空气–氦压力平衡 NS 的文献启发工况，不是空气–SF6 LES 的严格复现。使用立方体外边界、流体球心、物理 Chapman–Enskog 输运，没有论文的球面外边界、中心小球固壁和显式 SGS 模型。

## 默认参数

| 参数 | 值 |
|---|---|
| 名义共同球心 | (0,0,0) |
| 名义半径 R0 | 0.0254 m |
| 初始激波半径 | 1.1 R0 = 0.02794 m |
| 立方体 | [-0.0508,0.0508]^3 m |
| 阶数、网格 | N=3，32^3；单独一次运行，不是收敛扫描 |
| h / 泡径单元数 | 0.003175 m / 16 |
| 自由度 | 7×64×32^3 = 14,680,064 |
| 空气、He gamma | 1.4、5/3 |
| 摩尔质量 | 28.967、4.003 g/mol |
| 未激波 p、T | 101300 Pa、293 K |
| 未激波 rho_air、rho_He | 1.20451207834、0.166453614444 kg/m^3 |
| A0=(内-外)/(内+外) | -0.757173187746 |
| 名义背景撞击 Mach | 1.222，定义于背景激波 R=R0 |
| 背景模式 | ponchaut；保留可选 chisnell |
| 初始背景 Mach | 约1.205799 |
| 背景名义接触时间 | 约0.00000609922 s |
| 背景时间覆盖 | 生成至 t-end；只支持汇聚前背景，不给出未经验证的精确汇聚时刻 |
| 特征背景准备 | 弱启动Mach=1.005；log(r/Rs)上2048区间，xi_max=32，CFL=0.3 |
| 背景存储 | 512径向区间、128时间区间，额外插入精确R0/M名义接触帧 |
| 计算区间 | [0,0.00004] s |
| 界面形状 | R=R0-a0 abs(f)，a0/R0=0.03 |
| 谱 | l0=40，sigma=l0/30，保留l=32..48及全部m |
| 随机种子 | 42，可配置；不是论文原始随机实现 |
| 材料层 | He质量分数tanh，L/R0=0.002 |
| 球谐归一化 | unit-power，f的球面平均方差约1/4；系数以单位积分基存储 |
| 初值 | conservative-nodal；独立单元均值求积深度3，末级2×2×2；有界节点拟合 |
| 输运 | chapman-enskog；也可整体切换inviscid |
| 数值 | PE split HG DG/FV；HLLC；一阶FV；MPI alpha平滑；BR1；SSPRK3 |
| 双曲/抛物CFL | 0.08/0.1 |
| 正性、均值修复 | 每阶段限制、整步缩步重试；均值修复容限1e-7 |
| CSV | 每0.000001 s，含初末 |
| VTK | 每0.00001 s，初末及中间，默认5帧；appended binary |
| 角向诊断 | 128点Gauss-Legendre ×256个方位角 |
| 压缩波诊断 | 26条轴/面对角线/体对角线射线，每条513点 |
| checkpoint / AMR | 无 |

## 有限强度背景与旧 Chisnell 对照

默认 `--background=ponchaut`。`pullin_ponchaut_background.hpp` 参考 Ponchaut 第4节的完整有限强度思想，求解纯空气球对称无黏 Euler 的激波贴合特征背景，不再把强激波密度、速度和压力形状分别乘以弱激波 RH 状态。三维主体仍解笛卡尔七变量压力平衡 NS，没有改动库中的控制方程。

这是针对本算例编写的数值实现，采用 x=log(r/Rs)、ell=log(Rlaunch/Rs)，不是原文 eta/theta 网格及特征线插入算法的逐行移植。状态为 pi=log(p/p0)、v=u_r/a0、sigma=log[(p/p0)/(rho/rho0)^gamma]，径向特征速度为 1+(v±c/a0)/(xi M)，xi=r/Rs。声学特征使用二阶迎风差分，第一内部点一阶；sigma使用单调一阶迎风输运；SSPRK3推进。激波处由入射C−特征相容关系决定Mach增长，每个RK阶段施加完整有限Mach跳跃：

- rho_s/rho0=(gamma+1)M²/[(gamma−1)M²+2]；
- p_s/p0=1+2gamma(M²−1)/(gamma+1)；
- u_s/a0=−2(M−1/M)/(gamma+1)。

弱启动采用球形入射声学首项 p−p0∝1/r、u_r∝1/r²，熵按局部弱激波RH估计；不是原文的完整高阶弱激波级数。因此需要单独检查启动Mach、背景网格及存储插值的敏感性。tau_w/tau由式(3.32)截断近似和数值M=2半径估算，只作诊断；没有通过拟合论文表1来驱动流场。

先从弱激波准备到足以覆盖目标窗口，并继续到M=2取得上述诊断。缩放整个背景，使纯空气激波在R=R0时M=1.222，再把初始时刻设为Rs=1.1R0。默认生成的初始Mach约1.205799，名义接触时刻约6.09922微秒，40微秒时纯空气背景Rs约0.0102658 m、M约1.43718。这些是背景状态，不替代气泡存在时的实测波位置或撞击Mach。

准备仅在MPI rank 0执行，随后广播紧凑内存表；默认每rank约1.6 MB。p和rho通过对数状态恢复；p/u的径向三次Hermite插值保证平滑梯度，sigma线性插值保留其界限。时间上插值对数状态，激波节点重新施加当前Mach的精确RH；半径使用三次Hermite，速度由同一半径导数计算。程序没有截温、熵裁剪或重置theta。所有数据均在本次运行中独立产生，不读取旧例数据或外部一维CSV。

**当前验证范围：** RH、运动学一致性、正性/熵指标、球对称Euler方程残量、背景加密/弱启动/插值敏感性，以及短时三维MPI耦合。默认纯空气激波后背景最低温约308.77 K，未激波区域仍为293 K，原约103 K低温不再出现。但tau_w/tau约2.6541，相比原文表1的2.727仍相差约2.67%；原文也指出这些常数的计算精度有限。该差别如实保留，不能仅据温度恢复或smoke通过宣称论文背景已完整验证。尚未完成三维纯空气完整演化对背景轨迹的独立验证。

背景是无黏的外部驱动，并不是含物理输运的精确NS解。开启Chapman–Enskog后，边界驱动仍采用这一近似；物理输运引起的差异需另行评估。仅支持内爆汇聚前；准备时拒绝超出当前计算覆盖、逼近中心截止或角点超出xi覆盖的时间。默认直接改为0.0002 s会失败；尚未实现反射后的背景。

### 保留的 Chisnell 模式

`--background=chisnell` 完整保留原实现。`pullin_chisnell_background.hpp` 的代数匹配、n、函数表和原有限Mach缩放均保留；n≈0.717160726，初始Mach≈1.176919，名义接触约6.17471微秒，背景汇聚约49.61733微秒。该模式独立施加`t-end<tc`。

旧背景的强激波归一化形状分别乘有限Mach激波后状态，在当前弱激波工况中可能产生约103 K低温、S=(p/p0)/(rho/rho0)^gamma<1。该限制继续写入日志和诊断，暂不删除旧实现，也不将其作为新背景的物理真值。可在相同网格、扰动种子和终止时刻下切换对照。

## 界面、归一化和初场

f按论文式(3.3)–(3.5)生成。论文的球谐满足(1/4pi)积分Y_lm^2 dOmega=1，而求值和谱分析工具采用积分Y_lm^2 dOmega=1、Condon–Shortley相位。因此默认`--perturbation-normalization=unit-power`把系数乘sqrt(4pi)，存储系数平方和为4pi(2l+1)C_l；球面平均方差为sum_l (2l+1)C_l，默认l0=40时约1/4，f的RMS约0.5。随机系数按cos(2*pi*uniform[0,1])生成后归一化，六个sigma截断，保留奇偶次数。CSV中的系数和功率已经包含转换，重建时不可再乘一次sqrt(4pi)。

旧版漏掉这一基转换，f的RMS约0.1410474。`--perturbation-normalization=legacy-integral`保留旧幅值供隔离对照；a0/R0仍为0.03。旧batch001与新默认设置的初始几何不同，不能当作同一物理初值的连续加密结果。

`perturbation-amplitude=0.03`表示a0/R0，不表示半径角向RMS=3%。f的RMS依赖上述基与功率归一化，日志单独输出。abs(f)使表面向内偏移，既不做体积保持缩放，也不强制中心反演或强制质心回零。所谓同心指共同的名义参考中心；实际初始几何质心需要测量。

He质量分数Y=0.5*(1-tanh((r-R_surface)/L))。主界面定义Y=0.5，与摩尔分数X=0.5不同。未激波区域按共同p/T初始化rho、能量与theta，之后theta独立输运。

默认`--initialization=conservative-nodal`先采样真实LGL节点，再用独立递归凸求积取得每个单元的目标均值。在完全未激波单元内，七个状态量在氦摩尔分数X上是仿射的，求解加权最小二乘有界修正X_i=clip(X_i(point)+lambda,0,1)，使LGL平均匹配求积目标。随后按相同X线性组合纯气体状态，共同p/T、组分质量、能量和独立theta均匹配。激波切割及外部单元使用“目标均值+节点零均值涨落”，必要时向目标均值收缩以保证节点可容许性。

这里守恒指**离散积分匹配本次独立求积的目标**，不是承诺有限深度求积等于连续积分；需用projection-depth加密检查目标组分质量。最大节点修正量写入审计，过大意味着网格不足。有界节点也不保证节点之间的高阶多项式无超调。该方法是本算例的受约束节点拟合，不声称是论文原方法、Trixi原方法或精确L2投影。

`--initialization=legacy-dual`保留旧的双体积平均值直接赋给LGL节点的做法。双体积中心不等于LGL节点，且平均Y=0.5的体积配比不等于一半；保持总质量不能保证该等值面位置正确。旧模式用于隔离对照，不是默认。projection-depth只控制初值求积，不是AMR。

默认界面轮廓从单元内张量积DG多项式的rho_He-rho_air=0求取，沿每个射线单元片段采样括区并二分求根，保留最外交点和单元独立迹。不再用粗射线样本的割线近似根。多分支、切触和节点间超调仍可能影响提取，应检查有效率及角向加密。26条物理量剖面仍采用保正的子格三线性保守状态插值，日志明确区分；不能把它和DG轮廓混为同一重构。

32^3时l0=40特征波长约4 mm，仅跨1.26个单元，64^3也只有2.51个单元；tanh厚度参数50.8微米同样很薄。N=3不能保证这些尺度充分解析。粗网格只用于代码和主要形态检查；压力/温度/质量收支与界面谱应同时检查。

## 边界

六个立方体面均由当前位置r和RK阶段时间计算纯空气背景，再通过现有特征远场构造状态。u_bg=u_r*x/r，theta_air=2.5。流入时BR1使用配套特征状态的梯度变量；黏性通量沿用内部本构状态和梯度。角点r=sqrt(3)L的背景也必须覆盖在当前背景表范围内。不设置周期面、对称面或滑移壁。

## 编译与运行

```bash
cmake -S . -B build_mpi -DDGSEM_ENABLE_MPI=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build_mpi --target dgsem3d_pullin_air_helium_implosion_mpi -j 8
```

超算上直接运行（不是提交脚本；rank数按实际资源调整）：

```bash
yhrun -n 512 ./build_mpi/dgsem3d_pullin_air_helium_implosion_mpi \
  --background=ponchaut --elements=32 --degree=3 --t-end=0.00004 \
  --output-dir=RESULT/pullin_air_helium_implosion_mpi/batch_001
```

程序不接受`--reference`或任何旧数据路径。物性、尺寸、背景名义Mach、扰动、输运、网格和输出参数均在新入口独立配置，完整列表用`--help`查看。改变尺寸后需要检查背景的时间及径向覆盖；NS下也会改变Re/Pe。

仅本机smoke示例（不能用于物理评价）：

```bash
mpiexec -n 4 ./build_mpi/dgsem3d_pullin_air_helium_implosion_mpi \
  --elements=4 --degree=2 --projection-depth=0 \
  --angular-polar=4 --angular-azimuthal=8 --ray-points=33 \
  --t-end=0.00000001 --csv-interval=0.000000005 --vtk-interval=0.000000005 \
  --output-dir=/tmp/pullin_implosion_smoke
```

## 输出及评价

- `run_parameters.txt`：实际背景模式、物性/尺寸/网格、初始Mach、名义接触时间、温度/熵范围、背景准备分辨率/步数、tau_w/tau、谱定义及诊断范围。
- `initial_ponchaut_background.csv`：独立生成的初始纯空气径向背景；选择旧模式时为`initial_chisnell_background.csv`。
- `ponchaut_background_trajectory.csv`：新背景各存储帧的时间、半径、Mach和速度；旧模式不生成此文件。
- `analytic_background_diagnostics.csv`：为兼容保留文件名，内容为当前所选背景初始/终止的温度范围和熵指标；新模式来自数值特征背景，同样在启动日志中输出。
- `initial_spherical_harmonics.csv`：原始球谐场系数和各l的系数功率。
- `initial_interface_surface.csv`：理论初始表面、f、归一化角向权重；不代表投影后界面。
- `initial_interface_audit.csv`：同方向的给定半径、原始DG轮廓和三线性轮廓，分别标记有效性。
- `initialization_audit.csv`：共同p/T/闭合差（限完全未激波单元）、节点修正量、投影前单元均值残量、阶段钩子后七个状态的积分及求积目标差、两种轮廓的均值/RMS及与给定几何的误差。theta积分只是初值拟合检查，不是演化守恒定律；没有合格未激波单元时p/T误差为NaN。
- `pullin_air_helium_implosion_3d_mpi_history.csv`：时间、degree/ranks/网格/DOFs、背景Mach/半径、实测压缩波代理、界面半径/RMS、rho/p/T/Y/theta范围、涡量、闭合差、质心、有限核心平均压力、六守恒量的积分/变化/瞬时收支、限制器/修复/回退/重试及温度峰值位置。
- `pullin_NNNN_interface.csv`：各方向的最外层Y=0.5交点、初始理论半径及有效标记。该统计只覆盖内切球；越过该范围或无交点时必须检查有效率。
- `pullin_NNNN_rays.csv`：26条射线上的rho、径向速度、p、T、Y、X、theta、alpha。
- `pullin_NNNN_spectrum.csv`：当前半径场的实球谐功率，至2*l0；按VTK时刻和初末输出，即使关闭VTK也保留该时刻的谱。缺失任一方向的交点时，谱功率置NaN；低分辨率角网格另有标记。非线性abs形状及演化后的全谱还需角向加密核查。
- `pullin_NNNN.pvtu`和分rank VTU、`pullin_air_helium_implosion.pvd`：20个物理/输运/涡量字段，初始和最终按开关输出、中间默认每10微秒。
- `samples.csv`：每个CSV/VTK/谱快照的时间与文件标识。

压缩波位置按26条射线上的压力、径向速度梯度分类，属于分辨率相关代理，伴随有效射线数；可能受到多波竞争和噪声影响。`measured_air_front_mach_secant`是空气压缩波平均半径的时间割线速度除以初始空气声速，初始/缺失/重现时为NaN；不是背景Mach，也不自动宣称是材料首次接触处的精确Mach。较密的时间/空间采样及径向图用于核查。

守恒诊断使用与算子配套的双曲减黏性边界通量，检查integral(RHS)+net_outward_flux；开放边界下质量/能量总量本来就可能变化。无自动收敛阶数或PASS/FAIL判断。

本机验证仅运行小网格、极短时smoke；完整32^3/40微秒及64^3对照由超算执行。

### 先检查初场，不运行40微秒

`--initial-only=true`覆盖t-end为0，仅导出一次初场、审计和按开关启用的VTK，不做三维时间推进。背景准备仍会内部生成所需特征表，初始BR1梯度和收支诊断也会计算。64^3初场可以直接在本机导出；本机8个MPI进程、N=3、默认背景和求积深度3的实际导出用时约106秒，VTK及CSV合计约3.5 GiB。这只记录本次机器上的开销，不是完整40微秒演化时间。

本机命令：

```bash
mpiexec -n 8 ./build_mpi/dgsem3d_pullin_air_helium_implosion_mpi \
  --elements=64 --degree=3 --initial-only=true --projection-depth=3 \
  --output-dir=docs/results/3d/navier_stokes/pullin_air_helium_implosion_mpi/initial_corrected_local_k64_depth3
```

也可以放到超算，后处理命令相同：

```bash
yhrun -n 512 ./build_mpi/dgsem3d_pullin_air_helium_implosion_mpi \
  --elements=64 --degree=3 --initial-only=true --projection-depth=3 \
  --output-dir=RESULT/pullin_initial_corrected
python scripts/3d/navier_stokes/plot_3d_pullin_initial_audit.py RESULT/pullin_initial_corrected
python scripts/3d/navier_stokes/render_3d_pullin_initial_sphere.py RESULT/pullin_initial_corrected
```

第一个作图脚本检查同一子午线的半径/误差及f谱功率。第二个输出三者同尺度绿球：给定球面、求解器原始角向轮廓、共享节点连续显示。原始轮廓仅连接CSV的角向点；连续显示按LGL权重合并偏密度，再分片线性提面，会改变局部几何；两者都须与给定几何区分，不能用显示平滑掩盖离散误差。旧数据自动标记旧轮廓口径。

建议先固定所有物理参数，对比projection-depth=3与4及两档网格的初始质量、半径均值/RMS、逐方向几何误差。修正归一化后扰动增大，但64^3仍不保证解析l0=40和薄层，初始几何误差需要单独判断后再启动完整演化。

## 已完成的实现检查

新增的三个CTest分别覆盖：

1. 保留Chisnell的三个gamma、匹配与函数表检查；新增Ponchaut路径的精确RH、轨迹导数、热力学/熵界限、球对称Euler残量、MPI序列化；独立改变2048→4096准备区间、弱启动1.005→1.01、512/128→1024/256径向/时间存储，比较背景剖面。tau_w/tau差异只报告，不以宽松阈值宣称论文验证通过。另检查共同p/T、论文独立方差1/4、旧新幅值sqrt(4pi)关系、有界节点拟合的单元积分及张量积多项式再现。
2. 4-rank分布式NS算子对串行算子、一次极短NS步、配套开放通量收支、精确二次球面轮廓提取及超出诊断球的无效标记。
3. 在空工作目录下独立执行4^3、N=2、l0=40的新Ponchaut NS / 旧Chisnell inviscid smoke：NS到0.00000001 s，含初始/中间/最终CSV及4份VTU/PVTU；验证initial-only只导出初场和审计；拒绝旧reference参数和超出背景覆盖的终止时间。

默认背景在上述测试采样点的结果（只描述本次检查范围）：

| 检查 | 结果 |
|---|---|
| 精确RH相对残量最大值 | 9.73e-16 |
| 球对称Euler无量纲方程残量最大值 | 7.32e-4；残量分别用rho*a/r、a²/r、p*a/r归一化 |
| 背景准备区间2048→4096的最大相对变化 | 8.33e-6 |
| 弱启动Mach 1.005→1.01的最大相对变化 | 1.79e-3 |
| 径向/时间存储512/128→1024/256的最大相对变化 | 9.62e-8 |

后面三项比较指定时刻和半径的rho、径向速度、压力及激波半径，不是完整三维计算误差，也不覆盖所有可能的参数。

```bash
cmake --build build_mpi --target dgsem3d_pullin_air_helium_implosion_mpi \
  dgsem_test_pullin_air_helium_implosion_3d dgsem_test_pullin_air_helium_implosion_mpi_3d -j 4
ctest --test-dir build_mpi -R '^dgsem_test_pullin_air_helium_implosion' --output-on-failure
```

这验证实现和小规模MPI耦合，没有运行完整生产算例。新背景的论文常数对照差别及旧背景的低温/熵限制均在前文和启动输出中列出；旧Chisnell路径继续保留至新背景完成进一步验证。
