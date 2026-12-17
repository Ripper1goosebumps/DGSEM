# Wu 外侧拉伸笛卡尔网格与远端开放边界

本批独立实现外层：主体均匀根网格、向外递增的长方体根单元、真实最外盒面上的特征/Riemann 开放边界与配套 BR1。继续求解笛卡尔七变量压力平衡方程，没有球坐标几何源项，也没有新增阻尼项。

依据用户提供的通讯作者说明：原程序主体 256³，外加 44 层，合计 300³；L_sp=1.8 m 自 R_ext 起，采用拉伸网格与 Riemann 边界，没有显式 sponge 阻尼。邮件未恢复原三维节点分布、精确 Riemann 算法及拉伸率。本实现明确采用**三轴独立延伸的盒形网格**，不能等同于严格径向球壳或宣称逐点复现原程序。

## 算例入口与默认值

已有 `dgsem3d_wu_air_sf6_implosion_octant_amr_mpi` 新增：

| 参数 | 含义 |
|---|---|
| `--outer-layer=legacy` | 保持此前默认：[0,.2]³、原阻尼参数；不改变已有运行命令 |
| `--outer-layer=stretched` | 新外层；未显式给定 domain-length 时，主体取 [0,.157]³ |
| `--domain-length=...` | 主体每个方向长度，既有 base-elements 仅指主体根单元数 |
| `--buffer-length=1.8` | 各外侧轴向附加长度，默认外盒 [0,1.957]³ |
| `--buffer-elements=12` | 每个方向附加的 DG 根单元层数；是工程起点，不等于论文的 44 层差分网格 |

拉伸模式自动关闭 damping，显式同时指定 `--sponge=true` 会拒绝。原三个内侧镜面及远场高压空气参考态不变；三个特征远场与 BR1 注册到**最外盒面**，主体/缓冲连接面是普通内部面，不重复施加边界条件。

设主体长度 L、根单元数 K，首层缓冲宽度 h=L/K，后续宽度 h*q^j，j=0,...,B-1。根据 `sum(h*q^j)=buffer-length` 用括区间二分求 q>=1，首层与主体根单元匹配，末端精确到指定长度。要求 buffer-length>=B*h；B=1 时长度必须等于 h。不同轴可因主体根单元数不同而得到不同 q。AMR 继续对每个仿射根单元八分，实际细单元宽度受其 level 影响，不能把根单元连接连续理解成所有叶单元尺寸相同。

基础接口：`CartesianHexMeshGenerator3D::buildTopology(xEdges,yEdges,zEdges,numFaceNodes)` 接受严格递增的轴向**单元边缘**，不是 LGL 点；`geometricBufferAxis3D` 生成主体和外层边缘。以已有 UnstructuredHexMesh3D 保存这些仿射根单元，继续复用当前八叉树、mortar、MPI、BR1、守恒转移和输出。旧的均匀 buildTopology 接口和 CartesianHexMesh3D 未改变。

新模式没有强制整个缓冲区细化到最高层级，正常的指标及 2:1 平衡仍然生效。所有实际根单元计入初始叶数预算；uniform 路径按主体加外层的总根单元数检查全域细化成本。当前根网格几何仍被各进程持有，不能将 256³ 作为根单元数，或机械地把 44 层差分点变成 44 层 DG 根单元。

仅隔离测试新外层时，关闭中心赋值：

```bash
cmake --build build_mpi --target dgsem3d_wu_air_sf6_implosion_octant_amr_mpi dgsem3d_wu_stretched_buffer_mpi -j4

mpiexec -n 3 build_mpi/dgsem3d_wu_air_sf6_implosion_octant_amr_mpi \
  --outer-layer=stretched --buffer-elements=2 --buffer-length=0.4 \
  --center-assignment=none --base-elements=2,2,2 --levels=1 --degree=2 \
  --problem=uniform --projection-depth=0 --t-end=0.000000008 --snapshots= \
  --output-dir=results/wu_outer_smoke
```

上述仅为本机小网格 smoke。实际粗网格计算可先用默认主体 base=8³、levels=3、N=3，再比较 buffer-elements=12/16/24 与外层长度，不依据单次小波测试认定生产拉伸率已经足够。

## 独立 MPI 传播验证

新增 `dgsem3d_wu_stretched_buffer_mpi`，中心赋值、显式阻尼恒为关闭。只沿选定 x/y/z 方向延伸缓冲网格，横向设置镜面对称边界，构成嵌入三维算子的准一维传播问题；选定方向的最外侧使用配套开放边界。

| 参数 | 默认/含义 |
|---|---|
| problem | pulse；可选 uniform、compression |
| degree/main-elements/transverse-elements | 3 / 16 / 每横向 2 |
| main-length/buffer-length/buffer-elements | .157 m / 1.8 m / 12；buffer-elements=0 且 buffer-length=0 可将边界移回主体末端 |
| direction | x，可选 y/z |
| outlet | farfield；可选 pressure 作为固定静压出口对照，回流仍配套参考态 |
| transport | inviscid；可选 chapman-enskog |
| amplitude | 相对压力幅值 pulse=1e-4、compression=.1；两者使用同一类紧支集压缩声包，较大幅值不保证在所有终止时刻已形成激波 |
| cfl/cfl-parabolic | .12/.1，SSPRK3、现有正性与 typed retry |
| t-end | -1 自动：按背景声速估计声包越过最外面所需时间的 1.3 倍；非负值覆盖 |
| log-interval/vtk | 100 个接受步 / false，VTK 可选最终快照 |

背景为与 Wu 驱动态一致的纯空气，复用七变量方程和输运；没有气泡和材料界面。初始声包中心 .35L、半宽 .15L，形状 cos^4(pi*s/2)，|s|<1，外侧为零。按等熵简单波关系同时设置 rho、p、u，theta 保持背景值。均匀模式扰动为零；独立非平衡 theta 的混合物、非零输运与非共形面另由专项测试覆盖。

运行示例（完整传播留给超算；不附调度脚本）：

```bash
yhrun -n 16 ./build_mpi/dgsem3d_wu_stretched_buffer_mpi \
  --problem=pulse --main-elements=32 --transverse-elements=2 \
  --buffer-elements=24 --buffer-length=1.8 --direction=x --vtk=true \
  --output-dir=docs/results/3d/navier_stokes/wu_stretched_buffer_mpi/pulse_x
```

三个方向分别运行。若对照边界种类，保持网格/初值/输运/时间相同，只更改 outlet；若对照缓冲距离，则同样保持主体网格与波形不变，并为网格变化单独命名结果。局部测试使用每个方向不足十余个单元的微型传播问题，不运行默认三维内爆或默认验证规模。

## 日志与作图

独立验证日志以已有三维算例为基础：配置、N、MPI ranks、总单元数/自由度、主体/外层数、长度、实际增长率、边界位置及背景 rho/p/T/theta/声速；进度含普通十进制 time、步数、rho/p/T 范围、主体入射幅度、出主体后的入射峰值、能量收支和耗时。CSV 还包含 A+、全域 A-、dt、拒绝步及完整六变量累计收支。没有误差阶或自动物理 PASS/FAIL，因为这里不是精确解精度测试。

声学诊断 `A±=abs((p-p0) ± Z0*u_n)/(2*p0*amplitude)`，Z0=rho0*a_theta0。每个接受步更新峰值，不依赖日志间隔。`incoming_main_after_exit_peak` 从背景声速估计的主体出域时刻开始监测，不等于精确波前跟踪。它包含初始简单波的有限幅值效应、离散/拉伸/边界误差和 NS 耗散，**不是纯边界反射系数**。uniform_error 仅对 uniform 有意义，其他模式写 NaN。

| 文件 | 内容 |
|---|---|
| parameters.txt | 完整配置与上述指标解释 |
| buffer_grid_axes.csv | 三轴实际边缘坐标、前一层宽度、缓冲标记 |
| buffer_history.csv | 时间过程、声学分解与累计收支 |
| buffer_final_profile.csv | 各法向单元每个 LGL 点的坐标、缓冲标记、横向求积平均的 rho/p/T/u/Y/theta/closure；保留 DG 两侧重复坐标与不同迹 |
| buffer_final.pvtu、rank VTU | 可选最终节点场和根/层级/进程元数据 |

作图优先：x-dp 与 x-u 剖面叠加连接位置；主体内 A-(t) 与估计出域时刻；各缓冲层宽度/相邻比；不同层数、外层长度或出口的同条件比较；六变量边界收支与 p/T 范围。压缩波应同时看波形展宽、波位置和正性，不能仅用声学小扰动公式判断是否正确。

Wu 主算例新增 root_axis_coordinates.csv、outer_buffer_mask，以及 history/log 中 buffer_leaf_elements、buffer_Y_SF6_max、buffer_pressure_relative_max。旧的 center_assignment_audit.csv 保留，可用于后续中心与外层组合检查；关闭中心的独立传播入口不做中心赋值审计。

## 验证边界

专项检查包括：44 层轴向坐标闭合（不创建 300³ DG 网格）、首层匹配、非法坐标拒绝；非均匀根网格正 Jacobian；真实粗细面上非零物理输运、独立 theta 的均匀保持与收支；三方向声包实际穿越连接；静压出口反射正对照；有限幅值压缩波；MPI 空进程与节点输出。三维内爆的完整中心汇聚、再冲击，以及生产网格下缓冲区对界面演化的影响仍需超算验证。

本批 Release MPI 八项、无 MPI Release 四项、UBSan MPI 八项，以及旧均匀/非结构六面体两项回归，共 22 项通过。本机微型传播回归取 N=2、主体法向 8 个单元、3 个缓冲单元、长度 1/1.5、幅值 1e-4：x/y/z 三方向的主体出域后 A- 峰均约 1.69e-6；推进至实际远端出域窗口后，全程 A- 峰约 3.13e-5、剩余 A+ 最大值约 .0122。静压短域出口正对照 A- 峰约 .660，用于确认探测器能识别返回波，不能当作同网格单因素反射率比较。上述数字均相对于标称声包幅值，不是绝对压力误差，也不代表强激波或生产缓冲层已验证。

另核对十组独立验证输出及两组隔离的 Wu 均匀流输出，确认坐标/剖面/时间格式、状态为正、零阻尼源项和首层缓冲计数；所比较的串行/三进程最终剖面在 CSV 精度下一致。

## 拉伸分布与组合对照

可用 `--buffer-distribution=geometric|linear` 分别选择几何递增或线性递增的单元宽度。两者固定首层宽度、总长和层数；linear 不是线性等距节点。内爆中的中心开关、两档主体分辨率和两种外层分布组合，以及带扰动粗网格的完整运行命令见 [组合对照指南](3d_wu_implosion_combined_comparison_mpi.md)。
