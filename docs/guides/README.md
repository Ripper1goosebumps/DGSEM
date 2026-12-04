# 学习文档索引

这里存放推导、代码讲解和项目结构说明，不放数值算例输出。

后续算例与求解器开发使用笛卡尔网格及笛卡尔坐标形式的控制方程。引入圆柱或球坐标约化求解器前，需要用户另行明确要求。

- [三维原生 AMR 第一批：网格与守恒转移](3d_amr_first_batch.md)：原生八叉树、2:1 平衡、四细面连接、局部几何、L2 转移、MPI 本地存储契约与网格 VTU 示例。
- [三维原生 AMR 第二批：双曲空间算子](3d_amr_second_batch.md)：标量/Euler 非共形 mortar 通量、现有体积积分复用、面迹保护、固定网格 RK4、过积分精度与 CSV/VTU smoke。
- [三维原生 AMR 第三批：压力平衡、正性与 DG/FV](3d_amr_third_batch.md)：独立 theta 的双侧 mortar、统一混合权重、阶段与转移正性、SSPRK3 重试及串行接触/弱激波验证。
- [三维原生 AMR 第四批：BR1 与 NS 耦合](3d_amr_fourth_batch.md)：梯度/黏性通量四细面投影、真实壁面与开放边界、单/多组分输运、组合时间步及 NS 验证入口。
- [三维原生 AMR 第五批：实际 MPI 与负载迁移](3d_amr_fifth_batch.md)：面迹/BR1 两阶段通信、空进程、带权 Morton 分区、精确节点迁移、同步重试和分进程 VTU/PVTU 验证。
- [三维原生 AMR 第六批：运行时网格适应](3d_amr_sixth_batch.md)：分布式细化/粗化、2∶1 闭包、PE 守恒正性转移、迟滞与延迟控制器、事务重建和动态 MPI 验证。
- [三维动态 AMR 光滑精度验证 MPI](3d_amr_smooth_convergence_mpi.md)：规则/固定非共形/动态网格三路径、四种光滑问题、物理时刻适应、逐变量误差及时间步对照。
- [三维材料界面与激波穿越粗细面 MPI](3d_amr_crossing_mpi.md)：精确材料接触/有限强度激波、规则/固定/动态网格、双向穿越、转移前后诊断、开放边界收支与剖面/VTK。
- [激波–气泡组合 AMR 指标与初始加密 MPI](3d_shock_bubble_amr_initial_mpi.md)：材料/压力/压缩/涡量/HG、MPI 面缓冲、几何防漏标、反复细化和初场重采样，支持平面与 Pullin 初场审查。
- [平面激波–球形氦气泡动态 AMR MPI](3d_planar_shock_bubble_amr_mpi.md)：无黏/NS 演化、初始与运行时局部加密、迁移/BR1 重建、阶段边界收支、节点 VTU/PVTU/PVD、稳定叶 ID 和剖面/切片。
- [Pullin 空气–氦气内爆动态 AMR MPI](3d_pullin_air_helium_implosion_amr_mpi.md)：完整时间背景、扰动界面有界初值拟合、动态迁移/BR1、真实 DG 界面射线和球谐谱、径向波系与阶段边界收支、节点解场输出。
- [Wu 空气–SF₆ 八分之一内爆 AMR MPI](3d_wu_air_sf6_implosion_octant_amr_mpi.md)：独立静止高压驱动初场、k=32 扰动、三面 NS 对称与特征远场、三次海绵及源项收支，动态/固定/均匀网格和初中末节点快照。

- [二维笛卡尔内爆激波–扰动氦气泡 MPI](2d_imploding_shock_bubble_mpi.md)：独立固定网格空气–氦气圆形内爆、8模扰动、压力平衡 NS/Euler、DG/FV+BR1、界面模态和相位诊断、CSV/VTK、绘图及本机 smoke test。

- `3d_pressure_equilibrium_multicomponent_model.md`: 三维压力平衡双组分 Euler/NS 模型约定，七变量热力学、独立 theta、曾卫刚论文第二章依据及后续输运顺序。
- `3d_pressure_equilibrium_contact_mpi.md`: 压力平衡三维空间离散、HLLC/Rusanov、theta 体积/面涨落、HG/正性/RK/MPI，以及平面/球面/平滑材料接触算例、参数与日志。
- `3d_pressure_equilibrium_navier_stokes_mpi.md`: 三维压力平衡多组分 NS 的应力/导热/组分扩散/扩散焓、实际密度 BR1 状态、共用物性、MPI/RK/正性、制造解/精确扩散/均匀流验证及日志。
- `3d_air_helium_mixing_layer_mpi.md`: 无源空气–氦气变物性双混合层、x/y/z/倾斜方向、独立一维 FD4/RK4 粗细数值参考、MPI 剖面/误差/收支与可选 VTU/PVTU。
- `3d_air_helium_shock_interface_mpi.md`: 独立三维空气–氦气激波/材料层 NS MPI，混合物 RH 初值、完整 HG/BR1 耦合、开放收支与初末剖面/PVTU，支持纯组分均值修复。
- [三维平面激波–球形氦气泡 MPI](3d_planar_shock_bubble_mpi.md)：JFM 2008 Air/He、Mach 1.68，N=3、64×32×32 完整球体，DG/FV、无黏/NS 切换、论文时刻切片 CSV 和初末 VTU/PVTU。
- `3d_air_helium_isolation_mpi.md`: 静止材料层与匹配 2% 氦混合气单激波的 MPI 隔离检查、NS/Euler 对照、指定时刻剖面、闭合差 RMS 和温度尖峰定位。
- `3d_pressure_equilibrium_mean_repair.md`: 三维二元组分小幅负均值的全局守恒修复、曲线体积权重、MPI 补偿、阈值/失败处理和累计修复量统计。

- `3d_navier_stokes_shock_capturing_mpi.md`: 单组分三维 NS 的 HG DG/FV + 独立 BR1、MPI 邻居平滑、RK 阶段正性与全步缩步重试，独立黏性 Sod/球形爆破/均匀流 MPI 驱动、日志和最终 VTU/PVTU。

- `3d_navier_stokes_wall_mms_mpi.md`: 三维真实无滑移等温／绝热壁面制造解 MPI，解析源项、状态／温度／壁面牵引与热流误差、Cartesian／曲线体网格、日志与精度阶数、CSV/最终 PVTU。

- `3d_navier_stokes_open_boundaries.md`: 三维 NS 特征/总条件/超声速入口、压力/超声速出口与远场，Trixi 梯度/散度配套、回流参考、流出黏性策略，均匀流/开放通道/非周期制造解/声包 MPI 验证及日志。

- `3d_poiseuille_mpi.md`: 三维完整 NS Poiseuille MPI、恒力密度/当前阶段做功源项、四次温度与黏性加热、流量/阻力/热流收支、CSV 和最终 PVTU。

- `3d_couette_mpi.md`: 三维完整 NS Couette MPI、黏性加热、壁面剪切力/机械功/热流、稳态保持与插值阶辨析、剖面 CSV 和最终 PVTU。

- `3d_steady_heat_conduction_mpi.md`: 三维完整 NS 无源稳态导热 MPI、解析密度/温度/热流、稳态保持与插值阶辨析、日志、剖面 CSV 和可选最终 PVTU。

- `3d_navier_stokes_viscous_walls.md`: 三维 NS 无滑移、等温/绝热、切向运动壁面与时空回调，Euler/黏性配套、热流和机械功、曲线与 MPI 小规模验证。

- `3d_navier_stokes_fourth_batch.md`: 三维 NS 第四批：曲线共形六面体 BR1、度量一致性、自由流和热传导 SBP、曲线 MPI 制造解、过积分误差与日志。

- `3d_navier_stokes_third_batch.md`: 三维 NS 第三批：两阶段 BR1 MPI、全局双 CFL、RK 推进与失败同步、独立 MPI 制造解、超算命令及仅本机 smoke test。
- `3d_navier_stokes_second_batch.md`: 三维 NS 第二批：黏性 CFL、RK4／SSPRK3／2N54 串行推进、阶段 hook、制造解与热扩散 smoke test、日志和 CSV。
- `3d_navier_stokes_first_batch.md`: 三维常黏度单组分 NS 第一批（阶段 1–3）：本构模型、串行仿射／Cartesian BR1 梯度与黏性散度、Euler RHS 组合、Trixi 对应及小规模测试。
- `3d_viscous_taylor_green_mpi.md`: 独立三维黏性 NS TGV MPI，Trixi 参考初值、Re1600/Ma0.1、BR1、动能/涡量/物理耗散/压力功诊断、CSV 与可选物理定时 VTU/PVTU，仅本机短时验证。
- `3d_taylor_green_vortex_mpi.md`: Shu 等（JSC 2005）近不可压缩无黏 TGV 三维 DGSEM/MPI 非线性演化、动能/enstrophy 诊断、t=3/5 快照、方法切换与仅本机 smoke test。
- `3d_parallel_wall_blast_mpi.md`: Du 等（CCP 2019，§3.2.2）两平行反射壁面间高压球爆破，独立 DGSEM/MPI、壁面压力与柱坐标诊断、CSV/VTU/PVTU、本机 smoke test 和超算运行命令。
- `3d_sedov_pan_xu_mpi.md`: Pan-Xu（JSC 88:8，2021，§4.4）独立三维 Sedov 单单元爆炸 MPI 算例、与旧热球算例的区别、CFL 启动、日志、径向 CSV 和 VTU/PVTU。
- `3d_spherical_riemann_mpi.md`: Pan–Xu（JSC 88:8，2021）三维球面 Riemann 物理设置、固定网格 DGSEM/MPI、日志、径向 CSV、VTU/PVTU 与运行参数。
- `3d_high_performance_output.md`: 三维无 checkpoint 验证、旧运行参数移除、源码恢复备份，以及 binary VTU/PVTU、可选 zlib、变量筛选、可视化降采样和 CSV。
- `3d_external_unstructured_hexahedra.md`: 三维外部共形非结构六面体格式、高阶 LGL 几何、八种面排列自动推断、质量检查、图分区与 MPI。
- `dgsem1d_guide/`: 一维 DGSEM 算法总体讲解 PDF 与 LaTeX 源文件。
- `orthonormal_legendre1d_class_guide/`: `OrthonormalLegendre1D` 类和正交归一 Legendre 基函数说明。
- `mesh_test_step_by_step_guide/`: 一维网格测试代码逐步说明。
- `subsonic_cylinder_entropy_accuracy.md`: 无粘亚声速圆柱绕流的等熵误差、范数和网格收敛阶测试。
- `kpp_amr_mpi.md`: Doehring 等人 KPP 非凸标量守恒律的 weak/EC-FD/FV 自适应体积项、MPI、AMR、超算提交和绘图说明。
- `rayleigh_taylor_amr_mpi.md`: Doehring 等人 Rayleigh--Taylor 不稳定性的重力源、weak/FD/FV 体积项、MPI、AMR、超算运行与论文/Trixi 参数差异说明。
- `helium_bubble_amr_mpi.md`: Peyvan/Lv--Ihme 氦气泡激波作用的多组分 DGSEM、HG/FV 稳定化、分布式 AMR、MPI、保存时刻与超算运行说明。
- `pressure_equilibrium_navier_stokes_helium_bubble_amr_mpi.md`: 压力平衡多组分 Navier–Stokes 第二阶段控制方程、Chapman–Enskog 变物性、二元组分扩散/扩散焓、BR1、尖锐纯氦初值、正性、AMR/MPI 参数和本机验证说明。
- `naca0012_laminar_re5000_amr_mpi.md`: \(M=0.5,\ Re_c=5000\) 层流 NACA0012 的边界层网格、Navier--Stokes、AMR 与 MPI 运行说明。
- `naca0012_laminar_mach2_re10000_alpha2_amr_mpi.md`: \(M=2,\ Re_c=10000,\ \alpha=2^\circ\) 层流 NACA0012 的超声速边界、边界层网格、SSPRK3-LTS、AMR 与 MPI 运行说明。
- `naca0012_laminar_re5000_fixed_mpi.md`: 同一层流 NACA0012 工况的 192×64（12288 单元）固定生产网格、MPI LU-SGS、Forward Euler/SSPRK3 局部伪时间步、CFL 续接与参考阻力验证说明。
- `project_structure.md`: 当前工程目录结构说明。
- `build_logs/`: LaTeX 编译日志等辅助文件。

- [三维压力平衡多组分 NS 开放边界与 MPI 验证](3d_pressure_equilibrium_open_boundaries.md)
- [球对称多组分 NS 参考与三维球形内爆背景 MPI](3d_spherical_implosion_mpi.md)：完整压力平衡/theta、径向黏性与扩散、预演化映射、DG/FV+BR1、中心汇聚反射及开放收支诊断。
- [同心球形内爆激波–氦气泡 MPI](3d_concentric_shock_bubble_mpi.md)：独立含泡球对称参考、32³粗网格、可开关球谐界面扰动、DG/FV+BR1、界面/波系/He收支/温度峰值诊断。
- [独立 Pullin 空气–氦气内爆 MPI](3d_pullin_air_helium_implosion_mpi.md)：Ponchaut思路的有限强度特征背景（保留可选Chisnell）、立方体、论文式随机球谐abs扰动、质量分数tanh界面、DG/FV+BR1；无旧算例数据/外部一维表依赖，默认32³、N=3、40微秒，含界面谱及MPI快照。
