# 学习文档索引

这里存放推导、代码讲解和项目结构说明，不放数值算例输出。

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
