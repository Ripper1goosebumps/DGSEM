# 三维高性能输出与无 checkpoint 验证

当前三维静态六面体求解器保留两条独立输出路径：

- VTU/PVTU：面向 ParaView，可降采样、筛选变量和压缩；
- CSV：面向运行历史、守恒量和诊断量分析。

## 当前验证模式

2026-10-08 起，三维 checkpoint/restart 的接口、实现、构建入口、
算例读写调用和专属测试已暂时移除，以便先单独验证数值求解。
这不是只关闭默认写入：三维算例已经不再接受下面三个参数：

```text
--checkpoint
--checkpoint-interval
--restart
```

旧超算脚本必须从实际执行命令中删除这些参数及其值，否则新程序会明确报告
`Unknown option`。所有运行都从初值和 `t=0` 开始，不能从第 500 步等旧状态续算；
终止时间、CFL、MPI、通量、DG/FV 混合、正性限制和失败重试配置不变。
CSV 每次新建或覆盖，不再进行重启追加，建议每次使用独立输出目录。
VTU/PVTU 不能代替无损重启文件。

将更新后的源码同步到超算后，在超算重新配置并编译程序，
不能继续使用此前已链接 checkpoint 的旧可执行文件，也不要将本机 macOS 二进制直接用于超算：

```bash
cmake -S . -B build_mpi -DCMAKE_BUILD_TYPE=Release -DDGSEM_ENABLE_MPI=ON
cmake --build build_mpi --target dgsem3d_euler_shock_validation_mpi_example dgsem3d_euler_sedov_blast_wave_mpi_example -j 4
```

二维 checkpoint/AMR restart 代码不在本次移除范围内。
已有结果文件和旧 checkpoint 数据未删除。恢复三维功能所需的原始源码、测试、
文档及移除前调用方快照保存在：

```text
research/checkpoint_3d_backup_20261008.olUnBN/checkpoint_sources.tar.gz
```

## VTU/PVTU

核心输出接口保留 ASCII 兼容模式，同时支持 appended raw binary。
大型算例默认使用 binary；zlib 是 CMake 自动探测的可选能力，
没有 zlib 时仍可输出未压缩 binary。

Sedov 和统一激波验证程序支持：

```text
--vtk-format binary|ascii
--vtk-compression none|zlib
--vtk-subcells N
--vtk-fields name1,name2,...
--vtk-interval N
--no-initial-vtk
--no-final-vtk
--no-vtk
```

- `--vtk-subcells 0`：保留每个方向原生 LGL 节点；
- `--vtk-subcells 1`：每个 DG 单元只输出一个线性六面体，适合快速查看大规模结果；
- 正整数 `N`：在每个单元内插值到均匀的 `(N+1)^3` 可视化点；
- `--vtk-fields`：只写需要的原始量，例如 `density,pressure,mach`；
- 初始、间隔和最终快照互相独立；
- `--vtk-interval 0` 只关闭中间快照；
- `--no-vtk` 关闭所有 VTU/PVTU，但保留日志和 CSV。

VTU 保留间断单元自己的点，不在相邻 DG 单元间合并节点。
PVTU 只描述各 rank 的 piece，不承担重启职责。

## 日志和验证

Sedov 和统一激波验证程序保留原有物理诊断、VTK 编码/压缩/降采样设置和快照策略，
不再输出 checkpoint/restart 路径或发布记录。日志中的 time 继续使用普通小数显示。

相关小规模测试检查：旧参数被拒绝、从零开始并到达指定时间、CSV 初始/最终记录、
binary VTU/PVTU 初始/中间/最终快照、变量筛选，以及没有生成 checkpoint 文件。
现有 MPI 面交换、正性、DG/FV、自由流和网格回归继续保留：

```bash
ctest --test-dir build_mpi -R '3d' --output-on-failure
```
