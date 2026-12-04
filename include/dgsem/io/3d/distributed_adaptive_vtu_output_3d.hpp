#pragma once
#include "dgsem/operators/3d/distributed_adaptive_spatial_operator_3d.hpp"
#include <filesystem>
#include <map>
#include "dgsem/io/3d/mpi_vtu_output_3d.hpp"
namespace dgsem {
// Collective, rank-local owned VTU pieces; rank zero publishes PVTU only
// after every piece succeeds. No global solution gathering or checkpoint.
void writeDistributedAdaptiveVtu3D(
    const std::filesystem::path& pvtu,
    const DistributedAdaptiveDGSpatialOperator3D&, const AdaptiveField3D&,
    double time, std::uint64_t revision = 0,
    const std::map<std::string, Eigen::VectorXd>& cellFields = {});

// Discontinuous nodal solution output on OWNED adaptive leaves. Native LGL
// nodes by default; the fixed-grid binary/zlib backend is shared. Stable
// root/path/level metadata is repeated on each visualization subcell.
void writeDistributedAdaptiveSolutionVtu3D(
    const std::filesystem::path& pvtu,
    const DistributedAdaptiveDGSpatialOperator3D&,
    const AdaptiveField3D& fields, const std::vector<std::string>& names,
    double time, std::uint64_t revision,
    const VtuOutputOptions3D& options = {});
} // namespace dgsem
