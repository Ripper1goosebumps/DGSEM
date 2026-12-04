#pragma once
#include "dgsem/core/3d/amr/adaptive_leaf_data_3d.hpp"
#include <cstdint>
#include <filesystem>
#include <map>

namespace dgsem {
// Mesh diagnostic writer: one VTK hexahedron per affine leaf, duplicated
// corners, stable IDs/levels/owner/size and optional quadrature cell means.
// This is grid visualization, not high-order solution reconstruction or a
// restart file. It accepts owner-local and empty layouts without gathering.
void writeAdaptiveMeshVtu3D(const std::filesystem::path& path,
                            const AdaptiveLeafGeometry3D& geometry,
                            const OrthonormalLegendre3D& reference,
                            const AdaptiveField3D* field = nullptr,
                            int ownerRank = 0, std::uint64_t revision = 0,
                            double physicalTime = 0.0);
// Select owned stable IDs from a known (owned + ghost) geometry without
// copying high-order geometry or writing ghosts into a rank piece.
void writeOwnedAdaptiveMeshVtu3D(
    const std::filesystem::path&, const AdaptiveLeafGeometry3D&,
    const OrthonormalLegendre3D&, const AdaptiveField3D& owned, int ownerRank,
    std::uint64_t revision, double time,
    const std::map<std::string, Eigen::VectorXd>& cellFields = {});
} // namespace dgsem
