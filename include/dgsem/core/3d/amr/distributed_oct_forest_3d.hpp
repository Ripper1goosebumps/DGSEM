#pragma once
#include "dgsem/core/3d/amr/distributed_adaptive_mesh_storage_3d.hpp"
#include "dgsem/core/3d/amr/oct_forest_connectivity_3d.hpp"
#include "dgsem/utils/mpi_compat.hpp"

namespace dgsem {
// Only O(P) interval metadata is gathered. No global leaf/solution directory.
MortonPartition3D
distributedMortonPartition3D(std::size_t roots,
                             const std::vector<CellId3D>& owned,
                             MPI_Comm = MPI_COMM_WORLD);
std::vector<CellId3D> uniformDistributedLeaves3D(std::size_t roots, int level,
                                                 MPI_Comm = MPI_COMM_WORLD);
DistributedLocalLeafForest3D
discoverDistributedOctForest3D(const MeshTopology3D& roots,
                               const std::vector<CellId3D>& owned,
                               MPI_Comm = MPI_COMM_WORLD);
MortonPartition3D
weightedMortonPartition3D(const AdaptiveLeafLayout3D& owned,
                          const std::vector<std::uint64_t>& weights,
                          MPI_Comm = MPI_COMM_WORLD);
struct AdaptiveMigrationStatistics3D {
  std::uint64_t sentCells = 0, receivedCells = 0;
};
// Repartition an unchanged leaf set. Stable IDs and all nodal variables,
// including independent theta, are copied exactly. Old state is transactional.
AdaptiveField3D
migrateAdaptiveField3D(const AdaptiveField3D& owned,
                       const MortonPartition3D& target,
                       MPI_Comm = MPI_COMM_WORLD,
                       AdaptiveMigrationStatistics3D* statistics = nullptr,
                       std::size_t chunkEntries = 1u << 20);
} // namespace dgsem
