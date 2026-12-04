#include "dgsem/core/3d/static_element_partition_3d.hpp"

#include <algorithm>
#include <array>
#include <stdexcept>
#include <vector>

namespace {

void require(bool condition, const char* message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

void testLegacyContiguousPartition() {
  constexpr int numElements = 17;
  constexpr int size = 4;
  std::vector<int> visits(numElements, 0);
  for (int rank = 0; rank < size; ++rank) {
    const dgsem::StaticElementPartition3D partition(
        numElements, rank, size);
    require(!partition.isCartesianBlock(),
            "Legacy 3D partition should remain contiguous.");
    require(partition.localEnd() - partition.localBegin() ==
                partition.localNumElements(),
            "Legacy contiguous bounds are inconsistent.");
    for (int local = 0; local < partition.localNumElements(); ++local) {
      const int global = partition.globalElement(local);
      require(partition.localIndex(global) == local &&
                  partition.ownerOf(global) == rank,
              "Legacy partition mapping is not invertible.");
      ++visits[global];
    }
  }
  for (int count : visits) {
    require(count == 1, "Legacy partition does not cover each element once.");
  }
}

void testCartesianBlockPartition() {
  constexpr int nx = 8;
  constexpr int ny = 8;
  constexpr int nz = 8;
  constexpr int size = 8;
  constexpr int numElements = nx * ny * nz;
  std::vector<int> visits(numElements, 0);

  for (int rank = 0; rank < size; ++rank) {
    const dgsem::StaticElementPartition3D partition(
        nx, ny, nz, rank, size);
    require(partition.isCartesianBlock(),
            "Cartesian constructor did not select block ownership.");
    require(partition.globalElementShape() == std::array<int, 3>{{nx, ny, nz}},
            "Cartesian global element shape is incorrect.");
    require(partition.processGrid() == std::array<int, 3>{{2, 2, 2}},
            "Cubic eight-rank mesh should use a 2x2x2 process grid.");
    require(partition.localElementShape() == std::array<int, 3>{{4, 4, 4}},
            "Cubic block partition has an incorrect local shape.");
    require(static_cast<int>(partition.globalElements().size()) ==
                partition.localNumElements(),
            "Cartesian global-id list has an incorrect size.");

    for (int local = 0; local < partition.localNumElements(); ++local) {
      const int global = partition.globalElement(local);
      require(partition.globalElements()[local] == global,
              "Cartesian global-id ordering is inconsistent.");
      require(partition.ownsGlobalElement(global) &&
                  partition.localIndex(global) == local &&
                  partition.ownerOf(global) == rank,
              "Cartesian partition mapping is not invertible.");
      ++visits[global];
    }
  }

  for (int count : visits) {
    require(count == 1,
            "Cartesian block partition does not cover each element once.");
  }

  const dgsem::StaticElementPartition3D first(nx, ny, nz, 0, size);
  require(first.localEnd() - first.localBegin() > first.localNumElements(),
          "Cartesian regression did not exercise non-contiguous global ids.");
}

void testUnevenCartesianBlockPartition() {
  constexpr int nx = 7;
  constexpr int ny = 5;
  constexpr int nz = 3;
  constexpr int size = 6;
  constexpr int numElements = nx * ny * nz;
  std::vector<int> visits(numElements, 0);
  int minimumCount = numElements;
  int maximumCount = 0;

  for (int rank = 0; rank < size; ++rank) {
    const dgsem::StaticElementPartition3D partition(
        nx, ny, nz, rank, size);
    const auto grid = partition.processGrid();
    require(grid[0] * grid[1] * grid[2] == size,
            "Uneven process-grid product is incorrect.");
    require(partition.processCoordinates()[0] >= 0 &&
                partition.processCoordinates()[0] < grid[0] &&
                partition.processCoordinates()[1] >= 0 &&
                partition.processCoordinates()[1] < grid[1] &&
                partition.processCoordinates()[2] >= 0 &&
                partition.processCoordinates()[2] < grid[2],
            "Process coordinate is outside its process grid.");
    minimumCount = std::min(minimumCount, partition.localNumElements());
    maximumCount = std::max(maximumCount, partition.localNumElements());
    for (int global : partition.globalElements()) {
      require(partition.ownerOf(global) == rank,
              "Uneven Cartesian owner lookup is incorrect.");
      ++visits[global];
    }
  }
  require(minimumCount > 0 && maximumCount >= minimumCount,
          "Uneven Cartesian partition unexpectedly created an empty rank.");
  for (int count : visits) {
    require(count == 1,
            "Uneven Cartesian partition does not cover each element once.");
  }
}

int countRemoteFaceTraces(
    int nx, int ny, int nz,
    const std::vector<dgsem::StaticElementPartition3D>& partitions) {
  int count = 0;
  const auto owner = [&](int i, int j, int k) {
    const int global = i + nx * (j + ny * k);
    return partitions.front().ownerOf(global);
  };
  for (int k = 0; k < nz; ++k) {
    for (int j = 0; j < ny; ++j) {
      for (int i = 0; i < nx; ++i) {
        const int rank = owner(i, j, k);
        if (i + 1 < nx && rank != owner(i + 1, j, k)) {
          count += 2;
        }
        if (j + 1 < ny && rank != owner(i, j + 1, k)) {
          count += 2;
        }
        if (k + 1 < nz && rank != owner(i, j, k + 1)) {
          count += 2;
        }
      }
    }
  }
  return count;
}

void testBlockPartitionReducesCommunicationSurface() {
  constexpr int nx = 16;
  constexpr int ny = 16;
  constexpr int nz = 16;
  constexpr int size = 8;
  std::vector<dgsem::StaticElementPartition3D> contiguous;
  std::vector<dgsem::StaticElementPartition3D> blocks;
  contiguous.reserve(size);
  blocks.reserve(size);
  for (int rank = 0; rank < size; ++rank) {
    contiguous.emplace_back(nx * ny * nz, rank, size);
    blocks.emplace_back(nx, ny, nz, rank, size);
  }
  const int contiguousTraces =
      countRemoteFaceTraces(nx, ny, nz, contiguous);
  const int blockTraces = countRemoteFaceTraces(nx, ny, nz, blocks);
  require(blockTraces < contiguousTraces,
          "3D block decomposition did not reduce remote face traces for "
          "the cubic regression mesh.");
}

}  // namespace

int main() {
  testLegacyContiguousPartition();
  testCartesianBlockPartition();
  testUnevenCartesianBlockPartition();
  testBlockPartitionReducesCommunicationSurface();
  return 0;
}
