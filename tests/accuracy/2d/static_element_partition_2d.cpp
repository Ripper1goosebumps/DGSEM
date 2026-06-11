#include "dgsem/core/2d/static_element_partition_2d.hpp"
#include "dgsem/utils/mpi_environment.hpp"

#include <stdexcept>

namespace {

void require(bool condition, const char* message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

void checkPartitionShape(int numGlobalElements, int size) {
  int previousEnd = 0;
  int totalLocalElements = 0;
  for (int rank = 0; rank < size; ++rank) {
    const dgsem::StaticElementPartition2D partition(numGlobalElements, rank,
                                                    size);
    require(partition.localBegin() == previousEnd,
            "StaticElementPartition2D ranges must be contiguous.");
    require(partition.localEnd() >= partition.localBegin(),
            "StaticElementPartition2D range must be nonnegative.");
    require(partition.localNumElements() == partition.localEnd() -
                                                partition.localBegin(),
            "StaticElementPartition2D local count mismatch.");
    previousEnd = partition.localEnd();
    totalLocalElements += partition.localNumElements();

    for (int localElement = 0; localElement < partition.localNumElements();
         ++localElement) {
      const int globalElement = partition.globalElement(localElement);
      require(partition.localIndex(globalElement) == localElement,
              "StaticElementPartition2D local/global inverse mismatch.");
      require(partition.ownerOf(globalElement) == rank,
              "StaticElementPartition2D owner mismatch.");
    }
  }

  require(previousEnd == numGlobalElements,
          "StaticElementPartition2D final range end mismatch.");
  require(totalLocalElements == numGlobalElements,
          "StaticElementPartition2D total element count mismatch.");
}

void checkInvalidInputs() {
  bool caught = false;
  try {
    const dgsem::StaticElementPartition2D partition(-1, 0, 1);
    (void)partition;
  } catch (const std::invalid_argument&) {
    caught = true;
  }
  require(caught, "StaticElementPartition2D should reject negative counts.");

  caught = false;
  try {
    const dgsem::StaticElementPartition2D partition(1, 1, 1);
    (void)partition;
  } catch (const std::invalid_argument&) {
    caught = true;
  }
  require(caught, "StaticElementPartition2D should reject invalid ranks.");
}

}  // namespace

int main(int argc, char** argv) {
  dgsem::MPIEnvironment mpi(argc, argv);

  checkPartitionShape(0, mpi.size());
  checkPartitionShape(1, mpi.size());
  checkPartitionShape(7, mpi.size());
  checkPartitionShape(17, mpi.size());
  checkInvalidInputs();

  const dgsem::StaticElementPartition2D partition(17, mpi.rank(), mpi.size());
  const int localCount = partition.localNumElements();
  const double globalCount =
      dgsem::mpiAllReduceSum(static_cast<double>(localCount),
                             mpi.communicator());
  require(static_cast<int>(globalCount) == partition.numGlobalElements(),
          "StaticElementPartition2D MPI local counts do not sum globally.");

  return 0;
}
