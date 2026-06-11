#include "dgsem/utils/mpi_environment.hpp"
#include "dgsem/utils/mpi_logger.hpp"

#include <cmath>
#include <stdexcept>

namespace {

void requireNear(double actual, double expected, double tolerance,
                 const char* message) {
  if (std::abs(actual - expected) > tolerance) {
    throw std::runtime_error(message);
  }
}

}  // namespace

int main(int argc, char** argv) {
  dgsem::MPIEnvironment mpi(argc, argv);

  if (!dgsem::MPIEnvironment::initialized()) {
    throw std::runtime_error("MPIEnvironment did not initialize MPI.");
  }
  if (mpi.size() <= 0 || mpi.rank() < 0 || mpi.rank() >= mpi.size()) {
    throw std::runtime_error("MPIEnvironment produced an invalid rank/size.");
  }

  const double localValue = static_cast<double>(mpi.rank() + 1);
  const double expectedSum =
      0.5 * static_cast<double>(mpi.size()) *
      static_cast<double>(mpi.size() + 1);

  requireNear(dgsem::mpiAllReduceSum(localValue, mpi.communicator()),
              expectedSum, 1.0e-12, "MPI all-reduce sum mismatch.");
  requireNear(dgsem::mpiAllReduceMax(localValue, mpi.communicator()),
              static_cast<double>(mpi.size()), 1.0e-12,
              "MPI all-reduce max mismatch.");
  requireNear(dgsem::mpiAllReduceMin(localValue, mpi.communicator()), 1.0,
              1.0e-12, "MPI all-reduce min mismatch.");

  if (mpi.isRoot()) {
    dgsem::RankAwareLogger logger(mpi);
    logger.root() << "MPI environment smoke test passed with " << mpi.size()
                  << " ranks.\n";
  }

  return 0;
}
