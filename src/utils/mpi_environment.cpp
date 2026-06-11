#include "dgsem/utils/mpi_environment.hpp"

#include <stdexcept>
#include <string>

namespace dgsem {

#if DGSEM_USE_MPI
namespace {

void checkMpiError(int errorCode, const char* context) {
  if (errorCode == MPI_SUCCESS) {
    return;
  }
  throw std::runtime_error(std::string(context) + " failed.");
}

double allReduceDouble(double localValue, MPI_Op operation,
                       MPI_Comm communicator, const char* context) {
  double globalValue = 0.0;
  checkMpiError(MPI_Allreduce(&localValue, &globalValue, 1, MPI_DOUBLE,
                              operation, communicator),
                context);
  return globalValue;
}

}  // namespace

MPIEnvironment::MPIEnvironment(int& argc, char**& argv,
                               MPI_Comm communicator)
    : communicator_(communicator) {
  int alreadyFinalized = 0;
  checkMpiError(MPI_Finalized(&alreadyFinalized), "MPI_Finalized");
  if (alreadyFinalized != 0) {
    throw std::runtime_error(
        "MPIEnvironment cannot be constructed after MPI_Finalize.");
  }

  int alreadyInitialized = 0;
  checkMpiError(MPI_Initialized(&alreadyInitialized), "MPI_Initialized");
  if (alreadyInitialized == 0) {
    checkMpiError(MPI_Init(&argc, &argv), "MPI_Init");
    ownsMpi_ = true;
  }

  checkMpiError(MPI_Comm_rank(communicator_, &rank_), "MPI_Comm_rank");
  checkMpiError(MPI_Comm_size(communicator_, &size_), "MPI_Comm_size");
}

MPIEnvironment::~MPIEnvironment() noexcept {
  if (!ownsMpi_) {
    return;
  }

  int alreadyFinalized = 0;
  if (MPI_Finalized(&alreadyFinalized) != MPI_SUCCESS ||
      alreadyFinalized != 0) {
    return;
  }

  MPI_Finalize();
}

bool MPIEnvironment::initialized() noexcept {
  int initializedFlag = 0;
  return MPI_Initialized(&initializedFlag) == MPI_SUCCESS &&
         initializedFlag != 0;
}

bool MPIEnvironment::finalized() noexcept {
  int finalizedFlag = 0;
  return MPI_Finalized(&finalizedFlag) == MPI_SUCCESS && finalizedFlag != 0;
}

double mpiAllReduceSum(double localValue, MPI_Comm communicator) {
  return allReduceDouble(localValue, MPI_SUM, communicator, "MPI_Allreduce sum");
}

double mpiAllReduceMax(double localValue, MPI_Comm communicator) {
  return allReduceDouble(localValue, MPI_MAX, communicator, "MPI_Allreduce max");
}

double mpiAllReduceMin(double localValue, MPI_Comm communicator) {
  return allReduceDouble(localValue, MPI_MIN, communicator, "MPI_Allreduce min");
}

#else

MPIEnvironment::MPIEnvironment(int&, char**&, MPI_Comm communicator)
    : communicator_(communicator) {}

MPIEnvironment::~MPIEnvironment() noexcept = default;

bool MPIEnvironment::initialized() noexcept { return false; }

bool MPIEnvironment::finalized() noexcept { return false; }

double mpiAllReduceSum(double localValue, MPI_Comm) { return localValue; }

double mpiAllReduceMax(double localValue, MPI_Comm) { return localValue; }

double mpiAllReduceMin(double localValue, MPI_Comm) { return localValue; }

#endif

}  // namespace dgsem
