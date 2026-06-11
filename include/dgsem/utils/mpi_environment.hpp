#pragma once

#include "dgsem/utils/mpi_compat.hpp"

namespace dgsem {

class MPIEnvironment final {
 public:
  MPIEnvironment(int& argc, char**& argv,
                 MPI_Comm communicator = MPI_COMM_WORLD);
  MPIEnvironment(const MPIEnvironment&) = delete;
  MPIEnvironment& operator=(const MPIEnvironment&) = delete;
  ~MPIEnvironment() noexcept;

  MPI_Comm communicator() const noexcept { return communicator_; }
  int rank() const noexcept { return rank_; }
  int size() const noexcept { return size_; }
  bool isRoot(int root = 0) const noexcept { return rank_ == root; }

  static bool initialized() noexcept;
  static bool finalized() noexcept;

 private:
  MPI_Comm communicator_ = MPI_COMM_WORLD;
  int rank_ = 0;
  int size_ = 1;
  bool ownsMpi_ = false;
};

double mpiAllReduceSum(double localValue,
                       MPI_Comm communicator = MPI_COMM_WORLD);
double mpiAllReduceMax(double localValue,
                       MPI_Comm communicator = MPI_COMM_WORLD);
double mpiAllReduceMin(double localValue,
                       MPI_Comm communicator = MPI_COMM_WORLD);

}  // namespace dgsem
