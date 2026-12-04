#include "dgsem/core/3d/amr/adaptive_mpi_communication_3d.hpp"
#include <array>
#include <stdexcept>

namespace dgsem::amr_mpi3d {
void check(int error, const char* operation) {
#if DGSEM_USE_MPI
  if (error != MPI_SUCCESS) {
    std::array<char, MPI_MAX_ERROR_STRING> message{};
    int n = 0;
    MPI_Error_string(error, message.data(), &n);
    throw std::runtime_error(std::string(operation) + ": " +
                             std::string(message.data(), n));
  }
#else
  (void)error;
  (void)operation;
#endif
}
int rank(MPI_Comm comm) {
#if DGSEM_USE_MPI
  if (!MPIEnvironment::initialized() || MPIEnvironment::finalized())
    throw std::logic_error("AMR3D requires an active MPI environment.");
  int r = 0;
  check(MPI_Comm_rank(comm, &r), "AMR3D rank");
  return r;
#else
  (void)comm;
  return 0;
#endif
}
int size(MPI_Comm comm) {
#if DGSEM_USE_MPI
  (void)rank(comm);
  int n = 1;
  check(MPI_Comm_size(comm, &n), "AMR3D size");
  return n;
#else
  (void)comm;
  return 1;
#endif
}
Communicator::Communicator(MPI_Comm comm) : comm_(comm) {
#if DGSEM_USE_MPI
  (void)rank(comm);
  check(MPI_Comm_dup(comm, &comm_), "AMR3D communicator duplication");
#endif
}
Communicator::~Communicator() {
#if DGSEM_USE_MPI
  if (MPIEnvironment::initialized() && !MPIEnvironment::finalized())
    MPI_Comm_free(&comm_);
#endif
}
std::vector<std::uint64_t> gatherWords(const std::vector<std::uint64_t>& values,
                                       MPI_Comm comm) {
  const int n = size(comm);
  std::vector<std::uint64_t> result;
  mpiCollectiveTry(comm, "AMR3D metadata allocation", [&] {
    if (values.size() >
        static_cast<std::size_t>(std::numeric_limits<int>::max()))
      throw std::overflow_error("AMR3D metadata count too large.");
    result.resize(values.size() * n);
  });
#if DGSEM_USE_MPI
  check(MPI_Allgather(values.data(), static_cast<int>(values.size()),
                      MPI_UINT64_T, result.data(),
                      static_cast<int>(values.size()), MPI_UINT64_T, comm),
        "AMR3D metadata Allgather");
#else
  result = values;
#endif
  return result;
}
std::vector<double> reduceVector(const std::vector<double>& values,
                                 MPI_Comm comm, bool maximum) {
  std::vector<double> result;
  mpiCollectiveTry(comm, "AMR3D reduction allocation", [&] {
    if (values.size() >
        static_cast<std::size_t>(std::numeric_limits<int>::max()))
      throw std::overflow_error("AMR3D reduction size");
    result.resize(values.size());
  });
#if DGSEM_USE_MPI
  check(MPI_Allreduce(values.data(), result.data(),
                      static_cast<int>(values.size()), MPI_DOUBLE,
                      maximum ? MPI_MAX : MPI_SUM, comm),
        "AMR3D reduction");
#else
  (void)maximum;
  result = values;
#endif
  return result;
}
} // namespace dgsem::amr_mpi3d
