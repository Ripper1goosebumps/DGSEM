#pragma once
#include "dgsem/core/3d/amr/adaptive_mpi_communication_3d.hpp"
#include "dgsem/limiters/3d/hyperbolic_limiters_3d.hpp"
#include <array>
#include <cstring>

namespace dgsem {
// Preserve typed positivity rejection across ranks; other failures must not
// turn into an endless dt-reduction loop. No MPI requests may be outstanding.
template <class F>
void adaptiveMPICollectiveTry3D(MPI_Comm comm, const char* context,
                                F function) {
  int kind = 0;
  std::array<char, 1024> message{};
  try {
    function();
  } catch (const HyperbolicPositivityFailure3D& e) {
    kind = 1;
    std::strncpy(message.data(), e.what(), message.size() - 1);
  } catch (const std::exception& e) {
    kind = 2;
    std::strncpy(message.data(), e.what(), message.size() - 1);
  } catch (...) {
    kind = 2;
    std::strncpy(message.data(), "unknown local failure", message.size() - 1);
  }
  const int global = static_cast<int>(mpiAllReduceMax(kind, comm));
  if (!global)
    return;
  int first = 0;
#if DGSEM_USE_MPI
  const int candidate =
      kind == global ? amr_mpi3d::rank(comm) : amr_mpi3d::size(comm);
  amr_mpi3d::check(MPI_Allreduce(&candidate, &first, 1, MPI_INT, MPI_MIN, comm),
                   "AMR3D error rank");
  amr_mpi3d::check(
      MPI_Bcast(message.data(), message.size(), MPI_CHAR, first, comm),
      "AMR3D error message");
#endif
  const std::string text = std::string(context) + ": rank " +
                           std::to_string(first) + ": " + message.data();
  if (global == 1)
    throw HyperbolicPositivityFailure3D(text);
  throw std::runtime_error(text);
}
} // namespace dgsem
