#pragma once
#include "dgsem/utils/mpi_collective_guard.hpp"
#include <cstdint>
#include <limits>
#include <type_traits>
#include <vector>

namespace dgsem::amr_mpi3d {
int rank(MPI_Comm);
int size(MPI_Comm);
void check(int error, const char* operation);
class Communicator final {
 public:
  explicit Communicator(MPI_Comm);
  ~Communicator();
  Communicator(const Communicator&) = delete;
  Communicator& operator=(const Communicator&) = delete;
  MPI_Comm get() const noexcept { return comm_; }

 private:
  MPI_Comm comm_;
};
std::vector<std::uint64_t> gatherWords(const std::vector<std::uint64_t>&,
                                       MPI_Comm);
std::vector<double> reduceVector(const std::vector<double>&, MPI_Comm,
                                 bool maximum = false);

// Cached trace exchanges supply receive sizes and communicate only with peers.
// Topology and migration exchanges discover sizes once using Alltoall.
// Counts/offsets are 64-bit; each posted message fits MPI's int count.
template <class T>
std::vector<std::vector<T>>
exchangeKnown(const std::vector<std::vector<T>>& send,
              const std::vector<std::uint64_t>& receiveSizes, MPI_Comm comm,
              int tag, std::size_t chunk = 1u << 20) {
  static_assert(std::is_same_v<T, double> || std::is_same_v<T, std::uint64_t>);
  const int n = size(comm), me = rank(comm);
  std::vector<std::vector<T>> received;
#if DGSEM_USE_MPI
  std::vector<MPI_Request> requests;
#endif
  mpiCollectiveTry(comm, "AMR3D exchange allocation", [&] {
    if (send.size() != static_cast<std::size_t>(n) ||
        receiveSizes.size() != send.size() || chunk == 0 ||
        chunk > static_cast<std::size_t>(std::numeric_limits<int>::max()))
      throw std::invalid_argument("Invalid AMR3D exchange shape/chunk.");
    received.resize(n);
    std::size_t count = 0;
    for (int p = 0; p < n; ++p) {
      if (receiveSizes[p] > received[p].max_size())
        throw std::overflow_error("AMR3D receive buffer too large.");
      received[p].resize(static_cast<std::size_t>(receiveSizes[p]));
      if (p != me)
        count += (send[p].size() + chunk - 1) / chunk +
                 (received[p].size() + chunk - 1) / chunk;
    }
    if (received[me].size() != send[me].size())
      throw std::invalid_argument("AMR3D self-message size mismatch.");
#if DGSEM_USE_MPI
    requests.reserve(count);
#endif
  });
  received[me] = send[me];
#if DGSEM_USE_MPI
  const MPI_Datatype type =
      std::is_same_v<T, double> ? MPI_DOUBLE : MPI_UINT64_T;
  for (int p = 0; p < n; ++p)
    if (p != me)
      for (std::size_t offset = 0; offset < received[p].size();
           offset += chunk) {
        requests.push_back(MPI_REQUEST_NULL);
        check(MPI_Irecv(received[p].data() + offset,
                        static_cast<int>(
                            std::min(chunk, received[p].size() - offset)),
                        type, p, tag, comm, &requests.back()),
              "AMR3D Irecv");
      }
  for (int p = 0; p < n; ++p)
    if (p != me)
      for (std::size_t offset = 0; offset < send[p].size(); offset += chunk) {
        requests.push_back(MPI_REQUEST_NULL);
        check(MPI_Isend(
                  send[p].data() + offset,
                  static_cast<int>(std::min(chunk, send[p].size() - offset)),
                  type, p, tag, comm, &requests.back()),
              "AMR3D Isend");
      }
  for (std::size_t offset = 0; offset < requests.size();) {
    const int batch = static_cast<int>(std::min<std::size_t>(
        requests.size() - offset, std::numeric_limits<int>::max()));
    check(MPI_Waitall(batch, requests.data() + offset, MPI_STATUSES_IGNORE),
          "AMR3D Waitall");
    offset += batch;
  }
#else
  (void)tag;
#endif
  return received;
}
template <class T>
std::vector<std::vector<T>> exchange(const std::vector<std::vector<T>>& send,
                                     MPI_Comm comm, int tag,
                                     std::size_t chunk = 1u << 20) {
  const int n = size(comm);
  std::vector<std::uint64_t> outgoing, incoming;
  mpiCollectiveTry(comm, "AMR3D exchange sizes", [&] {
    if (send.size() != static_cast<std::size_t>(n))
      throw std::invalid_argument("Invalid AMR3D bucket count.");
    outgoing.resize(n);
    incoming.resize(n);
    for (int p = 0; p < n; ++p)
      outgoing[p] = send[p].size();
  });
#if DGSEM_USE_MPI
  check(MPI_Alltoall(outgoing.data(), 1, MPI_UINT64_T, incoming.data(), 1,
                     MPI_UINT64_T, comm),
        "AMR3D Alltoall sizes");
#else
  incoming = outgoing;
#endif
  return exchangeKnown(send, incoming, comm, tag, chunk);
}
} // namespace dgsem::amr_mpi3d
