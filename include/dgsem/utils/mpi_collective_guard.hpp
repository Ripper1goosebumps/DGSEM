#pragma once

#include "dgsem/utils/mpi_environment.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <stdexcept>
#include <string>

namespace dgsem {

// All ranks must call this at the same point. The callback must be local work
// or internally collective-safe (as required by applyWithMPI stage hooks).
// Never leave an outstanding exchange on a callback failure. Synchronize local failures
// before any rank enters the next communication phase. This cannot recover
// from process death, OOM kills, or a failed MPI transport.
template <class Function>
void mpiCollectiveTry(MPI_Comm communicator, const char* context, Function&& function) {
  std::array<char,1024> message{};
  bool failed=false;
  try { function(); }
  catch (const std::exception& error) {
    failed=true;
    std::strncpy(message.data(),error.what(),message.size()-1);
  } catch (...) {
    failed=true;
    std::strncpy(message.data(),"unknown local exception",message.size()-1);
  }
  if (mpiAllReduceMax(failed ? 1.0 : 0.0,communicator)==0.0) return;
  int rank=0, first=0;
#if DGSEM_USE_MPI
  int size=1;
  MPI_Comm_rank(communicator,&rank);
  MPI_Comm_size(communicator,&size);
  const int candidate=failed ? rank : size;
  MPI_Allreduce(&candidate,&first,1,MPI_INT,MPI_MIN,communicator);
  MPI_Bcast(message.data(),static_cast<int>(message.size()),MPI_CHAR,first,communicator);
#else
  (void)rank;
#endif
  throw std::runtime_error(std::string(context)+": rank "+std::to_string(first)+": "+message.data());
}

}  // namespace dgsem
