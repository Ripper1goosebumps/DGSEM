#pragma once

#ifndef DGSEM_USE_MPI
#define DGSEM_USE_MPI 0
#endif

#if DGSEM_USE_MPI
#include <mpi.h>
#else
using MPI_Comm = int;
inline constexpr MPI_Comm MPI_COMM_WORLD = 0;
#endif
