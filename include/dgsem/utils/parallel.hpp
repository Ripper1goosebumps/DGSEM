#pragma once

#ifdef DGSEM_USE_OPENMP
#define DGSEM_OMP_PARALLEL_FOR _Pragma("omp parallel for schedule(static)")
#else
#define DGSEM_OMP_PARALLEL_FOR
#endif
