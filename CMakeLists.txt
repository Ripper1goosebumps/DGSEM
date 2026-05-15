cmake_minimum_required(VERSION 3.16)
project(dgsem1d LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(DGSEM_ENABLE_OPENMP "Enable OpenMP parallel loops" ON)

enable_testing()

find_package(Eigen3 3.3 QUIET NO_MODULE)
if (NOT Eigen3_FOUND)
  if (EXISTS "/opt/homebrew/include/eigen3/Eigen/Core")
    add_library(Eigen3::Eigen INTERFACE IMPORTED)
    set_target_properties(Eigen3::Eigen PROPERTIES
      INTERFACE_INCLUDE_DIRECTORIES "/opt/homebrew/include/eigen3")
  else()
    message(FATAL_ERROR "Eigen3 not found. Install Eigen or set CMAKE_PREFIX_PATH.")
  endif()
endif()

set(DGSEM1D_CORE_SOURCES
  src/core/1d/reference_element_1d.cpp
  src/core/1d/mesh_1d.cpp
  src/core/1d/field_1d.cpp
)

set(DGSEM2D_CORE_SOURCES
  src/core/2d/reference_element_2d.cpp
  src/core/2d/field_2d.cpp
  src/core/2d/mesh_cache_2d.cpp
  src/core/2d/mesh_2d.cpp
  src/core/2d/quad/cartesian_quad_mesh_2d.cpp
  src/core/2d/quad/quad_geometry_2d.cpp
  src/core/2d/quad/quad_mesh_generator_2d.cpp
  src/core/2d/quad/quad_topology_builder_2d.cpp
  src/core/2d/quad/unstructured_quad_mesh_2d.cpp
)

set(DGSEM1D_EQUATION_SOURCES
  src/equations/1d/equation_1d.cpp
  src/equations/1d/euler_1d.cpp
)

set(DGSEM2D_EQUATION_SOURCES
  src/equations/2d/equation_2d.cpp
  src/equations/2d/euler_2d.cpp
)

set(DGSEM1D_BOUNDARY_SOURCES
  src/boundaries/1d/hyperbolic_boundary_1d.cpp
  src/boundaries/1d/euler_boundary_1d.cpp
)

set(DGSEM2D_BOUNDARY_SOURCES
  src/boundaries/2d/hyperbolic_boundary_2d.cpp
  src/boundaries/2d/euler_boundary_2d.cpp
)

set(DGSEM1D_HYPERBOLIC_SOURCES
  src/fluxes/1d/hyperbolic_numerical_flux_1d.cpp
  src/limiters/1d/hyperbolic_limiters_1d.cpp
)

set(DGSEM2D_HYPERBOLIC_SOURCES
  src/fluxes/2d/hyperbolic_numerical_flux_2d.cpp
  src/limiters/2d/hyperbolic_limiters_2d.cpp
)

set(DGSEM2D_INDICATOR_SOURCES
  src/indicators/2d/shock_indicator_2d.cpp
)

set(DGSEM1D_DISCRETIZATION_SOURCES
  src/operators/1d/spatial_operator_1d.cpp
  src/operators/1d/solver_1d.cpp
  src/time/1d/time_integrator_1d.cpp
)

set(DGSEM2D_DISCRETIZATION_SOURCES
  src/operators/2d/volume_integral_2d.cpp
  src/operators/2d/spatial_operator_2d.cpp
  src/operators/2d/solver_2d.cpp
)

set(DGSEM2D_TIME_SOURCES
  src/time/2d/time_integrator_2d.cpp
)

add_library(dgsem1d
  ${DGSEM1D_CORE_SOURCES}
  ${DGSEM2D_CORE_SOURCES}
  ${DGSEM1D_EQUATION_SOURCES}
  ${DGSEM2D_EQUATION_SOURCES}
  ${DGSEM1D_BOUNDARY_SOURCES}
  ${DGSEM2D_BOUNDARY_SOURCES}
  ${DGSEM1D_HYPERBOLIC_SOURCES}
  ${DGSEM2D_HYPERBOLIC_SOURCES}
  ${DGSEM2D_INDICATOR_SOURCES}
  ${DGSEM1D_DISCRETIZATION_SOURCES}
  ${DGSEM2D_DISCRETIZATION_SOURCES}
  ${DGSEM2D_TIME_SOURCES}
)

target_include_directories(dgsem1d PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(dgsem1d PUBLIC Eigen3::Eigen)

if (DGSEM_ENABLE_OPENMP)
  find_package(OpenMP QUIET)
  if (OpenMP_CXX_FOUND)
    target_link_libraries(dgsem1d PUBLIC OpenMP::OpenMP_CXX)
    target_compile_definitions(dgsem1d PUBLIC DGSEM_USE_OPENMP=1)
  elseif (APPLE AND CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    set(DGSEM_LIBOMP_PREFIX "")
    foreach(candidate "/opt/homebrew/opt/libomp" "/usr/local/opt/libomp")
      if (EXISTS "${candidate}/include/omp.h" AND EXISTS "${candidate}/lib/libomp.dylib")
        set(DGSEM_LIBOMP_PREFIX "${candidate}")
        break()
      endif()
    endforeach()

    if (DGSEM_LIBOMP_PREFIX)
      target_compile_options(dgsem1d PUBLIC -Xpreprocessor -fopenmp)
      target_include_directories(dgsem1d PUBLIC "${DGSEM_LIBOMP_PREFIX}/include")
      target_link_libraries(dgsem1d PUBLIC "${DGSEM_LIBOMP_PREFIX}/lib/libomp.dylib")
      target_compile_definitions(dgsem1d PUBLIC DGSEM_USE_OPENMP=1)
    else()
      message(WARNING "DGSEM_ENABLE_OPENMP=ON, but libomp was not found.")
    endif()
  else()
    message(WARNING "DGSEM_ENABLE_OPENMP=ON, but OpenMP was not found.")
  endif()
endif()

if (CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
  target_compile_options(dgsem1d PRIVATE -O3 -march=native)
endif()

add_executable(dgsem1d_example examples/1d/advection/main.cpp)
target_link_libraries(dgsem1d_example PRIVATE dgsem1d)

add_executable(dgsem1d_square_wave_example examples/1d/advection/main_square_wave.cpp)
target_link_libraries(dgsem1d_square_wave_example PRIVATE dgsem1d)

add_executable(dgsem1d_sine_wave_example examples/1d/advection/main_sine_wave.cpp)
target_link_libraries(dgsem1d_sine_wave_example PRIVATE dgsem1d)

add_executable(dgsem1d_euler_entropy_wave_example examples/1d/euler/main_euler_entropy_wave.cpp)
target_link_libraries(dgsem1d_euler_entropy_wave_example PRIVATE dgsem1d)

add_executable(dgsem1d_euler_noise_wave_packet_example
  examples/1d/euler/main_euler_noise_wave_packet.cpp)
target_link_libraries(dgsem1d_euler_noise_wave_packet_example PRIVATE dgsem1d)

add_executable(dgsem1d_euler_sod_example examples/1d/euler/main_euler_sod.cpp)
target_link_libraries(dgsem1d_euler_sod_example PRIVATE dgsem1d)

add_executable(dgsem1d_euler_lax_example examples/1d/euler/main_euler_lax.cpp)
target_link_libraries(dgsem1d_euler_lax_example PRIVATE dgsem1d)

add_executable(dgsem1d_euler_lax_limited_orders_example
  examples/1d/euler/main_euler_lax_limited_orders.cpp)
target_link_libraries(dgsem1d_euler_lax_limited_orders_example PRIVATE dgsem1d)

add_executable(dgsem1d_euler_sod_limited_orders_example
  examples/1d/euler/main_euler_sod_limited_orders.cpp)
target_link_libraries(dgsem1d_euler_sod_limited_orders_example PRIVATE dgsem1d)

add_executable(dgsem1d_euler_entropy_wave_convergence
  examples/1d/euler/convergence_study_euler_entropy_wave.cpp)
target_link_libraries(dgsem1d_euler_entropy_wave_convergence PRIVATE dgsem1d)

add_executable(dgsem1d_heat_example examples/1d/heat/main_heat.cpp)
target_link_libraries(dgsem1d_heat_example PRIVATE dgsem1d)

add_executable(dgsem1d_heat_gaussian_example examples/1d/heat/main_heat_gaussian.cpp)
target_link_libraries(dgsem1d_heat_gaussian_example PRIVATE dgsem1d)

add_executable(dgsem1d_heat_convergence_study examples/1d/heat/convergence_study_heat.cpp)
target_link_libraries(dgsem1d_heat_convergence_study PRIVATE dgsem1d)

add_executable(dgsem1d_convergence_study examples/1d/advection/convergence_study.cpp)
target_link_libraries(dgsem1d_convergence_study PRIVATE dgsem1d)

add_executable(mesh_test examples/1d/mesh/mesh_test.cpp)
target_link_libraries(mesh_test PRIVATE dgsem1d)

add_executable(dgsem2d_structured_mesh_example
  examples/2d/mesh/main_structured_quad_mesh.cpp)
target_link_libraries(dgsem2d_structured_mesh_example PRIVATE dgsem1d)

add_executable(dgsem2d_linear_advection_example
  examples/2d/advection/main_2d_linear_advection.cpp)
target_link_libraries(dgsem2d_linear_advection_example PRIVATE dgsem1d)

add_executable(dgsem2d_linear_advection_convergence
  examples/2d/advection/convergence_study_2d_linear_advection.cpp)
target_link_libraries(dgsem2d_linear_advection_convergence PRIVATE dgsem1d)

add_executable(dgsem2d_euler_smooth_source_terms_convergence
  examples/2d/euler/convergence_study_2d_euler_smooth_source_terms.cpp)
target_link_libraries(dgsem2d_euler_smooth_source_terms_convergence PRIVATE dgsem1d)

add_executable(dgsem2d_euler_isentropic_vortex_example
  examples/2d/euler/main_2d_euler_isentropic_vortex.cpp)
target_link_libraries(dgsem2d_euler_isentropic_vortex_example PRIVATE dgsem1d)

add_executable(dgsem2d_euler_isentropic_vortex_convergence
  examples/2d/euler/convergence_study_2d_euler_isentropic_vortex.cpp)
target_link_libraries(dgsem2d_euler_isentropic_vortex_convergence PRIVATE dgsem1d)

add_executable(dgsem2d_euler_isentropic_vortex_surface_flux_comparison
  examples/2d/euler/compare_2d_euler_isentropic_vortex_surface_fluxes.cpp)
target_link_libraries(dgsem2d_euler_isentropic_vortex_surface_flux_comparison PRIVATE dgsem1d)

add_executable(dgsem2d_euler_double_mach_reflection_example
  examples/2d/euler/main_2d_euler_double_mach_reflection.cpp)
target_link_libraries(dgsem2d_euler_double_mach_reflection_example PRIVATE dgsem1d)

add_subdirectory(tests)
