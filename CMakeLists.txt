cmake_minimum_required(VERSION 3.16)
project(dgsem LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

enable_testing()

option(DGSEM_ENABLE_MPI "Build DGSEM with MPI support" ON)
option(DGSEM_ENABLE_NATIVE_ARCH
  "Enable host-specific compiler instructions such as AVX-512" OFF)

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

if (DGSEM_ENABLE_MPI)
  find_package(MPI REQUIRED)
endif()

set(DGSEM_UTILS_SOURCES
  src/io/2d/mpi_output_2d.cpp
  src/utils/mpi_environment.cpp
  src/utils/mpi_logger.cpp
)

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
  src/core/2d/mpi_interface_exchange_2d.cpp
  src/core/2d/static_element_partition_2d.cpp
  src/core/2d/static_local_mesh_2d.cpp
  src/core/2d/quad/cartesian_quad_mesh_2d.cpp
  src/core/2d/quad/curvilinear_quad_geometry_2d.cpp
  src/core/2d/quad/curvilinear_quad_mesh_2d.cpp
  src/core/2d/quad/hohq_mesh_reader_2d.cpp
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
  src/equations/2d/navier_stokes_2d.cpp
)

set(DGSEM1D_BOUNDARY_SOURCES
  src/boundaries/1d/hyperbolic_boundary_1d.cpp
  src/boundaries/1d/euler_boundary_1d.cpp
)

set(DGSEM2D_BOUNDARY_SOURCES
  src/boundaries/2d/hyperbolic_boundary_2d.cpp
  src/boundaries/2d/euler_boundary_2d.cpp
  src/boundaries/2d/parabolic_boundary_2d.cpp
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
  src/operators/2d/br1_parabolic_operator_2d.cpp
  src/operators/2d/br2_parabolic_operator_2d.cpp
  src/operators/2d/hyperbolic_parabolic_operator_2d.cpp
  src/operators/2d/hyperbolic_parabolic_solver_2d.cpp
  src/operators/2d/parabolic_gradient_2d.cpp
  src/operators/2d/volume_integral_2d.cpp
  src/operators/2d/spatial_operator_2d.cpp
  src/operators/2d/solver_2d.cpp
)

set(DGSEM2D_TIME_SOURCES
  src/time/2d/time_integrator_2d.cpp
)

add_library(dgsem
  ${DGSEM_UTILS_SOURCES}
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

target_include_directories(dgsem PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(dgsem PUBLIC Eigen3::Eigen)
if (DGSEM_ENABLE_MPI)
  target_link_libraries(dgsem PUBLIC MPI::MPI_CXX)
  target_compile_definitions(dgsem PUBLIC DGSEM_USE_MPI=1)
else()
  target_compile_definitions(dgsem PUBLIC DGSEM_USE_MPI=0)
endif()

if (DGSEM_ENABLE_NATIVE_ARCH AND CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
  target_compile_options(dgsem PRIVATE -march=native)
endif()

function(add_dgsem_example target source)
  add_executable(${target} ${source})
  target_link_libraries(${target} PRIVATE dgsem)
endfunction()

add_dgsem_example(dgsem1d_example examples/1d/advection/main.cpp)
add_dgsem_example(dgsem1d_square_wave_example examples/1d/advection/main_square_wave.cpp)
add_dgsem_example(dgsem1d_sine_wave_example examples/1d/advection/main_sine_wave.cpp)
add_dgsem_example(dgsem1d_convergence_study examples/1d/advection/convergence_study.cpp)

add_dgsem_example(dgsem1d_euler_entropy_wave_example
  examples/1d/euler/main_euler_entropy_wave.cpp)
add_dgsem_example(dgsem1d_euler_noise_wave_packet_example
  examples/1d/euler/main_euler_noise_wave_packet.cpp)
add_dgsem_example(dgsem1d_euler_sod_example examples/1d/euler/main_euler_sod.cpp)
add_dgsem_example(dgsem1d_euler_lax_example examples/1d/euler/main_euler_lax.cpp)
add_dgsem_example(dgsem1d_euler_lax_limited_orders_example
  examples/1d/euler/main_euler_lax_limited_orders.cpp)
add_dgsem_example(dgsem1d_euler_sod_limited_orders_example
  examples/1d/euler/main_euler_sod_limited_orders.cpp)
add_dgsem_example(dgsem1d_euler_entropy_wave_convergence
  examples/1d/euler/convergence_study_euler_entropy_wave.cpp)

add_dgsem_example(dgsem1d_heat_example examples/1d/heat/main_heat.cpp)
add_dgsem_example(dgsem1d_heat_gaussian_example examples/1d/heat/main_heat_gaussian.cpp)
add_dgsem_example(dgsem1d_heat_convergence_study
  examples/1d/heat/convergence_study_heat.cpp)
add_dgsem_example(dgsem1d_heat_full_solution_convergence
  examples/1d/heat/convergence_study_heat_full.cpp)

add_dgsem_example(mesh_test examples/1d/mesh/mesh_test.cpp)

add_dgsem_example(dgsem2d_structured_mesh_example
  examples/2d/mesh/main_structured_quad_mesh.cpp)
add_dgsem_example(dgsem2d_imported_hohq_quad_mesh_example
  examples/2d/mesh/main_imported_hohq_quad_mesh.cpp)
add_dgsem_example(dgsem2d_linear_advection_example
  examples/2d/advection/main_2d_linear_advection.cpp)
add_dgsem_example(dgsem2d_unstructured_quad_linear_advection_example
  examples/2d/advection/main_2d_unstructured_quad_linear_advection.cpp)
add_dgsem_example(dgsem2d_linear_advection_convergence
  examples/2d/advection/convergence_study_2d_linear_advection.cpp)
add_dgsem_example(dgsem2d_euler_smooth_source_terms_convergence
  examples/2d/euler/convergence_study_2d_euler_smooth_source_terms.cpp)
add_dgsem_example(dgsem2d_euler_isentropic_vortex_example
  examples/2d/euler/main_2d_euler_isentropic_vortex.cpp)
add_dgsem_example(dgsem2d_euler_isentropic_vortex_convergence
  examples/2d/euler/convergence_study_2d_euler_isentropic_vortex.cpp)
add_dgsem_example(dgsem2d_euler_isentropic_vortex_surface_flux_comparison
  examples/2d/euler/compare_2d_euler_isentropic_vortex_surface_fluxes.cpp)
add_dgsem_example(dgsem2d_euler_double_mach_reflection_example
  examples/2d/euler/main_2d_euler_double_mach_reflection.cpp)
if (DGSEM_ENABLE_MPI)
  add_dgsem_example(dgsem2d_linear_advection_convergence_mpi
    examples/2d/advection/convergence_study_2d_linear_advection_mpi.cpp)
  add_dgsem_example(dgsem2d_euler_periodic_mpi_example
    examples/2d/euler/main_2d_euler_periodic_mpi.cpp)
  add_dgsem_example(dgsem2d_euler_isentropic_vortex_convergence_mpi
    examples/2d/euler/convergence_study_2d_euler_isentropic_vortex_mpi.cpp)
  add_dgsem_example(dgsem2d_euler_double_mach_reflection_mpi_example
    examples/2d/euler/main_2d_euler_double_mach_reflection_mpi.cpp)
  add_dgsem_example(dgsem2d_euler_imported_hohq_cylinder_mpi_example
    examples/2d/euler/main_2d_euler_imported_hohq_cylinder_mpi.cpp)
  add_dgsem_example(dgsem2d_navier_stokes_periodic_mpi_example
    examples/2d/navier_stokes/main_2d_navier_stokes_periodic_mpi.cpp)
  add_dgsem_example(dgsem2d_navier_stokes_couette_mpi_example
    examples/2d/navier_stokes/main_2d_navier_stokes_couette_mpi.cpp)
  add_dgsem_example(dgsem2d_navier_stokes_poiseuille_mpi_example
    examples/2d/navier_stokes/main_2d_navier_stokes_poiseuille_mpi.cpp)
  add_dgsem_example(dgsem2d_navier_stokes_flat_plate_mpi_example
    examples/2d/navier_stokes/main_2d_navier_stokes_flat_plate_mpi.cpp)
  add_dgsem_example(dgsem2d_navier_stokes_viscous_shock_tube_mpi_example
    examples/2d/navier_stokes/main_2d_navier_stokes_viscous_shock_tube_mpi.cpp)
endif()
add_dgsem_example(dgsem2d_euler_imported_hohq_cylinder_example
  examples/2d/euler/main_2d_euler_imported_hohq_cylinder.cpp)
add_dgsem_example(dgsem2d_navier_stokes_couette_flow_example
  examples/2d/navier_stokes/main_2d_navier_stokes_couette_flow.cpp)
add_dgsem_example(dgsem2d_navier_stokes_poiseuille_flow_example
  examples/2d/navier_stokes/main_2d_navier_stokes_poiseuille_flow.cpp)
add_dgsem_example(dgsem2d_navier_stokes_mms_convergence
  examples/2d/navier_stokes/convergence_study_2d_navier_stokes_mms.cpp)
add_dgsem_example(dgsem2d_navier_stokes_flat_plate_boundary_layer_example
  examples/2d/navier_stokes/main_2d_navier_stokes_flat_plate_boundary_layer.cpp)
add_dgsem_example(dgsem2d_navier_stokes_imported_hohq_cylinder_example
  examples/2d/navier_stokes/main_2d_navier_stokes_imported_hohq_cylinder.cpp)
add_dgsem_example(dgsem2d_navier_stokes_periodic_viscous_vortex_example
  examples/2d/navier_stokes/main_2d_navier_stokes_periodic_viscous_vortex.cpp)
add_dgsem_example(dgsem2d_navier_stokes_taylor_green_vortex_example
  examples/2d/navier_stokes/main_2d_navier_stokes_taylor_green_vortex.cpp)

add_subdirectory(tests)
