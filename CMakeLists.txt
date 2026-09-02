cmake_minimum_required(VERSION 3.16)
project(dgsem LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

enable_testing()

option(DGSEM_ENABLE_MPI "Build DGSEM with MPI support" ON)
option(DGSEM_ENABLE_NATIVE_ARCH
  "Enable host-specific compiler instructions such as AVX-512" OFF)

set(DGSEM_EIGEN3_INCLUDE_DIR "" CACHE PATH
  "Path to the Eigen3 include directory containing Eigen/Core")

find_package(Eigen3 3.3 QUIET NO_MODULE)
if (NOT Eigen3_FOUND)
  find_path(DGSEM_EIGEN3_INCLUDE_DIR_DETECTED
    NAMES Eigen/Core
    HINTS
      "${DGSEM_EIGEN3_INCLUDE_DIR}"
      "$ENV{EIGEN3_INCLUDE_DIR}"
      "$ENV{EIGEN_ROOT}"
      "$ENV{EIGEN3_ROOT}"
    PATHS
      /usr/include/eigen3
      /usr/local/include/eigen3
      /opt/homebrew/include/eigen3
      /APP/u22/x86/include/eigen3
  )
  if (DGSEM_EIGEN3_INCLUDE_DIR_DETECTED)
    add_library(Eigen3::Eigen INTERFACE IMPORTED)
    set_target_properties(Eigen3::Eigen PROPERTIES
      INTERFACE_INCLUDE_DIRECTORIES "${DGSEM_EIGEN3_INCLUDE_DIR_DETECTED}")
  else()
    message(FATAL_ERROR
      "Eigen3 not found. Load an Eigen module, set CMAKE_PREFIX_PATH to an "
      "Eigen install, or pass -DDGSEM_EIGEN3_INCLUDE_DIR=/path/to/eigen3.")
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
  src/core/2d/amr/adaptive_leaf_data_2d.cpp
  src/core/2d/amr/adaptive_mpi_trace_exchange_2d.cpp
  src/core/2d/amr/distributed_amr_boundary_exchange_2d.cpp
  src/core/2d/amr/amr_controller_constraints_2d.cpp
  src/core/2d/amr/distributed_amr_analysis_2d.cpp
  src/core/2d/amr/distributed_adaptive_mesh_storage_2d.cpp
  src/core/2d/amr/distributed_amr_restart_2d.cpp
  src/core/2d/amr/amr_restart_2d.cpp
  src/core/2d/amr/amr_transaction_2d.cpp
  src/core/2d/amr/coarsening_delay_2d.cpp
  src/core/2d/amr/dgsem_amr_transfer_2d.cpp
  src/core/2d/amr/distributed_leaf_directory_2d.cpp
  src/core/2d/amr/distributed_morton_load_balancer_2d.cpp
  src/core/2d/amr/distributed_two_to_one_balance_2d.cpp
  src/core/2d/amr/quad_forest_connectivity_2d.cpp
  src/core/2d/amr/quad_forest_2d.cpp
  src/core/2d/amr/three_level_amr_controller_2d.cpp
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
  src/equations/2d/kpp_2d.cpp
  src/equations/2d/multicomponent_euler_2d.cpp
  src/equations/2d/multicomponent_transport_2d.cpp
  src/equations/2d/pressure_equilibrium_multicomponent_euler_2d.cpp
  src/equations/2d/pressure_equilibrium_multicomponent_navier_stokes_2d.cpp
  src/equations/2d/navier_stokes_2d.cpp
)

set(DGSEM1D_BOUNDARY_SOURCES
  src/boundaries/1d/hyperbolic_boundary_1d.cpp
  src/boundaries/1d/euler_boundary_1d.cpp
)

set(DGSEM2D_BOUNDARY_SOURCES
  src/boundaries/2d/hyperbolic_boundary_2d.cpp
  src/boundaries/2d/euler_boundary_2d.cpp
  src/boundaries/2d/multicomponent_euler_boundary_2d.cpp
  src/boundaries/2d/pressure_equilibrium_boundary_2d.cpp
  src/boundaries/2d/parabolic_boundary_2d.cpp
)

set(DGSEM1D_HYPERBOLIC_SOURCES
  src/fluxes/1d/hyperbolic_numerical_flux_1d.cpp
  src/limiters/1d/hyperbolic_limiters_1d.cpp
)

set(DGSEM2D_HYPERBOLIC_SOURCES
  src/fluxes/2d/hyperbolic_numerical_flux_2d.cpp
  src/fluxes/2d/pressure_equilibrium_numerical_flux_2d.cpp
  src/limiters/2d/hyperbolic_limiters_2d.cpp
  src/limiters/2d/multicomponent_euler_positivity_2d.cpp
  src/limiters/2d/pressure_equilibrium_positivity_2d.cpp
)

set(DGSEM2D_INDICATOR_SOURCES
  src/indicators/2d/amr_indicator_2d.cpp
  src/indicators/2d/loehner_indicator_2d.cpp
  src/indicators/2d/shock_indicator_2d.cpp
)

set(DGSEM1D_DISCRETIZATION_SOURCES
  src/operators/1d/spatial_operator_1d.cpp
  src/operators/1d/solver_1d.cpp
  src/time/1d/time_integrator_1d.cpp
)

set(DGSEM2D_DISCRETIZATION_SOURCES
  src/operators/2d/adaptive_br1_parabolic_operator_2d.cpp
  src/operators/2d/adaptive_solver_2d.cpp
  src/operators/2d/adaptive_spatial_operator_2d.cpp
  src/operators/2d/pressure_equilibrium_volume_integral_2d.cpp
  src/operators/2d/distributed_adaptive_solver_2d.cpp
  src/operators/2d/br1_parabolic_operator_2d.cpp
  src/operators/2d/br2_parabolic_operator_2d.cpp
  src/operators/2d/hyperbolic_parabolic_operator_2d.cpp
  src/operators/2d/hyperbolic_parabolic_solver_2d.cpp
  src/operators/2d/parabolic_gradient_2d.cpp
  src/operators/2d/parabolic_local_kernels_2d.cpp
  src/operators/2d/volume_integral_2d.cpp
  src/operators/2d/spatial_operator_2d.cpp
  src/operators/2d/solver_2d.cpp
)

set(DGSEM2D_TIME_SOURCES
  src/time/2d/adaptive_time_integrator_2d.cpp
  src/time/2d/distributed_adaptive_stage_hook_2d.cpp
  src/time/2d/time_integrator_2d.cpp
)

set(DGSEM2D_STEADY_SOLVER_SOURCES
  src/solvers/2d/explicit_lts_solver_2d.cpp
  src/solvers/2d/lusgs_solver_2d.cpp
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
  ${DGSEM2D_STEADY_SOLVER_SOURCES}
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
add_dgsem_example(dgsem2d_euler_weak_blast_wave_amr_example
  examples/2d/euler/main_2d_euler_weak_blast_wave_amr.cpp)
if (DGSEM_ENABLE_MPI)
  add_dgsem_example(dgsem2d_kpp_amr_mpi_example
    examples/2d/scalar/main_2d_kpp_amr_mpi.cpp)
  add_dgsem_example(dgsem2d_euler_weak_blast_wave_amr_mpi_example
    examples/2d/euler/main_2d_euler_weak_blast_wave_amr_mpi.cpp)
  add_dgsem_example(dgsem2d_multicomponent_helium_bubble_amr_mpi_example
    examples/2d/euler/main_2d_multicomponent_helium_bubble_amr_mpi.cpp)
  add_dgsem_example(dgsem2d_pressure_equilibrium_helium_bubble_amr_mpi_example
    examples/2d/euler/main_2d_pressure_equilibrium_helium_bubble_amr_mpi.cpp)
  add_dgsem_example(
    dgsem2d_pressure_equilibrium_navier_stokes_helium_bubble_amr_mpi_example
    examples/2d/navier_stokes/main_2d_pressure_equilibrium_navier_stokes_helium_bubble_amr_mpi.cpp)
  add_dgsem_example(dgsem2d_euler_bagabir_drikakis_shock_bubble_amr_mpi_example
    examples/2d/euler/main_2d_euler_bagabir_drikakis_shock_bubble_amr_mpi.cpp)
  add_dgsem_example(dgsem2d_euler_rayleigh_taylor_amr_mpi_example
    examples/2d/euler/main_2d_euler_rayleigh_taylor_amr_mpi.cpp)
  add_dgsem_example(dgsem2d_linear_advection_convergence_mpi
    examples/2d/advection/convergence_study_2d_linear_advection_mpi.cpp)
  add_dgsem_example(dgsem2d_euler_periodic_mpi_example
    examples/2d/euler/main_2d_euler_periodic_mpi.cpp)
  add_dgsem_example(dgsem2d_euler_isentropic_vortex_convergence_mpi
    examples/2d/euler/convergence_study_2d_euler_isentropic_vortex_mpi.cpp)
  add_dgsem_example(dgsem2d_euler_isentropic_vortex_paper_2026_vta_convergence_mpi
    examples/2d/euler/convergence_study_2d_euler_isentropic_vortex_paper_2026_vta_mpi.cpp)
  add_dgsem_example(dgsem2d_euler_sinusoidal_mms_convergence_mpi
    examples/2d/euler/convergence_study_2d_euler_sinusoidal_mms_mpi.cpp)
  add_dgsem_example(dgsem2d_euler_primitive_mms_convergence_mpi
    examples/2d/euler/convergence_study_2d_euler_primitive_mms_mpi.cpp)
  add_dgsem_example(dgsem2d_euler_systems_example6_convergence_mpi
    examples/2d/euler/convergence_study_2d_euler_systems_example6_mpi.cpp)
  add_dgsem_example(dgsem2d_euler_systems_example7_convergence_mpi
    examples/2d/euler/convergence_study_2d_euler_systems_example7_mpi.cpp)
  add_dgsem_example(dgsem2d_navier_stokes_mms_convergence_mpi
    examples/2d/navier_stokes/convergence_study_2d_navier_stokes_mms_mpi.cpp)
  add_dgsem_example(dgsem2d_euler_double_mach_reflection_mpi_example
    examples/2d/euler/main_2d_euler_double_mach_reflection_mpi.cpp)
  add_dgsem_example(dgsem2d_euler_imported_hohq_cylinder_mpi_example
    examples/2d/euler/main_2d_euler_imported_hohq_cylinder_mpi.cpp)
  add_library(dgsem2d_euler_subsonic_cylinder_mpi_solver OBJECT
    examples/2d/euler/subsonic_cylinder_mpi_solver.cpp)
  target_link_libraries(dgsem2d_euler_subsonic_cylinder_mpi_solver
    PRIVATE dgsem)
  add_dgsem_example(dgsem2d_euler_subsonic_cylinder_annulus_mpi_example
    examples/2d/euler/main_2d_euler_subsonic_cylinder_annulus_mpi.cpp)
  target_sources(dgsem2d_euler_subsonic_cylinder_annulus_mpi_example PRIVATE
    $<TARGET_OBJECTS:dgsem2d_euler_subsonic_cylinder_mpi_solver>)
  add_dgsem_example(dgsem2d_euler_subsonic_cylinder_entropy_accuracy_mpi_example
    examples/2d/euler/main_2d_euler_subsonic_cylinder_entropy_accuracy_mpi.cpp)
  target_sources(dgsem2d_euler_subsonic_cylinder_entropy_accuracy_mpi_example PRIVATE
    $<TARGET_OBJECTS:dgsem2d_euler_subsonic_cylinder_mpi_solver>)
  add_dgsem_example(dgsem2d_euler_supersonic_vortex_annulus_mpi_example
    examples/2d/euler/main_2d_euler_supersonic_vortex_annulus_mpi.cpp)
  add_dgsem_example(dgsem2d_euler_naca0012_mach085_mpi_example
    examples/2d/euler/main_2d_euler_naca0012_mach085_mpi.cpp)
  add_dgsem_example(dgsem2d_euler_naca0012_mach085_amr_mpi_example
    examples/2d/euler/main_2d_euler_naca0012_mach085_amr_mpi.cpp)
  add_dgsem_example(dgsem2d_euler_naca0012_agard03_mach095_amr_mpi_example
    examples/2d/euler/main_2d_euler_naca0012_agard03_mach095_amr_mpi.cpp)
  add_dgsem_example(dgsem2d_euler_naca0012_agard04_mach120_amr_mpi_example
    examples/2d/euler/main_2d_euler_naca0012_agard04_mach120_amr_mpi.cpp)
  add_dgsem_example(dgsem2d_euler_naca0012_agard05_mach120_alpha7_amr_mpi_example
    examples/2d/euler/main_2d_euler_naca0012_agard05_mach120_alpha7_amr_mpi.cpp)
  add_dgsem_example(dgsem2d_navier_stokes_periodic_mpi_example
    examples/2d/navier_stokes/main_2d_navier_stokes_periodic_mpi.cpp)
  add_dgsem_example(dgsem2d_navier_stokes_couette_mpi_example
    examples/2d/navier_stokes/main_2d_navier_stokes_couette_mpi.cpp)
  add_dgsem_example(dgsem2d_navier_stokes_poiseuille_mpi_example
    examples/2d/navier_stokes/main_2d_navier_stokes_poiseuille_mpi.cpp)
  add_dgsem_example(dgsem2d_navier_stokes_flat_plate_mpi_example
    examples/2d/navier_stokes/main_2d_navier_stokes_flat_plate_mpi.cpp)
  add_dgsem_example(dgsem2d_navier_stokes_vortex_street_mpi_example
    examples/2d/navier_stokes/main_2d_navier_stokes_vortex_street_mpi.cpp)
  add_dgsem_example(dgsem2d_navier_stokes_viscous_shock_tube_mpi_example
    examples/2d/navier_stokes/main_2d_navier_stokes_viscous_shock_tube_mpi.cpp)
  add_dgsem_example(dgsem2d_navier_stokes_viscous_shock_tube_amr_mpi_example
    examples/2d/navier_stokes/main_2d_navier_stokes_viscous_shock_tube_amr_mpi.cpp)
  add_dgsem_example(dgsem2d_navier_stokes_shear_layer_amr_mpi_example
    examples/2d/navier_stokes/main_2d_navier_stokes_shear_layer_amr_mpi.cpp)
  add_dgsem_example(dgsem2d_navier_stokes_lid_driven_cavity_amr_mpi_example
    examples/2d/navier_stokes/main_2d_navier_stokes_lid_driven_cavity_amr_mpi.cpp)
  add_dgsem_example(dgsem2d_navier_stokes_naca0012_laminar_re5000_amr_mpi_example
    examples/2d/navier_stokes/main_2d_navier_stokes_naca0012_laminar_re5000_amr_mpi.cpp)
  add_dgsem_example(dgsem2d_navier_stokes_naca0012_laminar_mach2_re10000_alpha2_amr_mpi_example
    examples/2d/navier_stokes/main_2d_navier_stokes_naca0012_laminar_mach2_re10000_alpha2_amr_mpi.cpp)
  add_dgsem_example(dgsem2d_navier_stokes_naca0012_laminar_re5000_fixed_mpi_example
    examples/2d/navier_stokes/main_2d_navier_stokes_naca0012_laminar_re5000_fixed_mpi.cpp)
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
