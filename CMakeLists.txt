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

# Optional VTK XML block compression. Appended raw binary output remains
# available without zlib, so compute clusters do not acquire a hard runtime
# dependency merely to build the solver.
find_package(ZLIB QUIET)

if (DGSEM_ENABLE_MPI)
  find_package(MPI REQUIRED)
endif()

set(DGSEM_UTILS_SOURCES
  src/io/2d/mpi_output_2d.cpp
  src/utils/mpi_environment.cpp
  src/utils/mpi_logger.cpp
)

set(DGSEM3D_IO_SOURCES
  src/io/3d/adaptive_mesh_vtu_output_3d.cpp
  src/io/3d/distributed_adaptive_vtu_output_3d.cpp
  src/io/3d/mpi_vtu_output_3d.cpp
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

set(DGSEM3D_CORE_SOURCES
  src/core/3d/amr/shock_bubble_initialization_3d.cpp
  src/indicators/3d/shock_bubble_amr_indicator_3d.cpp
  src/core/3d/amr/three_level_amr_controller_3d.cpp
  src/core/3d/amr/distributed_amr_adaptation_3d.cpp
  src/core/3d/amr/adaptive_mpi_communication_3d.cpp
  src/core/3d/amr/adaptive_mpi_trace_exchange_3d.cpp
  src/core/3d/amr/distributed_oct_forest_3d.cpp
  src/core/3d/amr/oct_forest_3d.cpp
  src/core/3d/amr/adaptive_leaf_data_3d.cpp
  src/core/3d/amr/oct_forest_connectivity_3d.cpp
  src/core/3d/amr/dgsem_amr_transfer_3d.cpp
  src/core/3d/amr/distributed_adaptive_mesh_storage_3d.cpp
  src/core/3d/field_3d.cpp
  src/core/3d/graph_element_partition_3d.cpp
  src/core/3d/mesh_cache_3d.cpp
  src/core/3d/mesh_3d.cpp
  src/core/3d/mesh_topology_3d.cpp
  src/core/3d/mpi_interface_exchange_3d.cpp
  src/core/3d/static_element_partition_3d.cpp
  src/core/3d/static_local_mesh_3d.cpp
  src/core/3d/reference_element_3d.cpp
  src/core/3d/hexa/cartesian_hex_mesh_3d.cpp
  src/core/3d/hexa/curvilinear_hex_geometry_3d.cpp
  src/core/3d/hexa/curvilinear_hex_mesh_3d.cpp
  src/core/3d/hexa/external_hex_mesh_reader_3d.cpp
  src/core/3d/hexa/hex_geometry_3d.cpp
  src/core/3d/hexa/hex_mesh_quality_3d.cpp
  src/core/3d/hexa/hex_mesh_generator_3d.cpp
  src/core/3d/hexa/hex_topology_builder_3d.cpp
  src/core/3d/hexa/unstructured_hex_mesh_3d.cpp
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
  src/equations/multicomponent_transport.cpp
  src/equations/2d/pressure_equilibrium_multicomponent_euler_2d.cpp
  src/equations/2d/pressure_equilibrium_multicomponent_navier_stokes_2d.cpp
  src/equations/2d/navier_stokes_2d.cpp
)

set(DGSEM3D_EQUATION_SOURCES
  src/equations/3d/equation_3d.cpp
  src/equations/3d/euler_3d.cpp
  src/equations/3d/pressure_equilibrium_multicomponent_euler_3d.cpp
  src/equations/3d/navier_stokes_3d.cpp
  src/equations/3d/pressure_equilibrium_multicomponent_navier_stokes_3d.cpp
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

set(DGSEM3D_BOUNDARY_SOURCES
  src/boundaries/3d/pressure_equilibrium_open_boundary_3d.cpp
  src/boundaries/3d/pressure_equilibrium_boundary_3d.cpp
  src/boundaries/3d/pressure_equilibrium_parabolic_boundary_3d.cpp
  src/boundaries/3d/euler_boundary_3d.cpp
  src/boundaries/3d/hyperbolic_boundary_3d.cpp
  src/boundaries/3d/parabolic_boundary_3d.cpp
  src/boundaries/3d/navier_stokes_open_boundary_3d.cpp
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

set(DGSEM3D_HYPERBOLIC_SOURCES
  src/limiters/3d/pressure_equilibrium_positivity_3d.cpp
  src/limiters/3d/adaptive_pressure_equilibrium_positivity_3d.cpp
  src/fluxes/3d/pressure_equilibrium_numerical_flux_3d.cpp
  src/fluxes/3d/hyperbolic_numerical_flux_3d.cpp
  src/limiters/3d/hyperbolic_limiters_3d.cpp
)

set(DGSEM3D_DISCRETIZATION_SOURCES
  src/operators/3d/distributed_adaptive_spatial_operator_3d.cpp
  src/operators/3d/distributed_adaptive_runtime_3d.cpp
  src/operators/3d/distributed_adaptive_br1_parabolic_operator_3d.cpp
  src/operators/3d/adaptive_br1_parabolic_operator_3d.cpp
  src/operators/3d/adaptive_hyperbolic_parabolic_operator_3d.cpp
  src/operators/3d/adaptive_spatial_operator_3d.cpp
  src/operators/3d/pressure_equilibrium_volume_integral_3d.cpp
  src/operators/3d/br1_parabolic_operator_3d.cpp
  src/operators/3d/hyperbolic_parabolic_operator_3d.cpp
  src/operators/3d/hyperbolic_parabolic_solver_3d.cpp
  src/operators/3d/parabolic_gradient_3d.cpp
  src/operators/3d/parabolic_local_kernels_3d.cpp
  src/operators/3d/solver_3d.cpp
  src/operators/3d/spatial_operator_3d.cpp
  src/operators/3d/surface_integral_3d.cpp
  src/operators/3d/volume_integral_3d.cpp
)

set(DGSEM2D_INDICATOR_SOURCES
  src/indicators/2d/amr_indicator_2d.cpp
  src/indicators/2d/loehner_indicator_2d.cpp
  src/indicators/2d/shock_indicator_2d.cpp
)

set(DGSEM3D_INDICATOR_SOURCES
  src/indicators/3d/shock_indicator_3d.cpp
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

set(DGSEM3D_TIME_SOURCES
  src/time/3d/adaptive_time_integrator_3d.cpp
  src/time/3d/distributed_adaptive_time_integrator_3d.cpp
  src/time/3d/hyperbolic_parabolic_time_integrator_3d.cpp
  src/time/3d/time_integrator_3d.cpp
)

set(DGSEM2D_STEADY_SOLVER_SOURCES
  src/solvers/2d/explicit_lts_solver_2d.cpp
  src/solvers/2d/lusgs_solver_2d.cpp
)

add_library(dgsem
  ${DGSEM_UTILS_SOURCES}
  ${DGSEM3D_IO_SOURCES}
  ${DGSEM1D_CORE_SOURCES}
  ${DGSEM2D_CORE_SOURCES}
  ${DGSEM3D_CORE_SOURCES}
  ${DGSEM1D_EQUATION_SOURCES}
  ${DGSEM2D_EQUATION_SOURCES}
  ${DGSEM3D_EQUATION_SOURCES}
  ${DGSEM1D_BOUNDARY_SOURCES}
  ${DGSEM2D_BOUNDARY_SOURCES}
  ${DGSEM3D_BOUNDARY_SOURCES}
  ${DGSEM1D_HYPERBOLIC_SOURCES}
  ${DGSEM2D_HYPERBOLIC_SOURCES}
  ${DGSEM3D_HYPERBOLIC_SOURCES}
  ${DGSEM2D_INDICATOR_SOURCES}
  ${DGSEM3D_INDICATOR_SOURCES}
  ${DGSEM1D_DISCRETIZATION_SOURCES}
  ${DGSEM2D_DISCRETIZATION_SOURCES}
  ${DGSEM3D_DISCRETIZATION_SOURCES}
  ${DGSEM2D_TIME_SOURCES}
  ${DGSEM3D_TIME_SOURCES}
  ${DGSEM2D_STEADY_SOLVER_SOURCES}
)

target_include_directories(dgsem PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(dgsem PUBLIC Eigen3::Eigen)
if (ZLIB_FOUND)
  target_link_libraries(dgsem PRIVATE ZLIB::ZLIB)
  target_compile_definitions(dgsem PUBLIC DGSEM_USE_ZLIB=1)
else()
  target_compile_definitions(dgsem PUBLIC DGSEM_USE_ZLIB=0)
endif()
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

add_dgsem_example(dgsem3d_amr_mesh_example examples/3d/mesh/main_3d_amr_mesh.cpp)
add_dgsem_example(dgsem3d_amr_mpi
  examples/3d/amr/main_3d_amr_mpi.cpp)
add_dgsem_example(dgsem3d_dynamic_amr_mpi
  examples/3d/amr/main_3d_amr_mpi.cpp)
target_compile_definitions(dgsem3d_dynamic_amr_mpi PRIVATE DGSEM_DYNAMIC_AMR_DEMO=1)
add_dgsem_example(dgsem3d_amr_smooth_convergence_mpi
  examples/3d/amr/main_3d_amr_mpi.cpp)
target_compile_definitions(dgsem3d_amr_smooth_convergence_mpi PRIVATE DGSEM_SMOOTH_AMR_STUDY=1)
add_dgsem_example(dgsem3d_amr_crossing_mpi
  examples/3d/amr/main_3d_amr_crossing_mpi.cpp)
add_dgsem_example(dgsem3d_shock_bubble_amr_initial_mpi
  examples/3d/amr/main_3d_shock_bubble_amr_initial_mpi.cpp)
add_dgsem_example(dgsem3d_planar_shock_bubble_amr_mpi
  examples/3d/navier_stokes/main_3d_planar_shock_bubble_amr_mpi.cpp)
add_dgsem_example(dgsem3d_pullin_air_helium_implosion_amr_mpi
  examples/3d/navier_stokes/main_3d_pullin_air_helium_implosion_amr_mpi.cpp)
add_dgsem_example(dgsem3d_wu_air_sf6_implosion_octant_amr_mpi
  examples/3d/navier_stokes/main_3d_wu_air_sf6_implosion_octant_amr_mpi.cpp)
add_dgsem_example(dgsem3d_wu_air_sf6_implosion_full_mpi
  examples/3d/navier_stokes/main_3d_wu_air_sf6_implosion_full_mpi.cpp)
add_dgsem_example(dgsem3d_wu_stretched_buffer_mpi
  examples/3d/navier_stokes/main_3d_wu_stretched_buffer_mpi.cpp)
add_dgsem_example(dgsem3d_amr_navier_stokes
  examples/3d/navier_stokes/main_3d_amr_navier_stokes.cpp)
add_dgsem_example(dgsem3d_amr_pressure_equilibrium
  examples/3d/euler/main_3d_amr_pressure_equilibrium.cpp)
add_dgsem_example(dgsem3d_amr_hyperbolic_convergence
  examples/3d/advection/main_3d_amr_hyperbolic_convergence.cpp)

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
add_dgsem_example(dgsem3d_cartesian_hex_mesh_example
  examples/3d/mesh/main_cartesian_hex_mesh_3d.cpp)
add_dgsem_example(dgsem3d_navier_stokes_mms_convergence
  examples/3d/navier_stokes/convergence_study_3d_navier_stokes_mms.cpp)
add_dgsem_example(dgsem3d_navier_stokes_mms_convergence_mpi
  examples/3d/navier_stokes/convergence_study_3d_navier_stokes_mms_mpi.cpp)
add_dgsem_example(dgsem3d_navier_stokes_steady_heat_conduction_mpi
  examples/3d/navier_stokes/main_3d_navier_stokes_steady_heat_conduction_mpi.cpp)
add_dgsem_example(dgsem3d_navier_stokes_couette_mpi
  examples/3d/navier_stokes/main_3d_navier_stokes_couette_mpi.cpp)
add_dgsem_example(dgsem3d_navier_stokes_poiseuille_mpi
  examples/3d/navier_stokes/main_3d_navier_stokes_poiseuille_mpi.cpp)
add_dgsem_example(dgsem3d_navier_stokes_viscous_taylor_green_mpi
  examples/3d/navier_stokes/main_3d_navier_stokes_viscous_taylor_green_mpi.cpp)
add_dgsem_example(dgsem3d_navier_stokes_open_boundary_mpi
  examples/3d/navier_stokes/main_3d_navier_stokes_open_boundary_mpi.cpp)
add_dgsem_example(dgsem3d_navier_stokes_wall_mms_convergence_mpi
  examples/3d/navier_stokes/convergence_study_3d_navier_stokes_wall_mms_mpi.cpp)
add_dgsem_example(dgsem3d_navier_stokes_shock_capturing_mpi
  examples/3d/navier_stokes/main_3d_navier_stokes_shock_capturing_mpi.cpp)
add_dgsem_example(dgsem3d_pressure_equilibrium_contact_mpi
  examples/3d/euler/main_3d_pressure_equilibrium_contact_mpi.cpp)
add_dgsem_example(dgsem3d_pressure_equilibrium_open_boundary_mpi
  examples/3d/navier_stokes/main_3d_pressure_equilibrium_open_boundary_mpi.cpp)
add_dgsem_example(dgsem3d_pressure_equilibrium_navier_stokes_mpi
  examples/3d/navier_stokes/main_3d_pressure_equilibrium_navier_stokes_mpi.cpp)
add_dgsem_example(dgsem3d_air_helium_mixing_layer_mpi
  examples/3d/navier_stokes/main_3d_air_helium_mixing_layer_mpi.cpp)
add_dgsem_example(dgsem3d_air_helium_mixing_reference_1d
  examples/3d/navier_stokes/main_air_helium_mixing_reference_1d.cpp)
add_dgsem_example(dgsem3d_air_helium_shock_interface_mpi
  examples/3d/navier_stokes/main_3d_air_helium_shock_interface_mpi.cpp)
add_dgsem_example(dgsem3d_planar_shock_bubble_mpi
  examples/3d/navier_stokes/main_3d_planar_shock_bubble_mpi.cpp)
add_dgsem_example(dgsem3d_spherical_implosion_reference_1d
  examples/3d/euler/main_spherical_implosion_reference_1d.cpp)
add_dgsem_example(dgsem3d_spherical_implosion_mpi
  examples/3d/euler/main_3d_spherical_implosion_mpi.cpp)
add_dgsem_example(dgsem3d_concentric_shock_bubble_reference_1d
  examples/3d/navier_stokes/main_concentric_shock_bubble_reference_1d.cpp)
add_dgsem_example(dgsem3d_concentric_shock_bubble_mpi
  examples/3d/navier_stokes/main_3d_concentric_shock_bubble_mpi.cpp)
add_dgsem_example(dgsem3d_pullin_air_helium_implosion_mpi
  examples/3d/navier_stokes/main_3d_pullin_air_helium_implosion_mpi.cpp)
add_dgsem_example(dgsem3d_curvilinear_hex_free_stream_example
  examples/3d/mesh/main_curvilinear_hex_free_stream_3d.cpp)
add_dgsem_example(dgsem3d_imported_hex_mesh_mpi_example
  examples/3d/mesh/main_imported_hex_mesh_mpi.cpp)
add_dgsem_example(dgsem3d_linear_advection_example
  examples/3d/advection/main_3d_linear_advection.cpp)
add_dgsem_example(dgsem3d_linear_advection_convergence
  examples/3d/advection/convergence_study_3d_linear_advection.cpp)
add_dgsem_example(dgsem3d_curvilinear_linear_advection_convergence_mpi
  examples/3d/advection/convergence_study_3d_curvilinear_linear_advection_mpi.cpp)
add_dgsem_example(dgsem3d_euler_isentropic_vortex_convergence_mpi
  examples/3d/euler/convergence_study_3d_euler_isentropic_vortex_mpi.cpp)
add_dgsem_example(dgsem3d_euler_tilted_vta_vortex_convergence_mpi
  examples/3d/euler/convergence_study_3d_euler_tilted_vta_vortex_mpi.cpp)
add_dgsem_example(dgsem3d_euler_williams_isentropic_vortex_mpi_example
  examples/3d/euler/main_3d_euler_williams_isentropic_vortex_mpi.cpp)
add_dgsem_example(dgsem3d_euler_primitive_mms_convergence_mpi
  examples/3d/euler/convergence_study_3d_euler_primitive_mms_mpi.cpp)
add_dgsem_example(dgsem3d_euler_sedov_blast_wave_mpi_example
  examples/3d/euler/main_3d_euler_sedov_blast_wave_mpi.cpp)
add_dgsem_example(dgsem3d_euler_sedov_pan_xu_mpi_example
  examples/3d/euler/main_3d_euler_sedov_pan_xu_mpi.cpp)
add_dgsem_example(dgsem3d_euler_spherical_riemann_mpi_example
  examples/3d/euler/main_3d_euler_spherical_riemann_mpi.cpp)
add_dgsem_example(dgsem3d_euler_parallel_wall_blast_mpi_example
  examples/3d/euler/main_3d_euler_parallel_wall_blast_mpi.cpp)
add_dgsem_example(dgsem3d_euler_taylor_green_vortex_mpi_example
  examples/3d/euler/main_3d_euler_taylor_green_vortex_mpi.cpp)
add_dgsem_example(dgsem3d_euler_shock_validation_mpi_example
  examples/3d/euler/main_3d_euler_shock_validation_mpi.cpp)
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
  add_dgsem_example(dgsem3d_linear_advection_mpi_example
    examples/3d/advection/main_3d_linear_advection_mpi.cpp)
  add_dgsem_example(dgsem3d_linear_advection_convergence_mpi
    examples/3d/advection/convergence_study_3d_linear_advection_mpi.cpp)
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
  add_dgsem_example(dgsem2d_imploding_shock_bubble_mpi
    examples/2d/navier_stokes/main_2d_imploding_shock_bubble_mpi.cpp)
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
