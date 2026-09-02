function(add_dgsem_regression_test target source label)
  add_executable(${target} ${source})
  target_link_libraries(${target} PRIVATE dgsem)
  target_include_directories(${target} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/..)
  target_compile_definitions(${target} PRIVATE
    DGSEM_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
  add_test(NAME ${target} COMMAND ${target})
  set_tests_properties(${target} PROPERTIES LABELS ${label})
endfunction()

if (DGSEM_ENABLE_MPI)
  function(add_dgsem_mpi_regression_test target source label num_procs)
    add_executable(${target} ${source})
    target_link_libraries(${target} PRIVATE dgsem)
    target_include_directories(${target} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/..)
    target_compile_definitions(${target} PRIVATE
      DGSEM_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
    add_test(NAME ${target}
      COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${num_procs}
              $<TARGET_FILE:${target}>)
    set_tests_properties(${target} PROPERTIES LABELS ${label})
    if (APPLE)
      set_tests_properties(${target} PROPERTIES
        ENVIRONMENT "HYDRA_IFACE=lo0;FI_PROVIDER=tcp")
    endif()
  endfunction()

  add_dgsem_mpi_regression_test(dgsem_test_mpi_environment
    ${CMAKE_CURRENT_SOURCE_DIR}/accuracy/mpi_environment.cpp
    accuracy
    2)

  add_dgsem_mpi_regression_test(dgsem_test_mpi_logger
    ${CMAKE_CURRENT_SOURCE_DIR}/accuracy/mpi_logger.cpp
    accuracy
    3)

  add_dgsem_mpi_regression_test(dgsem_test_static_element_partition_2d
    ${CMAKE_CURRENT_SOURCE_DIR}/accuracy/2d/static_element_partition_2d.cpp
    accuracy
    4)

  add_dgsem_mpi_regression_test(dgsem_test_static_local_mesh_2d
    ${CMAKE_CURRENT_SOURCE_DIR}/accuracy/2d/static_local_mesh_2d.cpp
    accuracy
    4)

  add_dgsem_mpi_regression_test(dgsem_test_euler_local_volume_rhs_2d
    ${CMAKE_CURRENT_SOURCE_DIR}/accuracy/2d/euler_local_volume_rhs_2d.cpp
    accuracy
    4)

  add_dgsem_mpi_regression_test(dgsem_test_euler_partitioned_rhs_2d
    ${CMAKE_CURRENT_SOURCE_DIR}/accuracy/2d/euler_partitioned_rhs_2d.cpp
    accuracy
    4)

  add_dgsem_mpi_regression_test(dgsem_test_lusgs_solver_2d_mpi
    ${CMAKE_CURRENT_SOURCE_DIR}/accuracy/2d/lusgs_solver_2d_mpi.cpp
    accuracy
    2)

  add_dgsem_mpi_regression_test(
    dgsem_test_explicit_lts_solver_2d_mpi
    ${CMAKE_CURRENT_SOURCE_DIR}/accuracy/2d/explicit_lts_solver_2d_mpi.cpp
    accuracy
    2)

  add_dgsem_mpi_regression_test(
    dgsem_test_distributed_adaptive_spatial_operator_2d
    ${CMAKE_CURRENT_SOURCE_DIR}/accuracy/2d/distributed_adaptive_spatial_operator_2d.cpp
    accuracy
    2)

  add_dgsem_mpi_regression_test(
    dgsem_test_distributed_adaptive_solver_2d
    ${CMAKE_CURRENT_SOURCE_DIR}/accuracy/2d/distributed_adaptive_solver_2d.cpp
    accuracy
    2)

  add_dgsem_mpi_regression_test(
    dgsem_test_distributed_navier_stokes_amr_accuracy_2d
    ${CMAKE_CURRENT_SOURCE_DIR}/accuracy/2d/distributed_navier_stokes_amr_accuracy_2d.cpp
    accuracy
    2)

  add_dgsem_mpi_regression_test(
    dgsem_test_distributed_amr_boundary_exchange_2d
    ${CMAKE_CURRENT_SOURCE_DIR}/accuracy/2d/distributed_amr_boundary_exchange_2d.cpp
    accuracy
    8)

  set_tests_properties(
    dgsem_test_distributed_adaptive_spatial_operator_2d
    dgsem_test_distributed_adaptive_solver_2d
    dgsem_test_distributed_amr_boundary_exchange_2d
    PROPERTIES TIMEOUT 30)
  set_tests_properties(
    dgsem_test_distributed_navier_stokes_amr_accuracy_2d
    PROPERTIES TIMEOUT 90)

  add_test(
    NAME dgsem_test_navier_stokes_viscous_shock_tube_amr_mpi_smoke
    COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2
            $<TARGET_FILE:dgsem2d_navier_stokes_viscous_shock_tube_amr_mpi_example>
            --root-nx 4
            --root-ny 2
            --degree 2
            --medium-level 1
            --max-level 1
            --amr-interval 1
            --cfl 0.02
            --cfl-parabolic 0.04
            --t-end 0.00001
            --analysis-interval 10
            --no-output
            --require-nonconforming)
  set_tests_properties(
    dgsem_test_navier_stokes_viscous_shock_tube_amr_mpi_smoke
    PROPERTIES LABELS robustness TIMEOUT 60)

  if (APPLE)
    set_tests_properties(
      dgsem_test_navier_stokes_viscous_shock_tube_amr_mpi_smoke
      PROPERTIES ENVIRONMENT "HYDRA_IFACE=lo0;FI_PROVIDER=tcp")
  endif()

  add_test(
    NAME dgsem_test_multicomponent_helium_bubble_amr_mpi_smoke
    COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2
            $<TARGET_FILE:dgsem2d_multicomponent_helium_bubble_amr_mpi_example>
            --root-nx 13
            --root-ny 4
            --degree 2
            --medium-level 1
            --max-level 1
            --amr-interval 1
            --coarsening-delay 1
            --cfl 0.05
            --t-end 1e-8
            --save-times-us 0.01
            --analysis-interval 10
            --no-output
            --require-amr)
  set_tests_properties(
    dgsem_test_multicomponent_helium_bubble_amr_mpi_smoke
    PROPERTIES LABELS robustness TIMEOUT 60)
  if (APPLE)
    set_tests_properties(
      dgsem_test_multicomponent_helium_bubble_amr_mpi_smoke
      PROPERTIES ENVIRONMENT "HYDRA_IFACE=lo0;FI_PROVIDER=tcp")
  endif()

  add_test(
    NAME dgsem_test_pressure_equilibrium_helium_bubble_amr_mpi_smoke
    COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2
            $<TARGET_FILE:dgsem2d_pressure_equilibrium_helium_bubble_amr_mpi_example>
            --root-nx 13
            --root-ny 4
            --degree 2
            --medium-level 1
            --max-level 1
            --amr-interval 1
            --coarsening-delay 1
            --cfl 0.02
            --t-end 1e-7
            --save-times-us 0.1
            --analysis-interval 10
            --no-output
            --require-amr)
  add_test(
    NAME dgsem_test_pressure_equilibrium_helium_bubble_flux_differencing_amr_mpi_smoke
    COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2
            $<TARGET_FILE:dgsem2d_pressure_equilibrium_helium_bubble_amr_mpi_example>
            --root-nx 13
            --root-ny 4
            --degree 2
            --medium-level 1
            --max-level 1
            --amr-interval 1
            --coarsening-delay 1
            --cfl 0.02
            --volume-integral flux-differencing
            --t-end 1e-7
            --save-times-us 0.1
            --analysis-interval 10
            --no-output
            --require-amr)
  add_test(
    NAME dgsem_test_pressure_equilibrium_helium_bubble_flux_differencing_hllc_theta_amr_mpi_smoke
    COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2
            $<TARGET_FILE:dgsem2d_pressure_equilibrium_helium_bubble_amr_mpi_example>
            --root-nx 13
            --root-ny 4
            --degree 2
            --medium-level 1
            --max-level 1
            --amr-interval 1
            --coarsening-delay 1
            --cfl 0.02
            --volume-integral flux-differencing
            --theta-interface-speed hllc-contact
            --t-end 1e-7
            --save-times-us 0.1
            --analysis-interval 10
            --no-output
            --require-amr)
  set_tests_properties(
    dgsem_test_pressure_equilibrium_helium_bubble_amr_mpi_smoke
    dgsem_test_pressure_equilibrium_helium_bubble_flux_differencing_amr_mpi_smoke
    dgsem_test_pressure_equilibrium_helium_bubble_flux_differencing_hllc_theta_amr_mpi_smoke
    PROPERTIES LABELS robustness TIMEOUT 60)
  if (APPLE)
    set_tests_properties(
      dgsem_test_pressure_equilibrium_helium_bubble_amr_mpi_smoke
      dgsem_test_pressure_equilibrium_helium_bubble_flux_differencing_amr_mpi_smoke
      dgsem_test_pressure_equilibrium_helium_bubble_flux_differencing_hllc_theta_amr_mpi_smoke
      PROPERTIES ENVIRONMENT "HYDRA_IFACE=lo0;FI_PROVIDER=tcp")
  endif()

  add_test(
    NAME dgsem_test_pressure_equilibrium_navier_stokes_helium_bubble_amr_mpi_smoke
    COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2
            $<TARGET_FILE:dgsem2d_pressure_equilibrium_navier_stokes_helium_bubble_amr_mpi_example>
            --root-nx 13
            --root-ny 4
            --degree 2
            --medium-level 1
            --max-level 1
            --amr-interval 1
            --coarsening-delay 1
            --cfl 0.02
            --cfl-parabolic 0.2
            --t-end 1e-7
            --save-times-us 0.1
            --analysis-interval 10
            --no-output
            --require-amr)
  add_test(
    NAME dgsem_test_pressure_equilibrium_navier_stokes_helium_bubble_flux_differencing_amr_mpi_smoke
    COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2
            $<TARGET_FILE:dgsem2d_pressure_equilibrium_navier_stokes_helium_bubble_amr_mpi_example>
            --root-nx 13
            --root-ny 4
            --degree 2
            --medium-level 1
            --max-level 1
            --amr-interval 1
            --coarsening-delay 1
            --cfl 0.02
            --cfl-parabolic 0.2
            --volume-integral flux-differencing
            --t-end 1e-7
            --save-times-us 0.1
            --analysis-interval 10
            --no-output
            --require-amr)
  add_test(
    NAME dgsem_test_pressure_equilibrium_navier_stokes_stage_one_fallback_amr_mpi_smoke
    COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2
            $<TARGET_FILE:dgsem2d_pressure_equilibrium_navier_stokes_helium_bubble_amr_mpi_example>
            --root-nx 13
            --root-ny 4
            --degree 2
            --medium-level 1
            --max-level 1
            --amr-interval 1
            --coarsening-delay 1
            --cfl 0.02
            --cfl-parabolic 0.2
            --transport-model constant
            --t-end 1e-7
            --save-times-us 0.1
            --analysis-interval 10
            --no-output
            --require-amr)
  add_test(
    NAME dgsem_test_pressure_equilibrium_navier_stokes_stage_two_sharp_diffusion_mpi_smoke
    COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2
            $<TARGET_FILE:dgsem2d_pressure_equilibrium_navier_stokes_helium_bubble_amr_mpi_example>
            --root-nx 13
            --root-ny 4
            --degree 2
            --medium-level 0
            --max-level 0
            --cfl 0.02
            --cfl-parabolic 0.2
            --t-end 1e-7
            --save-times-us 0.1
            --analysis-interval 10
            --no-output)
  set_tests_properties(
    dgsem_test_pressure_equilibrium_navier_stokes_helium_bubble_amr_mpi_smoke
    dgsem_test_pressure_equilibrium_navier_stokes_helium_bubble_flux_differencing_amr_mpi_smoke
    dgsem_test_pressure_equilibrium_navier_stokes_stage_one_fallback_amr_mpi_smoke
    dgsem_test_pressure_equilibrium_navier_stokes_stage_two_sharp_diffusion_mpi_smoke
    PROPERTIES LABELS robustness TIMEOUT 60)
  if (APPLE)
    set_tests_properties(
      dgsem_test_pressure_equilibrium_navier_stokes_helium_bubble_amr_mpi_smoke
      dgsem_test_pressure_equilibrium_navier_stokes_helium_bubble_flux_differencing_amr_mpi_smoke
      dgsem_test_pressure_equilibrium_navier_stokes_stage_one_fallback_amr_mpi_smoke
      dgsem_test_pressure_equilibrium_navier_stokes_stage_two_sharp_diffusion_mpi_smoke
      PROPERTIES ENVIRONMENT "HYDRA_IFACE=lo0;FI_PROVIDER=tcp")
  endif()
endif()

add_dgsem_regression_test(dgsem1d_test_advection_sine_accuracy
  ${CMAKE_CURRENT_SOURCE_DIR}/accuracy/1d/advection_sine_accuracy.cpp
  accuracy)

add_dgsem_regression_test(dgsem1d_test_euler_entropy_wave_accuracy
  ${CMAKE_CURRENT_SOURCE_DIR}/accuracy/1d/euler_entropy_wave_accuracy.cpp
  accuracy)

add_dgsem_regression_test(dgsem_test_mesh_2d
  ${CMAKE_CURRENT_SOURCE_DIR}/accuracy/2d/mesh_2d.cpp
  accuracy)

add_dgsem_regression_test(dgsem_test_amr_controller_constraints_2d
  ${CMAKE_CURRENT_SOURCE_DIR}/accuracy/2d/amr_controller_constraints_2d.cpp
  accuracy)

add_dgsem_regression_test(dgsem_test_amr_transaction_2d
  ${CMAKE_CURRENT_SOURCE_DIR}/accuracy/2d/amr_transaction_2d.cpp
  accuracy)

add_dgsem_regression_test(dgsem_test_amr_restart_2d
  ${CMAKE_CURRENT_SOURCE_DIR}/accuracy/2d/amr_restart_2d.cpp
  accuracy)

add_dgsem_regression_test(dgsem_test_adaptive_time_solver_2d
  ${CMAKE_CURRENT_SOURCE_DIR}/accuracy/2d/adaptive_time_solver_2d.cpp
  accuracy)

add_dgsem_regression_test(dgsem_test_amr_indicator_2d
  ${CMAKE_CURRENT_SOURCE_DIR}/accuracy/2d/amr_indicator_2d.cpp
  accuracy)

add_dgsem_regression_test(dgsem_test_adaptive_euler_positivity_2d
  ${CMAKE_CURRENT_SOURCE_DIR}/accuracy/2d/adaptive_euler_positivity_2d.cpp
  accuracy)

add_test(NAME dgsem_test_euler_weak_blast_wave_amr_smoke
  COMMAND $<TARGET_FILE:dgsem2d_euler_weak_blast_wave_amr_example>
          --root-nx 4
          --root-ny 4
          --degree 2
          --t-end 0.04
          --cfl 0.2
          --max-level 1
          --medium-level 1
          --medium-threshold 0.05
          --max-threshold 0.5
          --amr-interval 2
          --no-output
          --require-amr
          --require-nonconforming)
set_tests_properties(dgsem_test_euler_weak_blast_wave_amr_smoke PROPERTIES
  LABELS robustness
  TIMEOUT 60)

add_dgsem_regression_test(dgsem_test_spatial_operator_2d
  ${CMAKE_CURRENT_SOURCE_DIR}/accuracy/2d/spatial_operator_2d.cpp
  accuracy)

add_dgsem_regression_test(dgsem_test_euler_equation_2d
  ${CMAKE_CURRENT_SOURCE_DIR}/accuracy/2d/euler_equation_2d.cpp
  accuracy)

add_dgsem_regression_test(dgsem_test_multicomponent_euler_equation_2d
  ${CMAKE_CURRENT_SOURCE_DIR}/accuracy/2d/multicomponent_euler_equation_2d.cpp
  accuracy)

add_dgsem_regression_test(
  dgsem_test_pressure_equilibrium_multicomponent_euler_2d
  ${CMAKE_CURRENT_SOURCE_DIR}/accuracy/2d/pressure_equilibrium_multicomponent_euler_2d.cpp
  accuracy)

add_dgsem_regression_test(
  dgsem_test_pressure_equilibrium_volume_integral_2d
  ${CMAKE_CURRENT_SOURCE_DIR}/accuracy/2d/pressure_equilibrium_volume_integral_2d.cpp
  accuracy)

add_dgsem_regression_test(
  dgsem_test_pressure_equilibrium_multicomponent_navier_stokes_2d
  ${CMAKE_CURRENT_SOURCE_DIR}/accuracy/2d/pressure_equilibrium_multicomponent_navier_stokes_2d.cpp
  accuracy)

add_dgsem_regression_test(dgsem_test_euler_boundary_2d
  ${CMAKE_CURRENT_SOURCE_DIR}/accuracy/2d/euler_boundary_2d.cpp
  accuracy)

add_dgsem_regression_test(dgsem_test_multicomponent_euler_boundary_2d
  ${CMAKE_CURRENT_SOURCE_DIR}/accuracy/2d/multicomponent_euler_boundary_2d.cpp
  accuracy)

add_dgsem_regression_test(dgsem_test_parabolic_boundary_2d
  ${CMAKE_CURRENT_SOURCE_DIR}/accuracy/2d/parabolic_boundary_2d.cpp
  accuracy)

add_dgsem_regression_test(dgsem_test_adaptive_br1_parabolic_operator_2d
  ${CMAKE_CURRENT_SOURCE_DIR}/accuracy/2d/adaptive_br1_parabolic_operator_2d.cpp
  accuracy)

add_dgsem_regression_test(dgsem_test_hyperbolic_limiters_2d
  ${CMAKE_CURRENT_SOURCE_DIR}/accuracy/2d/hyperbolic_limiters_2d.cpp
  accuracy)

add_dgsem_regression_test(dgsem_test_hennemann_gassner_indicator_2d
  ${CMAKE_CURRENT_SOURCE_DIR}/accuracy/2d/hennemann_gassner_indicator_2d.cpp
  accuracy)

add_dgsem_regression_test(dgsem_test_time_integrator_2d
  ${CMAKE_CURRENT_SOURCE_DIR}/accuracy/2d/time_integrator_2d.cpp
  accuracy)

add_dgsem_regression_test(dgsem_test_lusgs_solver_2d
  ${CMAKE_CURRENT_SOURCE_DIR}/accuracy/2d/lusgs_solver_2d.cpp
  accuracy)

add_dgsem_regression_test(dgsem1d_test_sod_positivity
  ${CMAKE_CURRENT_SOURCE_DIR}/robustness/1d/sod_positivity.cpp
  robustness)

add_dgsem_regression_test(dgsem1d_test_lax_positivity
  ${CMAKE_CURRENT_SOURCE_DIR}/robustness/1d/lax_positivity.cpp
  robustness)
