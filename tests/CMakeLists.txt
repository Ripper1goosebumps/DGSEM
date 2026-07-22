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

add_dgsem_regression_test(dgsem_test_spatial_operator_2d
  ${CMAKE_CURRENT_SOURCE_DIR}/accuracy/2d/spatial_operator_2d.cpp
  accuracy)

add_dgsem_regression_test(dgsem_test_euler_equation_2d
  ${CMAKE_CURRENT_SOURCE_DIR}/accuracy/2d/euler_equation_2d.cpp
  accuracy)

add_dgsem_regression_test(dgsem_test_euler_boundary_2d
  ${CMAKE_CURRENT_SOURCE_DIR}/accuracy/2d/euler_boundary_2d.cpp
  accuracy)

add_dgsem_regression_test(dgsem_test_parabolic_boundary_2d
  ${CMAKE_CURRENT_SOURCE_DIR}/accuracy/2d/parabolic_boundary_2d.cpp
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
