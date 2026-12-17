function(add_dgsem_regression_test target source label)
  add_executable(${target} ${source})
  target_link_libraries(${target} PRIVATE dgsem)
  target_include_directories(${target} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/..)
  target_compile_definitions(${target} PRIVATE
    DGSEM_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
  add_test(NAME ${target} COMMAND ${target})
  set_tests_properties(${target} PROPERTIES LABELS ${label})
endfunction()

add_dgsem_regression_test(dgsem_test_wu_mirror_perturbation_3d
  ${CMAKE_CURRENT_SOURCE_DIR}/accuracy/3d/wu_mirror_perturbation_3d.cpp accuracy)
set_tests_properties(dgsem_test_wu_mirror_perturbation_3d PROPERTIES TIMEOUT 60 LABELS "accuracy;amr")

add_dgsem_regression_test(dgsem_test_wu_symmetry_3d
  ${CMAKE_CURRENT_SOURCE_DIR}/accuracy/3d/wu_symmetry_3d.cpp accuracy)
set_tests_properties(dgsem_test_wu_symmetry_3d PROPERTIES TIMEOUT 120 LABELS "accuracy;amr")
if(DGSEM_ENABLE_MPI)
  add_test(NAME dgsem_test_wu_symmetry_3d_mpi COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 3
    $<TARGET_FILE:dgsem_test_wu_symmetry_3d>)
  set_tests_properties(dgsem_test_wu_symmetry_3d_mpi PROPERTIES TIMEOUT 120 LABELS "accuracy;amr;mpi")
endif()

add_dgsem_regression_test(dgsem_test_wu_implosion_diagnostics_3d
  ${CMAKE_CURRENT_SOURCE_DIR}/accuracy/3d/wu_implosion_diagnostics_3d.cpp accuracy)
set_tests_properties(dgsem_test_wu_implosion_diagnostics_3d PROPERTIES TIMEOUT 60 LABELS "accuracy;amr")
add_test(NAME dgsem_test_wu_implosion_comparison_3d_smoke COMMAND ${CMAKE_COMMAND}
  "-DEXECUTABLE=$<TARGET_FILE:dgsem3d_wu_air_sf6_implosion_octant_amr_mpi>"
  "-DOUTPUT_BASE=${CMAKE_CURRENT_BINARY_DIR}/wu_comparison_smoke"
  -P ${CMAKE_CURRENT_SOURCE_DIR}/common/3d/verify_wu_implosion_comparison_3d.cmake)
set_tests_properties(dgsem_test_wu_implosion_comparison_3d_smoke PROPERTIES TIMEOUT 180 LABELS "accuracy;amr;smoke")
if(DGSEM_ENABLE_MPI)
  add_test(NAME dgsem_test_wu_implosion_diagnostics_3d_mpi COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 3
    $<TARGET_FILE:dgsem_test_wu_implosion_diagnostics_3d>)
  set_tests_properties(dgsem_test_wu_implosion_diagnostics_3d_mpi PROPERTIES TIMEOUT 60 LABELS "accuracy;amr;mpi")
  add_test(NAME dgsem_test_wu_implosion_comparison_3d_mpi_smoke COMMAND ${CMAKE_COMMAND}
    "-DEXECUTABLE=$<TARGET_FILE:dgsem3d_wu_air_sf6_implosion_octant_amr_mpi>"
    "-DOUTPUT_BASE=${CMAKE_CURRENT_BINARY_DIR}/wu_comparison_mpi_smoke"
    "-DMPIEXEC_EXEC=${MPIEXEC_EXECUTABLE}" "-DMPI_NP_FLAG=${MPIEXEC_NUMPROC_FLAG}"
    -P ${CMAKE_CURRENT_SOURCE_DIR}/common/3d/verify_wu_implosion_comparison_3d.cmake)
  set_tests_properties(dgsem_test_wu_implosion_comparison_3d_mpi_smoke PROPERTIES TIMEOUT 180 LABELS "accuracy;amr;mpi;smoke")
endif()

add_dgsem_regression_test(dgsem_test_stretched_buffer_3d
  ${CMAKE_CURRENT_SOURCE_DIR}/accuracy/3d/stretched_buffer_3d.cpp accuracy)
set_tests_properties(dgsem_test_stretched_buffer_3d PROPERTIES TIMEOUT 120 LABELS "accuracy;amr")
add_test(NAME dgsem_test_stretched_buffer_3d_smoke COMMAND ${CMAKE_COMMAND}
  "-DEXECUTABLE=$<TARGET_FILE:dgsem3d_wu_stretched_buffer_mpi>"
  "-DOUTPUT_BASE=${CMAKE_CURRENT_BINARY_DIR}/wu_buffer_smoke"
  -P ${CMAKE_CURRENT_SOURCE_DIR}/common/3d/verify_wu_buffer_output_3d.cmake)
set_tests_properties(dgsem_test_stretched_buffer_3d_smoke PROPERTIES TIMEOUT 180 LABELS "accuracy;amr;smoke")
if(DGSEM_ENABLE_MPI)
  add_test(NAME dgsem_test_stretched_buffer_3d_mpi COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 3
    $<TARGET_FILE:dgsem_test_stretched_buffer_3d>)
  set_tests_properties(dgsem_test_stretched_buffer_3d_mpi PROPERTIES TIMEOUT 120 LABELS "accuracy;amr;mpi")
  add_test(NAME dgsem_test_stretched_buffer_3d_mpi_smoke COMMAND ${CMAKE_COMMAND}
    "-DEXECUTABLE=$<TARGET_FILE:dgsem3d_wu_stretched_buffer_mpi>"
    "-DOUTPUT_BASE=${CMAKE_CURRENT_BINARY_DIR}/wu_buffer_mpi_smoke"
    "-DMPIEXEC_EXEC=${MPIEXEC_EXECUTABLE}" "-DMPI_NP_FLAG=${MPIEXEC_NUMPROC_FLAG}"
    -P ${CMAKE_CURRENT_SOURCE_DIR}/common/3d/verify_wu_buffer_output_3d.cmake)
  set_tests_properties(dgsem_test_stretched_buffer_3d_mpi_smoke PROPERTIES TIMEOUT 180 LABELS "accuracy;amr;mpi;smoke")
endif()

add_dgsem_regression_test(dgsem_test_wu_full_sphere_3d
  ${CMAKE_CURRENT_SOURCE_DIR}/accuracy/3d/wu_full_sphere_3d.cpp accuracy)
set_tests_properties(dgsem_test_wu_full_sphere_3d PROPERTIES TIMEOUT 100 LABELS "accuracy;amr")
add_test(NAME dgsem_test_wu_full_sphere_3d_smoke COMMAND ${CMAKE_COMMAND}
  "-DEXECUTABLE=$<TARGET_FILE:dgsem3d_wu_air_sf6_implosion_full_mpi>"
  "-DOUTPUT_BASE=${CMAKE_CURRENT_BINARY_DIR}/wu_sf6_full_smoke"
  -P ${CMAKE_CURRENT_SOURCE_DIR}/common/3d/verify_wu_full_sphere_3d.cmake)
set_tests_properties(dgsem_test_wu_full_sphere_3d_smoke PROPERTIES TIMEOUT 180 LABELS "accuracy;amr;smoke")
if(DGSEM_ENABLE_MPI)
  add_test(NAME dgsem_test_wu_full_sphere_3d_mpi COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 3
    $<TARGET_FILE:dgsem_test_wu_full_sphere_3d>)
  set_tests_properties(dgsem_test_wu_full_sphere_3d_mpi PROPERTIES TIMEOUT 100 LABELS "accuracy;amr;mpi")
  add_test(NAME dgsem_test_wu_full_sphere_3d_mpi_smoke COMMAND ${CMAKE_COMMAND}
    "-DEXECUTABLE=$<TARGET_FILE:dgsem3d_wu_air_sf6_implosion_full_mpi>"
    "-DOUTPUT_BASE=${CMAKE_CURRENT_BINARY_DIR}/wu_sf6_full_mpi_smoke"
    "-DMPIEXEC_EXEC=${MPIEXEC_EXECUTABLE}" "-DMPI_NP_FLAG=${MPIEXEC_NUMPROC_FLAG}"
    -P ${CMAKE_CURRENT_SOURCE_DIR}/common/3d/verify_wu_full_sphere_3d.cmake)
  set_tests_properties(dgsem_test_wu_full_sphere_3d_mpi_smoke PROPERTIES TIMEOUT 180 LABELS "accuracy;amr;mpi;smoke")
endif()

add_dgsem_regression_test(dgsem_test_wu_air_sf6_implosion_3d
  ${CMAKE_CURRENT_SOURCE_DIR}/accuracy/3d/wu_air_sf6_implosion_3d.cpp accuracy)
set_tests_properties(dgsem_test_wu_air_sf6_implosion_3d PROPERTIES TIMEOUT 100 LABELS "accuracy;amr")
add_test(NAME dgsem_test_wu_air_sf6_implosion_3d_smoke COMMAND ${CMAKE_COMMAND}
  "-DEXECUTABLE=$<TARGET_FILE:dgsem3d_wu_air_sf6_implosion_octant_amr_mpi>"
  "-DOUTPUT_BASE=${CMAKE_CURRENT_BINARY_DIR}/wu_sf6_octant_smoke"
  -P ${CMAKE_CURRENT_SOURCE_DIR}/common/3d/verify_wu_air_sf6_implosion_3d.cmake)
set_tests_properties(dgsem_test_wu_air_sf6_implosion_3d_smoke PROPERTIES TIMEOUT 180 LABELS "accuracy;amr;smoke")
if(DGSEM_ENABLE_MPI)
  add_test(NAME dgsem_test_wu_air_sf6_implosion_3d_mpi COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 3
    $<TARGET_FILE:dgsem_test_wu_air_sf6_implosion_3d>)
  set_tests_properties(dgsem_test_wu_air_sf6_implosion_3d_mpi PROPERTIES TIMEOUT 100 LABELS "accuracy;amr;mpi")
  add_test(NAME dgsem_test_wu_air_sf6_implosion_3d_mpi_smoke COMMAND ${CMAKE_COMMAND}
    "-DEXECUTABLE=$<TARGET_FILE:dgsem3d_wu_air_sf6_implosion_octant_amr_mpi>"
    "-DOUTPUT_BASE=${CMAKE_CURRENT_BINARY_DIR}/wu_sf6_octant_mpi_smoke"
    "-DMPIEXEC_EXEC=${MPIEXEC_EXECUTABLE}" "-DMPI_NP_FLAG=${MPIEXEC_NUMPROC_FLAG}"
    -P ${CMAKE_CURRENT_SOURCE_DIR}/common/3d/verify_wu_air_sf6_implosion_3d.cmake)
  set_tests_properties(dgsem_test_wu_air_sf6_implosion_3d_mpi_smoke PROPERTIES TIMEOUT 180 LABELS "accuracy;amr;mpi;smoke")
endif()

add_dgsem_regression_test(dgsem_test_adaptive_pullin_implosion_3d
  ${CMAKE_CURRENT_SOURCE_DIR}/accuracy/3d/adaptive_pullin_implosion_3d.cpp accuracy)
set_tests_properties(dgsem_test_adaptive_pullin_implosion_3d PROPERTIES TIMEOUT 120 LABELS "accuracy;amr")
add_test(NAME dgsem_test_pullin_implosion_amr_3d_smoke COMMAND ${CMAKE_COMMAND}
  "-DEXECUTABLE=$<TARGET_FILE:dgsem3d_pullin_air_helium_implosion_amr_mpi>"
  "-DOUTPUT_BASE=${CMAKE_CURRENT_BINARY_DIR}/pullin_implosion_amr_smoke"
  -P ${CMAKE_CURRENT_SOURCE_DIR}/common/3d/verify_pullin_implosion_amr_3d.cmake)
set_tests_properties(dgsem_test_pullin_implosion_amr_3d_smoke PROPERTIES TIMEOUT 450 LABELS "accuracy;amr;smoke")
if(DGSEM_ENABLE_MPI)
  add_test(NAME dgsem_test_adaptive_pullin_implosion_3d_mpi COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 3
    $<TARGET_FILE:dgsem_test_adaptive_pullin_implosion_3d>)
  set_tests_properties(dgsem_test_adaptive_pullin_implosion_3d_mpi PROPERTIES TIMEOUT 120 LABELS "accuracy;amr;mpi")
  add_test(NAME dgsem_test_pullin_implosion_amr_3d_mpi_smoke COMMAND ${CMAKE_COMMAND}
    "-DEXECUTABLE=$<TARGET_FILE:dgsem3d_pullin_air_helium_implosion_amr_mpi>"
    "-DOUTPUT_BASE=${CMAKE_CURRENT_BINARY_DIR}/pullin_implosion_amr_mpi_smoke"
    "-DMPIEXEC_EXEC=${MPIEXEC_EXECUTABLE}" "-DMPI_NP_FLAG=${MPIEXEC_NUMPROC_FLAG}"
    -P ${CMAKE_CURRENT_SOURCE_DIR}/common/3d/verify_pullin_implosion_amr_3d.cmake)
  set_tests_properties(dgsem_test_pullin_implosion_amr_3d_mpi_smoke PROPERTIES TIMEOUT 450 LABELS "accuracy;amr;mpi;smoke")
endif()

add_dgsem_regression_test(dgsem_test_adaptive_shock_bubble_evolution_3d
  ${CMAKE_CURRENT_SOURCE_DIR}/accuracy/3d/adaptive_shock_bubble_evolution_3d.cpp accuracy)
set_tests_properties(dgsem_test_adaptive_shock_bubble_evolution_3d PROPERTIES TIMEOUT 120 LABELS "accuracy;amr")
add_test(NAME dgsem_test_planar_shock_bubble_amr_3d_smoke COMMAND ${CMAKE_COMMAND}
  "-DEXECUTABLE=$<TARGET_FILE:dgsem3d_planar_shock_bubble_amr_mpi>"
  "-DOUTPUT_BASE=${CMAKE_CURRENT_BINARY_DIR}/planar_shock_bubble_amr_smoke"
  -P ${CMAKE_CURRENT_SOURCE_DIR}/common/3d/verify_planar_shock_bubble_amr_3d.cmake)
set_tests_properties(dgsem_test_planar_shock_bubble_amr_3d_smoke PROPERTIES TIMEOUT 350 LABELS "accuracy;amr;smoke")
if(DGSEM_ENABLE_MPI)
  add_test(NAME dgsem_test_adaptive_shock_bubble_evolution_3d_mpi COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 3
    $<TARGET_FILE:dgsem_test_adaptive_shock_bubble_evolution_3d>)
  set_tests_properties(dgsem_test_adaptive_shock_bubble_evolution_3d_mpi PROPERTIES TIMEOUT 120 LABELS "accuracy;amr;mpi")
  add_test(NAME dgsem_test_planar_shock_bubble_amr_3d_mpi_smoke COMMAND ${CMAKE_COMMAND}
    "-DEXECUTABLE=$<TARGET_FILE:dgsem3d_planar_shock_bubble_amr_mpi>"
    "-DOUTPUT_BASE=${CMAKE_CURRENT_BINARY_DIR}/planar_shock_bubble_amr_mpi_smoke"
    "-DMPIEXEC_EXEC=${MPIEXEC_EXECUTABLE}" "-DMPI_NP_FLAG=${MPIEXEC_NUMPROC_FLAG}"
    -P ${CMAKE_CURRENT_SOURCE_DIR}/common/3d/verify_planar_shock_bubble_amr_3d.cmake)
  set_tests_properties(dgsem_test_planar_shock_bubble_amr_3d_mpi_smoke PROPERTIES TIMEOUT 350 LABELS "accuracy;amr;mpi;smoke")
endif()

add_dgsem_regression_test(dgsem_test_shock_bubble_amr_3d
  ${CMAKE_CURRENT_SOURCE_DIR}/accuracy/3d/shock_bubble_amr_3d.cpp accuracy)
set_tests_properties(dgsem_test_shock_bubble_amr_3d PROPERTIES TIMEOUT 120 LABELS "accuracy;amr")
add_test(NAME dgsem_test_shock_bubble_amr_initial_3d_smoke COMMAND ${CMAKE_COMMAND}
  "-DEXECUTABLE=$<TARGET_FILE:dgsem3d_shock_bubble_amr_initial_mpi>"
  "-DOUTPUT_BASE=${CMAKE_CURRENT_BINARY_DIR}/shock_bubble_amr_initial_smoke"
  -P ${CMAKE_CURRENT_SOURCE_DIR}/common/3d/verify_shock_bubble_amr_initial_3d.cmake)
set_tests_properties(dgsem_test_shock_bubble_amr_initial_3d_smoke PROPERTIES TIMEOUT 150 LABELS "accuracy;amr;smoke")
if(DGSEM_ENABLE_MPI)
  add_test(NAME dgsem_test_shock_bubble_amr_3d_mpi COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 3
    $<TARGET_FILE:dgsem_test_shock_bubble_amr_3d>)
  set_tests_properties(dgsem_test_shock_bubble_amr_3d_mpi PROPERTIES TIMEOUT 120 LABELS "accuracy;amr;mpi")
  add_test(NAME dgsem_test_shock_bubble_amr_initial_3d_mpi_smoke COMMAND ${CMAKE_COMMAND}
    "-DEXECUTABLE=$<TARGET_FILE:dgsem3d_shock_bubble_amr_initial_mpi>"
    "-DOUTPUT_BASE=${CMAKE_CURRENT_BINARY_DIR}/shock_bubble_amr_initial_mpi_smoke"
    "-DMPIEXEC_EXEC=${MPIEXEC_EXECUTABLE}" "-DMPI_NP_FLAG=${MPIEXEC_NUMPROC_FLAG}"
    -P ${CMAKE_CURRENT_SOURCE_DIR}/common/3d/verify_shock_bubble_amr_initial_3d.cmake)
  set_tests_properties(dgsem_test_shock_bubble_amr_initial_3d_mpi_smoke PROPERTIES TIMEOUT 150 LABELS "accuracy;amr;mpi;smoke")
endif()

add_dgsem_regression_test(dgsem_test_amr_crossing_3d
  ${CMAKE_CURRENT_SOURCE_DIR}/accuracy/3d/amr_crossing_3d.cpp accuracy)
set_tests_properties(dgsem_test_amr_crossing_3d PROPERTIES TIMEOUT 120 LABELS "accuracy;amr")
add_test(NAME dgsem_test_amr_crossing_3d_smoke COMMAND ${CMAKE_COMMAND}
  "-DEXECUTABLE=$<TARGET_FILE:dgsem3d_amr_crossing_mpi>"
  "-DOUTPUT_BASE=${CMAKE_CURRENT_BINARY_DIR}/amr_crossing_smoke"
  -P ${CMAKE_CURRENT_SOURCE_DIR}/common/3d/verify_amr_crossing_3d.cmake)
set_tests_properties(dgsem_test_amr_crossing_3d_smoke PROPERTIES TIMEOUT 180 LABELS "accuracy;amr;smoke")
if(DGSEM_ENABLE_MPI)
  add_test(NAME dgsem_test_amr_crossing_3d_mpi COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 3
    $<TARGET_FILE:dgsem_test_amr_crossing_3d>)
  set_tests_properties(dgsem_test_amr_crossing_3d_mpi PROPERTIES TIMEOUT 120 LABELS "accuracy;amr;mpi")
  add_test(NAME dgsem_test_amr_crossing_3d_mpi_smoke COMMAND ${CMAKE_COMMAND}
    "-DEXECUTABLE=$<TARGET_FILE:dgsem3d_amr_crossing_mpi>"
    "-DOUTPUT_BASE=${CMAKE_CURRENT_BINARY_DIR}/amr_crossing_mpi_smoke"
    "-DMPIEXEC_EXEC=${MPIEXEC_EXECUTABLE}" "-DMPI_NP_FLAG=${MPIEXEC_NUMPROC_FLAG}"
    -P ${CMAKE_CURRENT_SOURCE_DIR}/common/3d/verify_amr_crossing_3d.cmake)
  set_tests_properties(dgsem_test_amr_crossing_3d_mpi_smoke PROPERTIES TIMEOUT 180 LABELS "accuracy;amr;mpi;smoke")
endif()

add_dgsem_regression_test(dgsem_test_adaptive_error_analysis_3d
  ${CMAKE_CURRENT_SOURCE_DIR}/accuracy/3d/adaptive_error_analysis_3d.cpp accuracy)
set_tests_properties(dgsem_test_adaptive_error_analysis_3d PROPERTIES TIMEOUT 100 LABELS "accuracy;amr")
add_test(NAME dgsem_test_amr_smooth_convergence_3d_smoke COMMAND ${CMAKE_COMMAND}
  "-DEXECUTABLE=$<TARGET_FILE:dgsem3d_amr_smooth_convergence_mpi>"
  "-DOUTPUT_BASE=${CMAKE_CURRENT_BINARY_DIR}/amr_smooth_convergence_smoke"
  -P ${CMAKE_CURRENT_SOURCE_DIR}/common/3d/verify_amr_smooth_convergence_3d.cmake)
set_tests_properties(dgsem_test_amr_smooth_convergence_3d_smoke PROPERTIES TIMEOUT 700 LABELS "accuracy;amr;smoke")
if(DGSEM_ENABLE_MPI)
  add_test(NAME dgsem_test_adaptive_error_analysis_3d_mpi COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 3
    $<TARGET_FILE:dgsem_test_adaptive_error_analysis_3d>)
  set_tests_properties(dgsem_test_adaptive_error_analysis_3d_mpi PROPERTIES TIMEOUT 100 LABELS "accuracy;amr;mpi")
  add_test(NAME dgsem_test_amr_smooth_convergence_3d_mpi_smoke COMMAND ${CMAKE_COMMAND}
    "-DEXECUTABLE=$<TARGET_FILE:dgsem3d_amr_smooth_convergence_mpi>"
    "-DOUTPUT_BASE=${CMAKE_CURRENT_BINARY_DIR}/amr_smooth_convergence_mpi_smoke"
    "-DMPIEXEC_EXEC=${MPIEXEC_EXECUTABLE}" "-DMPI_NP_FLAG=${MPIEXEC_NUMPROC_FLAG}"
    -P ${CMAKE_CURRENT_SOURCE_DIR}/common/3d/verify_amr_smooth_convergence_3d.cmake)
  set_tests_properties(dgsem_test_amr_smooth_convergence_3d_mpi_smoke PROPERTIES TIMEOUT 700 LABELS "accuracy;amr;mpi;smoke")
endif()

add_dgsem_regression_test(dgsem_test_distributed_amr_adaptation_3d
  ${CMAKE_CURRENT_SOURCE_DIR}/accuracy/3d/distributed_amr_adaptation_3d.cpp accuracy)
set_tests_properties(dgsem_test_distributed_amr_adaptation_3d PROPERTIES TIMEOUT 180 LABELS "accuracy;amr")
add_test(NAME dgsem_test_dynamic_amr_output_3d_smoke COMMAND ${CMAKE_COMMAND}
  "-DEXECUTABLE=$<TARGET_FILE:dgsem3d_dynamic_amr_mpi>"
  "-DOUTPUT_BASE=${CMAKE_CURRENT_BINARY_DIR}/dynamic_amr_output_smoke"
  -P ${CMAKE_CURRENT_SOURCE_DIR}/common/3d/verify_dynamic_amr_output_3d.cmake)
set_tests_properties(dgsem_test_dynamic_amr_output_3d_smoke PROPERTIES TIMEOUT 450 LABELS "accuracy;amr;smoke")
if(DGSEM_ENABLE_MPI)
  add_test(NAME dgsem_test_dynamic_amr_output_3d_mpi_smoke COMMAND ${CMAKE_COMMAND}
    "-DEXECUTABLE=$<TARGET_FILE:dgsem3d_dynamic_amr_mpi>"
    "-DOUTPUT_BASE=${CMAKE_CURRENT_BINARY_DIR}/dynamic_amr_mpi_output_smoke"
    "-DMPIEXEC_EXEC=${MPIEXEC_EXECUTABLE}" "-DMPI_NP_FLAG=${MPIEXEC_NUMPROC_FLAG}"
    -P ${CMAKE_CURRENT_SOURCE_DIR}/common/3d/verify_dynamic_amr_output_3d.cmake)
  set_tests_properties(dgsem_test_dynamic_amr_output_3d_mpi_smoke PROPERTIES TIMEOUT 450 LABELS "accuracy;amr;mpi;smoke")
  foreach(ranks 2 3 4)
    add_test(NAME dgsem_test_distributed_amr_adaptation_3d_mpi_${ranks}
      COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${ranks}
      $<TARGET_FILE:dgsem_test_distributed_amr_adaptation_3d>)
    set_tests_properties(dgsem_test_distributed_amr_adaptation_3d_mpi_${ranks}
      PROPERTIES TIMEOUT 180 LABELS "accuracy;amr;mpi")
  endforeach()
endif()

add_test(NAME dgsem_test_native_amr_output_3d_smoke COMMAND ${CMAKE_COMMAND}
  "-DEXECUTABLE=$<TARGET_FILE:dgsem3d_amr_mpi>"
  "-DOUTPUT_BASE=${CMAKE_CURRENT_BINARY_DIR}/native_amr_output_smoke"
  -P ${CMAKE_CURRENT_SOURCE_DIR}/common/3d/verify_native_amr_mpi_output_3d.cmake)
set_tests_properties(dgsem_test_native_amr_output_3d_smoke PROPERTIES TIMEOUT 300 LABELS "accuracy;amr;smoke")
if(DGSEM_ENABLE_MPI)
  add_test(NAME dgsem_test_native_amr_output_3d_mpi_smoke COMMAND ${CMAKE_COMMAND}
    "-DEXECUTABLE=$<TARGET_FILE:dgsem3d_amr_mpi>"
    "-DOUTPUT_BASE=${CMAKE_CURRENT_BINARY_DIR}/native_amr_mpi_output_smoke"
    "-DMPIEXEC_EXEC=${MPIEXEC_EXECUTABLE}" "-DMPI_NP_FLAG=${MPIEXEC_NUMPROC_FLAG}"
    -P ${CMAKE_CURRENT_SOURCE_DIR}/common/3d/verify_native_amr_mpi_output_3d.cmake)
  set_tests_properties(dgsem_test_native_amr_output_3d_mpi_smoke PROPERTIES TIMEOUT 300 LABELS "accuracy;amr;mpi;smoke")
endif()

add_dgsem_regression_test(dgsem_test_distributed_adaptive_solver_3d
  ${CMAKE_CURRENT_SOURCE_DIR}/accuracy/3d/distributed_adaptive_solver_3d.cpp accuracy)
set_tests_properties(dgsem_test_distributed_adaptive_solver_3d PROPERTIES TIMEOUT 150 LABELS "accuracy;amr")
if(DGSEM_ENABLE_MPI)
  foreach(ranks 2 3 4)
    add_test(NAME dgsem_test_distributed_adaptive_solver_3d_mpi_${ranks}
      COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${ranks}
      $<TARGET_FILE:dgsem_test_distributed_adaptive_solver_3d>)
    set_tests_properties(dgsem_test_distributed_adaptive_solver_3d_mpi_${ranks} PROPERTIES TIMEOUT 150 LABELS "accuracy;amr;mpi")
    if(APPLE)
      set_tests_properties(dgsem_test_distributed_adaptive_solver_3d_mpi_${ranks} PROPERTIES ENVIRONMENT "HYDRA_IFACE=lo0;FI_PROVIDER=tcp")
    endif()
  endforeach()
endif()

add_test(NAME dgsem_test_amr_navier_stokes_output_3d_smoke COMMAND ${CMAKE_COMMAND}
  "-DEXECUTABLE=$<TARGET_FILE:dgsem3d_amr_navier_stokes>"
  "-DOUTPUT_BASE=${CMAKE_CURRENT_BINARY_DIR}/amr_navier_stokes_output_smoke"
  -P ${CMAKE_CURRENT_SOURCE_DIR}/common/3d/verify_amr_navier_stokes_output_3d.cmake)
set_tests_properties(dgsem_test_amr_navier_stokes_output_3d_smoke PROPERTIES TIMEOUT 180 LABELS "accuracy;amr;smoke")

add_dgsem_regression_test(dgsem_test_adaptive_br1_parabolic_operator_3d
  ${CMAKE_CURRENT_SOURCE_DIR}/accuracy/3d/adaptive_br1_parabolic_operator_3d.cpp accuracy)
set_tests_properties(dgsem_test_adaptive_br1_parabolic_operator_3d PROPERTIES TIMEOUT 120 LABELS "accuracy;amr")

add_test(NAME dgsem_test_amr_pressure_equilibrium_output_3d_smoke COMMAND ${CMAKE_COMMAND}
  "-DEXECUTABLE=$<TARGET_FILE:dgsem3d_amr_pressure_equilibrium>"
  "-DOUTPUT_BASE=${CMAKE_CURRENT_BINARY_DIR}/amr_pressure_equilibrium_output_smoke"
  -P ${CMAKE_CURRENT_SOURCE_DIR}/common/3d/verify_amr_pressure_equilibrium_output_3d.cmake)
set_tests_properties(dgsem_test_amr_pressure_equilibrium_output_3d_smoke PROPERTIES TIMEOUT 150 LABELS "accuracy;amr;smoke")

add_dgsem_regression_test(dgsem_test_adaptive_pressure_equilibrium_3d
  ${CMAKE_CURRENT_SOURCE_DIR}/accuracy/3d/adaptive_pressure_equilibrium_3d.cpp accuracy)
set_tests_properties(dgsem_test_adaptive_pressure_equilibrium_3d PROPERTIES TIMEOUT 120 LABELS "accuracy;amr")

add_dgsem_regression_test(dgsem_test_adaptive_spatial_operator_3d
  ${CMAKE_CURRENT_SOURCE_DIR}/accuracy/3d/adaptive_spatial_operator_3d.cpp accuracy)
set_tests_properties(dgsem_test_adaptive_spatial_operator_3d PROPERTIES TIMEOUT 120 LABELS "accuracy;amr")
add_test(NAME dgsem_test_amr_hyperbolic_output_3d_smoke COMMAND ${CMAKE_COMMAND}
  "-DEXECUTABLE=$<TARGET_FILE:dgsem3d_amr_hyperbolic_convergence>"
  "-DOUTPUT_BASE=${CMAKE_CURRENT_BINARY_DIR}/amr_hyperbolic_output_smoke"
  -P ${CMAKE_CURRENT_SOURCE_DIR}/common/3d/verify_amr_hyperbolic_output_3d.cmake)
set_tests_properties(dgsem_test_amr_hyperbolic_output_3d_smoke PROPERTIES TIMEOUT 150 LABELS "accuracy;amr;smoke")

add_dgsem_regression_test(dgsem_test_amr_foundation_3d
  ${CMAKE_CURRENT_SOURCE_DIR}/accuracy/3d/amr_foundation_3d.cpp accuracy)
set_tests_properties(dgsem_test_amr_foundation_3d PROPERTIES TIMEOUT 120 LABELS "accuracy;amr")
add_test(NAME dgsem_test_amr_mesh_output_3d_smoke COMMAND ${CMAKE_COMMAND}
  "-DEXECUTABLE=$<TARGET_FILE:dgsem3d_amr_mesh_example>"
  "-DOUTPUT_BASE=${CMAKE_CURRENT_BINARY_DIR}/amr_mesh_output_smoke"
  -P ${CMAKE_CURRENT_SOURCE_DIR}/common/3d/verify_amr_mesh_output_3d.cmake)
set_tests_properties(dgsem_test_amr_mesh_output_3d_smoke PROPERTIES TIMEOUT 120 LABELS "accuracy;amr;smoke")

add_dgsem_regression_test(dgsem_test_pullin_air_helium_implosion_3d
  ${CMAKE_CURRENT_SOURCE_DIR}/accuracy/3d/pullin_air_helium_implosion_3d.cpp accuracy)
set_tests_properties(dgsem_test_pullin_air_helium_implosion_3d PROPERTIES TIMEOUT 120)
set(pullin_launcher "")
set(pullin_ranks 1)
if(DGSEM_ENABLE_MPI)
  set(pullin_launcher "${MPIEXEC_EXECUTABLE};${MPIEXEC_NUMPROC_FLAG};4")
  set(pullin_ranks 4)
endif()
add_test(NAME dgsem_test_pullin_air_helium_implosion_output_3d_smoke COMMAND ${CMAKE_COMMAND}
  "-DEXECUTABLE=$<TARGET_FILE:dgsem3d_pullin_air_helium_implosion_mpi>"
  "-DMPI_LAUNCHER=${pullin_launcher}" "-DRANKS=${pullin_ranks}"
  "-DOUTPUT_BASE=${CMAKE_CURRENT_BINARY_DIR}/pullin_air_helium_implosion_output_smoke"
  -P ${CMAKE_CURRENT_SOURCE_DIR}/common/3d/verify_pullin_air_helium_implosion_output_3d.cmake)
set_tests_properties(dgsem_test_pullin_air_helium_implosion_output_3d_smoke PROPERTIES LABELS "accuracy;smoke" TIMEOUT 180)
if(APPLE AND DGSEM_ENABLE_MPI)
  set_tests_properties(dgsem_test_pullin_air_helium_implosion_3d dgsem_test_pullin_air_helium_implosion_output_3d_smoke
    PROPERTIES ENVIRONMENT "HYDRA_IFACE=lo0;FI_PROVIDER=tcp")
endif()

add_dgsem_regression_test(dgsem_test_spherical_implosion_3d
  ${CMAKE_CURRENT_SOURCE_DIR}/accuracy/3d/spherical_implosion_3d.cpp accuracy)
set_tests_properties(dgsem_test_spherical_implosion_3d PROPERTIES TIMEOUT 120)
add_dgsem_regression_test(dgsem_test_spherical_implosion_ns_3d
  ${CMAKE_CURRENT_SOURCE_DIR}/accuracy/3d/spherical_implosion_ns_3d.cpp accuracy)
set_tests_properties(dgsem_test_spherical_implosion_ns_3d PROPERTIES TIMEOUT 120)
add_dgsem_regression_test(dgsem_test_concentric_shock_bubble_3d
  ${CMAKE_CURRENT_SOURCE_DIR}/accuracy/3d/concentric_shock_bubble_3d.cpp accuracy)
set_tests_properties(dgsem_test_concentric_shock_bubble_3d PROPERTIES TIMEOUT 120)
set(implosion_launcher "")
set(implosion_ranks 1)
if(DGSEM_ENABLE_MPI)
  set(implosion_launcher "${MPIEXEC_EXECUTABLE};${MPIEXEC_NUMPROC_FLAG};4")
  set(implosion_ranks 4)
endif()
add_test(NAME dgsem_test_spherical_implosion_output_3d_smoke COMMAND ${CMAKE_COMMAND}
  "-DEXECUTABLE=$<TARGET_FILE:dgsem3d_spherical_implosion_mpi>"
  "-DREFERENCE_EXECUTABLE=$<TARGET_FILE:dgsem3d_spherical_implosion_reference_1d>"
  "-DMPI_LAUNCHER=${implosion_launcher}" "-DRANKS=${implosion_ranks}"
  "-DOUTPUT_BASE=${CMAKE_CURRENT_BINARY_DIR}/spherical_implosion_output_smoke"
  -P ${CMAKE_CURRENT_SOURCE_DIR}/common/3d/verify_spherical_implosion_output_3d.cmake)
set_tests_properties(dgsem_test_spherical_implosion_output_3d_smoke PROPERTIES LABELS "accuracy;smoke" TIMEOUT 120)
add_test(NAME dgsem_test_concentric_shock_bubble_output_3d_smoke COMMAND ${CMAKE_COMMAND}
  "-DEXECUTABLE=$<TARGET_FILE:dgsem3d_concentric_shock_bubble_mpi>"
  "-DREFERENCE_EXECUTABLE=$<TARGET_FILE:dgsem3d_concentric_shock_bubble_reference_1d>"
  "-DBACKGROUND_EXECUTABLE=$<TARGET_FILE:dgsem3d_spherical_implosion_mpi>"
  "-DMPI_LAUNCHER=${implosion_launcher}" "-DRANKS=${implosion_ranks}"
  "-DOUTPUT_BASE=${CMAKE_CURRENT_BINARY_DIR}/concentric_shock_bubble_output_smoke"
  -P ${CMAKE_CURRENT_SOURCE_DIR}/common/3d/verify_concentric_shock_bubble_output_3d.cmake)
set_tests_properties(dgsem_test_concentric_shock_bubble_output_3d_smoke PROPERTIES LABELS "accuracy;smoke" TIMEOUT 180)
if(APPLE AND DGSEM_ENABLE_MPI)
  set_tests_properties(dgsem_test_spherical_implosion_3d dgsem_test_spherical_implosion_output_3d_smoke
    PROPERTIES ENVIRONMENT "HYDRA_IFACE=lo0;FI_PROVIDER=tcp")
endif()

add_dgsem_regression_test(dgsem_test_planar_shock_bubble_3d
  ${CMAKE_CURRENT_SOURCE_DIR}/accuracy/3d/planar_shock_bubble_3d.cpp accuracy)
set_tests_properties(dgsem_test_planar_shock_bubble_3d PROPERTIES TIMEOUT 120)
set(bubble_launcher "")
set(bubble_ranks 1)
if(DGSEM_ENABLE_MPI)
  set(bubble_launcher "${MPIEXEC_EXECUTABLE};${MPIEXEC_NUMPROC_FLAG};4")
  set(bubble_ranks 4)
endif()
add_test(NAME dgsem_test_planar_shock_bubble_output_3d_smoke COMMAND ${CMAKE_COMMAND}
  "-DEXECUTABLE=$<TARGET_FILE:dgsem3d_planar_shock_bubble_mpi>"
  "-DMPI_LAUNCHER=${bubble_launcher}" "-DRANKS=${bubble_ranks}"
  "-DOUTPUT_BASE=${CMAKE_CURRENT_BINARY_DIR}/planar_shock_bubble_output_smoke"
  -P ${CMAKE_CURRENT_SOURCE_DIR}/common/3d/verify_planar_shock_bubble_output_3d.cmake)
set_tests_properties(dgsem_test_planar_shock_bubble_output_3d_smoke PROPERTIES LABELS "accuracy;smoke" TIMEOUT 180)
if(APPLE AND DGSEM_ENABLE_MPI)
  set_tests_properties(dgsem_test_planar_shock_bubble_3d dgsem_test_planar_shock_bubble_output_3d_smoke
    PROPERTIES ENVIRONMENT "HYDRA_IFACE=lo0;FI_PROVIDER=tcp")
endif()

add_dgsem_regression_test(dgsem_test_pressure_equilibrium_open_boundary_3d
  ${CMAKE_CURRENT_SOURCE_DIR}/accuracy/3d/pressure_equilibrium_open_boundary_3d.cpp accuracy)
set_tests_properties(dgsem_test_pressure_equilibrium_open_boundary_3d PROPERTIES TIMEOUT 120)

set(pe_open_launcher "")
set(pe_open_ranks 1)
if(DGSEM_ENABLE_MPI)
  set(pe_open_launcher "${MPIEXEC_EXECUTABLE};${MPIEXEC_NUMPROC_FLAG};2")
  set(pe_open_ranks 2)
endif()
add_test(NAME dgsem_test_pressure_equilibrium_open_output_3d_smoke COMMAND ${CMAKE_COMMAND}
  "-DEXECUTABLE=$<TARGET_FILE:dgsem3d_pressure_equilibrium_open_boundary_mpi>"
  "-DMPI_LAUNCHER=${pe_open_launcher}" "-DRANKS=${pe_open_ranks}"
  "-DOUTPUT_BASE=${CMAKE_CURRENT_BINARY_DIR}/pe_open_output_smoke"
  -P ${CMAKE_CURRENT_SOURCE_DIR}/common/3d/verify_pressure_equilibrium_open_output_3d.cmake)
set_tests_properties(dgsem_test_pressure_equilibrium_open_output_3d_smoke PROPERTIES LABELS "accuracy;smoke" TIMEOUT 240)
if(APPLE AND DGSEM_ENABLE_MPI)
  set_tests_properties(dgsem_test_pressure_equilibrium_open_output_3d_smoke PROPERTIES
    ENVIRONMENT "HYDRA_IFACE=lo0;FI_PROVIDER=tcp;OMPI_MCA_btl=^tcp")
endif()

add_dgsem_regression_test(dgsem_test_pressure_equilibrium_mean_repair_3d
  ${CMAKE_CURRENT_SOURCE_DIR}/accuracy/3d/pressure_equilibrium_mean_repair_3d.cpp accuracy)
set_tests_properties(dgsem_test_pressure_equilibrium_mean_repair_3d PROPERTIES TIMEOUT 90)

add_dgsem_regression_test(dgsem_test_air_helium_shock_interface_3d
  ${CMAKE_CURRENT_SOURCE_DIR}/accuracy/3d/air_helium_shock_interface_3d.cpp accuracy)
set_tests_properties(dgsem_test_air_helium_shock_interface_3d PROPERTIES TIMEOUT 120)
set(air_he_shock_launcher "")
set(air_he_shock_ranks 1)
if(DGSEM_ENABLE_MPI)
  set(air_he_shock_launcher "${MPIEXEC_EXECUTABLE};${MPIEXEC_NUMPROC_FLAG};2")
  set(air_he_shock_ranks 2)
endif()
add_test(NAME dgsem_test_air_he_shock_output_3d_smoke COMMAND ${CMAKE_COMMAND}
  "-DEXECUTABLE=$<TARGET_FILE:dgsem3d_air_helium_shock_interface_mpi>"
  "-DMPI_LAUNCHER=${air_he_shock_launcher}" "-DRANKS=${air_he_shock_ranks}"
  "-DOUTPUT_BASE=${CMAKE_CURRENT_BINARY_DIR}/air_he_shock_output_smoke"
  -P ${CMAKE_CURRENT_SOURCE_DIR}/common/3d/verify_air_helium_shock_output_3d.cmake)
set_tests_properties(dgsem_test_air_he_shock_output_3d_smoke PROPERTIES LABELS "accuracy;smoke" TIMEOUT 180)
add_test(NAME dgsem_test_air_he_isolation_output_3d_smoke COMMAND ${CMAKE_COMMAND}
  "-DEXECUTABLE=$<TARGET_FILE:dgsem3d_air_helium_shock_interface_mpi>"
  "-DMPI_LAUNCHER=${air_he_shock_launcher}" "-DRANKS=${air_he_shock_ranks}"
  "-DOUTPUT_BASE=${CMAKE_CURRENT_BINARY_DIR}/air_he_isolation_output_smoke"
  -P ${CMAKE_CURRENT_SOURCE_DIR}/common/3d/verify_air_helium_isolation_3d.cmake)
set_tests_properties(dgsem_test_air_he_isolation_output_3d_smoke PROPERTIES LABELS "accuracy;smoke" TIMEOUT 180)
if(APPLE AND DGSEM_ENABLE_MPI)
  set_tests_properties(dgsem_test_air_he_shock_output_3d_smoke dgsem_test_air_he_isolation_output_3d_smoke
    PROPERTIES ENVIRONMENT "HYDRA_IFACE=lo0;FI_PROVIDER=tcp")
endif()

add_dgsem_regression_test(dgsem_test_air_helium_mixing_layer_3d
  ${CMAKE_CURRENT_SOURCE_DIR}/accuracy/3d/air_helium_mixing_layer_3d.cpp accuracy)
set_tests_properties(dgsem_test_air_helium_mixing_layer_3d PROPERTIES TIMEOUT 90)
add_executable(dgsem_verify_air_helium_mixing_output_3d accuracy/3d/air_helium_mixing_output_3d.cpp)
target_link_libraries(dgsem_verify_air_helium_mixing_output_3d PRIVATE dgsem)
target_include_directories(dgsem_verify_air_helium_mixing_output_3d PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/..)
set(air_he_mpiexec "")
if(DGSEM_ENABLE_MPI)
  set(air_he_mpiexec "${MPIEXEC_EXECUTABLE}")
endif()
add_test(NAME dgsem_test_air_he_output_3d_smoke COMMAND ${CMAKE_COMMAND}
  "-DEXECUTABLE=$<TARGET_FILE:dgsem3d_air_helium_mixing_layer_mpi>"
  "-DREFERENCE_EXECUTABLE=$<TARGET_FILE:dgsem3d_air_helium_mixing_reference_1d>"
  "-DVERIFIER=$<TARGET_FILE:dgsem_verify_air_helium_mixing_output_3d>"
  "-DMPIEXEC=${air_he_mpiexec}" "-DNUMPROC_FLAG=${MPIEXEC_NUMPROC_FLAG}"
  "-DOUTPUT_BASE=${CMAKE_CURRENT_BINARY_DIR}/air_he_output_smoke"
  -P ${CMAKE_CURRENT_SOURCE_DIR}/common/3d/verify_air_helium_mixing_output_3d.cmake)
set_tests_properties(dgsem_test_air_he_output_3d_smoke PROPERTIES LABELS "accuracy;smoke" TIMEOUT 240)
if(APPLE AND DGSEM_ENABLE_MPI)
  set_tests_properties(dgsem_test_air_he_output_3d_smoke PROPERTIES ENVIRONMENT "HYDRA_IFACE=lo0;FI_PROVIDER=tcp")
endif()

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

  add_dgsem_mpi_regression_test(dgsem_test_pullin_air_helium_implosion_mpi_3d
    ${CMAKE_CURRENT_SOURCE_DIR}/accuracy/3d/pullin_air_helium_implosion_3d.cpp accuracy 4)
  set_tests_properties(dgsem_test_pullin_air_helium_implosion_mpi_3d PROPERTIES TIMEOUT 120)

  add_dgsem_regression_test(dgsem_test_imploding_shock_bubble_2d
    ${CMAKE_CURRENT_SOURCE_DIR}/accuracy/2d/imploding_shock_bubble_2d.cpp accuracy)
  add_dgsem_mpi_regression_test(dgsem_test_imploding_shock_bubble_mpi_2d
    ${CMAKE_CURRENT_SOURCE_DIR}/accuracy/2d/imploding_shock_bubble_2d.cpp accuracy 4)
  set_tests_properties(dgsem_test_imploding_shock_bubble_2d dgsem_test_imploding_shock_bubble_mpi_2d
    PROPERTIES TIMEOUT 120)
  add_test(NAME dgsem_test_imploding_shock_bubble_output_2d_smoke COMMAND ${CMAKE_COMMAND}
    "-DEXECUTABLE=$<TARGET_FILE:dgsem2d_imploding_shock_bubble_mpi>"
    "-DMPI_LAUNCHER=${MPIEXEC_EXECUTABLE};${MPIEXEC_NUMPROC_FLAG};4" -DRANKS=4
    "-DOUTPUT_BASE=${CMAKE_CURRENT_BINARY_DIR}/imploding_shock_bubble_output_smoke"
    -P ${CMAKE_CURRENT_SOURCE_DIR}/common/2d/verify_imploding_shock_bubble_output_2d.cmake)
  set_tests_properties(dgsem_test_imploding_shock_bubble_output_2d_smoke PROPERTIES LABELS "accuracy;smoke" TIMEOUT 180)
  if(APPLE)
    set_tests_properties(dgsem_test_imploding_shock_bubble_2d dgsem_test_imploding_shock_bubble_output_2d_smoke
      PROPERTIES ENVIRONMENT "HYDRA_IFACE=lo0;FI_PROVIDER=tcp")
  endif()

  add_dgsem_mpi_regression_test(dgsem_test_planar_shock_bubble_mpi_3d
    ${CMAKE_CURRENT_SOURCE_DIR}/accuracy/3d/planar_shock_bubble_3d.cpp accuracy 4)
  set_tests_properties(dgsem_test_planar_shock_bubble_mpi_3d PROPERTIES TIMEOUT 120)
  add_dgsem_mpi_regression_test(dgsem_test_spherical_implosion_mpi_3d
    ${CMAKE_CURRENT_SOURCE_DIR}/accuracy/3d/spherical_implosion_3d.cpp accuracy 4)
  set_tests_properties(dgsem_test_spherical_implosion_mpi_3d PROPERTIES TIMEOUT 120)
  add_dgsem_mpi_regression_test(dgsem_test_spherical_implosion_ns_mpi_3d
    ${CMAKE_CURRENT_SOURCE_DIR}/accuracy/3d/spherical_implosion_ns_3d.cpp accuracy 4)
  set_tests_properties(dgsem_test_spherical_implosion_ns_mpi_3d PROPERTIES TIMEOUT 120)
  add_dgsem_mpi_regression_test(dgsem_test_concentric_shock_bubble_mpi_3d
    ${CMAKE_CURRENT_SOURCE_DIR}/accuracy/3d/concentric_shock_bubble_3d.cpp accuracy 4)
  set_tests_properties(dgsem_test_concentric_shock_bubble_mpi_3d PROPERTIES TIMEOUT 120)
  add_dgsem_mpi_regression_test(dgsem_test_pressure_equilibrium_open_boundary_mpi_3d
    ${CMAKE_CURRENT_SOURCE_DIR}/accuracy/3d/pressure_equilibrium_open_boundary_3d.cpp accuracy 4)
  set_tests_properties(dgsem_test_pressure_equilibrium_open_boundary_mpi_3d PROPERTIES TIMEOUT 120)
  add_dgsem_mpi_regression_test(dgsem_test_air_helium_shock_interface_mpi_3d
    ${CMAKE_CURRENT_SOURCE_DIR}/accuracy/3d/air_helium_shock_interface_3d.cpp accuracy 4)
  set_tests_properties(dgsem_test_air_helium_shock_interface_mpi_3d PROPERTIES TIMEOUT 120)
  add_dgsem_mpi_regression_test(dgsem_test_pressure_equilibrium_mean_repair_mpi_3d
    ${CMAKE_CURRENT_SOURCE_DIR}/accuracy/3d/pressure_equilibrium_mean_repair_3d.cpp accuracy 4)
  set_tests_properties(dgsem_test_pressure_equilibrium_mean_repair_mpi_3d PROPERTIES TIMEOUT 90)
  foreach(case x_1 x_2 x_4 y_4 z_4 p3_2 pure_1 pure_2 pure_4 purep3_2 puresharp_2 constant_2 inviscid_2 fullfv_2 rusanov_2 rk4_2 ck2n54_2 sharp_2 shock_2 contact_2 uniform_2)
    string(REPLACE "_" ";" parts ${case})
    list(GET parts 0 variant)
    list(GET parts 1 ranks)
    set(extra "")
    set(degree 2)
    set(normal_elements 6)
    set(transverse_elements 2)
    if(variant STREQUAL "y" OR variant STREQUAL "z")
      set(extra --direction=${variant})
    elseif(variant STREQUAL "constant" OR variant STREQUAL "inviscid")
      set(extra --transport=${variant})
    elseif(variant STREQUAL "p3")
      set(degree 3)
      set(normal_elements 80)
      set(transverse_elements 1)
    elseif(variant STREQUAL "pure" OR variant STREQUAL "puresharp" OR variant STREQUAL "purep3")
      set(extra --y-left=0 --y-right=1)
      if(variant STREQUAL "puresharp")
        list(APPEND extra --interface-width=0)
      elseif(variant STREQUAL "purep3")
        set(degree 3)
        set(normal_elements 10)
      endif()
    elseif(variant STREQUAL "fullfv")
      set(extra --mode=full-fv)
    elseif(variant STREQUAL "rusanov")
      set(extra --surface-flux=rusanov --fv-flux=rusanov --volume-form=standard --theta-speed=arithmetic)
    elseif(variant STREQUAL "rk4" OR variant STREQUAL "ck2n54")
      set(extra --integrator=${variant})
    elseif(variant STREQUAL "sharp")
      set(extra --interface-width=0)
    elseif(variant STREQUAL "shock" OR variant STREQUAL "contact" OR variant STREQUAL "uniform")
      set(extra --problem=${variant})
    endif()
    add_test(NAME dgsem_test_air_he_shock_${case}_smoke
      COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${ranks}
        $<TARGET_FILE:dgsem3d_air_helium_shock_interface_mpi>
        --degree=${degree} --normal-elements=${normal_elements} --transverse-elements=${transverse_elements}
        --t-end=0.00000002 --log-interval=0
        ${extra} --output-dir=${CMAKE_CURRENT_BINARY_DIR}/air_he_shock_${case}_smoke)
    set_tests_properties(dgsem_test_air_he_shock_${case}_smoke PROPERTIES LABELS "accuracy;smoke" TIMEOUT 90)
    if(APPLE)
      set_tests_properties(dgsem_test_air_he_shock_${case}_smoke PROPERTIES ENVIRONMENT "HYDRA_IFACE=lo0;FI_PROVIDER=tcp")
    endif()
  endforeach()

  foreach(case x_1 x_2 x_4 y_2 z_2 diagonal_4 constant_2 standard_2 rusanov_2 ssprk3_2 ck2n54_2 thermal_2 advected_2)
    string(REPLACE "_" ";" parts ${case})
    list(GET parts 0 variant)
    list(GET parts 1 ranks)
    set(direction x)
    set(transport chapman-enskog)
    set(form split)
    set(flux hllc)
    set(method rk4)
    set(temperature_amplitude 0)
    set(velocity 0,0,0)
    if(variant STREQUAL "y" OR variant STREQUAL "z" OR variant STREQUAL "diagonal")
      set(direction ${variant})
    elseif(variant STREQUAL "constant")
      set(transport constant)
    elseif(variant STREQUAL "standard")
      set(form standard)
    elseif(variant STREQUAL "rusanov")
      set(flux rusanov)
    elseif(variant STREQUAL "ssprk3" OR variant STREQUAL "ck2n54")
      set(method ${variant})
    elseif(variant STREQUAL "thermal")
      set(temperature_amplitude 0.05)
    elseif(variant STREQUAL "advected")
      set(direction diagonal)
      set(velocity 1,-2,3)
    endif()
    add_test(NAME dgsem_test_air_he_${case}_smoke
      COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${ranks}
        $<TARGET_FILE:dgsem3d_air_helium_mixing_layer_mpi>
        --degree=3 --meshes=3,6 --t-end=0.000000005 --layer-width=0.15 --y-low=0.2 --y-high=0.8
        --reference-points=16 --profile-points=32 --log-interval=0
        --direction=${direction} --transport=${transport} --volume-form=${form} --flux=${flux}
        --integrator=${method} --temperature-amplitude=${temperature_amplitude} --velocity=${velocity}
        --output-dir=${CMAKE_CURRENT_BINARY_DIR}/air_he_${case}_smoke)
    set_tests_properties(dgsem_test_air_he_${case}_smoke PROPERTIES LABELS "accuracy;smoke" TIMEOUT 120)
    if(APPLE)
      set_tests_properties(dgsem_test_air_he_${case}_smoke PROPERTIES ENVIRONMENT "HYDRA_IFACE=lo0;FI_PROVIDER=tcp")
    endif()
  endforeach()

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

  add_dgsem_mpi_regression_test(dgsem_test_linear_advection_mpi_3d
    ${CMAKE_CURRENT_SOURCE_DIR}/accuracy/3d/linear_advection_mpi_3d.cpp
    accuracy
    4)

  add_dgsem_mpi_regression_test(dgsem_test_pressure_equilibrium_equation_mpi_3d
    ${CMAKE_CURRENT_SOURCE_DIR}/accuracy/3d/pressure_equilibrium_equation_mpi_3d.cpp accuracy 4)
  set_tests_properties(dgsem_test_pressure_equilibrium_equation_mpi_3d PROPERTIES TIMEOUT 60)
  add_dgsem_mpi_regression_test(dgsem_test_pressure_equilibrium_discretization_mpi_3d
    ${CMAKE_CURRENT_SOURCE_DIR}/accuracy/3d/pressure_equilibrium_discretization_3d.cpp accuracy 4)
  set_tests_properties(dgsem_test_pressure_equilibrium_discretization_mpi_3d PROPERTIES TIMEOUT 120)
  add_dgsem_mpi_regression_test(dgsem_test_pressure_equilibrium_navier_stokes_mpi_3d
    ${CMAKE_CURRENT_SOURCE_DIR}/accuracy/3d/pressure_equilibrium_navier_stokes_3d.cpp accuracy 4)
  set_tests_properties(dgsem_test_pressure_equilibrium_navier_stokes_mpi_3d PROPERTIES TIMEOUT 120)
  foreach(case mms_1 mms_2 mms_4 diffusion_4 curved_2 dirichlet_2 hybrid_2 fullfv_2 standard_2 rusanov_2 ssprk3_2 ck2n54_2 mupr_2 molecular_2 isothermal_2 adiabatic_2)
    string(REPLACE "_" ";" parts ${case})
    list(GET parts 0 variant)
    list(GET parts 1 ranks)
    set(problem mms)
    set(geometry cartesian)
    set(boundary periodic)
    set(mode dg)
    set(form split)
    set(flux hllc)
    set(method rk4)
    set(transport constant)
    set(end_time 0.002)
    if(variant STREQUAL "diffusion")
      set(problem diffusion)
    elseif(variant STREQUAL "curved")
      set(geometry curvilinear)
    elseif(variant STREQUAL "dirichlet")
      set(boundary dirichlet)
    elseif(variant STREQUAL "hybrid")
      set(mode hybrid)
    elseif(variant STREQUAL "fullfv")
      set(mode full-fv)
    elseif(variant STREQUAL "standard")
      set(form standard)
    elseif(variant STREQUAL "rusanov")
      set(flux rusanov)
    elseif(variant STREQUAL "ssprk3" OR variant STREQUAL "ck2n54")
      set(method ${variant})
    elseif(variant STREQUAL "mupr")
      set(transport mu-pr)
    elseif(variant STREQUAL "molecular")
      set(problem uniform)
      set(transport chapman-enskog)
      set(end_time 0.000001)
    elseif(variant STREQUAL "isothermal" OR variant STREQUAL "adiabatic")
      set(problem uniform)
      set(boundary walls-${variant})
    endif()
    add_test(NAME dgsem_test_pe_ns_${case}_smoke
      COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${ranks}
        $<TARGET_FILE:dgsem3d_pressure_equilibrium_navier_stokes_mpi>
        --degree=3 --meshes=3,6 --t-end=${end_time} --log-interval=0 --problem=${problem}
        --geometry=${geometry} --boundary=${boundary} --mode=${mode} --volume-form=${form}
        --flux=${flux} --integrator=${method} --transport=${transport}
        --output-dir=${CMAKE_CURRENT_BINARY_DIR}/pe_ns_${case}_smoke)
    set_tests_properties(dgsem_test_pe_ns_${case}_smoke PROPERTIES LABELS "accuracy;smoke" TIMEOUT 120)
    if(APPLE)
      set_tests_properties(dgsem_test_pe_ns_${case}_smoke PROPERTIES ENVIRONMENT "HYDRA_IFACE=lo0;FI_PROVIDER=tcp")
    endif()
  endforeach()
  foreach(case sphere_1 sphere_2 sphere_4 plane_4 smooth_2 standard_2 fullfv_2 rusanov_2 contact_2 rk4_2 ck2n54_2)
    string(REPLACE "_" ";" parts ${case})
    list(GET parts 0 variant)
    list(GET parts 1 ranks)
    set(problem sphere)
    set(mode hybrid)
    set(form split)
    set(flux hllc)
    set(method ssprk3)
    set(theta_speed arithmetic)
    if(variant STREQUAL "plane")
      set(problem plane)
    elseif(variant STREQUAL "smooth")
      set(problem smooth)
      set(mode dg)
    elseif(variant STREQUAL "standard")
      set(form standard)
    elseif(variant STREQUAL "fullfv")
      set(mode full-fv)
    elseif(variant STREQUAL "rusanov")
      set(flux rusanov)
    elseif(variant STREQUAL "contact")
      set(theta_speed hllc-contact)
    elseif(variant STREQUAL "rk4" OR variant STREQUAL "ck2n54")
      set(method ${variant})
    endif()
    add_test(NAME dgsem_test_pe_contact_${case}_smoke
      COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${ranks}
        $<TARGET_FILE:dgsem3d_pressure_equilibrium_contact_mpi>
        --degree=2 --elements=4 --t-end=0.002 --log-interval=1 --problem=${problem}
        --mode=${mode} --volume-form=${form} --flux=${flux} --integrator=${method} --theta-speed=${theta_speed}
        --output-dir=${CMAKE_CURRENT_BINARY_DIR}/pe_contact_${case}_smoke)
    set_tests_properties(dgsem_test_pe_contact_${case}_smoke PROPERTIES LABELS "accuracy;smoke" TIMEOUT 90)
    if(APPLE)
      set_tests_properties(dgsem_test_pe_contact_${case}_smoke PROPERTIES ENVIRONMENT "HYDRA_IFACE=lo0;FI_PROVIDER=tcp")
    endif()
  endforeach()

  add_dgsem_mpi_regression_test(dgsem_test_navier_stokes_mpi_3d
    ${CMAKE_CURRENT_SOURCE_DIR}/accuracy/3d/navier_stokes_mpi_3d.cpp
    accuracy
    4)
  set_tests_properties(dgsem_test_navier_stokes_mpi_3d PROPERTIES TIMEOUT 90)

  add_dgsem_mpi_regression_test(dgsem_test_navier_stokes_shock_capturing_mpi_3d
    ${CMAKE_CURRENT_SOURCE_DIR}/accuracy/3d/navier_stokes_shock_capturing_3d.cpp accuracy 4)
  set_tests_properties(dgsem_test_navier_stokes_shock_capturing_mpi_3d PROPERTIES TIMEOUT 120)
  foreach(case sod_1 sod_2 sod_4 blast_4 fullfv_2 minmod_2 mc_2 rk4_2 ck2n54_2 zero_mu_2 ranocha_2 standard_2)
    string(REPLACE "_" ";" parts ${case})
    # zero_mu has three parts, all other variants have two.
    list(GET parts -1 ranks)
    set(problem sod)
    set(volume hybrid)
    set(reconstruction first-order)
    set(method ssprk3)
    set(low_flux rusanov)
    set(mu 0.001)
    if(case MATCHES "^blast")
      set(problem blast)
    elseif(case MATCHES "^fullfv")
      set(volume full-fv)
    elseif(case MATCHES "^minmod")
      set(reconstruction muscl-minmod)
    elseif(case MATCHES "^mc")
      set(reconstruction muscl-mc)
      set(low_flux hllc)
    elseif(case MATCHES "^rk4")
      set(method rk4)
    elseif(case MATCHES "^ck2n54")
      set(method ck2n54)
    elseif(case MATCHES "^zero_mu")
      set(mu 0)
    elseif(case MATCHES "^ranocha")
      set(volume ranocha)
      set(problem uniform)
    elseif(case MATCHES "^standard")
      set(volume standard)
      set(problem uniform)
    endif()
    add_test(NAME dgsem_test_ns_shock_${case}_smoke
      COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${ranks}
        $<TARGET_FILE:dgsem3d_navier_stokes_shock_capturing_mpi>
        --problem=${problem} --elements=4 --degree=3 --t-end=0.003 --log-interval=1
        --volume-form=${volume} --reconstruction=${reconstruction} --integrator=${method}
        --surface-flux=${low_flux} --fv-flux=${low_flux} --mu=${mu} --output-dir=)
    set_tests_properties(dgsem_test_ns_shock_${case}_smoke PROPERTIES LABELS "accuracy;smoke" TIMEOUT 90)
    if(APPLE)
      set_tests_properties(dgsem_test_ns_shock_${case}_smoke PROPERTIES ENVIRONMENT "HYDRA_IFACE=lo0;FI_PROVIDER=tcp")
    endif()
  endforeach()

  add_dgsem_mpi_regression_test(dgsem_test_navier_stokes_wall_mpi_3d
    ${CMAKE_CURRENT_SOURCE_DIR}/accuracy/3d/navier_stokes_wall_3d.cpp
    accuracy
    4)
  set_tests_properties(dgsem_test_navier_stokes_wall_mpi_3d PROPERTIES TIMEOUT 90)

  add_dgsem_mpi_regression_test(dgsem_test_navier_stokes_wall_mms_mpi_3d
    ${CMAKE_CURRENT_SOURCE_DIR}/accuracy/3d/navier_stokes_wall_mms_3d.cpp accuracy 4)
  set_tests_properties(dgsem_test_navier_stokes_wall_mms_mpi_3d PROPERTIES TIMEOUT 120)
  foreach(case isothermal_1 isothermal_2 isothermal_4 adiabatic_2 curvilinear_2 ssprk3_2 ck2n54_2 standard_2)
    string(REPLACE "_" ";" parts ${case})
    list(GET parts 0 variant)
    list(GET parts 1 ranks)
    set(thermal isothermal)
    set(geometry cartesian)
    set(method rk4)
    set(volume ranocha)
    if(variant STREQUAL "adiabatic")
      set(thermal adiabatic)
    elseif(variant STREQUAL "curvilinear")
      set(geometry curvilinear)
    elseif(variant STREQUAL "standard")
      set(volume standard)
    elseif(variant STREQUAL "ssprk3" OR variant STREQUAL "ck2n54")
      set(method ${variant})
    endif()
    add_test(NAME dgsem_test_navier_stokes_wall_mms_${case}_smoke
      COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${ranks}
        $<TARGET_FILE:dgsem3d_navier_stokes_wall_mms_convergence_mpi>
        --wall=${thermal} --geometry=${geometry} --degree=3 --meshes=3,6 --t-end=0.002
        --integrator=${method} --volume-form=${volume} --log-interval=2
        --output-dir=${CMAKE_CURRENT_BINARY_DIR}/wall_mms_${case}_smoke)
    set_tests_properties(dgsem_test_navier_stokes_wall_mms_${case}_smoke PROPERTIES LABELS "accuracy;smoke" TIMEOUT 90)
    if(APPLE)
      set_tests_properties(dgsem_test_navier_stokes_wall_mms_${case}_smoke PROPERTIES ENVIRONMENT "HYDRA_IFACE=lo0;FI_PROVIDER=tcp")
    endif()
  endforeach()

  add_dgsem_mpi_regression_test(dgsem_test_navier_stokes_open_boundary_mpi_3d
    ${CMAKE_CURRENT_SOURCE_DIR}/accuracy/3d/navier_stokes_open_boundary_3d.cpp accuracy 4)
  set_tests_properties(dgsem_test_navier_stokes_open_boundary_mpi_3d PROPERTIES TIMEOUT 120)

  foreach(case uniform_1 uniform_2 uniform_4 mms_2 channel_2 ssprk3_2 ck2n54_2 standard_2)
    string(REPLACE "_" ";" parts ${case})
    list(GET parts 0 problem)
    list(GET parts 1 ranks)
    set(method rk4)
    set(volume ranocha)
    if(problem STREQUAL "ssprk3" OR problem STREQUAL "ck2n54")
      set(method ${problem})
      set(problem channel)
    elseif(problem STREQUAL "standard")
      set(volume standard)
      set(problem channel)
    endif()
    add_test(NAME dgsem_test_navier_stokes_open_boundary_${case}_smoke
      COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${ranks}
        $<TARGET_FILE:dgsem3d_navier_stokes_open_boundary_mpi>
        --problem=${problem} --degree=3 --meshes=3,6 --t-end=0.002 --log-interval=2
        --integrator=${method} --volume-form=${volume}
        --output-dir=${CMAKE_CURRENT_BINARY_DIR}/ns_open_${case}_smoke)
    set_tests_properties(dgsem_test_navier_stokes_open_boundary_${case}_smoke PROPERTIES LABELS "accuracy;smoke" TIMEOUT 90)
    if(APPLE)
      set_tests_properties(dgsem_test_navier_stokes_open_boundary_${case}_smoke PROPERTIES ENVIRONMENT "HYDRA_IFACE=lo0;FI_PROVIDER=tcp")
    endif()
  endforeach()

  add_dgsem_mpi_regression_test(dgsem_test_steady_heat_conduction_mpi_3d
    ${CMAKE_CURRENT_SOURCE_DIR}/accuracy/3d/steady_heat_conduction_3d.cpp
    accuracy 4)
  set_tests_properties(dgsem_test_steady_heat_conduction_mpi_3d PROPERTIES TIMEOUT 90)

  add_dgsem_mpi_regression_test(dgsem_test_couette_flow_mpi_3d
    ${CMAKE_CURRENT_SOURCE_DIR}/accuracy/3d/couette_flow_3d.cpp
    accuracy 4)
  set_tests_properties(dgsem_test_couette_flow_mpi_3d PROPERTIES TIMEOUT 90)

  add_dgsem_mpi_regression_test(dgsem_test_poiseuille_flow_mpi_3d
    ${CMAKE_CURRENT_SOURCE_DIR}/accuracy/3d/poiseuille_flow_3d.cpp
    accuracy 4)
  set_tests_properties(dgsem_test_poiseuille_flow_mpi_3d PROPERTIES TIMEOUT 90)

  add_dgsem_mpi_regression_test(dgsem_test_viscous_taylor_green_mpi_3d
    ${CMAKE_CURRENT_SOURCE_DIR}/accuracy/3d/viscous_taylor_green_3d.cpp
    accuracy 4)
  set_tests_properties(dgsem_test_viscous_taylor_green_mpi_3d PROPERTIES TIMEOUT 90)

  foreach(case rk4_1 rk4_2 rk4_4 ssprk3_2 ck2n54_2 standard_2 hllc_2)
    string(REPLACE "_" ";" parts ${case})
    list(GET parts 0 method)
    list(GET parts 1 ranks)
    set(volume ranocha)
    set(surface ranocha-rusanov)
    if(method STREQUAL "standard")
      set(method rk4)
      set(volume standard)
      set(surface rusanov)
    elseif(method STREQUAL "hllc")
      set(method rk4)
      set(surface hllc)
    endif()
    add_test(NAME dgsem_test_viscous_taylor_green_mpi_3d_${case}_smoke
      COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${ranks}
        $<TARGET_FILE:dgsem3d_navier_stokes_viscous_taylor_green_mpi>
        --degree=3 --elements=3 --t-end=0.002 --log-interval=1 --integrator=${method}
        --volume-form=${volume} --surface-flux=${surface} --vtk=true
        --output-dir=${CMAKE_CURRENT_BINARY_DIR}/viscous_tgv_${case}_smoke)
    set_tests_properties(dgsem_test_viscous_taylor_green_mpi_3d_${case}_smoke
      PROPERTIES LABELS "accuracy;smoke" TIMEOUT 90)
    if(APPLE)
      set_tests_properties(dgsem_test_viscous_taylor_green_mpi_3d_${case}_smoke
        PROPERTIES ENVIRONMENT "HYDRA_IFACE=lo0;FI_PROVIDER=tcp")
    endif()
  endforeach()

  foreach(case rk4_1 rk4_2 rk4_4 ssprk3_2 ck2n54_2 standard_2)
    string(REPLACE "_" ";" parts ${case})
    list(GET parts 0 method)
    list(GET parts 1 ranks)
    set(volume ranocha)
    if(method STREQUAL "standard")
      set(method rk4)
      set(volume standard)
    endif()
    add_test(NAME dgsem_test_poiseuille_flow_mpi_3d_${case}_smoke
      COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${ranks}
        $<TARGET_FILE:dgsem3d_navier_stokes_poiseuille_mpi>
        --degree=3 --meshes=3,6 --t-end=0.002 --log-interval=2 --integrator=${method}
        --volume-form=${volume} --vtk=true
        --output-dir=${CMAKE_CURRENT_BINARY_DIR}/poiseuille_${case}_smoke)
    set_tests_properties(dgsem_test_poiseuille_flow_mpi_3d_${case}_smoke
      PROPERTIES LABELS "accuracy;smoke" TIMEOUT 90)
    if(APPLE)
      set_tests_properties(dgsem_test_poiseuille_flow_mpi_3d_${case}_smoke
        PROPERTIES ENVIRONMENT "HYDRA_IFACE=lo0;FI_PROVIDER=tcp")
    endif()
  endforeach()

  foreach(case rk4_1 rk4_2 rk4_4 ssprk3_2 ck2n54_2 standard_2)
    string(REPLACE "_" ";" parts ${case})
    list(GET parts 0 method)
    list(GET parts 1 ranks)
    set(volume ranocha)
    if(method STREQUAL "standard")
      set(method rk4)
      set(volume standard)
    endif()
    add_test(NAME dgsem_test_couette_flow_mpi_3d_${case}_smoke
      COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${ranks}
        $<TARGET_FILE:dgsem3d_navier_stokes_couette_mpi>
        --degree=3 --meshes=3,6 --t-end=0.002 --log-interval=2 --integrator=${method}
        --volume-form=${volume} --vtk=true
        --output-dir=${CMAKE_CURRENT_BINARY_DIR}/couette_${case}_smoke)
    set_tests_properties(dgsem_test_couette_flow_mpi_3d_${case}_smoke
      PROPERTIES LABELS "accuracy;smoke" TIMEOUT 90)
    if(APPLE)
      set_tests_properties(dgsem_test_couette_flow_mpi_3d_${case}_smoke
        PROPERTIES ENVIRONMENT "HYDRA_IFACE=lo0;FI_PROVIDER=tcp")
    endif()
  endforeach()

  foreach(case rk4_1 rk4_2 rk4_4 ssprk3_2 ck2n54_2 standard_2)
    string(REPLACE "_" ";" parts ${case})
    list(GET parts 0 method)
    list(GET parts 1 ranks)
    set(volume ranocha)
    if(method STREQUAL "standard")
      set(method rk4)
      set(volume standard)
    endif()
    add_test(NAME dgsem_test_steady_heat_conduction_mpi_3d_${case}_smoke
      COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${ranks}
        $<TARGET_FILE:dgsem3d_navier_stokes_steady_heat_conduction_mpi>
        --degree=3 --meshes=3,6 --t-end=0.002 --log-interval=2 --integrator=${method}
        --volume-form=${volume} --vtk=true
        --output-dir=${CMAKE_CURRENT_BINARY_DIR}/steady_heat_conduction_${case}_smoke)
    set_tests_properties(dgsem_test_steady_heat_conduction_mpi_3d_${case}_smoke
      PROPERTIES LABELS "accuracy;smoke" TIMEOUT 90)
    if(APPLE)
      set_tests_properties(dgsem_test_steady_heat_conduction_mpi_3d_${case}_smoke
        PROPERTIES ENVIRONMENT "HYDRA_IFACE=lo0;FI_PROVIDER=tcp")
    endif()
  endforeach()

  foreach(case rk4_1 rk4_2 rk4_4 ssprk3_2 ck2n54_2 standard_2 uneven_4)
    string(REPLACE "_" ";" parts ${case})
    list(GET parts 0 method)
    list(GET parts 1 ranks)
    set(volume ranocha)
    set(meshes 2,4)
    if(method STREQUAL "standard")
      set(method rk4)
      set(volume standard)
    elseif(method STREQUAL "uneven")
      set(method rk4)
      set(meshes 3,6)
    endif()
    add_test(NAME dgsem_test_navier_stokes_mms_mpi_3d_${case}_smoke
      COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${ranks}
        $<TARGET_FILE:dgsem3d_navier_stokes_mms_convergence_mpi>
        --degree=3 --meshes=${meshes} --t-end=0.002 --integrator=${method}
        --volume-form=${volume}
        --csv=${CMAKE_CURRENT_BINARY_DIR}/ns_mms_mpi_3d_${case}_smoke.csv)
    set_tests_properties(dgsem_test_navier_stokes_mms_mpi_3d_${case}_smoke
      PROPERTIES LABELS "accuracy;smoke" TIMEOUT 90)
    if(APPLE)
      set_tests_properties(dgsem_test_navier_stokes_mms_mpi_3d_${case}_smoke
        PROPERTIES ENVIRONMENT "HYDRA_IFACE=lo0;FI_PROVIDER=tcp")
    endif()
  endforeach()

  foreach(case rk4_1 rk4_2 rk4_4 ssprk3_2 ck2n54_2 standard_2 subparametric_4 superparametric_4)
    string(REPLACE "_" ";" parts ${case})
    list(GET parts 0 method)
    list(GET parts 1 ranks)
    set(volume ranocha)
    set(geometry_degree 3)
    if(method STREQUAL "standard")
      set(method rk4)
      set(volume standard)
    elseif(method STREQUAL "subparametric")
      set(method rk4)
      set(geometry_degree 2)
    elseif(method STREQUAL "superparametric")
      set(method rk4)
      set(geometry_degree 4)
    endif()
    add_test(NAME dgsem_test_navier_stokes_curved_mms_mpi_3d_${case}_smoke
      COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${ranks}
        $<TARGET_FILE:dgsem3d_navier_stokes_mms_convergence_mpi>
        --degree=3 --meshes=3,6 --t-end=0.002 --integrator=${method}
        --volume-form=${volume} --geometry=curvilinear --geometry-degree=${geometry_degree}
        --csv=${CMAKE_CURRENT_BINARY_DIR}/ns_curved_mms_mpi_3d_${case}_smoke.csv)
    set_tests_properties(dgsem_test_navier_stokes_curved_mms_mpi_3d_${case}_smoke
      PROPERTIES LABELS "accuracy;smoke" TIMEOUT 90)
    if(APPLE)
      set_tests_properties(dgsem_test_navier_stokes_curved_mms_mpi_3d_${case}_smoke
        PROPERTIES ENVIRONMENT "HYDRA_IFACE=lo0;FI_PROVIDER=tcp")
    endif()
  endforeach()

  add_dgsem_mpi_regression_test(dgsem_test_mpi_vtu_output_3d
    ${CMAKE_CURRENT_SOURCE_DIR}/accuracy/3d/mpi_vtu_output_3d.cpp
    accuracy
    4)

  add_dgsem_mpi_regression_test(dgsem_test_unstructured_hex_mesh_mpi_3d
    ${CMAKE_CURRENT_SOURCE_DIR}/accuracy/3d/unstructured_hex_mesh_mpi_3d.cpp
    accuracy
    4)

  add_dgsem_mpi_regression_test(dgsem_test_curvilinear_free_stream_mpi_3d
    ${CMAKE_CURRENT_SOURCE_DIR}/accuracy/3d/curvilinear_free_stream_mpi_3d.cpp
    accuracy
    4)

  add_dgsem_mpi_regression_test(dgsem_test_euler_positivity_mpi_3d
    ${CMAKE_CURRENT_SOURCE_DIR}/accuracy/3d/euler_positivity_mpi_3d.cpp
    accuracy
    4)

  add_dgsem_mpi_regression_test(dgsem_test_spherical_riemann_mpi_3d
    ${CMAKE_CURRENT_SOURCE_DIR}/accuracy/3d/spherical_riemann_3d.cpp
    robustness
    4)
  set_tests_properties(dgsem_test_spherical_riemann_mpi_3d
    PROPERTIES TIMEOUT 60)

  add_dgsem_mpi_regression_test(dgsem_test_parallel_wall_blast_mpi_3d
    ${CMAKE_CURRENT_SOURCE_DIR}/accuracy/3d/parallel_wall_blast_3d.cpp
    robustness
    4)
  set_tests_properties(dgsem_test_parallel_wall_blast_mpi_3d
    PROPERTIES TIMEOUT 60)

  add_dgsem_mpi_regression_test(dgsem_test_taylor_green_vortex_mpi_3d
    ${CMAKE_CURRENT_SOURCE_DIR}/accuracy/3d/taylor_green_vortex_3d.cpp
    accuracy
    4)
  set_tests_properties(dgsem_test_taylor_green_vortex_mpi_3d PROPERTIES TIMEOUT 90)

  add_dgsem_mpi_regression_test(dgsem_test_sedov_pan_xu_mpi_3d
    ${CMAKE_CURRENT_SOURCE_DIR}/accuracy/3d/sedov_pan_xu_3d.cpp
    robustness
    4)
  set_tests_properties(dgsem_test_sedov_pan_xu_mpi_3d PROPERTIES TIMEOUT 60)

  add_dgsem_mpi_regression_test(
    dgsem_test_hennemann_gassner_indicator_mpi_3d
    ${CMAKE_CURRENT_SOURCE_DIR}/accuracy/3d/hennemann_gassner_indicator_mpi_3d.cpp
    accuracy
    4)

  add_dgsem_mpi_regression_test(
    dgsem_test_shock_capturing_volume_integral_mpi_3d
    ${CMAKE_CURRENT_SOURCE_DIR}/accuracy/3d/shock_capturing_volume_integral_mpi_3d.cpp
    accuracy
    4)

  add_test(NAME dgsem_test_curvilinear_advection_convergence_mpi_3d_smoke
    COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 4
            $<TARGET_FILE:dgsem3d_curvilinear_linear_advection_convergence_mpi>
            ${CMAKE_CURRENT_BINARY_DIR}/curvilinear_advection_convergence_smoke.csv
            2 2,4 0.02 0.12)
  set_tests_properties(
    dgsem_test_curvilinear_advection_convergence_mpi_3d_smoke
    PROPERTIES LABELS accuracy TIMEOUT 30)
  if (APPLE)
    set_tests_properties(
      dgsem_test_curvilinear_advection_convergence_mpi_3d_smoke
      PROPERTIES ENVIRONMENT "HYDRA_IFACE=lo0;FI_PROVIDER=tcp")
  endif()

  add_test(NAME dgsem_test_euler_isentropic_vortex_mpi_3d_smoke
    COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 4
            $<TARGET_FILE:dgsem3d_euler_isentropic_vortex_convergence_mpi>
            ${CMAKE_CURRENT_BINARY_DIR}/isentropic_vortex_3d_mpi_smoke.csv
            2 2,4 0.002 0.05 none standard)
  set_tests_properties(
    dgsem_test_euler_isentropic_vortex_mpi_3d_smoke
    PROPERTIES LABELS accuracy TIMEOUT 60)
  if (APPLE)
    set_tests_properties(
      dgsem_test_euler_isentropic_vortex_mpi_3d_smoke
      PROPERTIES ENVIRONMENT "HYDRA_IFACE=lo0;FI_PROVIDER=tcp")
  endif()

  add_test(NAME dgsem_test_euler_tilted_vta_vortex_mpi_3d_smoke
    COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 4
            $<TARGET_FILE:dgsem3d_euler_tilted_vta_vortex_convergence_mpi>
            ${CMAKE_CURRENT_BINARY_DIR}/tilted_vta_vortex_3d_mpi_smoke.csv
            3 2,4 0.002 0.05 ranocha)
  set_tests_properties(
    dgsem_test_euler_tilted_vta_vortex_mpi_3d_smoke
    PROPERTIES LABELS accuracy TIMEOUT 60)
  if (APPLE)
    set_tests_properties(
      dgsem_test_euler_tilted_vta_vortex_mpi_3d_smoke
      PROPERTIES ENVIRONMENT "HYDRA_IFACE=lo0;FI_PROVIDER=tcp")
  endif()

  add_test(NAME dgsem_test_euler_williams_isentropic_vortex_mpi_3d_smoke
    COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 4
            $<TARGET_FILE:dgsem3d_euler_williams_isentropic_vortex_mpi_example>
            --degree 2
            --elements 2,4
            --t-end 0.002
            --base-cfl 0.05
            --vortex-strength 0.4
            --analysis-interval 10
            --output-dir ${CMAKE_CURRENT_BINARY_DIR}/williams_vortex_3d_mpi_smoke
            --no-vtk)
  set_tests_properties(
    dgsem_test_euler_williams_isentropic_vortex_mpi_3d_smoke
    PROPERTIES LABELS accuracy TIMEOUT 60)
  if (APPLE)
    set_tests_properties(
      dgsem_test_euler_williams_isentropic_vortex_mpi_3d_smoke
      PROPERTIES ENVIRONMENT "HYDRA_IFACE=lo0;FI_PROVIDER=tcp")
  endif()

  add_test(NAME dgsem_test_euler_primitive_mms_mpi_3d_smoke
    COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 4
            $<TARGET_FILE:dgsem3d_euler_primitive_mms_convergence_mpi>
            ${CMAKE_CURRENT_BINARY_DIR}/primitive_mms_3d_mpi_smoke.csv
            2 2,4 0.002 0.05 cartesian)
  set_tests_properties(
    dgsem_test_euler_primitive_mms_mpi_3d_smoke
    PROPERTIES LABELS accuracy TIMEOUT 60)
  if (APPLE)
    set_tests_properties(
      dgsem_test_euler_primitive_mms_mpi_3d_smoke
      PROPERTIES ENVIRONMENT "HYDRA_IFACE=lo0;FI_PROVIDER=tcp")
  endif()

  add_test(NAME dgsem_test_euler_sedov_blast_wave_mpi_3d_smoke
    COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 4
            $<TARGET_FILE:dgsem3d_euler_sedov_blast_wave_mpi_example>
            --elements 4
            --degree 2
            --cfl 0.03
            --t-end 0.0001
            --blast-radius 0.6
            --analysis-interval 10
            --output-dir ${CMAKE_CURRENT_BINARY_DIR}/sedov_3d_mpi_smoke
            --no-vtk)
  set_tests_properties(
    dgsem_test_euler_sedov_blast_wave_mpi_3d_smoke
    PROPERTIES LABELS robustness TIMEOUT 60)
  if (APPLE)
    set_tests_properties(
      dgsem_test_euler_sedov_blast_wave_mpi_3d_smoke
      PROPERTIES ENVIRONMENT "HYDRA_IFACE=lo0;FI_PROVIDER=tcp")
  endif()

  function(add_dgsem_shock_validation_mpi_smoke problem)
    string(REPLACE "-" "_" problem_target ${problem})
    add_test(NAME dgsem_test_euler_${problem_target}_mpi_3d_smoke
      COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 4
              $<TARGET_FILE:dgsem3d_euler_shock_validation_mpi_example>
              --problem ${problem}
              --elements 4
              --degree 2
              --cfl 0.02
              --t-end 0.0001
              --analysis-interval 10
              --output-dir
              ${CMAKE_CURRENT_BINARY_DIR}/${problem_target}_3d_mpi_smoke
              --no-vtk)
    set_tests_properties(
      dgsem_test_euler_${problem_target}_mpi_3d_smoke
      PROPERTIES LABELS robustness TIMEOUT 60)
    if (APPLE)
      set_tests_properties(
        dgsem_test_euler_${problem_target}_mpi_3d_smoke
        PROPERTIES ENVIRONMENT "HYDRA_IFACE=lo0;FI_PROVIDER=tcp")
    endif()
  endfunction()

  add_dgsem_shock_validation_mpi_smoke(tilted-sod)
  add_dgsem_shock_validation_mpi_smoke(tilted-lax)
  add_dgsem_shock_validation_mpi_smoke(riemann-3d)
  add_dgsem_shock_validation_mpi_smoke(shock-entropy)
  add_dgsem_shock_validation_mpi_smoke(shock-vortex)

  add_test(NAME dgsem_test_euler_full_fv_muscl_mpi_3d_smoke
    COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 4
            $<TARGET_FILE:dgsem3d_euler_shock_validation_mpi_example>
            --problem tilted-sod
            --elements 4
            --degree 2
            --cfl 0.02
            --t-end 0.0001
            --volume-mode full-fv
            --reconstruction muscl-minmod
            --low-order-flux rusanov
            --analysis-interval 10
            --output-dir
            ${CMAKE_CURRENT_BINARY_DIR}/full_fv_muscl_3d_mpi_smoke
            --no-vtk)
  set_tests_properties(
    dgsem_test_euler_full_fv_muscl_mpi_3d_smoke
    PROPERTIES LABELS robustness TIMEOUT 60)
  if (APPLE)
    set_tests_properties(
      dgsem_test_euler_full_fv_muscl_mpi_3d_smoke
      PROPERTIES ENVIRONMENT "HYDRA_IFACE=lo0;FI_PROVIDER=tcp")
  endif()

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

function(add_dgsem_output_smoke_3d name target problem)
  set(mpi_launcher "")
  if (DGSEM_ENABLE_MPI)
    set(mpi_launcher "${MPIEXEC_EXECUTABLE};${MPIEXEC_NUMPROC_FLAG};2")
  endif()
  add_test(NAME ${name}
    COMMAND ${CMAKE_COMMAND}
            "-DEXECUTABLE=$<TARGET_FILE:${target}>"
            "-DMPI_LAUNCHER=${mpi_launcher}"
            "-DPROBLEM=${problem}"
            "-DOUTPUT_BASE=${CMAKE_CURRENT_BINARY_DIR}/${name}"
            -P ${CMAKE_CURRENT_SOURCE_DIR}/common/3d/verify_example_output_3d.cmake)
  set_tests_properties(${name} PROPERTIES LABELS robustness TIMEOUT 60)
  if (APPLE AND DGSEM_ENABLE_MPI)
    set_tests_properties(${name} PROPERTIES
      ENVIRONMENT "HYDRA_IFACE=lo0;FI_PROVIDER=tcp")
  endif()
endfunction()

add_dgsem_output_smoke_3d(dgsem_test_euler_shock_output_3d_smoke
  dgsem3d_euler_shock_validation_mpi_example tilted-sod)
add_dgsem_output_smoke_3d(dgsem_test_euler_sedov_output_3d_smoke
  dgsem3d_euler_sedov_blast_wave_mpi_example sedov)
add_dgsem_output_smoke_3d(dgsem_test_euler_spherical_output_3d_smoke
  dgsem3d_euler_spherical_riemann_mpi_example spherical-riemann)
add_dgsem_output_smoke_3d(dgsem_test_euler_parallel_wall_blast_output_3d_smoke
  dgsem3d_euler_parallel_wall_blast_mpi_example parallel-wall-blast)
add_dgsem_output_smoke_3d(dgsem_test_euler_sedov_pan_xu_output_3d_smoke
  dgsem3d_euler_sedov_pan_xu_mpi_example sedov-pan-xu)

add_dgsem_regression_test(dgsem_test_sedov_pan_xu_3d
  ${CMAKE_CURRENT_SOURCE_DIR}/accuracy/3d/sedov_pan_xu_3d.cpp
  robustness)
set_tests_properties(dgsem_test_sedov_pan_xu_3d PROPERTIES TIMEOUT 60)

add_dgsem_regression_test(dgsem_test_spherical_riemann_3d
  ${CMAKE_CURRENT_SOURCE_DIR}/accuracy/3d/spherical_riemann_3d.cpp
  robustness)
set_tests_properties(dgsem_test_spherical_riemann_3d PROPERTIES TIMEOUT 60)

add_dgsem_regression_test(dgsem_test_parallel_wall_blast_3d
  ${CMAKE_CURRENT_SOURCE_DIR}/accuracy/3d/parallel_wall_blast_3d.cpp
  robustness)
set_tests_properties(dgsem_test_parallel_wall_blast_3d PROPERTIES TIMEOUT 60)

add_dgsem_regression_test(dgsem_test_taylor_green_vortex_3d
  ${CMAKE_CURRENT_SOURCE_DIR}/accuracy/3d/taylor_green_vortex_3d.cpp
  accuracy)
set_tests_properties(dgsem_test_taylor_green_vortex_3d PROPERTIES TIMEOUT 90)

set(tgv_mpi_launcher "")
if (DGSEM_ENABLE_MPI)
  set(tgv_mpi_launcher "${MPIEXEC_EXECUTABLE};${MPIEXEC_NUMPROC_FLAG};2")
endif()
add_test(NAME dgsem_test_euler_taylor_green_output_3d_smoke
  COMMAND ${CMAKE_COMMAND}
    "-DEXECUTABLE=$<TARGET_FILE:dgsem3d_euler_taylor_green_vortex_mpi_example>"
    "-DMPI_LAUNCHER=${tgv_mpi_launcher}"
    "-DOUTPUT_BASE=${CMAKE_CURRENT_BINARY_DIR}/taylor_green_output_smoke"
    -P ${CMAKE_CURRENT_SOURCE_DIR}/common/3d/verify_taylor_green_output_3d.cmake)
set_tests_properties(dgsem_test_euler_taylor_green_output_3d_smoke
  PROPERTIES LABELS robustness TIMEOUT 90)
if (APPLE AND DGSEM_ENABLE_MPI)
  set_tests_properties(dgsem_test_euler_taylor_green_output_3d_smoke
    PROPERTIES ENVIRONMENT "HYDRA_IFACE=lo0;FI_PROVIDER=tcp")
endif()

add_dgsem_regression_test(dgsem1d_test_advection_sine_accuracy
  ${CMAKE_CURRENT_SOURCE_DIR}/accuracy/1d/advection_sine_accuracy.cpp
  accuracy)

add_dgsem_regression_test(dgsem1d_test_euler_entropy_wave_accuracy
  ${CMAKE_CURRENT_SOURCE_DIR}/accuracy/1d/euler_entropy_wave_accuracy.cpp
  accuracy)

add_dgsem_regression_test(dgsem_test_reference_element_3d
  ${CMAKE_CURRENT_SOURCE_DIR}/accuracy/3d/reference_element_3d.cpp
  accuracy)

add_dgsem_regression_test(dgsem_test_field_3d
  ${CMAKE_CURRENT_SOURCE_DIR}/accuracy/3d/field_3d.cpp
  accuracy)

add_dgsem_regression_test(dgsem_test_static_element_partition_3d
  ${CMAKE_CURRENT_SOURCE_DIR}/accuracy/3d/static_element_partition_3d.cpp
  accuracy)

add_dgsem_regression_test(dgsem_test_mesh_3d
  ${CMAKE_CURRENT_SOURCE_DIR}/accuracy/3d/mesh_3d.cpp
  accuracy)

add_dgsem_regression_test(dgsem_test_curvilinear_hex_mesh_3d
  ${CMAKE_CURRENT_SOURCE_DIR}/accuracy/3d/curvilinear_hex_mesh_3d.cpp
  accuracy)

add_dgsem_regression_test(dgsem_test_unstructured_hex_mesh_3d
  ${CMAKE_CURRENT_SOURCE_DIR}/accuracy/3d/unstructured_hex_mesh_3d.cpp
  accuracy)

add_dgsem_regression_test(dgsem_test_pressure_equilibrium_multicomponent_euler_3d
  ${CMAKE_CURRENT_SOURCE_DIR}/accuracy/3d/pressure_equilibrium_multicomponent_euler_3d.cpp accuracy)
add_dgsem_regression_test(dgsem_test_pressure_equilibrium_discretization_3d
  ${CMAKE_CURRENT_SOURCE_DIR}/accuracy/3d/pressure_equilibrium_discretization_3d.cpp accuracy)
set_tests_properties(dgsem_test_pressure_equilibrium_discretization_3d PROPERTIES TIMEOUT 120)
add_dgsem_regression_test(dgsem_test_pressure_equilibrium_navier_stokes_3d
  ${CMAKE_CURRENT_SOURCE_DIR}/accuracy/3d/pressure_equilibrium_navier_stokes_3d.cpp accuracy)
set_tests_properties(dgsem_test_pressure_equilibrium_navier_stokes_3d PROPERTIES TIMEOUT 120)
set(pe_ns_launcher "")
set(pe_ns_ranks 1)
if(DGSEM_ENABLE_MPI)
  set(pe_ns_launcher "${MPIEXEC_EXECUTABLE};${MPIEXEC_NUMPROC_FLAG};2")
  set(pe_ns_ranks 2)
endif()
add_test(NAME dgsem_test_pe_ns_output_3d_smoke
  COMMAND ${CMAKE_COMMAND}
    "-DEXECUTABLE=$<TARGET_FILE:dgsem3d_pressure_equilibrium_navier_stokes_mpi>"
    "-DMPI_LAUNCHER=${pe_ns_launcher}" "-DRANKS=${pe_ns_ranks}"
    "-DOUTPUT_BASE=${CMAKE_CURRENT_BINARY_DIR}/pe_ns_output_smoke"
    -P ${CMAKE_CURRENT_SOURCE_DIR}/common/3d/verify_pressure_equilibrium_ns_output_3d.cmake)
set_tests_properties(dgsem_test_pe_ns_output_3d_smoke PROPERTIES LABELS "accuracy;smoke" TIMEOUT 180)
if(APPLE AND DGSEM_ENABLE_MPI)
  set_tests_properties(dgsem_test_pe_ns_output_3d_smoke PROPERTIES ENVIRONMENT "HYDRA_IFACE=lo0;FI_PROVIDER=tcp")
endif()
set(pe_contact_launcher "")
set(pe_contact_ranks 1)
if(DGSEM_ENABLE_MPI)
  set(pe_contact_launcher "${MPIEXEC_EXECUTABLE};${MPIEXEC_NUMPROC_FLAG};2")
  set(pe_contact_ranks 2)
endif()
add_test(NAME dgsem_test_pe_contact_output_3d_smoke
  COMMAND ${CMAKE_COMMAND}
    "-DEXECUTABLE=$<TARGET_FILE:dgsem3d_pressure_equilibrium_contact_mpi>"
    "-DMPI_LAUNCHER=${pe_contact_launcher}" "-DRANKS=${pe_contact_ranks}"
    "-DOUTPUT_BASE=${CMAKE_CURRENT_BINARY_DIR}/pe_contact_output_smoke"
    -P ${CMAKE_CURRENT_SOURCE_DIR}/common/3d/verify_pressure_equilibrium_contact_output_3d.cmake)
set_tests_properties(dgsem_test_pe_contact_output_3d_smoke PROPERTIES LABELS "accuracy;smoke" TIMEOUT 180)
if(APPLE AND DGSEM_ENABLE_MPI)
  set_tests_properties(dgsem_test_pe_contact_output_3d_smoke PROPERTIES ENVIRONMENT "HYDRA_IFACE=lo0;FI_PROVIDER=tcp")
endif()

add_dgsem_regression_test(dgsem_test_equation_3d
  ${CMAKE_CURRENT_SOURCE_DIR}/accuracy/3d/equation_3d.cpp
  accuracy)

add_dgsem_regression_test(dgsem_test_navier_stokes_3d
  ${CMAKE_CURRENT_SOURCE_DIR}/accuracy/3d/navier_stokes_3d.cpp
  accuracy)

add_dgsem_regression_test(dgsem_test_br1_parabolic_operator_3d
  ${CMAKE_CURRENT_SOURCE_DIR}/accuracy/3d/br1_parabolic_operator_3d.cpp
  accuracy)

add_dgsem_regression_test(dgsem_test_navier_stokes_wall_3d
  ${CMAKE_CURRENT_SOURCE_DIR}/accuracy/3d/navier_stokes_wall_3d.cpp
  accuracy)
set_tests_properties(dgsem_test_navier_stokes_wall_3d PROPERTIES TIMEOUT 90)

add_dgsem_regression_test(dgsem_test_navier_stokes_shock_capturing_3d
  ${CMAKE_CURRENT_SOURCE_DIR}/accuracy/3d/navier_stokes_shock_capturing_3d.cpp accuracy)
set_tests_properties(dgsem_test_navier_stokes_shock_capturing_3d PROPERTIES TIMEOUT 120)
set(ns_shock_launcher "")
set(ns_shock_ranks 1)
if(DGSEM_ENABLE_MPI)
  set(ns_shock_launcher "${MPIEXEC_EXECUTABLE};${MPIEXEC_NUMPROC_FLAG};2")
  set(ns_shock_ranks 2)
endif()
add_test(NAME dgsem_test_ns_shock_output_3d_smoke
  COMMAND ${CMAKE_COMMAND}
    "-DEXECUTABLE=$<TARGET_FILE:dgsem3d_navier_stokes_shock_capturing_mpi>"
    "-DMPI_LAUNCHER=${ns_shock_launcher}" "-DRANKS=${ns_shock_ranks}"
    "-DOUTPUT_BASE=${CMAKE_CURRENT_BINARY_DIR}/ns_shock_output_smoke"
    -P ${CMAKE_CURRENT_SOURCE_DIR}/common/3d/verify_navier_stokes_shock_output_3d.cmake)
set_tests_properties(dgsem_test_ns_shock_output_3d_smoke PROPERTIES LABELS "accuracy;smoke" TIMEOUT 180)
if(APPLE AND DGSEM_ENABLE_MPI)
  set_tests_properties(dgsem_test_ns_shock_output_3d_smoke PROPERTIES ENVIRONMENT "HYDRA_IFACE=lo0;FI_PROVIDER=tcp")
endif()

add_dgsem_regression_test(dgsem_test_navier_stokes_wall_mms_3d
  ${CMAKE_CURRENT_SOURCE_DIR}/accuracy/3d/navier_stokes_wall_mms_3d.cpp accuracy)
set_tests_properties(dgsem_test_navier_stokes_wall_mms_3d PROPERTIES TIMEOUT 120)
set(wall_mms_launcher "")
set(wall_mms_ranks 1)
if(DGSEM_ENABLE_MPI)
  set(wall_mms_launcher "${MPIEXEC_EXECUTABLE};${MPIEXEC_NUMPROC_FLAG};2")
  set(wall_mms_ranks 2)
endif()
add_test(NAME dgsem_test_navier_stokes_wall_mms_output_3d_smoke
  COMMAND ${CMAKE_COMMAND}
    "-DEXECUTABLE=$<TARGET_FILE:dgsem3d_navier_stokes_wall_mms_convergence_mpi>"
    "-DMPI_LAUNCHER=${wall_mms_launcher}" "-DRANKS=${wall_mms_ranks}"
    "-DOUTPUT_BASE=${CMAKE_CURRENT_BINARY_DIR}/wall_mms_output_smoke"
    -P ${CMAKE_CURRENT_SOURCE_DIR}/common/3d/verify_navier_stokes_wall_mms_output_3d.cmake)
set_tests_properties(dgsem_test_navier_stokes_wall_mms_output_3d_smoke PROPERTIES LABELS "accuracy;smoke" TIMEOUT 180)
if(APPLE AND DGSEM_ENABLE_MPI)
  set_tests_properties(dgsem_test_navier_stokes_wall_mms_output_3d_smoke PROPERTIES ENVIRONMENT "HYDRA_IFACE=lo0;FI_PROVIDER=tcp")
endif()

add_dgsem_regression_test(dgsem_test_navier_stokes_open_boundary_3d
  ${CMAKE_CURRENT_SOURCE_DIR}/accuracy/3d/navier_stokes_open_boundary_3d.cpp accuracy)
set_tests_properties(dgsem_test_navier_stokes_open_boundary_3d PROPERTIES TIMEOUT 120)

set(ns_open_launcher "")
set(ns_open_ranks 1)
if(DGSEM_ENABLE_MPI)
  set(ns_open_launcher "${MPIEXEC_EXECUTABLE};${MPIEXEC_NUMPROC_FLAG};2")
  set(ns_open_ranks 2)
endif()
add_test(NAME dgsem_test_navier_stokes_open_boundary_output_3d_smoke
  COMMAND ${CMAKE_COMMAND}
    "-DEXECUTABLE=$<TARGET_FILE:dgsem3d_navier_stokes_open_boundary_mpi>"
    "-DMPI_LAUNCHER=${ns_open_launcher}" "-DRANKS=${ns_open_ranks}"
    "-DOUTPUT_BASE=${CMAKE_CURRENT_BINARY_DIR}/ns_open_output_smoke"
    -P ${CMAKE_CURRENT_SOURCE_DIR}/common/3d/verify_navier_stokes_open_boundary_output_3d.cmake)
set_tests_properties(dgsem_test_navier_stokes_open_boundary_output_3d_smoke PROPERTIES LABELS "accuracy;smoke" TIMEOUT 180)
if(APPLE AND DGSEM_ENABLE_MPI)
  set_tests_properties(dgsem_test_navier_stokes_open_boundary_output_3d_smoke PROPERTIES ENVIRONMENT "HYDRA_IFACE=lo0;FI_PROVIDER=tcp")
endif()

add_dgsem_regression_test(dgsem_test_steady_heat_conduction_3d
  ${CMAKE_CURRENT_SOURCE_DIR}/accuracy/3d/steady_heat_conduction_3d.cpp
  accuracy)
set_tests_properties(dgsem_test_steady_heat_conduction_3d PROPERTIES TIMEOUT 90)

add_dgsem_regression_test(dgsem_test_couette_flow_3d
  ${CMAKE_CURRENT_SOURCE_DIR}/accuracy/3d/couette_flow_3d.cpp
  accuracy)
set_tests_properties(dgsem_test_couette_flow_3d PROPERTIES TIMEOUT 90)

add_dgsem_regression_test(dgsem_test_poiseuille_flow_3d
  ${CMAKE_CURRENT_SOURCE_DIR}/accuracy/3d/poiseuille_flow_3d.cpp
  accuracy)
set_tests_properties(dgsem_test_poiseuille_flow_3d PROPERTIES TIMEOUT 90)

add_dgsem_regression_test(dgsem_test_viscous_taylor_green_3d
  ${CMAKE_CURRENT_SOURCE_DIR}/accuracy/3d/viscous_taylor_green_3d.cpp
  accuracy)
set_tests_properties(dgsem_test_viscous_taylor_green_3d PROPERTIES TIMEOUT 90)

set(conduction_mpi_launcher "")
set(conduction_ranks 1)
if(DGSEM_ENABLE_MPI)
  set(conduction_mpi_launcher "${MPIEXEC_EXECUTABLE};${MPIEXEC_NUMPROC_FLAG};2")
  set(conduction_ranks 2)
endif()
add_test(NAME dgsem_test_steady_heat_conduction_output_3d_smoke
  COMMAND ${CMAKE_COMMAND}
    "-DEXECUTABLE=$<TARGET_FILE:dgsem3d_navier_stokes_steady_heat_conduction_mpi>"
    "-DMPI_LAUNCHER=${conduction_mpi_launcher}"
    "-DRANKS=${conduction_ranks}"
    "-DOUTPUT_BASE=${CMAKE_CURRENT_BINARY_DIR}/steady_heat_conduction_output_smoke"
    -P ${CMAKE_CURRENT_SOURCE_DIR}/common/3d/verify_steady_heat_conduction_output_3d.cmake)
set_tests_properties(dgsem_test_steady_heat_conduction_output_3d_smoke
  PROPERTIES LABELS "accuracy;smoke" TIMEOUT 120)
if(APPLE AND DGSEM_ENABLE_MPI)
  set_tests_properties(dgsem_test_steady_heat_conduction_output_3d_smoke
    PROPERTIES ENVIRONMENT "HYDRA_IFACE=lo0;FI_PROVIDER=tcp")
endif()

add_test(NAME dgsem_test_couette_flow_output_3d_smoke
  COMMAND ${CMAKE_COMMAND}
    "-DEXECUTABLE=$<TARGET_FILE:dgsem3d_navier_stokes_couette_mpi>"
    "-DMPI_LAUNCHER=${conduction_mpi_launcher}"
    "-DRANKS=${conduction_ranks}"
    "-DOUTPUT_BASE=${CMAKE_CURRENT_BINARY_DIR}/couette_output_smoke"
    -P ${CMAKE_CURRENT_SOURCE_DIR}/common/3d/verify_couette_output_3d.cmake)
set_tests_properties(dgsem_test_couette_flow_output_3d_smoke
  PROPERTIES LABELS "accuracy;smoke" TIMEOUT 120)
if(APPLE AND DGSEM_ENABLE_MPI)
  set_tests_properties(dgsem_test_couette_flow_output_3d_smoke
    PROPERTIES ENVIRONMENT "HYDRA_IFACE=lo0;FI_PROVIDER=tcp")
endif()

set(poiseuille_mpi_launcher "")
set(poiseuille_ranks 1)
if(DGSEM_ENABLE_MPI)
  set(poiseuille_mpi_launcher "${MPIEXEC_EXECUTABLE};${MPIEXEC_NUMPROC_FLAG};2")
  set(poiseuille_ranks 2)
endif()
add_test(NAME dgsem_test_poiseuille_flow_output_3d_smoke
  COMMAND ${CMAKE_COMMAND}
    "-DEXECUTABLE=$<TARGET_FILE:dgsem3d_navier_stokes_poiseuille_mpi>"
    "-DMPI_LAUNCHER=${poiseuille_mpi_launcher}"
    "-DRANKS=${poiseuille_ranks}"
    "-DOUTPUT_BASE=${CMAKE_CURRENT_BINARY_DIR}/poiseuille_output_smoke"
    -P ${CMAKE_CURRENT_SOURCE_DIR}/common/3d/verify_poiseuille_output_3d.cmake)
set_tests_properties(dgsem_test_poiseuille_flow_output_3d_smoke
  PROPERTIES LABELS "accuracy;smoke" TIMEOUT 120)
if(APPLE AND DGSEM_ENABLE_MPI)
  set_tests_properties(dgsem_test_poiseuille_flow_output_3d_smoke
    PROPERTIES ENVIRONMENT "HYDRA_IFACE=lo0;FI_PROVIDER=tcp")
endif()

add_test(NAME dgsem_test_viscous_taylor_green_output_3d_smoke
  COMMAND ${CMAKE_COMMAND}
    "-DEXECUTABLE=$<TARGET_FILE:dgsem3d_navier_stokes_viscous_taylor_green_mpi>"
    "-DMPI_LAUNCHER=${poiseuille_mpi_launcher}"
    "-DRANKS=${poiseuille_ranks}"
    "-DOUTPUT_BASE=${CMAKE_CURRENT_BINARY_DIR}/viscous_tgv_output_smoke"
    -P ${CMAKE_CURRENT_SOURCE_DIR}/common/3d/verify_viscous_taylor_green_output_3d.cmake)
set_tests_properties(dgsem_test_viscous_taylor_green_output_3d_smoke
  PROPERTIES LABELS "accuracy;smoke" TIMEOUT 120)
if(APPLE AND DGSEM_ENABLE_MPI)
  set_tests_properties(dgsem_test_viscous_taylor_green_output_3d_smoke
    PROPERTIES ENVIRONMENT "HYDRA_IFACE=lo0;FI_PROVIDER=tcp")
endif()

add_dgsem_regression_test(dgsem_test_hyperbolic_parabolic_operator_3d
  ${CMAKE_CURRENT_SOURCE_DIR}/accuracy/3d/hyperbolic_parabolic_operator_3d.cpp
  accuracy)

add_dgsem_regression_test(dgsem_test_hyperbolic_parabolic_time_3d
  ${CMAKE_CURRENT_SOURCE_DIR}/accuracy/3d/hyperbolic_parabolic_time_3d.cpp
  accuracy)

add_dgsem_regression_test(dgsem_test_navier_stokes_evolution_3d
  ${CMAKE_CURRENT_SOURCE_DIR}/accuracy/3d/navier_stokes_evolution_3d.cpp
  accuracy)

add_dgsem_regression_test(dgsem_test_curvilinear_navier_stokes_3d
  ${CMAKE_CURRENT_SOURCE_DIR}/accuracy/3d/curvilinear_navier_stokes_3d.cpp
  accuracy)
set_tests_properties(dgsem_test_curvilinear_navier_stokes_3d PROPERTIES TIMEOUT 90)

foreach(method rk4 ssprk3 ck2n54)
  add_test(NAME dgsem_test_navier_stokes_mms_3d_${method}_smoke
    COMMAND $<TARGET_FILE:dgsem3d_navier_stokes_mms_convergence>
      --degree=3 --meshes=2,4 --t-end=0.002 --integrator=${method}
      --csv=${CMAKE_CURRENT_BINARY_DIR}/ns_mms_3d_${method}_smoke.csv)
  set_tests_properties(dgsem_test_navier_stokes_mms_3d_${method}_smoke
    PROPERTIES LABELS "accuracy;smoke" TIMEOUT 60)
endforeach()

add_dgsem_regression_test(dgsem_test_euler_boundary_3d
  ${CMAKE_CURRENT_SOURCE_DIR}/accuracy/3d/euler_boundary_3d.cpp
  accuracy)

add_dgsem_regression_test(dgsem_test_volume_integral_3d
  ${CMAKE_CURRENT_SOURCE_DIR}/accuracy/3d/volume_integral_3d.cpp
  accuracy)

add_dgsem_regression_test(dgsem_test_mesh_cache_3d
  ${CMAKE_CURRENT_SOURCE_DIR}/accuracy/3d/mesh_cache_3d.cpp
  accuracy)

add_dgsem_regression_test(dgsem_test_surface_integral_3d
  ${CMAKE_CURRENT_SOURCE_DIR}/accuracy/3d/surface_integral_3d.cpp
  accuracy)

add_dgsem_regression_test(dgsem_test_spatial_operator_3d
  ${CMAKE_CURRENT_SOURCE_DIR}/accuracy/3d/spatial_operator_3d.cpp
  accuracy)

add_dgsem_regression_test(dgsem_test_time_integrator_3d
  ${CMAKE_CURRENT_SOURCE_DIR}/accuracy/3d/time_integrator_3d.cpp
  accuracy)

add_dgsem_regression_test(dgsem_test_hyperbolic_limiters_3d
  ${CMAKE_CURRENT_SOURCE_DIR}/accuracy/3d/hyperbolic_limiters_3d.cpp
  accuracy)

add_dgsem_regression_test(dgsem_test_hennemann_gassner_indicator_3d
  ${CMAKE_CURRENT_SOURCE_DIR}/accuracy/3d/hennemann_gassner_indicator_3d.cpp
  accuracy)

add_dgsem_regression_test(dgsem_test_shock_capturing_volume_integral_3d
  ${CMAKE_CURRENT_SOURCE_DIR}/accuracy/3d/shock_capturing_volume_integral_3d.cpp
  accuracy)

add_dgsem_regression_test(dgsem_test_linear_advection_3d
  ${CMAKE_CURRENT_SOURCE_DIR}/accuracy/3d/linear_advection_3d.cpp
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
