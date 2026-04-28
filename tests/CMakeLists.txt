function(add_dgsem1d_regression_test target source label)
  add_executable(${target} ${source})
  target_link_libraries(${target} PRIVATE dgsem1d)
  target_include_directories(${target} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/..)
  add_test(NAME ${target} COMMAND ${target})
  set_tests_properties(${target} PROPERTIES LABELS ${label})
endfunction()

add_dgsem1d_regression_test(dgsem1d_test_advection_sine_accuracy
  ${CMAKE_CURRENT_SOURCE_DIR}/accuracy/1d/advection_sine_accuracy.cpp
  accuracy)

add_dgsem1d_regression_test(dgsem1d_test_euler_entropy_wave_accuracy
  ${CMAKE_CURRENT_SOURCE_DIR}/accuracy/1d/euler_entropy_wave_accuracy.cpp
  accuracy)

add_dgsem1d_regression_test(dgsem_test_mesh_2d
  ${CMAKE_CURRENT_SOURCE_DIR}/accuracy/2d/mesh_2d.cpp
  accuracy)

add_dgsem1d_regression_test(dgsem_test_spatial_operator_2d
  ${CMAKE_CURRENT_SOURCE_DIR}/accuracy/2d/spatial_operator_2d.cpp
  accuracy)

add_dgsem1d_regression_test(dgsem_test_euler_equation_2d
  ${CMAKE_CURRENT_SOURCE_DIR}/accuracy/2d/euler_equation_2d.cpp
  accuracy)

add_dgsem1d_regression_test(dgsem_test_euler_boundary_2d
  ${CMAKE_CURRENT_SOURCE_DIR}/accuracy/2d/euler_boundary_2d.cpp
  accuracy)

add_dgsem1d_regression_test(dgsem_test_hyperbolic_limiters_2d
  ${CMAKE_CURRENT_SOURCE_DIR}/accuracy/2d/hyperbolic_limiters_2d.cpp
  accuracy)

add_dgsem1d_regression_test(dgsem_test_hennemann_gassner_indicator_2d
  ${CMAKE_CURRENT_SOURCE_DIR}/accuracy/2d/hennemann_gassner_indicator_2d.cpp
  accuracy)

add_dgsem1d_regression_test(dgsem_test_time_integrator_2d
  ${CMAKE_CURRENT_SOURCE_DIR}/accuracy/2d/time_integrator_2d.cpp
  accuracy)

add_dgsem1d_regression_test(dgsem1d_test_sod_positivity
  ${CMAKE_CURRENT_SOURCE_DIR}/robustness/1d/sod_positivity.cpp
  robustness)

add_dgsem1d_regression_test(dgsem1d_test_lax_positivity
  ${CMAKE_CURRENT_SOURCE_DIR}/robustness/1d/lax_positivity.cpp
  robustness)
