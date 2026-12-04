foreach(name EXECUTABLE REFERENCE_EXECUTABLE BACKGROUND_EXECUTABLE OUTPUT_BASE)
  if(NOT DEFINED ${name})
    message(FATAL_ERROR "Missing ${name}")
  endif()
endforeach()
string(RANDOM LENGTH 12 ALPHABET 0123456789abcdef run_id)
set(base "${OUTPUT_BASE}/${run_id}")
execute_process(COMMAND "${REFERENCE_EXECUTABLE}" --cells=64 --intervals=4 --t-end=0.000002
  "--output-dir=${base}/reference" RESULT_VARIABLE result OUTPUT_VARIABLE log ERROR_VARIABLE error TIMEOUT 30)
if(NOT "${result}" STREQUAL "0" OR NOT log MATCHES "Bubble reference: time = 0.000002,")
  message(FATAL_ERROR "Bubble reference failed: ${log}\n${error}")
endif()
file(READ "${base}/reference/reference_1d.csv" metadata)
if(NOT metadata MATCHES "# spherical_implosion_reference_v3" OR NOT metadata MATCHES "# bubble_radius="
    OR NOT metadata MATCHES "# problem=concentric-bubble")
  message(FATAL_ERROR "Bubble geometry/case signature missing from reference")
endif()
set(common "--reference=${base}/reference/reference_1d.csv" --degree=3 --meshes=4 --ray-points=65
  --snapshot-intervals=2 --log-interval=0)
execute_process(COMMAND ${MPI_LAUNCHER} "${EXECUTABLE}" ${common} --reference-start=0
  --vtk=true --vtk-snapshots=true "--output-dir=${base}/run"
  RESULT_VARIABLE result OUTPUT_VARIABLE log ERROR_VARIABLE error TIMEOUT 60)
if(NOT "${result}" STREQUAL "0" OR NOT log MATCHES "Final: time = 0.000002," OR
    NOT log MATCHES "helium_rate_balance" OR log MATCHES "time = [^,\n]*[eE][-+][0-9]")
  message(FATAL_ERROR "Bubble MPI NS smoke failed: ${log}\n${error}")
endif()
set(directory "${base}/run/k4")
foreach(file concentric_shock_bubble_3d_mpi_history.csv concentric_bubble_diagnostics.csv)
  file(STRINGS "${directory}/${file}" rows)
  list(LENGTH rows count)
  if(NOT count EQUAL 4)
    message(FATAL_ERROR "Missing initial/intermediate/final history rows: ${file}")
  endif()
  list(GET rows 0 header)
  string(REGEX REPLACE "[^,]" "" commas "${header}")
  string(LENGTH "${commas}" columns)
  list(REMOVE_AT rows 0)
  foreach(row IN LISTS rows)
    string(REGEX REPLACE "[^,]" "" commas "${row}")
    string(LENGTH "${commas}" row_columns)
    if(NOT row_columns EQUAL columns OR row MATCHES "(^|,)[-+]?(nan|inf)(,|$)")
      message(FATAL_ERROR "Invalid bubble history row: ${file}")
    endif()
  endforeach()
endforeach()
file(READ "${directory}/concentric_bubble_diagnostics.csv" history)
foreach(field interface_valid_rays interface_radius incident_radius transmitted_radius outward_shock_radius
    helium_mass reference_helium_mass helium_rate_balance temperature_peak_x species_mass_redistributed)
  if(NOT history MATCHES "${field}")
    message(FATAL_ERROR "Missing diagnostic ${field}")
  endif()
endforeach()
foreach(index 0000 0001 0002)
  file(READ "${directory}/concentric_bubble_${index}.pvtu" pvtu)
  string(REGEX MATCHALL "<Piece Source=\"[^\"]+\"" pieces "${pvtu}")
  list(LENGTH pieces count)
  if(NOT count EQUAL RANKS OR NOT pvtu MATCHES "Name=\"X_He\"" OR NOT pvtu MATCHES "Name=\"closure_relative\"")
    message(FATAL_ERROR "Missing bubble PVTU fields/pieces")
  endif()
  file(STRINGS "${directory}/concentric_bubble_${index}_rays.csv" rays)
  list(LENGTH rays count)
  if(NOT count EQUAL 1691)
    message(FATAL_ERROR "Incomplete bubble ray coverage")
  endif()
endforeach()
# Exercise a nonzero physical start, full-FV, and physical transport together.
execute_process(COMMAND ${MPI_LAUNCHER} "${EXECUTABLE}" ${common} --reference-start=0.0000005
  --volume-mode=full-fv --vtk=false "--output-dir=${base}/pre_evolved"
  RESULT_VARIABLE result OUTPUT_VARIABLE log ERROR_VARIABLE error TIMEOUT 60)
if(NOT "${result}" STREQUAL "0" OR NOT log MATCHES "Initial: time = 0.0000005," OR NOT log MATCHES "Final: time = 0.000002,")
  message(FATAL_ERROR "Full-state pre-evolved bubble smoke failed: ${log}\n${error}")
endif()
# Only a coarse 64/128-shell reference and a 0.2-microsecond 4^3 MPI window:
# exercise an already interacting shock/interface without a local production run.
execute_process(COMMAND "${REFERENCE_EXECUTABLE}" --cells=64 --intervals=40 --t-end=0.0002
  "--output-dir=${base}/interaction_reference" RESULT_VARIABLE result OUTPUT_VARIABLE log ERROR_VARIABLE error TIMEOUT 30)
if(NOT "${result}" STREQUAL "0")
  message(FATAL_ERROR "Coarse interacting radial smoke failed: ${log}\n${error}")
endif()
execute_process(COMMAND ${MPI_LAUNCHER} "${EXECUTABLE}"
  "--reference=${base}/interaction_reference/reference_1d.csv" --degree=3 --meshes=4
  --reference-start=0.00008 --t-end=0.0000802 --ray-points=65 --snapshot-intervals=1 --vtk=false
  "--output-dir=${base}/interaction" RESULT_VARIABLE result OUTPUT_VARIABLE log ERROR_VARIABLE error TIMEOUT 60)
if(NOT "${result}" STREQUAL "0" OR NOT log MATCHES "Final: time = 0.0000802,")
  message(FATAL_ERROR "Interacting bubble MPI smoke failed: ${log}\n${error}")
endif()
# Same geometry without an incident shock, no physical transport.
execute_process(COMMAND "${REFERENCE_EXECUTABLE}" --cells=32 --intervals=2 --mach=1 --transport=inviscid
  --t-end=0.0000002 "--output-dir=${base}/contact_reference"
  RESULT_VARIABLE result OUTPUT_VARIABLE log ERROR_VARIABLE error TIMEOUT 30)
if(NOT "${result}" STREQUAL "0")
  message(FATAL_ERROR "Stationary bubble reference failed: ${log}\n${error}")
endif()
execute_process(COMMAND ${MPI_LAUNCHER} "${EXECUTABLE}"
  "--reference=${base}/contact_reference/reference_1d.csv" --degree=3 --meshes=4
  --initialization=rh --ray-points=65 --snapshot-intervals=1 --vtk=false "--output-dir=${base}/contact"
  RESULT_VARIABLE result OUTPUT_VARIABLE log ERROR_VARIABLE error TIMEOUT 30)
if(NOT "${result}" STREQUAL "0" OR NOT log MATCHES "Final: time = 0.0000002,")
  message(FATAL_ERROR "Inviscid stationary bubble smoke failed: ${log}\n${error}")
endif()
# Perturbation defaults to a fresh t=0 analytic projection, never a spherical
# pre-evolved bubble. Exercise it with physical transport and parallel output.
execute_process(COMMAND ${MPI_LAUNCHER} "${EXECUTABLE}" ${common}
  --interface-perturbation=true --vtk=true --vtk-snapshots=true
  "--output-dir=${base}/perturbed" RESULT_VARIABLE result OUTPUT_VARIABLE log ERROR_VARIABLE error TIMEOUT 60)
if(NOT "${result}" STREQUAL "0" OR NOT log MATCHES "Interface perturbation: on; effective=1" OR
    NOT log MATCHES "Initial: time = 0([.]0+)?," OR NOT log MATCHES "Final: time = 0.000002,")
  message(FATAL_ERROR "Perturbed bubble MPI NS smoke failed: ${log}\n${error}")
endif()
set(perturbed "${base}/perturbed/k4")
foreach(file interface_perturbation_initial_surface.csv interface_perturbation_coefficients.csv)
  if(NOT EXISTS "${perturbed}/${file}")
    message(FATAL_ERROR "Missing reproducible perturbation geometry: ${file}")
  endif()
endforeach()
file(STRINGS "${perturbed}/concentric_shock_bubble_3d_mpi_history.csv" rows)
list(POP_FRONT rows header)
string(REPLACE "," ";" fields "${header}")
list(FIND fields density_rms_error error_column)
list(FIND fields density_background_rms_difference background_column)
list(FIND fields interface_perturbation flag_column)
list(LENGTH fields columns)
foreach(row IN LISTS rows)
  string(REPLACE "," ";" values "${row}")
  list(LENGTH values row_columns)
  list(GET values ${error_column} diagnostic_error)
  list(GET values ${background_column} background)
  list(GET values ${flag_column} flag)
  if(NOT columns EQUAL row_columns OR NOT diagnostic_error MATCHES "^[Nn][Aa][Nn]$" OR
      background MATCHES "[Nn][Aa][Nn]|[Ii][Nn][Ff]" OR NOT flag STREQUAL "1")
    message(FATAL_ERROR "Perturbed flow mislabeled its radial background as an accuracy reference: ${row}")
  endif()
endforeach()
file(READ "${perturbed}/concentric_bubble_0000.pvtu" pvtu)
if(NOT pvtu MATCHES "Name=\"initial_interface_signed_distance\"" OR NOT pvtu MATCHES "Name=\"initial_perturbation_field\"")
  message(FATAL_ERROR "Missing perturbed geometry in initial PVTU")
endif()
foreach(option --reference-start=0.0000005 --initialization=reference)
  execute_process(COMMAND ${MPI_LAUNCHER} "${EXECUTABLE}" ${common} --interface-perturbation=true ${option}
    "--output-dir=${base}/incompatible" RESULT_VARIABLE result OUTPUT_QUIET ERROR_VARIABLE error TIMEOUT 15)
  if("${result}" STREQUAL "0" OR NOT error MATCHES "perturbation requires")
    message(FATAL_ERROR "Incompatible spherical initialization accepted for perturbed bubble: ${error}")
  endif()
endforeach()
# Never allow the no-bubble executable to silently consume this initial/BC table.
execute_process(COMMAND ${MPI_LAUNCHER} "${BACKGROUND_EXECUTABLE}" ${common}
  RESULT_VARIABLE result OUTPUT_QUIET ERROR_VARIABLE error TIMEOUT 15)
if("${result}" STREQUAL "0" OR NOT error MATCHES "case mismatch")
  message(FATAL_ERROR "Background executable accepted a bubble reference: ${error}")
endif()
message(STATUS "Bubble v3 / MPI NS / pre-evolved baseline / switchable perturbation / diagnostics / PVTU verified")
