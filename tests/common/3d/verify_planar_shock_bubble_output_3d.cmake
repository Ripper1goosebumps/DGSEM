foreach(required EXECUTABLE OUTPUT_BASE RANKS)
  if(NOT DEFINED ${required})
    message(FATAL_ERROR "Missing ${required}")
  endif()
endforeach()
string(RANDOM LENGTH 12 ALPHABET 0123456789abcdef run_id)
set(base "${OUTPUT_BASE}/${run_id}")
# Tiny N=3 grid, three binary snapshots and all CSV slices. No production run.
set(directory "${base}/output")
execute_process(COMMAND ${MPI_LAUNCHER} "${EXECUTABLE}"
  --degree=3 --elements-x=8 --elements-y=4 --elements-z=4 --t-end=0.000001
  --snapshot-times=0.0000005 --vtk-snapshots=true --slice-nx=17 --slice-nr=9 --line-points=33
  --log-interval=0 "--output-dir=${directory}"
  RESULT_VARIABLE result OUTPUT_VARIABLE log ERROR_VARIABLE error TIMEOUT 90)
if(NOT "${result}" STREQUAL "0" OR NOT log MATCHES "Final: time = 0.000001," OR
    NOT log MATCHES "hyperbolic-only RK" OR log MATCHES "time = [^,\n]*[eE][-+][0-9]")
  message(FATAL_ERROR "Bubble output smoke failed: ${log}\n${error}")
endif()
file(STRINGS "${directory}/planar_shock_bubble_3d_mpi_history.csv" rows)
if(NOT log MATCHES "characteristic on all six faces" OR NOT log MATCHES "hot_cell/node = ")
  message(FATAL_ERROR "Expected characteristic farfield and temperature peak diagnostics.")
endif()
list(POP_FRONT rows header)
string(REPLACE "," ";" columns "${header}")
list(LENGTH columns field_count)
list(LENGTH rows row_count)
if(NOT row_count EQUAL 3)
  message(FATAL_ERROR "Expected initial, snapshot and final history rows.")
endif()
set(required_columns sample time tau degree mpi_ranks num_elements_x num_elements_y num_elements_z dofs
  density_min pressure_theta_min temperature_min Y_He_min Y_He_max theta_min
  closure_relative_linf weighted_species_volume weighted_species_volume_ratio
  integral_mass_helium relative_rate_balance_mass_air relative_rate_balance_mass_helium relative_rate_balance_energy
  species_mean_repaired species_mass_redistributed hllc_fallbacks dt_parabolic
  hot_element hot_node hot_x hot_y hot_z hot_rho hot_pressure hot_Y_He hot_alpha hot_temperature_rhs)
foreach(name IN LISTS required_columns)
  list(FIND columns ${name} index_${name})
  if(index_${name} LESS 0)
    message(FATAL_ERROR "Missing bubble CSV column ${name}")
  endif()
endforeach()
foreach(row IN LISTS rows)
  string(REPLACE "," ";" values "${row}")
  list(LENGTH values count)
  if(NOT count EQUAL field_count OR row MATCHES "nan|inf")
    message(FATAL_ERROR "Malformed/nonfinite bubble history.")
  endif()
  foreach(name IN LISTS required_columns)
    list(GET values ${index_${name}} value_${name})
  endforeach()
  if(NOT value_mpi_ranks EQUAL RANKS OR NOT value_degree EQUAL 3 OR
      NOT value_num_elements_x EQUAL 8 OR NOT value_num_elements_y EQUAL 4 OR NOT value_num_elements_z EQUAL 4 OR
      NOT value_dofs EQUAL 57344 OR NOT value_dt_parabolic EQUAL 0)
    message(FATAL_ERROR "Wrong bubble metadata or inactive parabolic timestep.")
  endif()
  foreach(name density_min pressure_theta_min temperature_min theta_min weighted_species_volume integral_mass_helium)
    if(NOT value_${name} GREATER 0)
      message(FATAL_ERROR "Nonpositive bubble ${name}")
    endif()
  endforeach()
  if(value_Y_He_min LESS 0 OR value_Y_He_max GREATER 1)
    message(FATAL_ERROR "Unbounded bubble mass fraction.")
  endif()
  if(value_hot_element LESS 0 OR value_hot_element GREATER_EQUAL 128 OR
      value_hot_node LESS 0 OR value_hot_node GREATER_EQUAL 64 OR
      NOT value_hot_rho GREATER 0 OR NOT value_hot_pressure GREATER 0 OR
      value_hot_alpha LESS 0 OR value_hot_alpha GREATER 1)
    message(FATAL_ERROR "Invalid temperature peak metadata.")
  endif()
  foreach(name relative_rate_balance_mass_air relative_rate_balance_mass_helium relative_rate_balance_energy)
    if(value_${name} LESS -1e-10 OR value_${name} GREATER 1e-10)
      message(FATAL_ERROR "Bubble open conservative rate budget failed: ${name}")
    endif()
  endforeach()
endforeach()
foreach(stem shock_bubble_initial shock_bubble_sample_0001 shock_bubble_final)
  foreach(plane axis xy xz rotated30)
    file(STRINGS "${directory}/${stem}_${plane}.csv" samples REGEX "^[^#]")
    list(POP_FRONT samples sample_header)
    list(LENGTH samples sample_count)
    set(expected 153)
    if(plane STREQUAL "axis")
      set(expected 33)
    endif()
    if(NOT sample_count EQUAL expected OR NOT sample_header MATCHES "X_He" OR NOT sample_header MATCHES "vorticity_normal,time,tau")
      message(FATAL_ERROR "Wrong bubble sampled CSV shape: ${stem}/${plane}")
    endif()
    foreach(row IN LISTS samples)
      if(row MATCHES "nan|inf")
        message(FATAL_ERROR "Nonfinite sampled bubble CSV.")
      endif()
    endforeach()
  endforeach()
  file(READ "${directory}/${stem}.pvtu" pvtu)
  foreach(name density pressure_theta temperature Y_He X_He theta rho_air rho_helium alpha vorticity_magnitude closure_relative)
    if(NOT pvtu MATCHES "Name=\"${name}\"")
      message(FATAL_ERROR "Missing bubble VTK field ${name}")
    endif()
  endforeach()
  string(REGEX MATCHALL "<Piece Source=\"[^\"]+\"" pieces "${pvtu}")
  list(LENGTH pieces count)
  if(NOT count EQUAL RANKS)
    message(FATAL_ERROR "Wrong bubble VTU rank count.")
  endif()
  foreach(piece IN LISTS pieces)
    string(REGEX MATCH "Source=\"([^\"]+)\"" ignored "${piece}")
    file(READ "${directory}/${CMAKE_MATCH_1}" prefix LIMIT 16384)
    if(NOT prefix MATCHES "format=\"appended\"" OR NOT prefix MATCHES "Name=\"TimeValue\"")
      message(FATAL_ERROR "Bubble VTK must be binary and time tagged.")
    endif()
  endforeach()
endforeach()
file(STRINGS "${directory}/shock_bubble_samples.csv" manifest)
list(LENGTH manifest count)
if(NOT count EQUAL 4)
  message(FATAL_ERROR "Missing bubble snapshot manifest rows.")
endif()

# Short post-impact run: coarse N=2, 128 elements, tau=0.2, no volume output.
execute_process(COMMAND ${MPI_LAUNCHER} "${EXECUTABLE}" --degree=2
  --elements-x=8 --elements-y=4 --elements-z=4 --tau-end=0.2 --snapshot-taus=0
  --vtk=false --slices=false --profiles=false --log-interval=0 "--output-dir=${base}/impact"
  RESULT_VARIABLE result OUTPUT_VARIABLE log ERROR_VARIABLE error TIMEOUT 60)
if(NOT "${result}" STREQUAL "0" OR NOT log MATCHES "Final: time = [^,]+, tau = 0.200000" OR
    NOT log MATCHES "Snapshot:")
  message(FATAL_ERROR "Tiny bubble post-impact smoke failed: ${log}\n${error}")
endif()

# One-step NS extension and characteristic/open-boundary combinations.
foreach(variant chapman-enskog extrapolate)
  set(extra --transport=${variant})
  if(variant STREQUAL "extrapolate")
    set(extra --boundary=extrapolate --transport=chapman-enskog)
  endif()
  execute_process(COMMAND ${MPI_LAUNCHER} "${EXECUTABLE}" --degree=2
    --elements-x=8 --elements-y=4 --elements-z=4 --t-end=0.000000001
    --vtk=false --slices=false --profiles=false --log-interval=0 ${extra}
    "--output-dir=${base}/${variant}" RESULT_VARIABLE result OUTPUT_VARIABLE log ERROR_VARIABLE error TIMEOUT 40)
  if(NOT "${result}" STREQUAL "0" OR NOT log MATCHES "Final: time = 0.000000001,")
    message(FATAL_ERROR "Bubble NS/boundary smoke failed: ${log}\n${error}")
  endif()
endforeach()

foreach(option --degree=0 --elements-x=0 --bubble-radius=-1 --shock-position=0.06 --gamma-air=1
    --boundary=wall --transport=bad --snapshot-times=none, --snapshot-times=0 --snapshot-times=0.1
    --snapshot-times=0.0000001,0.0000001 --temperature=nan --interface-samples=0 --unknown=1)
  execute_process(COMMAND ${MPI_LAUNCHER} "${EXECUTABLE}" "${option}"
    RESULT_VARIABLE result OUTPUT_QUIET ERROR_VARIABLE error TIMEOUT 15)
  if("${result}" STREQUAL "0" OR NOT error MATCHES "planar shock/bubble error")
    message(FATAL_ERROR "Invalid bubble option accepted: ${option}\n${error}")
  endif()
endforeach()
execute_process(COMMAND ${MPI_LAUNCHER} "${EXECUTABLE}" --degree=2 --elements-x=8 --elements-y=4 --elements-z=4
  --max-steps=1 --t-end=0.0001 --vtk=false --slices=false --profiles=false --log-interval=0
  "--output-dir=${base}/incomplete" RESULT_VARIABLE result OUTPUT_VARIABLE log ERROR_VARIABLE error TIMEOUT 30)
if("${result}" STREQUAL "0" OR NOT error MATCHES "Maximum steps" OR log MATCHES "Final:")
  message(FATAL_ERROR "Incomplete bubble run reported success.")
endif()
message(STATUS "Bubble binary VTK, CSV slices/profiles, clocks, tiny post-impact and NS/open-boundary paths verified")
