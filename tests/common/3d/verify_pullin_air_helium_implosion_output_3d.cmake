if(NOT DEFINED EXECUTABLE OR NOT EXISTS "${EXECUTABLE}")
  message(FATAL_ERROR "Missing independent Pullin executable")
endif()
string(RANDOM LENGTH 12 ALPHABET 0123456789abcdef tag)
set(directory "${OUTPUT_BASE}/${tag}")
file(MAKE_DIRECTORY "${directory}/clean_working_directory")
# Deliberately run in an empty working directory: no old example data can be found.
set(common --elements=4 --degree=2 --projection-depth=0 --angular-polar=4 --angular-azimuthal=8
  --ray-points=33 --log-interval=0 --vtk-compression=none
  --background-intervals=512 --background-launch-mach=1.02)
execute_process(COMMAND ${MPI_LAUNCHER} "${EXECUTABLE}" ${common}
  --t-end=0.00000001 --csv-interval=0.000000005 --vtk-interval=0.000000005
  --output-dir=${directory}/ns
  WORKING_DIRECTORY "${directory}/clean_working_directory"
  RESULT_VARIABLE result OUTPUT_VARIABLE log ERROR_VARIABLE error TIMEOUT 100)
if(NOT result EQUAL 0)
  message(FATAL_ERROR "Independent NS smoke failed: ${result}\n${log}\n${error}")
endif()
foreach(token "Final: time = 0.00000001" "degree" "independent" "measured_air_Mach_secant" "temperature_range")
  if(NOT log MATCHES "${token}")
    message(FATAL_ERROR "Missing log diagnostic: ${token}\n${log}")
  endif()
endforeach()
file(READ "${directory}/ns/samples.csv" manifest)
file(STRINGS "${directory}/ns/samples.csv" samples)
list(LENGTH samples count)
if(NOT count EQUAL 4)
  message(FATAL_ERROR "Expected header plus initial/intermediate/final snapshots: ${manifest}")
endif()
foreach(stem pullin_0000 pullin_0001 pullin_0002)
  foreach(suffix _interface.csv _rays.csv _spectrum.csv .pvtu)
    if(NOT EXISTS "${directory}/ns/${stem}${suffix}")
      message(FATAL_ERROR "Missing ${stem}${suffix}")
    endif()
  endforeach()
  file(READ "${directory}/ns/${stem}.pvtu" pvtu)
  string(REGEX MATCHALL "<Piece " pieces "${pvtu}")
  list(LENGTH pieces count)
  if(NOT count EQUAL RANKS)
    message(FATAL_ERROR "Wrong number of VTU rank pieces")
  endif()
endforeach()
foreach(name initial_spherical_harmonics.csv initial_interface_surface.csv initial_ponchaut_background.csv ponchaut_background_trajectory.csv
    analytic_background_diagnostics.csv initialization_audit.csv initial_interface_audit.csv
    pullin_air_helium_implosion.pvd run_parameters.txt pullin_air_helium_implosion_3d_mpi_history.csv)
  if(NOT EXISTS "${directory}/ns/${name}")
    message(FATAL_ERROR "Missing initialization/history file ${name}")
  endif()
endforeach()
execute_process(COMMAND ${MPI_LAUNCHER} "${EXECUTABLE}" ${common}
  --initial-only=true --t-end=0.0002 --vtk=false --output-dir=${directory}/initial_only
  WORKING_DIRECTORY "${directory}/clean_working_directory"
  RESULT_VARIABLE result OUTPUT_VARIABLE log ERROR_VARIABLE error TIMEOUT 100)
if(NOT result EQUAL 0 OR NOT log MATCHES "Initial only : 1" OR log MATCHES "Final: time")
  message(FATAL_ERROR "Initial-only export unexpectedly evolved or failed: ${result}\n${log}\n${error}")
endif()
file(STRINGS "${directory}/initial_only/samples.csv" initial_samples)
list(LENGTH initial_samples initial_count)
if(NOT initial_count EQUAL 2 OR NOT EXISTS "${directory}/initial_only/initialization_audit.csv")
  message(FATAL_ERROR "Initial-only export must contain one initial sample and its audit")
endif()
execute_process(COMMAND ${MPI_LAUNCHER} "${EXECUTABLE}" ${common}
  --transport=inviscid --background=chisnell --interface-perturbation=false --t-end=0.000000002
  --initialization=legacy-dual --perturbation-normalization=legacy-integral
  --csv-interval=0 --vtk-interval=0 --vtk=false --output-dir=${directory}/inviscid
  WORKING_DIRECTORY "${directory}/clean_working_directory"
  RESULT_VARIABLE result OUTPUT_VARIABLE log ERROR_VARIABLE error TIMEOUT 60)
if(NOT result EQUAL 0 OR NOT log MATCHES "Final: time = 0.000000002")
  message(FATAL_ERROR "Independent inviscid smoke failed: ${result}\n${log}\n${error}")
endif()
if(NOT EXISTS "${directory}/inviscid/initial_chisnell_background.csv")
  message(FATAL_ERROR "Legacy Chisnell initialization is missing")
endif()
foreach(argument --t-end=0.0002 --background=unknown --reference=forbidden_old_reference.csv)
  execute_process(COMMAND ${MPI_LAUNCHER} "${EXECUTABLE}" ${common} "${argument}"
    --vtk=false --output-dir=${directory}/invalid
    WORKING_DIRECTORY "${directory}/clean_working_directory"
    RESULT_VARIABLE result OUTPUT_VARIABLE log ERROR_VARIABLE error TIMEOUT 30)
  if(result EQUAL 0)
    message(FATAL_ERROR "Invalid/post-focus/old-reference argument was accepted: ${argument}")
  endif()
endforeach()
message(STATUS "Independent Pullin NS/inviscid/VTK smoke succeeded: ${directory}")
