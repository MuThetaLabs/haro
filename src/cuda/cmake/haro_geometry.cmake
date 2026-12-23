# cmake/haro_geometry.cmake - choose the model shape the kernels are compiled for (${HARO_INCLUDE_DIR}/haro/core/geometry.hpp).
#
#   -DHARO_GEOMETRY=<name>        ${HARO_INCLUDE_DIR}/haro/core/geometries/<name>.hpp   (default: flash_next)
#   -DHARO_GEOMETRY_FILE=<path>   any geometry header, for a shape that is not in the tree yet (day one of a new model)
#
# With neither set (or HARO_GEOMETRY=flash_next) nothing is added: no include directory, no definition, so the compile
# commands are the ones the build had before shapes were selectable.  Otherwise a one-line header
# <build>/haro_geometry/haro/core/geometry_selected.hpp names the chosen file and its directory goes first on the include
# path (geometry.hpp picks it up with __has_include).  Included by CMakeLists.txt, metal/CMakeLists.txt and sycl/CMakeLists.txt
# before any target is declared.
set(HARO_GEOMETRY "flash_next" CACHE STRING "model shape the kernels are compiled for: a header in ${HARO_INCLUDE_DIR}/haro/core/geometries")
set(HARO_GEOMETRY_FILE "" CACHE FILEPATH "a geometry header outside the tree (overrides HARO_GEOMETRY)")

get_filename_component(_haro_geo_root "${CMAKE_CURRENT_LIST_DIR}/.." ABSOLUTE)
set(_haro_geo_dir "${HARO_INCLUDE_DIR}/haro/core/geometries")
file(GLOB _haro_geo_all RELATIVE "${_haro_geo_dir}" "${_haro_geo_dir}/*.hpp")
string(REGEX REPLACE "\.hpp" "" _haro_geo_names "${_haro_geo_all}")
list(SORT _haro_geo_names)

set(_haro_geo_header "")
if(HARO_GEOMETRY_FILE)
  if(NOT EXISTS "${HARO_GEOMETRY_FILE}")
    message(FATAL_ERROR "HARO_GEOMETRY_FILE=${HARO_GEOMETRY_FILE} does not exist")
  endif()
  get_filename_component(_haro_geo_header "${HARO_GEOMETRY_FILE}" ABSOLUTE)
  get_filename_component(_haro_geo_label "${HARO_GEOMETRY_FILE}" NAME_WE)
elseif(NOT HARO_GEOMETRY STREQUAL "flash_next")
  if(NOT EXISTS "${_haro_geo_dir}/${HARO_GEOMETRY}.hpp")
    string(REPLACE ";" ", " _haro_geo_list "${_haro_geo_names}")
    message(FATAL_ERROR "HARO_GEOMETRY=${HARO_GEOMETRY}: no ${HARO_INCLUDE_DIR}/haro/core/geometries/${HARO_GEOMETRY}.hpp (have: ${_haro_geo_list})")
  endif()
  set(_haro_geo_header "${_haro_geo_dir}/${HARO_GEOMETRY}.hpp")
  set(_haro_geo_label "${HARO_GEOMETRY}")
endif()

if(_haro_geo_header)
  set(_haro_geo_out "${CMAKE_BINARY_DIR}/haro_geometry")
  file(MAKE_DIRECTORY "${_haro_geo_out}/haro/core")
  file(WRITE "${_haro_geo_out}/haro/core/geometry_selected.hpp.tmp"
       "// written by cmake/haro_geometry.cmake: the shape this build is compiled for\n#pragma once\n#include \"${_haro_geo_header}\"\n")
  configure_file("${_haro_geo_out}/haro/core/geometry_selected.hpp.tmp" "${_haro_geo_out}/haro/core/geometry_selected.hpp" COPYONLY)
  include_directories(BEFORE "${_haro_geo_out}")
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_haro_geo_header}")
  message(STATUS "haro: compiled geometry ${_haro_geo_label} (${_haro_geo_header})")
else()
  message(STATUS "haro: compiled geometry flash_next (default)")
endif()
