# tools/vision - haro-vision, the picture reader of Haro's multimodal path (optional; setup.py builds it when the vision encoder is chosen).  Since
# 0.2.16 it is Haro's own Qwen vision tower alone (tools/vision/own): no llama.cpp, mtmd or ggml is compiled or linked into it (own-stack step 6).
#
#   cmake -S tools/vision -B build-vision -G Ninja -DCMAKE_BUILD_TYPE=Release
#         [-DHARO_VISION_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=native] [-DHARO_PORTABLE=OFF]
#         [-DHARO_VISION_SYCL=ON -DCMAKE_C_COMPILER=icx -DCMAKE_CXX_COMPILER=icpx (oneAPI sourced; Linux)]
#         [-DHARO_VISION_HIP=ON -DHARO_VISION_HIP_ARCHS="gfx1200;gfx1201" + the HIP compiler the engine build uses]
#         [-DHARO_VISION_ORACLES=ON -DLLAMA_DIR=<a llama.cpp checkout at the pin, outside this repository>: also the test oracle that needs llama.cpp's
#          mtmd (haro-vision-prep-oracle); nothing of it reaches haro-vision]
#   cmake --build build-vision --target haro-vision
#
# Portable (AVX2 baseline) is the default, so a reader built without extra flags runs on any AVX2 PC: the 0.1.32 release's encoder was built native on an
# AVX-512 machine and stopped with an illegal instruction elsewhere (#411 #412 #419).  setup.py, which builds for the PC it runs on, passes
# -DHARO_PORTABLE=OFF.  The CPU tower picks its kernel tier at run time (tools/vision/own/cpu_caps.h), so the flag only decides the generic code's floor.
# -DLLAMA_DIR is read only with HARO_VISION_ORACLES=ON (the package scripts and setup never pass it).
cmake_minimum_required(VERSION 3.21)
set(CMAKE_OSX_DEPLOYMENT_TARGET "15.0" CACHE STRING "the oldest macOS the binaries run on")
project(haro_vision C CXX)
include(${CMAKE_CURRENT_SOURCE_DIR}/../../cuda/cmake/haro_symbols.cmake)   # -DHARO_KEEP_SYMBOLS=ON: host debug information, same machine code

if(DEFINED CACHE{GGML_CCACHE})
  option(GGML_CCACHE "ggml: use ccache if available" ON)
endif()

set(LLAMA_DIR "" CACHE PATH "a llama.cpp checkout at the pin (engine/third_party/ggml/VERSION.txt), outside this repository: for the test oracle only (HARO_VISION_ORACLES)")
option(HARO_VISION_CUDA "run the vision encoder on an NVIDIA GPU (our tower with cuBLAS)" OFF)
option(HARO_VISION_HIP "run the vision encoder on an AMD GPU (our tower with hipBLAS); the program is named haro-vision-hip" OFF)
option(HARO_VISION_SYCL "run the vision encoder on an Intel GPU (our tower with oneMKL, needs the oneAPI icx/icpx compilers); the program is named haro-vision-sycl" OFF)
set(HARO_VISION_HIP_ARCHS "" CACHE STRING "the gfx architectures haro-vision-hip is compiled for (';'-separated)")
option(HARO_VISION_ORACLES "also build the llama.cpp-based test oracles (not part of any package)" OFF)
if(HARO_VISION_HIP AND HARO_VISION_CUDA)
  message(FATAL_ERROR "haro-vision: HARO_VISION_CUDA and HARO_VISION_HIP are two different programs")
endif()
if(HARO_VISION_SYCL AND (HARO_VISION_CUDA OR HARO_VISION_HIP))
  message(FATAL_ERROR "haro-vision: HARO_VISION_SYCL is its own program: not together with CUDA or HIP")
endif()
if(HARO_VISION_HIP AND NOT HARO_VISION_HIP_ARCHS)
  message(FATAL_ERROR "haro-vision: HARO_VISION_HIP needs HARO_VISION_HIP_ARCHS, for example \"gfx1200;gfx1201\"")
endif()
option(HARO_VISION_METAL "a Mac: our tower's Metal kernels in the program, so --gpu reads pictures on the Mac's GPU (OFF: CPU only)" ON)
option(HARO_PORTABLE "build for other PCs: AVX2 baseline, static MSVC runtime" ON)
if(HARO_PORTABLE AND MSVC)
  set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded")
endif()
if(HARO_PORTABLE)
  message(STATUS "haro-vision: portable build (AVX2 baseline, runs on other PCs)")
else()
  message(STATUS "haro-vision: native build for this CPU (HARO_PORTABLE=OFF) - not for other PCs")
endif()
# An older-CPU test build (the engine's HARO_ISA_FLOOR, CMakeLists.txt at the top): the own tower's reference for that floor instead of this machine's, so a
# newer box builds the program a CPU without AVX2 runs (with -DHARO_PORTABLE=OFF).  none = SSE4.2 (Nehalem / Westmere), avx = Sandy Bridge (AVX, no F16C /
# FMA), avx_f16c = Ivy Bridge.  Empty (the default) changes nothing.
set(HARO_ISA_FLOOR "" CACHE STRING "older-CPU test build: empty (default), none (SSE4.2), avx or avx_f16c")
set_property(CACHE HARO_ISA_FLOOR PROPERTY STRINGS "" none avx avx_f16c)
if(HARO_ISA_FLOOR)
  if(NOT HARO_ISA_FLOOR MATCHES "^(none|avx|avx_f16c)$")
    message(FATAL_ERROR "HARO_ISA_FLOOR must be empty, none, avx or avx_f16c (got '${HARO_ISA_FLOOR}')")
  endif()
  if(HARO_PORTABLE)
    message(FATAL_ERROR "HARO_ISA_FLOOR (an older-CPU build) needs -DHARO_PORTABLE=OFF")
  endif()
  message(STATUS "haro-vision: the own tower's reference for the floor ${HARO_ISA_FLOOR} (an older-CPU test build)")
endif()
if(HARO_VISION_HIP)
  # the GPU languages are enabled here, in the program's own directory, before the tower's subdirectory compiles its one CUDA / HIP source
  set(CMAKE_HIP_ARCHITECTURES "${HARO_VISION_HIP_ARCHS}")
  # #3359: a Linux toolchain links a PIE; the HIP objects must be position independent (the engine's HIP build says the same in cmake/hip_backend.cmake)
  set(CMAKE_POSITION_INDEPENDENT_CODE ON)
  enable_language(HIP)
endif()
if(HARO_VISION_CUDA)
  enable_language(CUDA)
endif()

# Haro's own Qwen vision tower (own-stack phase 3): tools/vision/own, no ggml or llama.cpp inside
add_subdirectory(own)

add_executable(haro-vision haro_vision.cpp)
if(MSVC)   # #3202: the ANSI code page of the process is UTF-8, so a Cyrillic model folder reaches the reader intact (see ../../CMakeLists.txt)
  target_sources(haro-vision PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/haro-utf8.manifest)
endif()
target_link_libraries(haro-vision PRIVATE haro_vit_own)
target_compile_features(haro-vision PRIVATE cxx_std_17)
set_target_properties(haro-vision PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
if(HARO_VISION_HIP)
  # beside haro (and, in a component, the CPU reader "haro-vision"): the GPU reader is its own program, so a PC where
  # the HIP runtime does not load still has the CPU one to fall back on
  set_target_properties(haro-vision PROPERTIES OUTPUT_NAME haro-vision-hip)
  string(REPLACE ";" "," _hip_archs "${HARO_VISION_HIP_ARCHS}")
  target_compile_definitions(haro-vision PRIVATE HARO_VISION_HIP HARO_VISION_HIP_ARCHS="${_hip_archs}")
endif()
if(APPLE AND HARO_VISION_METAL)
  target_compile_definitions(haro-vision PRIVATE HARO_VISION_METAL)
endif()
if(HARO_VISION_SYCL)
  # the Intel GPU reader is its own program too, beside the CPU reader "haro-vision" it falls back on
  set_target_properties(haro-vision PROPERTIES OUTPUT_NAME haro-vision-sycl)
  target_compile_definitions(haro-vision PRIVATE HARO_VISION_SYCL)
endif()
if(WIN32 AND HARO_VISION_HIP)
  # hipblas.dll (and rocblas.dll behind it) live in rocm\bin of the engine package: loaded on first use, after main() has put that folder on
  # the DLL search path, so the reader starts from any PATH and says "no GPU" itself where there is none
  target_link_libraries(haro-vision PRIVATE delayimp)
  target_link_options(haro-vision PRIVATE -Wl,/delayload:hipblas.dll)
endif()
if(UNIX AND NOT APPLE)
  # the libraries it needs are the ones in its own folder (a component folder is relocatable): RUNPATH $ORIGIN
  set_target_properties(haro-vision PROPERTIES BUILD_WITH_INSTALL_RPATH ON INSTALL_RPATH "$ORIGIN")
  target_link_options(haro-vision PRIVATE -Wl,--enable-new-dtags)
endif()
if(HARO_VISION_SYCL AND UNIX AND NOT APPLE)
  # libsycl and the OpenMP runtime live in the oneAPI compiler's lib folder, which only a sourced setvars.sh puts on the search path:
  # recorded in the program, it starts from a plain shell (the server starts it with the PC's own environment)
  get_filename_component(_icpx_bin "${CMAKE_CXX_COMPILER}" REALPATH)
  get_filename_component(_icpx_bin "${_icpx_bin}" DIRECTORY)
  get_filename_component(_icpx_lib "${_icpx_bin}/../lib" ABSOLUTE)
  set_target_properties(haro-vision PROPERTIES INSTALL_RPATH "$ORIGIN;${_icpx_lib}")
endif()

# the HIP reader's architecture check (gpu_arch.h), without a GPU
add_executable(haro-vision-arch-test EXCLUDE_FROM_ALL gpu_arch_test.cpp)
target_compile_features(haro-vision-arch-test PRIVATE cxx_std_17)
set_target_properties(haro-vision-arch-test PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

if(HARO_VISION_ORACLES)
  # Test oracle only: llama.cpp's mtmd from an EXTERNAL checkout (-DLLAMA_DIR; the tree is not part of this repository), CPU only, for the
  # picture-preparation check (own/oracle_prep.cpp, the class mtmd_tokenize uses).  No package carries it, and haro-vision never links it.
  if(NOT EXISTS "${LLAMA_DIR}/tools/mtmd/mtmd.h")
    message(FATAL_ERROR "HARO_VISION_ORACLES needs -DLLAMA_DIR=<a llama.cpp checkout at the pin>: it is not vendored")
  endif()
  set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
  foreach(_o LLAMA_BUILD_COMMON LLAMA_BUILD_TOOLS LLAMA_BUILD_TESTS LLAMA_BUILD_EXAMPLES LLAMA_BUILD_SERVER LLAMA_BUILD_APP LLAMA_OPENSSL LLAMA_CURL
             GGML_BACKEND_DL GGML_CUDA GGML_HIP GGML_SYCL GGML_METAL GGML_OPENMP)
    set(${_o} OFF CACHE BOOL "" FORCE)
  endforeach()
  set(LLAMA_BUILD_MTMD ON CACHE BOOL "" FORCE)
  add_subdirectory(${LLAMA_DIR} llama EXCLUDE_FROM_ALL)
  add_executable(haro-vision-prep-oracle EXCLUDE_FROM_ALL own/oracle_prep.cpp)
  target_link_libraries(haro-vision-prep-oracle PRIVATE mtmd llama)
  target_include_directories(haro-vision-prep-oracle PRIVATE ${LLAMA_DIR}/tools/mtmd ${LLAMA_DIR}/ggml/include ${LLAMA_DIR}/include)
  target_compile_features(haro-vision-prep-oracle PRIVATE cxx_std_17)
  set_target_properties(haro-vision-prep-oracle PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
endif()
