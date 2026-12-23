# Haro Engine: High-Density CUDA/Metal Inference Engine - top-level build.
#   cmake -S . -B build/cuda  -G Ninja -DHARO_BACKEND=cuda    (Linux or Windows, NVIDIA GPU)
#   cmake -S . -B build/metal -DHARO_BACKEND=metal            (macOS, Apple Silicon)
# Each backend is also a standalone CMake project (src/cuda, src/metal); scripts/ has the release commands.
cmake_minimum_required(VERSION 3.24)
project(haro LANGUAGES C CXX)
# ctest in the build root runs the engine's tests: they are registered in src/cuda, a subdirectory, and a test
# directory is reachable from the root only when the root itself enables testing
enable_testing()

option(HARO_HOST_CHECKS_ONLY "Build portable continuation and overlay checks without a GPU runtime" OFF)
include(cmake/HaroV12.cmake)
if(HARO_HOST_CHECKS_ONLY)
  add_executable(haro_host_checks
      src/cuda/tests/continuation_host.cpp
      src/cuda/src/core/haro_trunk_overlay.cpp
      src/cuda/src/core/haro_vxdf.cpp
      src/cuda/src/quant/dequant.cpp
      src/cuda/src/quant/types.cpp)
  target_compile_features(haro_host_checks PRIVATE cxx_std_17)
  target_compile_definitions(haro_host_checks PRIVATE HARO_HOST_CHECKS_ONLY=1 NOMINMAX)
  target_include_directories(haro_host_checks PRIVATE include)
  if(MSVC)
    target_compile_options(haro_host_checks PRIVATE /utf-8 /fp:strict /bigobj)
  endif()
  add_test(NAME branch_acceptance COMMAND haro_host_checks tree)
  foreach(test split8 split16 split32 ring dispatch reserve clipping)
    add_test(NAME ${test} COMMAND haro_host_checks ${test})
  endforeach()
  foreach(page 15 16 17)
    add_test(NAME checkpoint_${page} COMMAND haro_host_checks checkpoint ${page})
  endforeach()
  foreach(tag 8 12 14)
    foreach(width 256 512 2048)
      foreach(add 0 1)
        add_test(NAME native_${tag}_${width}_${add} COMMAND haro_host_checks quant ${tag} ${width} ${add})
      endforeach()
    endforeach()
  endforeach()
  return()
endif()

set(HARO_BACKEND "cuda" CACHE STRING "Backend to build: cuda or metal")
set_property(CACHE HARO_BACKEND PROPERTY STRINGS cuda metal)
option(HARO_BUILD_VISION "Build the Native Vision (BF16) encoder tool (haro-vision)" ON)
set(HARO_INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/include" CACHE PATH "Haro engine headers")

function(haro_default name type value doc)
  if(NOT DEFINED ${name})
    set(${name} "${value}" CACHE ${type} "${doc}")
  endif()
endfunction()

if(HARO_BACKEND STREQUAL "cuda")
  # Release defaults: the configuration measured on the CUDA build hosts. Override any of them with -D.
  haro_default(HARO_ENABLE_CUDA BOOL ON "Build the CUDA engine")
  haro_default(HARO_ENABLE_HIP BOOL OFF "HIP engine (not part of this release)")
  haro_default(HARO_ENABLE_SYCL BOOL OFF "SYCL engine (not part of this release)")
  haro_default(HARO_BUILD_HY4 BOOL OFF "Hunyuan engine (not part of this release)")
  haro_default(HARO_BUILD_HY4_FLASH BOOL OFF "Hunyuan Flash engine (not part of this release)")
  haro_default(HARO_BUILD_SPLIT BOOL OFF "Layer-split engine (not part of this release)")
  haro_default(HARO_BUILD_INKLING BOOL ON "Inkling drafter support")
  haro_default(HARO_BUILD_INKLING2 BOOL ON "Inkling-2 drafter support")
  haro_default(HARO_PORTABLE BOOL ON "Portable CPU code paths")
  haro_default(HARO_GEOMETRY STRING q4_lite "Model geometry preset")
  haro_default(HARO_NATIVE_EXPERTS BOOL ON "Native expert kernels")
  haro_default(HARO_Q6K_EXPERTS BOOL ON "Q6_K expert kernels")
  haro_default(HARO_OWN_CPU_QUANT BOOL ON "Built-in CPU quantization")
  haro_default(HARO_WERROR BOOL OFF "Warnings as errors")
  haro_default(HARO_VISION_CUDA BOOL ON "CUDA path of the vision encoder")
  add_subdirectory(src/cuda)
  if(HARO_BUILD_VISION)
    add_subdirectory(src/common/vision)
  endif()
elseif(HARO_BACKEND STREQUAL "metal")
  if(NOT APPLE)
    message(FATAL_ERROR "HARO_BACKEND=metal needs macOS on Apple Silicon")
  endif()
  haro_default(GGML_METAL BOOL ON "Metal backend")
  haro_default(GGML_METAL_EMBED_LIBRARY BOOL ON "Embed the Metal library")
  haro_default(GGML_BLAS BOOL ON "BLAS backend")
  haro_default(GGML_BLAS_VENDOR STRING Apple "BLAS vendor")
  haro_default(GGML_ACCELERATE BOOL ON "Apple Accelerate")
  haro_default(LLAMA_BUILD_COMMON BOOL ON "Common library")
  haro_default(LLAMA_BUILD_TOOLS BOOL ON "Tools (includes the server)")
  haro_default(LLAMA_BUILD_SERVER BOOL ON "haro-server")
  haro_default(LLAMA_BUILD_TESTS BOOL OFF "Upstream test suite")
  haro_default(LLAMA_BUILD_EXAMPLES BOOL OFF "Upstream examples")
  haro_default(LLAMA_BUILD_UI BOOL OFF "Web UI build (needs Node.js)")
  add_subdirectory(src/metal)
else()
  message(FATAL_ERROR "HARO_BACKEND must be cuda or metal (got '${HARO_BACKEND}')")
endif()

# Keep the original link graph when all candidate features are disabled.
if(HARO_V12_ENABLED)
  foreach(consumer haro haro-vision llama-server haro-server)
    if(TARGET ${consumer})
      target_link_libraries(${consumer} PRIVATE Haro::v12)
    endif()
  endforeach()
endif()

# On CUDA the existing HTTP service starts the native engine with --serve.
# Give the same linked engine a buildable server name without a second compilation.
if(HARO_BACKEND STREQUAL "cuda" AND TARGET haro AND NOT TARGET haro-server)
    add_custom_target(haro-server
        COMMAND "${CMAKE_COMMAND}" -E copy_if_different
            "$<TARGET_FILE:haro>" "$<TARGET_FILE_DIR:haro>/haro-server${CMAKE_EXECUTABLE_SUFFIX}"
        DEPENDS haro VERBATIM)
endif()
