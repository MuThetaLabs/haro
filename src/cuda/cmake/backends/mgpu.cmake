# cmake/backends/mgpu.cmake - haro_mgpu, the shared multi-GPU layer (PLAN-MULTIGPU.md section 3), phase P0: nothing in the engine calls it yet.
#
#   haro_mgpu_core   CPU only, no GPU header: the topology data model (DeviceSet, JSON), the placement planner, the transport choice, PCIe/sysfs reading.
#                      Built wherever tests are built or a GPU backend is on; its unit tests need no GPU and run on any CPU runner.
#   haro_mgpu        GPU builds (CUDA, and HIP through the hip_compat shim): DeviceGuard, the topology probe, the peer-copy and host-staged transports.
#   haro-topo        the probe as a program (`haro topo --json` in the Terminal runs it).
#
# Called from CMakeLists.txt after haro_cpu_tests(); `_haro_gpu_runtime_target` / `_haro_gpu_include_directories` are set by then.
macro(haro_mgpu)
  if(HARO_BUILD_TESTS OR HARO_ENABLE_CUDA OR HARO_ENABLE_HIP)
    add_library(haro_mgpu_core STATIC
      src/mgpu/device_set.cpp src/mgpu/placement.cpp src/mgpu/transport_choice.cpp src/mgpu/pcie_link.cpp)
    target_include_directories(haro_mgpu_core PUBLIC ${HARO_INCLUDE_DIR})
    target_compile_features(haro_mgpu_core PUBLIC cxx_std_20)
    target_link_libraries(haro_mgpu_core PUBLIC haro_warnings ${CMAKE_DL_LIBS})
  endif()

  if(HARO_BUILD_TESTS)
    foreach(_t device_set_test placement_test transport_choice_test pcie_link_test)
      add_executable(mgpu_${_t} tests/mgpu/${_t}.cpp)
      target_link_libraries(mgpu_${_t} PRIVATE haro_mgpu_core)
      add_test(NAME mgpu_${_t} COMMAND mgpu_${_t})
      set_tests_properties(mgpu_${_t} PROPERTIES TIMEOUT 120)
    endforeach()
  endif()

  if(HARO_ENABLE_CUDA OR HARO_ENABLE_HIP)
    add_library(haro_mgpu STATIC
      src/mgpu/device_guard.cpp src/mgpu/probe.cpp src/mgpu/probe_kernels.cu src/mgpu/transport_rt.cpp)
    target_include_directories(haro_mgpu PUBLIC ${HARO_INCLUDE_DIR} PRIVATE ${_haro_gpu_include_directories})
    target_link_libraries(haro_mgpu PUBLIC haro_mgpu_core ${_haro_gpu_runtime_target})

    add_executable(haro-topo src/mgpu/topo_main.cpp)
    haro_utf8_manifest(haro-topo)
    target_link_libraries(haro-topo PRIVATE haro_mgpu)

    # GPU tests: a stated skip (exit 77) on a machine with too few devices, never a silent pass
    if(HARO_BUILD_TESTS)
      foreach(_t device_guard_test probe_test transport_test)
        add_executable(mgpu_${_t} tests/mgpu/${_t}.cpp)
        target_include_directories(mgpu_${_t} PRIVATE ${_haro_gpu_include_directories})
        target_link_libraries(mgpu_${_t} PRIVATE haro_mgpu)
        add_test(NAME mgpu_${_t} COMMAND mgpu_${_t})
        set_tests_properties(mgpu_${_t} PROPERTIES TIMEOUT 300 SKIP_RETURN_CODE 77)
      endforeach()
    endif()
  endif()
endmacro()
