# Modified for the RTX 2080 Ti (sm_75) port.
add_library(hdlab_quant_fitq10 STATIC fitq10_loader.cpp fitq10_decode.cpp fitq10_kernels.cu)
add_library(hdlab::quant_fitq10 ALIAS hdlab_quant_fitq10)
target_compile_definitions(hdlab_quant_fitq10 PUBLIC HDLAB_ENABLE_QUANT_FITQ10=1)
target_link_libraries(hdlab_quant_fitq10 PUBLIC hdlab::quant_common)
set_target_properties(hdlab_quant_fitq10 PROPERTIES POSITION_INDEPENDENT_CODE ON)

if(BUILD_TESTING AND HDLAB_FAST_FMAD)
  add_executable(test_fitq10_gpu "${PROJECT_SOURCE_DIR}/tests/quant/test_fitq10_gpu.cu" ${hdlab_exe_manifest})
  target_link_libraries(test_fitq10_gpu PRIVATE hdlab_quant_fitq10 hdlab_core)
endif()

if(BUILD_TESTING AND HDLAB_SM75_BUILD)
  add_executable(test_t2_cpu_gpu "${PROJECT_SOURCE_DIR}/tests/quant/test_t2_cpu_gpu.cu" ${hdlab_exe_manifest})
  target_link_libraries(test_t2_cpu_gpu PRIVATE hdlab_quant_fitq10 hdlab_core)
  add_test(NAME quant.t2_cpu_gpu COMMAND test_t2_cpu_gpu)
  set_tests_properties(quant.t2_cpu_gpu PROPERTIES LABELS GPU SKIP_RETURN_CODE 77)
endif()
