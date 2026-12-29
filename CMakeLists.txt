cmake_minimum_required(VERSION 3.16)

project(ebsd_cpp_restoration LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs photo)
find_package(GTest REQUIRED)

add_executable(hello hello.cpp)

add_executable(opencv_check opencv_check.cpp)
target_include_directories(
    opencv_check PRIVATE ${OpenCV_INCLUDE_DIRS}
)
target_link_libraries(opencv_check PRIVATE ${OpenCV_LIBS})

add_library(ebsd_core src/stats.cpp)
target_include_directories(
    ebsd_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${OpenCV_INCLUDE_DIRS}
)
target_link_libraries(ebsd_core PUBLIC ${OpenCV_LIBS})
target_compile_options(
    ebsd_core PRIVATE -Wall -Wextra -Wpedantic
)

add_executable(image_stats src/image_stats.cpp)
target_link_libraries(image_stats PRIVATE ebsd_core)

enable_testing()
add_test(NAME opencv_smoke_test COMMAND opencv_check)

add_executable(test_stats tests/test_stats.cpp)
target_link_libraries(
    test_stats PRIVATE ebsd_core GTest::gtest_main
)

include(GoogleTest)
gtest_discover_tests(test_stats)
# Rotation core
target_sources(ebsd_core PRIVATE src/rotation.cpp)

add_executable(rotation_check src/rotation_check.cpp)
target_link_libraries(rotation_check PRIVATE ebsd_core)

add_executable(test_rotation tests/test_rotation.cpp)
target_link_libraries(
    test_rotation PRIVATE ebsd_core GTest::gtest_main
)
gtest_discover_tests(test_rotation)

find_package(Python3 REQUIRED COMPONENTS Interpreter)
add_test(
    NAME rotation_python_cpp_parity
    COMMAND
        ${Python3_EXECUTABLE}
        ${CMAKE_CURRENT_SOURCE_DIR}/python/check_rotation_parity.py
        --exe $<TARGET_FILE:rotation_check>
)

# Masked orientation metrics
target_sources(ebsd_core PRIVATE src/orientation_metrics.cpp)

add_executable(
    test_orientation_metrics
    tests/test_orientation_metrics.cpp
)

target_link_libraries(
    test_orientation_metrics PRIVATE ebsd_core GTest::gtest_main
)

gtest_discover_tests(test_orientation_metrics)

# Masked AMD Python/C++ parity
add_executable(masked_amd_check src/masked_amd_check.cpp)
target_link_libraries(masked_amd_check PRIVATE ebsd_core)

add_test(
    NAME masked_amd_python_cpp_parity
    COMMAND
        ${Python3_EXECUTABLE}
        ${CMAKE_CURRENT_SOURCE_DIR}/python/check_masked_amd_parity.py
        --exe $<TARGET_FILE:masked_amd_check>
)

# Notebook fixture comparison (registered only when the fixture exists)
set(NOTEBOOK_AMD_FIXTURE
    ${CMAKE_CURRENT_SOURCE_DIR}/tests/data/notebook_amd_fixture.json)
if(EXISTS ${NOTEBOOK_AMD_FIXTURE})
    add_test(
        NAME masked_amd_notebook_fixture
        COMMAND
            ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/python/check_notebook_amd_fixture.py
            --exe $<TARGET_FILE:masked_amd_check>
            --fixture ${NOTEBOOK_AMD_FIXTURE}
    )
endif()

# Chordal mean
target_sources(ebsd_core PRIVATE src/chordal_mean.cpp)

add_executable(test_chordal_mean tests/test_chordal_mean.cpp)
target_link_libraries(
    test_chordal_mean PRIVATE ebsd_core GTest::gtest_main
)
gtest_discover_tests(test_chordal_mean)

add_executable(chordal_mean_check src/chordal_mean_check.cpp)
target_link_libraries(chordal_mean_check PRIVATE ebsd_core)

set(CHORDAL_MEAN_FIXTURE
    ${CMAKE_CURRENT_SOURCE_DIR}/tests/data/chordal_mean_fixture.json)
if(EXISTS ${CHORDAL_MEAN_FIXTURE})
    add_test(
        NAME chordal_mean_python_cpp_parity
        COMMAND
            ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/python/check_chordal_mean_parity.py
            --exe $<TARGET_FILE:chordal_mean_check>
            --fixture ${CHORDAL_MEAN_FIXTURE}
    )
endif()

# Rotation matrix to Euler
target_sources(ebsd_core PRIVATE src/euler_conversion.cpp)

add_executable(test_euler_conversion tests/test_euler_conversion.cpp)
target_link_libraries(
    test_euler_conversion PRIVATE ebsd_core GTest::gtest_main
)
gtest_discover_tests(test_euler_conversion)

add_executable(rotation_to_euler_check src/rotation_to_euler_check.cpp)
target_link_libraries(rotation_to_euler_check PRIVATE ebsd_core)

set(ROTATION_TO_EULER_FIXTURE
    ${CMAKE_CURRENT_SOURCE_DIR}/tests/data/rotation_to_euler_fixture.json)
if(EXISTS ${ROTATION_TO_EULER_FIXTURE})
    add_test(
        NAME rotation_to_euler_notebook_fixture
        COMMAND
            ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/python/check_rotation_to_euler_parity.py
            --exe $<TARGET_FILE:rotation_to_euler_check>
            --fixture ${ROTATION_TO_EULER_FIXTURE}
    )
endif()

# TTA fusion
target_sources(ebsd_core PRIVATE src/tta_fusion.cpp)

add_executable(test_tta_fusion tests/test_tta_fusion.cpp)
target_link_libraries(
    test_tta_fusion PRIVATE ebsd_core GTest::gtest_main
)
gtest_discover_tests(test_tta_fusion)

add_executable(tta_fusion_check src/tta_fusion_check.cpp)
target_link_libraries(tta_fusion_check PRIVATE ebsd_core)

set(TTA_FUSION_FIXTURE
    ${CMAKE_CURRENT_SOURCE_DIR}/tests/data/tta_fusion_fixture.json)
if(EXISTS ${TTA_FUSION_FIXTURE})
    add_test(
        NAME tta_fusion_notebook_fixture
        COMMAND
            ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/python/check_tta_fusion_parity.py
            --exe $<TARGET_FILE:tta_fusion_check>
            --fixture ${TTA_FUSION_FIXTURE}
    )
endif()

# Exemplar refinement
target_sources(ebsd_core PRIVATE src/exemplar_refinement.cpp)

add_executable(test_exemplar_refinement tests/test_exemplar_refinement.cpp)
target_link_libraries(
    test_exemplar_refinement PRIVATE ebsd_core GTest::gtest_main
)
gtest_discover_tests(test_exemplar_refinement)

add_executable(exemplar_refine_check src/exemplar_refine_check.cpp)
target_link_libraries(exemplar_refine_check PRIVATE ebsd_core)

set(EXEMPLAR_FIXTURE
    ${CMAKE_CURRENT_SOURCE_DIR}/tests/data/exemplar_fixture.json)
if(EXISTS ${EXEMPLAR_FIXTURE})
    add_test(
        NAME exemplar_notebook_fixture
        COMMAND
            ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/python/check_exemplar_parity.py
            --exe $<TARGET_FILE:exemplar_refine_check>
            --fixture ${EXEMPLAR_FIXTURE}
    )
endif()

set(EXEMPLAR_EUCLID_FIXTURE
    ${CMAKE_CURRENT_SOURCE_DIR}/tests/data/exemplar_euclid_fixture.json)
if(EXISTS ${EXEMPLAR_EUCLID_FIXTURE})
    add_test(
        NAME exemplar_euclid_fixture
        COMMAND
            ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/python/check_exemplar_parity.py
            --exe $<TARGET_FILE:exemplar_refine_check>
            --fixture ${EXEMPLAR_EUCLID_FIXTURE}
    )
endif()

# Rotation-space Navier-Stokes inpainting
target_sources(ebsd_core PRIVATE src/rotation_space_ns.cpp)

add_executable(test_rotation_space_ns tests/test_rotation_space_ns.cpp)
target_link_libraries(
    test_rotation_space_ns PRIVATE ebsd_core GTest::gtest_main
)
gtest_discover_tests(test_rotation_space_ns)

add_executable(rotation_space_ns_check src/rotation_space_ns_check.cpp)
target_link_libraries(rotation_space_ns_check PRIVATE ebsd_core)

set(NS_FIXTURE
    ${CMAKE_CURRENT_SOURCE_DIR}/tests/data/rotation_space_ns_fixture.json)
set(NS_PARITY_ARGS "")
if(OpenCV_VERSION VERSION_LESS 4.10)
    # opencv issue 25389: before OpenCV 4.10 inpaint is wrong for holes close
    # to the top or left image border.
    list(APPEND NS_PARITY_ARGS --skip-near-top-left-border)
    message(STATUS
        "OpenCV ${OpenCV_VERSION} < 4.10: the rotation-space NS fixture skips "
        "cases whose holes are close to the top or left border.")
endif()
if(EXISTS ${NS_FIXTURE})
    add_test(
        NAME rotation_space_ns_notebook_fixture
        COMMAND
            ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/python/check_ns_parity.py
            --exe $<TARGET_FILE:rotation_space_ns_check>
            --fixture ${NS_FIXTURE}
            ${NS_PARITY_ARGS}
    )
endif()

# Timing benchmark (not registered as a test)
add_executable(pipeline_benchmark src/pipeline_benchmark.cpp)
target_link_libraries(pipeline_benchmark PRIVATE ebsd_core)

# Spatial rotation (quarter turns)
target_sources(ebsd_core PRIVATE src/spatial_rotation.cpp)

add_executable(test_spatial_rotation tests/test_spatial_rotation.cpp)
target_link_libraries(
    test_spatial_rotation PRIVATE ebsd_core GTest::gtest_main
)
gtest_discover_tests(test_spatial_rotation)

# Network input preparation (does not need ONNX Runtime)
target_sources(ebsd_core PRIVATE src/network_input.cpp)

add_executable(test_network_input tests/test_network_input.cpp)
target_link_libraries(
    test_network_input PRIVATE ebsd_core GTest::gtest_main
)
gtest_discover_tests(test_network_input)

add_executable(network_input_check src/network_input_check.cpp)
target_link_libraries(network_input_check PRIVATE ebsd_core)

set(NETWORK_FIXTURE
    ${CMAKE_CURRENT_SOURCE_DIR}/tests/data/ours_network_fixture.json)
if(EXISTS ${NETWORK_FIXTURE})
    add_test(
        NAME network_soft_mask_notebook_fixture
        COMMAND
            ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/python/check_network_parity.py
            --mode soft
            --exe $<TARGET_FILE:network_input_check>
            --fixture ${NETWORK_FIXTURE}
    )
endif()

# Network inference with ONNX Runtime (optional)
set(ONNXRUNTIME_ROOT "" CACHE PATH
    "ONNX Runtime release directory (contains include/ and lib/)")
if(NOT ONNXRUNTIME_ROOT
   AND EXISTS /opt/onnxruntime/include/onnxruntime_cxx_api.h)
    set(ONNXRUNTIME_ROOT /opt/onnxruntime)
endif()

if(ONNXRUNTIME_ROOT
   AND EXISTS ${ONNXRUNTIME_ROOT}/include/onnxruntime_cxx_api.h)
    message(STATUS "ONNX Runtime found at ${ONNXRUNTIME_ROOT}")

    add_library(
        ebsd_network src/network_runner.cpp src/restoration_pipeline.cpp
    )
    target_include_directories(
        ebsd_network SYSTEM PUBLIC ${ONNXRUNTIME_ROOT}/include
    )
    target_link_libraries(
        ebsd_network PUBLIC ebsd_core
        ${ONNXRUNTIME_ROOT}/lib/libonnxruntime.so
    )
    target_compile_options(
        ebsd_network PRIVATE -Wall -Wextra -Wpedantic
    )

    # pipeline_benchmark times the network stages when --model is given
    target_link_libraries(pipeline_benchmark PRIVATE ebsd_network)
    target_compile_definitions(pipeline_benchmark PRIVATE EBSD_HAVE_NETWORK=1)

    add_executable(network_check src/network_check.cpp)
    target_link_libraries(network_check PRIVATE ebsd_network)

    set(NETWORK_MODEL
        ${CMAKE_CURRENT_SOURCE_DIR}/models/ours_official_ft_best.onnx)
    if(EXISTS ${NETWORK_FIXTURE} AND EXISTS ${NETWORK_MODEL})
        add_test(
            NAME network_onnx_notebook_fixture
            COMMAND
                ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/python/check_network_parity.py
                --mode network
                --exe $<TARGET_FILE:network_check>
                --model ${NETWORK_MODEL}
                --fixture ${NETWORK_FIXTURE}
        )
    else()
        message(STATUS
            "models/ours_official_ft_best.onnx or the network fixture is "
            "missing: the ONNX comparison test is not registered.")
    endif()

    add_executable(pipeline_check src/pipeline_check.cpp)
    target_link_libraries(pipeline_check PRIVATE ebsd_network)

    set(PIPELINE_FIXTURE
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/data/ours_pipeline_fixture.json)
    if(EXISTS ${PIPELINE_FIXTURE} AND EXISTS ${NETWORK_MODEL})
        add_test(
            NAME pipeline_onnx_notebook_fixture
            COMMAND
                ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/python/check_pipeline_parity.py
                --exe $<TARGET_FILE:pipeline_check>
                --model ${NETWORK_MODEL}
                --fixture ${PIPELINE_FIXTURE}
        )
    endif()

    # Second case: another map, other hole shapes, a hole touching the border
    set(PIPELINE_FIXTURE_B
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/data/ours_pipeline_fixture_b.json)
    if(EXISTS ${PIPELINE_FIXTURE_B} AND EXISTS ${NETWORK_MODEL})
        add_test(
            NAME pipeline_onnx_notebook_fixture_b
            COMMAND
                ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/python/check_pipeline_parity.py
                --exe $<TARGET_FILE:pipeline_check>
                --model ${NETWORK_MODEL}
                --fixture ${PIPELINE_FIXTURE_B}
        )
    endif()
else()
    message(STATUS
        "ONNX Runtime not found: network inference targets are skipped. "
        "Set -DONNXRUNTIME_ROOT=<dir> to enable them.")
endif()
