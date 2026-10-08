cmake_minimum_required(VERSION 3.16)

project(ebsd_cpp_restoration LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Locate the installed OpenCV core module.
find_package(OpenCV REQUIRED COMPONENTS core)

# Build the existing hello-world program.
add_executable(hello hello.cpp)

# Build the OpenCV verification program.
add_executable(opencv_check opencv_check.cpp)

target_include_directories(
    opencv_check PRIVATE ${OpenCV_INCLUDE_DIRS}
)

target_link_libraries(
    opencv_check PRIVATE ${OpenCV_LIBS}
)

# Register the verification program as a basic smoke test.
enable_testing()
add_test(NAME opencv_smoke_test COMMAND opencv_check)