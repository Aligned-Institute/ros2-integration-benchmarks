cmake_minimum_required(VERSION 3.16)
project(hdc_robotics_kernel LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

add_library(hdc_kernel SHARED src/hdc_kernel.cpp)
target_include_directories(hdc_kernel PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang|AppleClang")
  target_compile_options(hdc_kernel PRIVATE -O3 -Wall -Wextra)
  if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
    target_compile_options(hdc_kernel PRIVATE -march=native)
  endif()
endif()

add_executable(bench_kernel tests/bench_kernel.cpp)
target_link_libraries(bench_kernel PRIVATE hdc_kernel)
