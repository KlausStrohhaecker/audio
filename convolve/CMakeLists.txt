cmake_minimum_required(VERSION 3.20)

project(convolve VERSION 2.0 LANGUAGES CXX)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(CONVOLVE_NATIVE "Optimize for the CPU of the build machine (-march=native)" ON)
option(CONVOLVE_TESTS "Build the unit tests" ON)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(Threads REQUIRED)

# link-time optimization for optimized builds
include(CheckIPOSupported)
check_ipo_supported(RESULT CONVOLVE_IPO OUTPUT CONVOLVE_IPO_MSG LANGUAGES CXX)
if(CONVOLVE_IPO)
  set(CMAKE_INTERPROCEDURAL_OPTIMIZATION_RELEASE ON)
endif()

# Note: no -ffast-math: the Karatsuba combination steps rely on IEEE evaluation order.
add_library(convolver STATIC src/convolver.cpp src/audio_file.cpp)
target_include_directories(convolver PUBLIC src)
target_link_libraries(convolver PUBLIC Threads::Threads)
target_compile_options(convolver PUBLIC
  -Wall -Wextra -Wpedantic -Werror
  $<$<CONFIG:Release>:-O3>
  $<$<BOOL:${CONVOLVE_NATIVE}>:-march=native>)

add_executable(convolve src/main.cpp)
target_link_libraries(convolve PRIVATE convolver)
target_link_options(convolve PRIVATE $<$<CONFIG:Release>:-s>)

if(CONVOLVE_TESTS)
  enable_testing()
  add_executable(convolver_test tests/convolver_test.cpp)
  target_link_libraries(convolver_test PRIVATE convolver)
  add_test(NAME convolver_test COMMAND convolver_test)
endif()
