cmake_minimum_required(VERSION 3.13)

project(adc-stats CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS ON)   # gnu++17 (M_PI)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

find_package(ALSA REQUIRED)

add_executable(adc-stats src/main.cpp)
target_link_libraries(adc-stats PRIVATE ALSA::ALSA)
target_compile_options(adc-stats PRIVATE -Wall -Wextra -Werror)
