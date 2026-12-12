cmake_minimum_required(VERSION 3.13)

project(convolve C)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

add_executable(convolve src/main.c src/convolve.c)

target_compile_options(convolve PRIVATE -O3 -Wall -Wextra -Werror)
target_link_options(convolve PRIVATE -s)
