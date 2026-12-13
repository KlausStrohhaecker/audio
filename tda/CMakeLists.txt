cmake_minimum_required(VERSION 3.20)

project(tda VERSION 1.0 LANGUAGES CXX)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(TDA_NATIVE "Optimize for the CPU of the build machine (-march=native)" ON)
option(TDA_TESTS "Build the unit tests" ON)
option(TDA_ALSA "Build the ALSA plugin and tda-ctrl" ON)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# the sample file I/O is shared with the convolve tool
set(AUDIO_FILE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../convolve/src)

# Note: no -ffast-math: the compensated float summation relies on IEEE evaluation order.
# tda_core: the averaging process, no file I/O
add_library(tda_core STATIC src/tda.cpp)
target_include_directories(tda_core PUBLIC src)
set_target_properties(tda_core PROPERTIES POSITION_INDEPENDENT_CODE ON)  # also linked into the ALSA plugin
target_compile_options(tda_core PUBLIC
  -Wall -Wextra -Wpedantic -Werror
  $<$<CONFIG:Release>:-O3>
  $<$<BOOL:${TDA_NATIVE}>:-march=native>)

# tda: command line tool
add_executable(tda src/main.cpp ${AUDIO_FILE_DIR}/audio_file.cpp)
target_include_directories(tda PRIVATE ${AUDIO_FILE_DIR})
target_link_libraries(tda PRIVATE tda_core)
target_link_options(tda PRIVATE $<$<CONFIG:Release>:-s>)

if(TDA_TESTS)
  enable_testing()
  add_executable(tda_test tests/tda_test.cpp)
  target_link_libraries(tda_test PRIVATE tda_core)
  add_test(NAME tda_test COMMAND tda_test)
endif()

include(GNUInstallDirs)
install(TARGETS tda RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})

# ALSA plugin (ALSA looks for libasound_module_pcm_<type>.so) and its control app
if(TDA_ALSA)
  find_package(ALSA REQUIRED)

  add_library(asound_module_pcm_tda MODULE alsa/pcm_tda.cpp)
  target_compile_definitions(asound_module_pcm_tda PRIVATE PIC)
  target_link_libraries(asound_module_pcm_tda PRIVATE tda_core ALSA::ALSA)
  target_link_options(asound_module_pcm_tda PRIVATE $<$<CONFIG:Release>:-s>)

  add_executable(tda-ctrl alsa/tda-ctrl.cpp)
  target_link_libraries(tda-ctrl PRIVATE tda_core ALSA::ALSA)
  target_link_options(tda-ctrl PRIVATE $<$<CONFIG:Release>:-s>)

  set(TDA_PLUGIN_DIR ${CMAKE_INSTALL_FULL_LIBDIR}/alsa-lib)
  install(TARGETS asound_module_pcm_tda LIBRARY DESTINATION ${TDA_PLUGIN_DIR})
  install(TARGETS tda-ctrl RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})

  # example ALSA config with the plugin's install path filled in
  configure_file(alsa/asoundrc.tda.in asoundrc.tda @ONLY)
endif()
