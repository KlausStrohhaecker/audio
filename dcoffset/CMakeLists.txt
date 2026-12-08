cmake_minimum_required(VERSION 3.13)

project(dcoffset C CXX)

set(CMAKE_C_STANDARD 11)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

find_package(ALSA REQUIRED)

# ALSA plugin: ALSA looks for libasound_module_pcm_<type>.so
add_library(asound_module_pcm_dcoffset MODULE src/pcm_dcoffset.c)
target_compile_definitions(asound_module_pcm_dcoffset PRIVATE PIC)
target_link_libraries(asound_module_pcm_dcoffset PRIVATE ALSA::ALSA)
target_compile_options(asound_module_pcm_dcoffset PRIVATE -Wall -Wextra -Werror)

add_executable(dcoffset-ctl src/dcoffset-ctl.cpp)
target_compile_options(dcoffset-ctl PRIVATE -Wall -Wextra -Werror)

include(GNUInstallDirs)
set(DCOFFSET_PLUGIN_DIR ${CMAKE_INSTALL_FULL_LIBDIR}/alsa-lib)
install(TARGETS asound_module_pcm_dcoffset LIBRARY DESTINATION ${DCOFFSET_PLUGIN_DIR})
install(TARGETS dcoffset-ctl RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})

# Example ALSA config with the plugin's install path filled in
configure_file(asoundrc.dcoffset.in asoundrc.dcoffset @ONLY)
