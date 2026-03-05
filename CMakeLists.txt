cmake_minimum_required(VERSION 3.18)
project(vs-nvoffruc LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# Find CUDA Toolkit
find_package(CUDAToolkit REQUIRED)

# Source files
set(SOURCES
    src/plugin.cpp
    src/nvoffruc_filter.cpp
)

# CUDA source files
set(CUDA_SOURCES
    src/format_convert.cu
)

# Include directories
include_directories(
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/../vapoursynth/sdk/include/vapoursynth
)

# Create shared library
add_library(vs-nvoffruc SHARED ${SOURCES} ${CUDA_SOURCES})

# Set output name
set_target_properties(vs-nvoffruc PROPERTIES
    PREFIX ""
    OUTPUT_NAME "vs-nvoffruc"
)

# Link libraries
target_link_libraries(vs-nvoffruc
    CUDA::cuda_driver
    ${CMAKE_CURRENT_SOURCE_DIR}/../vapoursynth/sdk/lib64/VapourSynth.lib
)

# Windows-specific settings
if(WIN32)
    target_compile_definitions(vs-nvoffruc PRIVATE _WIN32)
endif()

# CUDA architecture
set_target_properties(vs-nvoffruc PROPERTIES
    CUDA_ARCHITECTURES "75;86;89"  # Turing, Ampere, Ada
)
