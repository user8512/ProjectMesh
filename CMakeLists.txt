cmake_minimum_required(VERSION 3.18)

option(PROJECTMESH_ENABLE_CUDA "Enable CUDA acceleration for selected mesh kernels" OFF)

if(PROJECTMESH_ENABLE_CUDA)
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
        set(CMAKE_CUDA_ARCHITECTURES 86)
    endif()
    project(ProjectMeshTCSR LANGUAGES CXX CUDA)
else()
    project(ProjectMeshTCSR LANGUAGES CXX)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(PROJECTMESH_ENABLE_CUDA)
    set(CMAKE_CUDA_STANDARD 17)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    find_package(CUDAToolkit REQUIRED)
endif()

if(MSVC)
    add_compile_options($<$<COMPILE_LANGUAGE:CXX>:/utf-8>)
endif()

set(EIGEN_INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/external/eigen-5.0.0")

if(NOT EXISTS "${EIGEN_INCLUDE_DIR}/Eigen/Core")
    message(FATAL_ERROR "Eigen headers not found at: ${EIGEN_INCLUDE_DIR}")
endif()

add_library(meshblock
    src/MeshBlock.cpp
    include/MeshBlock.h
    src/MeshBlockSubdivision.cpp
    include/MeshBlockSubdivision.h
    src/Mesh.cpp
    include/Mesh.h
    src/clustering.cpp
    include/clustering.h
)

if(PROJECTMESH_ENABLE_CUDA)
    target_sources(meshblock
        PRIVATE
            src/MeshBlockCuda.cu
            include/MeshBlockCuda.cuh
            src/MeshBlockConnectivityCuda.cu
            include/MeshBlockConnectivityCuda.cuh
            src/MeshBlockSubdivisionCuda.cu
            include/MeshBlockSubdivisionCuda.cuh
    )
    target_compile_definitions(meshblock
        PUBLIC
            PROJECTMESH_ENABLE_CUDA
    )
    target_link_libraries(meshblock
        PUBLIC
            CUDA::cudart
    )
    target_compile_options(meshblock
        PRIVATE
            $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr --expt-extended-lambda --default-stream=per-thread -Xcompiler=/utf-8>
    )
    set_target_properties(meshblock PROPERTIES
        CUDA_SEPARABLE_COMPILATION ON
        CUDA_RESOLVE_DEVICE_SYMBOLS ON
        VS_DEBUGGER_ENVIRONMENT
            "TMP=D:/Temp\nTEMP=D:/Temp\nCUDA_CACHE_PATH=D:/CudaCache\n__GL_SHADER_DISK_CACHE_PATH=D:/GLCache\n_NT_SYMBOL_PATH=srv*D:/Symbols*https://msdl.microsoft.com/download/symbols"
    )
endif()

target_include_directories(meshblock
    PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
        "${EIGEN_INCLUDE_DIR}"
)

add_executable(meshblock_test
    test.cpp
)

target_link_libraries(meshblock_test
    PRIVATE
        meshblock
)
