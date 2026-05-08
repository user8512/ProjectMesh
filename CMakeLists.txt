cmake_minimum_required(VERSION 3.16)

project(ProjectMeshTCSR LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(MSVC)
    add_compile_options(/utf-8)
endif()

set(EIGEN_INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/external/eigen-5.0.0")

if(NOT EXISTS "${EIGEN_INCLUDE_DIR}/Eigen/Core")
    message(FATAL_ERROR "Eigen headers not found at: ${EIGEN_INCLUDE_DIR}")
endif()

add_library(meshblock
    src/MeshBlock.cpp
    include/MeshBlock.h
    src/Mesh.cpp
    include/Mesh.h
    src/clustering.cpp
    include/clustering.h
)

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
