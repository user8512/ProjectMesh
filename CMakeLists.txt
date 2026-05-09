cmake_minimum_required(VERSION 3.16)

project(ProjectMeshTCSR LANGUAGES CXX)

# 当前项目只依赖 C++17 和头文件版 Eigen。
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# 确保 MSVC 正确处理源码中的中文注释。
if(MSVC)
    add_compile_options(/utf-8)
endif()

# Eigen 作为外部头文件库放在项目内，避免依赖系统安装路径。
set(EIGEN_INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/external/eigen-5.0.0")

if(NOT EXISTS "${EIGEN_INCLUDE_DIR}/Eigen/Core")
    message(FATAL_ERROR "Eigen headers not found at: ${EIGEN_INCLUDE_DIR}")
endif()

# meshblock 是核心库，包含 mesh IO、TCSR/TCSC 构建和 AABB 分块。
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

# meshblock_test 是当前主要测试入口，负责分阶段计时和输出可视化文件。
add_executable(meshblock_test
    test.cpp
)

target_link_libraries(meshblock_test
    PRIVATE
        meshblock
)
