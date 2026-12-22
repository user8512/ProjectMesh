cmake_minimum_required(VERSION 3.18)

if(POLICY CMP0091)
    cmake_policy(SET CMP0091 NEW)
endif()

set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>DLL")
set(CMAKE_CUDA_RUNTIME_LIBRARY Shared)

option(PROJECTMESH_BUILD_VIEWER "Build the OpenGL mesh viewer" ON)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 86)
endif()
project(ProjectMeshTCSR LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
find_package(CUDAToolkit REQUIRED)

if(MSVC)
    add_compile_options($<$<COMPILE_LANGUAGE:CXX>:/utf-8>)
endif()

set(EIGEN_INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/external/eigen")

if(NOT EXISTS "${EIGEN_INCLUDE_DIR}/Eigen/Core")
    message(FATAL_ERROR "Eigen headers not found at: ${EIGEN_INCLUDE_DIR}")
endif()

set(PROJECTMESH_CORE_SOURCES
    modules/Core/src/MeshBlock.cpp
    modules/Core/include/MeshBlock.h
    modules/Core/src/Mesh.cpp
    modules/Core/include/Mesh.h
    modules/Core/include/configure.h
)

set(PROJECTMESH_CLUSTERING_SOURCES
    modules/Clustering/src/clustering.cpp
    modules/Clustering/include/clustering.h
)

set(PROJECTMESH_CCSUBDIV_SOURCES
    modules/CCSubdiv/src/MeshBlockSubdivision.cpp
    modules/CCSubdiv/include/MeshBlockSubdivision.h
)

set(PROJECTMESH_WORKBENCH_SOURCES
    modules/Workbench/src/MeshDocument.cpp
    modules/Workbench/include/MeshDocument.h
)

set(PROJECTMESH_QUALITY_SOURCES
    modules/Quality/include/MeshQuality.h
    modules/Quality/include/QualityStatistics.h
    modules/Quality/src/QualityStatistics.cpp
)

add_library(meshblock
    ${PROJECTMESH_CORE_SOURCES}
    ${PROJECTMESH_CLUSTERING_SOURCES}
    ${PROJECTMESH_CCSUBDIV_SOURCES}
    ${PROJECTMESH_WORKBENCH_SOURCES}
    ${PROJECTMESH_QUALITY_SOURCES}
)

target_sources(meshblock
    PRIVATE
        modules/CCSubdiv/src/MeshBlockCuda.cu
        modules/CCSubdiv/include/MeshBlockCuda.cuh
        modules/CCSubdiv/src/MeshBlockConnectivityCuda.cu
        modules/CCSubdiv/include/MeshBlockConnectivityCuda.cuh
        modules/CCSubdiv/src/MeshBlockSubdivisionCuda.cu
        modules/CCSubdiv/include/MeshBlockSubdivisionCuda.cuh
        modules/Core/src/MeshSmoothingCuda.cu
        modules/Core/include/MeshSmoothingCuda.cuh
        modules/Quality/src/MeshQualityCuda.cu
        modules/Quality/include/MeshQualityCuda.cuh
)
target_link_libraries(meshblock
    PUBLIC
        CUDA::cudart
)
target_compile_options(meshblock
    PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr --expt-extended-lambda --default-stream=per-thread>
)
if(MSVC)
    target_compile_options(meshblock PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8>)
endif()
set_target_properties(meshblock PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_RESOLVE_DEVICE_SYMBOLS ON
    VS_DEBUGGER_ENVIRONMENT
        "TMP=D:/Temp\nTEMP=D:/Temp\nCUDA_CACHE_PATH=D:/CudaCache\n__GL_SHADER_DISK_CACHE_PATH=D:/GLCache\n_NT_SYMBOL_PATH=srv*D:/Symbols*https://msdl.microsoft.com/download/symbols"
)

target_include_directories(meshblock
    PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}/modules/Core/include"
        "${CMAKE_CURRENT_SOURCE_DIR}/modules/Clustering/include"
        "${CMAKE_CURRENT_SOURCE_DIR}/modules/CCSubdiv/include"
        "${CMAKE_CURRENT_SOURCE_DIR}/modules/Workbench/include"
        "${CMAKE_CURRENT_SOURCE_DIR}/modules/Quality/include"
        "${EIGEN_INCLUDE_DIR}"
)

add_executable(meshblock_test
    test.cpp
)

target_link_libraries(meshblock_test
    PRIVATE
        meshblock
)

if(PROJECTMESH_BUILD_VIEWER)
    set(GLFW_BUILD_DOCS OFF CACHE BOOL "" FORCE)
    set(GLFW_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    set(GLFW_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
    set(GLFW_INSTALL OFF CACHE BOOL "" FORCE)
    set(USE_MSVC_RUNTIME_LIBRARY_DLL ON CACHE BOOL "" FORCE)
    add_subdirectory(external/glfw)

    add_library(glad STATIC
        external/glad/src/glad.c
    )
    set_target_properties(glad PROPERTIES
        MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>DLL"
    )
    target_include_directories(glad
        PUBLIC
            "${CMAKE_CURRENT_SOURCE_DIR}/external/glad/include"
    )

    add_library(imgui STATIC
        external/imgui/imgui.cpp
        external/imgui/imgui_draw.cpp
        external/imgui/imgui_tables.cpp
        external/imgui/imgui_widgets.cpp
        external/imgui/backends/imgui_impl_glfw.cpp
        external/imgui/backends/imgui_impl_opengl3.cpp
    )
    target_include_directories(imgui
        PUBLIC
            "${CMAKE_CURRENT_SOURCE_DIR}/external/imgui"
            "${CMAKE_CURRENT_SOURCE_DIR}/external/imgui/backends"
    )
    target_compile_definitions(imgui
        PUBLIC
            IMGUI_IMPL_OPENGL_LOADER_GLAD
    )
    target_link_libraries(imgui
        PUBLIC
            glfw
            glad
    )

    add_library(viewer_quality STATIC
        modules/Viewer/src/QualityQueue.cpp
        modules/Viewer/include/QualityQueue.h
    )
    target_include_directories(viewer_quality PUBLIC modules/Viewer/include)
    target_link_libraries(viewer_quality PUBLIC meshblock)

    enable_testing()
    add_executable(quality_queue_test test/quality_queue_test.cpp)
    target_link_libraries(quality_queue_test PRIVATE viewer_quality)
    add_test(NAME viewer_quality_queue COMMAND quality_queue_test)
    set_tests_properties(viewer_quality_queue PROPERTIES TIMEOUT 60)

    add_executable(meshblock_viewer
        modules/Viewer/src/ViewerApp.cpp
        modules/Viewer/src/ViewerRender.cpp
        modules/Viewer/include/ViewerRender.h
    )
    target_include_directories(meshblock_viewer
        PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}/modules/Viewer/include"
            "${CMAKE_CURRENT_SOURCE_DIR}/external/glm"
            "${CMAKE_CURRENT_SOURCE_DIR}/external/glfw/deps"
    )
    target_link_libraries(meshblock_viewer
        PRIVATE
            viewer_quality
            glfw
            glad
            imgui
    )
    if(WIN32)
        target_link_libraries(meshblock_viewer
            PRIVATE
                comdlg32
        )
    endif()
endif()
