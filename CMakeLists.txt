cmake_minimum_required(VERSION 3.16)

project(NBodies LANGUAGES C CXX CUDA)

find_package(glfw3 CONFIG REQUIRED)

find_package(CUDAToolkit REQUIRED)

# set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# set(CMAKE_CUDA_STANDARD 20)
# set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# set(CMAKE_CUDA_ARCHITECTURES 89)

option(ENABLE_CUDA "Build the CUDA backend" ON)

add_executable(NBodies
    src/main.cpp

    src/application/App.cpp

    src/camera/Camera.cpp

    src/graphics/mesh/RectangleMesh.cpp
    src/graphics/mesh/CuboidMesh.cpp
    src/graphics/Shader.cpp

    src/gui/Gui.cpp
    
    src/renderer/Renderer.cpp

    src/simulation/InitialConditions.cpp
    src/simulation/Simulation.cpp
    src/simulation/SimulationFactory.cpp
    

    src/simulation/backend/BackendFactory.cpp
    src/simulation/backend/cpu/CPUBackend.cpp

    src/simulation/spatial/cpu/SpatialHashing.cpp
    src/simulation/spatial/cpu/Quadtree.cpp 

    src/simulation/storage/StorageFactory.cpp 

    src/window/Window.cpp

    third_party/glad/gl.c
    third_party/imgui/imgui.cpp
    third_party/imgui/imgui_draw.cpp
    third_party/imgui/imgui_tables.cpp
    third_party/imgui/imgui_widgets.cpp
    third_party/imgui/imgui_demo.cpp
    third_party/imgui/backends/imgui_impl_glfw.cpp
    third_party/imgui/backends/imgui_impl_opengl3.cpp
)

if(ENABLE_CUDA)
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)

    target_sources(NBodies PRIVATE
        src/graphics/buffer/ParticleBuffer.cu

        src/simulation/backend/cuda/CUDABackend.cu

        src/simulation/spatial/cuda/SortedUniformGrid.cu
        src/simulation/spatial/cuda/LBVH.cu

        src/simulation/physics/cuda/ContactGenerator.cu
        src/simulation/physics/cuda/JacobiSolver.cu

        src/simulation/storage/cuda/ParticleRenderKernels.cu
    )

    set_target_properties(NBodies PROPERTIES
        CUDA_STANDARD 17
        CUDA_STANDARD_REQUIRED ON
        CUDA_ARCHITECTURES 89
    )

    target_compile_definitions(NBodies PRIVATE ENABLE_CUDA)
    target_link_libraries(NBodies PRIVATE CUDA::cudart)
endif()

target_include_directories(NBodies PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    # src/application

    # src/window

    # src/gui

    # src/simulation

    # src/graphics

    # src/camera

    # src/renderer
    
    third_party
    third_party/glad/include
    third_party/imgui
    third_party/imgui/backends
)

target_compile_options(NBodies PRIVATE
    $<$<COMPILE_LANGUAGE:C,CXX>:/W4>
)
target_link_libraries(NBodies PRIVATE
    glfw
    opengl32
    CUDA::cudart
)