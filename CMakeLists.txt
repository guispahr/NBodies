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

    src/application/application.cpp

    src/window/window.cpp

    src/gui/gui.cpp

    src/simulation/simulation.cpp
    src/simulation/initial_conditions.cpp
    src/simulation/simulation_factory.cpp
    src/simulation/storage_factory.cpp 
    src/simulation/backend_factory.cpp
    src/simulation/cpu/cpu_physics_backend.cpp
    src/simulation/cpu/spatial_hash.cpp
    src/simulation/cpu/quadtree.cpp 
    # src/simulation/cpu/storage_factory.cpp 

    src/camera/camera.cpp
    
    src/renderer/renderer.cpp

    src/graphics/rectangle_mesh.cpp
    src/graphics/cuboid_mesh.cpp
    src/graphics/shader.cpp
    src/graphics/particle_buffer.cu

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
        src/simulation/cuda/cuda_physics_backend.cu
        src/simulation/cuda/sorted_uniform_grid.cu
        src/simulation/cuda/lbvh.cu
        src/simulation/cuda/contact_generator.cu
        src/simulation/cuda/jacobi_solver.cu
        src/simulation/cuda/particle_render_kernels.cu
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
    src/application

    src/window

    src/gui

    src/simulation

    src/graphics

    src/camera

    src/renderer
    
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