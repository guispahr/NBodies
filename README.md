# GPU Particle Simulation

> **Work in progress!** This project is still under development, and things are changing as I experiment with different algorithms and implementations.

A particle simulation written in **C++ and CUDA**, where I'm exploring different ways to simulate and visualize large numbers of particles efficiently.

The project started as a way to learn more about GPU programming and physics simulations, and has gradually grown into a playground for implementing and comparing different algorithms, especially for collision detection and spatial queries.

## What does it do?

The idea is to simulate particles with different positions, velocities, and sizes, and let them interact with each other through physical forces and collisions.

I'm working on both 2D and 3D simulations, with a focus on making the computations efficient enough to handle large numbers of particles.

One of the main challenges is figuring out how to find nearby particles without having to check every possible pair. This is where spatial data structures come in.

## Algorithms

I've been experimenting with several approaches, both on the CPU and GPU:

- **Spatial Hashing (CPU):** A simple way to organize particles into cells and quickly find their neighbors.
- **Barnes–Hut (CPU):** A hierarchical approach to approximate long-range interactions between particles.
- **Sorted Uniform Grid (GPU):** Particles are sorted by their cell, making it possible to efficiently query neighboring cells using CUDA.
- **LBVH (GPU):** A Linear Bounding Volume Hierarchy built using Morton codes and a binary radix tree. I'm exploring it as an alternative to the uniform grid for spatial queries.

I'm particularly interested in comparing these approaches and understanding their trade-offs in terms of performance, memory usage, and scalability.

## Collision detection and resolution

The collision pipeline is split into two parts:

1. **Contact generation:** Use a spatial structure to find potentially colliding particles and generate contact constraints.
2. **Contact resolution:** Pass those contacts to a Jacobi-style iterative solver to resolve collisions.

Keeping these two steps separate means I can switch between different spatial structures without having to change the solver.

## Project structure

I'm trying to keep the code modular so that different algorithms and implementations can be tested independently.

The main parts are:

- **Simulation:** Handles particles, parameters, and the simulation loop.
- **Physics backend:** Allows switching between CPU and CUDA implementations.
- **Spatial structures:** Build the data structures used to find nearby particles.
- **Contact generator:** Turns spatial queries into collision contacts.
- **Jacobi solver:** Handles collision resolution.
- **Renderer:** Uses OpenGL to visualize the simulation, with CUDA/OpenGL interoperability for GPU data sharing.

## Technologies

- C++
- CUDA
- OpenGL
- CUB

## Bugs discovered

- Setting coefficient of restitution to zero produces error in Jacobi SOlver

## Things I'd like to explore next

There are still plenty of things I'd like to try:

- Improving the performance of the GPU implementations.
- Comparing LBVH and uniform grids for collision detection.
- Reducing memory usage, especially for large simulation domains.
- Adding more physical interactions and force models.
- Exploring whether hierarchical structures like BVHs could also be useful for long-range interactions.
- Improving the rendering pipeline and CUDA/OpenGL interoperability.

The main goal is to keep experimenting, understand the algorithms behind the simulation, and see how far I can push the computations on the GPU.


## Installation

### 1. Install CMake, Git and a C++ compiler

**Linux (Ubuntu):**

```bash
sudo apt update
sudo apt install build-essential cmake git
```

**Windows:**

- Install [Visual Studio Build Tools](https://visualstudio.microsoft.com/downloads/). Make sure to select **Desktop development with C++**, including MSVC and the Windows SDK.
- Install [CMake](https://cmake.org/download/).
- Install [Git](https://git-scm.com/downloads/).

### 2. Install the CUDA Toolkit

The CUDA Toolkit provides the CUDA compiler (`nvcc`) and the libraries required to build and run the GPU code.

**Linux:**

Follow the installation instructions for your distribution on the [NVIDIA CUDA Toolkit website](https://developer.nvidia.com/cuda-downloads).

**Windows:**

Download and install the [NVIDIA CUDA Toolkit](https://developer.nvidia.com/cuda-downloads).

Verify the installation by running:

```bash
nvcc --version
```

### 3. Install OpenGL and GLFW

GLFW is used to create the application window and OpenGL context.

**Linux (Ubuntu):**

```bash
sudo apt install libglfw3-dev libgl1-mesa-dev
```

**Windows:**

Install [vcpkg](https://github.com/microsoft/vcpkg) to manage the dependencies:

```powershell
cd C:\
git clone https://github.com/microsoft/vcpkg.git
cd C:\vcpkg
.\bootstrap-vcpkg.bat
```

Install GLFW for 64-bit Windows:

```powershell
C:\vcpkg\vcpkg.exe install glfw3:x64-windows
```

Verify the installation:

```powershell
C:\vcpkg\vcpkg.exe version
```

### 4. Configure the project

From the root directory of the project:

**Linux:**

```bash
cmake -S . -B build
```

**Windows:**

```powershell
cmake -S . -B build `
    -DCMAKE_TOOLCHAIN_FILE="C:\vcpkg\scripts\buildsystems\vcpkg.cmake"
```

### 5. Build the project

**Linux:**

```bash
cmake --build build
```

**Windows:**

Release:

```powershell
cmake --build build --config Release
```

Debug:

```powershell
cmake --build build --config Debug
```

### 6. Run the application

**Linux:**

```bash
./build/NBodies
```

**Windows:**

Release:

```powershell
.\build\Release\NBodies.exe
```

Debug:

```powershell
.\build\Debug\NBodies.exe
```