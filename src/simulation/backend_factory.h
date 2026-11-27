#pragma once

#include "physics_backend.h"
#include "simulation_parameters.h"
#include "cpu/cpu_backend_parameters.h"
#include "cuda/cuda_backend_parameters.h"

#include <memory>

template<int D, typename T>
std::unique_ptr<PhysicsBackend<D, T>>
makePhysicsBackend(
    ComputeType type, 
    CpuBackendParameters& cpuParams, 
    CudaBackendParameters& cudaParams
);

