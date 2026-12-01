#pragma once

#include "simulation/backend/PhysicsBackend.h"
#include "simulation/SimulationParameters.h"
#include "simulation/backend/cpu/CPUBackendParameters.h"
#include "simulation/backend/cuda/CUDABackendParameters.h"

#include <memory>

template<int D, typename T>
std::unique_ptr<PhysicsBackend<D, T>>
makePhysicsBackend(
    ComputeType type, 
    CpuBackendParameters& cpuParams, 
    CudaBackendParameters& cudaParams
);

