#include "simulation/backend/BackendFactory.h"
#include "simulation/backend/cpu/CPUBackend.h"
#include "simulation/backend/cuda/CUDABackend.cuh"


#include <stdexcept>

template<int D, typename T>
std::unique_ptr<PhysicsBackend<D, T>>
makePhysicsBackend(
    ComputeType type, 
    CpuBackendParameters& cpuParams, 
    CudaBackendParameters& cudaParams
)
{
    switch (type) {
    case ComputeType::CPU:
        return std::make_unique<CpuPhysicsBackend<D, T>>(cpuParams);

    case ComputeType::CUDA:
        return std::make_unique<CudaPhysicsBackend<D, T>>(cudaParams);
    }

    throw std::invalid_argument("Unsupported physics backend");
}

template std::unique_ptr<PhysicsBackend<2, float>>
makePhysicsBackend<2, float>(
    ComputeType, CpuBackendParameters&, 
    CudaBackendParameters&
);

template std::unique_ptr<PhysicsBackend<2, double>> 
makePhysicsBackend<2, double>(
    ComputeType, CpuBackendParameters&, 
    CudaBackendParameters&
);

template std::unique_ptr<PhysicsBackend<3, float>> 
makePhysicsBackend<3, float>(
    ComputeType, CpuBackendParameters&, 
    CudaBackendParameters&
);

template std::unique_ptr<PhysicsBackend<3, double>> 
makePhysicsBackend<3, double>( 
    ComputeType, CpuBackendParameters&, 
    CudaBackendParameters&
);