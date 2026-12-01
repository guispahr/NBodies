#include "simulation/storage/StorageFactory.h"
#include "simulation/storage/cpu/CPUParticleStorage.h"
#include "simulation/storage/cuda/CUDAParticleStorage.cuh"

#include <stdexcept>

template<int D, typename T>
std::unique_ptr<ParticleStorage<D, T>>
makeParticleStorage<D, T>(
    ComputeType type
)
{
    switch (type) {
    case ComputeType::CPU:
        return std::make_unique<CpuParticleStorage<D, T>>();

    case ComputeType::CUDA:
        return std::make_unique<CudaParticleStorage<D, T>>();
    }
}

template std::unique_ptr<ParticleStorage<2, float>>
makeParticleStorage<2, float>(ComputeType);

template std::unique_ptr<ParticleStorage<2, double>> 
makeParticleStorage<2, double>(ComputeType);

template std::unique_ptr<ParticleStorage<3, float>> 
makeParticleStorage<3, float>(ComputeType);

template std::unique_ptr<ParticleStorage<3, double>> 
makeParticleStorage<3, double>(ComputeType);