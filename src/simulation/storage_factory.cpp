#include "storage_factory.h"
#include "cpu/cpu_particle_storage.h"
#include "cuda/cuda_particle_storage.cuh"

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