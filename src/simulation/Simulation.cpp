#include "simulation/Simulation.hpp"
// #include "cpu/cpu_physics_backend.h"
#include "simulation/InitialConditions.h"
#include "simulation/storage/StorageFactory.h"
#include "simulation/storage/cpu/CPUParticleStorage.h"
#include "simulation/storage/cuda/CUDAParticleStorage.cuh"
#include "simulation/storage/cuda/ParticleRenderKernels.cuh"
#include "simulation/backend/BackendFactory.h"
#include "simulation/storage/ParticleStorage.h"

#include <cstddef>
#include <iostream>
#include <stdexcept>

template<int D, typename T>
Simulation<D, T>::Simulation(
    SimulationParameters parameters
)
    : simParameters(parameters)
{
    if constexpr (D == 2)
    {
        std::cout << "Grid size : "
              << simParameters.bounds.x << " x " 
              << simParameters.bounds.y << '\n';
    }

    else if constexpr (D == 3)
    {
        std::cout << "Grid size : "
              << simParameters.bounds.x << " x " 
              << simParameters.bounds.y << " x " 
              << simParameters.bounds.z << '\n';
    }
    

    initialize();

    // if (parameters.computeType == ComputeType::CUDA)
    //     backend.
}

template<int D, typename T>
void Simulation<D, T>::step(float dt)
{
    if (!backend) {
        throw std::runtime_error(
            "Physics backend has not been configured"
        );
        return;
    }
    
    backend->step(*storage, dt, simParameters.bounds);
}

template<int D, typename T>
void Simulation<D, T>::step()
{
    if (!backend) {
        throw std::runtime_error(
            "Physics backend has not been configured"
        );
        return;
    }
    
    backend->step(*storage, simParameters.timeStep, simParameters.bounds);
}

template<int D, typename T>
void Simulation<D, T>::initStorage()
{
    auto storage_pointer = makeParticleStorage<D, T>(simParameters.computeType);
    storage = std::move(storage_pointer);
}

template<int D, typename T>
void Simulation<D, T>::initialize()
{
    std::vector<ParticleType> particles;
    particles.resize(simParameters.count);
    initializeParticles<D, T>(particles, simParameters.bounds);

    initStorage();
    storage->initialize(particles);

    setBackend();
}

template<int D, typename T>
SimulationParameters& Simulation<D, T>::getSimulationParameters()
{
    return simParameters;
}


template<int D, typename T>
CpuBackendParameters& Simulation<D, T>::getCpuParameters()
{
    return cpuBackendParameters;
}

template<int D, typename T>
CudaBackendParameters& Simulation<D, T>::getCudaParameters()
{
    return cudaBackendParameters;
}

template<int D, typename T>
std::size_t Simulation<D, T>::getParticleCount() const 
{
    return storage->size();
}

template<int D, typename T>
SimulationBounds Simulation<D, T>::getBounds() const
{
    return simParameters.bounds;
}

template<int D, typename T>
Dimensions Simulation<D, T>::getDimension() const
{
    return simParameters.dimension;
}

template<int D, typename T>
bool Simulation<D, T>::isCuda() const
{
    if (simParameters.computeType == ComputeType::CUDA)
        return true;

    return false;
}

template<int D, typename T>
void Simulation<D, T>::setBackend()
{
    // auto backendPointer = 
    //     makePhysicsBackend<D, T>(simParameters.computeType);

    auto backendPointer = 
        makePhysicsBackend<D, T>(
            simParameters.computeType, 
            cpuBackendParameters, 
            cudaBackendParameters
        );

    backend = std::move(backendPointer);
    // backend->init(particles);
}

template<int D, typename T>
void Simulation<D, T>::writeRenderData(
    std::vector<RenderParticle>& output
) const
{
    output.clear();
    output.reserve(storage->size());
    std::vector<Particle<D, T>> particles(storage->size());

    storage->copyToCPU(particles);

    for (const auto& p : particles)
    {
        RenderParticle rp;

        rp.x = static_cast<float>(p.position[0]);
        rp.y = static_cast<float>(p.position[1]);
        rp.radius = static_cast<float>(p.radius);

        if constexpr (D == 3)
        {
            rp.z = static_cast<float>(p.position[2]);
        }

        output.push_back(rp);
    }
}


template<int D, typename T>
void Simulation<D, T>::writeRenderDataToGPU(
    RenderParticle* deviceOutput
) const
{
    auto* cudaStorage = dynamic_cast<
        const ICudaParticleStorage<D, T>*
    >(storage.get());

    if (!cudaStorage)
        throw std::runtime_error("CUDA storage required.");

    const ParticleType* deviceParticles =
        cudaStorage->getDeviceData();

    const std::size_t count = storage->size();

    // constexpr int threads = 256;
    // const int blocks = (count + threads - 1) / threads;

    launchConvertParticlesToRenderData(
        deviceParticles,
        deviceOutput,
        count
    );
}

template class Simulation<2, float>;
template class Simulation<2, double>;
template class Simulation<3, float>;
template class Simulation<3, double>;


// template<int D, typename T>
// void Simulation<D, T>::setComputeType(const SimulationParameters& p)
// {
//     switch (p.computeType)
//     {
//         case ComputeType::CPU:
//             backend =
//                 std::make_unique<CpuPhysicsBackend<D, T>>();
//             break;

//         case ComputeType::CUDA:
//             // Add the CUDA backend when it is implemented.
//             throw std::runtime_error(
//                 "CUDA backend is not implemented"
//             );
//     }
// }