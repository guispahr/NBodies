#pragma once

#include "simulation/backend/PhysicsBackend.h"
#include "simulation/storage/cuda/CUDAParticleStorage.cuh"

#include <vector>
#include <cstddef>
#include <memory>

// Forward declarations
template<int D, typename T>
class Particle;

struct CudaBackendParameters;

template<int D, typename T>
class SortedUniformGrid;

template<int D, typename T>
class LinearBoundingVolumeHierarchy;

template<int D, typename T>
class ContactGenerator;

template<int D, typename T>
class JacobiSolver;

template<int D, typename T>
class CudaPhysicsBackend final : public PhysicsBackend<D, T>
{
public:

    using ParticleType = Particle<D, T>;

    CudaPhysicsBackend(CudaBackendParameters& parameters);
    ~CudaPhysicsBackend();

    void step(
        ParticleStorage<D, T>& storage,
        float dt,
        SimulationBounds bounds
    ) override;

    // void copyParticlesToGPU(
    //     const std::vector<ParticleType>& input
    // );

    // void copyParticlesToCPU(
    //     std::vector<ParticleType>& output
    // ) const;

private:

    // ParticleType* d_particles_ = nullptr;
    // std::size_t particleCount_ = 0;
    // std::size_t particleCapacity_ = 0;
 
    CudaBackendParameters& parameters;
    std::unique_ptr<SortedUniformGrid<D, T>> sortedUniformGrid;
    std::unique_ptr<ContactGenerator<D, T>> contactGenerator;
    std::unique_ptr<JacobiSolver<D, T>> jacobiSolver;

    std::unique_ptr<LinearBoundingVolumeHierarchy<D, T>> lbvh;

    double* d_energy_ = nullptr;

private:

    void step2D(
        CudaParticleStorage<D, T>& storage,
        float dt,
        SimulationBounds bounds
    );

    void step3D(
        CudaParticleStorage<D, T>& storage,
        float dt,
        SimulationBounds bounds
    );
};