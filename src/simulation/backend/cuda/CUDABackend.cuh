#pragma once

#include "simulation/backend/PhysicsBackend.h"
#include "simulation/storage/cuda/CUDAParticleStorage.cuh"

#include <cstddef>
#include <memory>

// Forward declarations
template<int D, typename T>
class Particle;

struct CudaBackendParameters;

template<int D, typename T>
class SortedUniformGrid;

template<int D, typename T>
class LBVH;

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

    // Avoid copying large structures :)
    CudaPhysicsBackend(const CudaPhysicsBackend&) = delete;
    CudaPhysicsBackend& operator=(const CudaPhysicsBackend&) = delete;

    // Handle std::move if needed
    CudaPhysicsBackend(CudaPhysicsBackend&& other) noexcept;
    CudaPhysicsBackend& operator=(CudaPhysicsBackend&& other) noexcept;

    void step(
        ParticleStorage<D, T>& storage,
        float dt,
        SimulationBounds bounds
    ) override;

private:
 
    CudaBackendParameters& parameters;
    std::unique_ptr<SortedUniformGrid<D, T>> sortedUniformGrid;
    std::unique_ptr<LBVH<D, T>> lbvh;
    std::unique_ptr<ContactGenerator<D, T>> contactGenerator;
    std::unique_ptr<JacobiSolver<D, T>> jacobiSolver;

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