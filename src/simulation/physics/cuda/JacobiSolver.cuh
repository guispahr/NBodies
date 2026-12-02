#pragma once

#include "simulation/backend/PhysicsBackend.h"
#include "simulation/Particle.h"
#include "simulation/Vec.h"
#include "simulation/physics/cuda/CUDAContact.h"

#include <cuda_runtime.h>
#include <vector>
#include <cstddef>

struct JacobiSolverParameters;

template<int D, typename T>
class JacobiSolver
{
public:

    // JacobiSolver() = default;
    JacobiSolver(JacobiSolverParameters& solverParameters);

    ~JacobiSolver();

    // These buffers are owned by this object.
    JacobiSolver(const JacobiSolver&) = delete;
    JacobiSolver& operator=(const JacobiSolver&) = delete;

    JacobiSolver(JacobiSolver&& other) noexcept;
    JacobiSolver& operator=(JacobiSolver&& other) noexcept;

    void solve(
        Particle<D, T>* d_particles,
        CudaContact<D, T>* d_contacts_,
        std::size_t numContacts,
        std::size_t particleCount,
        int threadsPerBlock,
        int numBlocks
    );

private:

    JacobiSolverParameters& solverParameters;

    Vec<D, T>* d_new_vel_ = nullptr;
    T *d_residuals_ = nullptr;
    T* d_maxResidual_ = nullptr;

    std::size_t size_            = 0;
    std::size_t residualCapacity_ = 0;

    void* d_reduceTemp_ = nullptr;
    std::size_t reduceTempBytes_ = 0;

    int checkInterval = 2;

    void allocateResidualsBuffer(std::size_t numContacts);
    void release() noexcept;
};


template<int D, typename T>
__global__ void accumulateImpulse(
    const Particle<D, T>* d_particles,
    CudaContact<D, T>* d_contacts_,
    std::size_t numContacts
);

template<int D, typename T>
__global__ void accumulateImpulse(
    const Particle<D, T>* d_particles,
    Vec<D,T>* d_dv,
    CudaContact<D, T>* d_contacts_,
    T* d_residuals,
    std::size_t numContacts
);

template<int D, typename T>
__global__ void applyVelocityDeltas(
    Particle<D,T>* p, 
    Vec<D,T>* d_dv, 
    size_t n
);

template<int D, typename T>
__global__ void updateParticleVelocities(
    Particle<D, T>* d_particles,
    const CudaContact<D, T>* d_contacts,
    std::size_t numContacts,
    std::size_t particleCount
);

// template<typename T>
// __global__ void computeNewVelocities2D(
//     const Particle<2, T>* d_particles,
//     Vec<2, T>* d_new_vel,
//     const std::size_t* d_values_,
//     const std::size_t* d_cellStart_,
//     const std::size_t* d_cellEnd_,
//     std::size_t particleCount_,
//     int nx,
//     int ny,
//     T invCellSize
// );

// template<int D, typename T>
// __device__ Vec<D, T> computeImpulse(
//     Particle<D, T> pA,
//     Particle<D, T> pB
// );

// template<int D, typename T>
// __global__ void copyNewVelocities(
//     Particle<D, T>* d_particles,
//     Vec<D, T>* d_new_vel,
//     std::size_t particleCount_
// );