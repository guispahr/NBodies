#pragma once

#include "physics_backend.h"
#include "particle.h"
#include "vec.h"

#include <cuda_runtime.h>
#include <vector>
#include <cstddef>

template<int D, typename T>
struct CudaContact
{
    std::size_t a;
    std::size_t b;

    Vec<D, T> normal;

    T accumulatedImpulse = T(0);
    T deltaImpulse = T(0);
    T targetNormalVelocity = T(0);
};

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

    void solve(
        Particle<D, T>* d_particles,
        const std::size_t* d_values_,
        const std::size_t* d_cellStart_,
        const std::size_t* d_cellEnd_,
        std::size_t particleCount,
        int nx,
        int ny,
        int nz,
        T invCellSize,
        int threadsPerBlock,
        int numBlocks
    );

    void solve(
        Particle<D, T>* d_particles,
        CudaContact<D, T>* d_contacts_,
        std::size_t particleCount,
        int threadsPerBlock,
        int numBlocks
    );

private:

    JacobiSolverParameters& solverParameters;

    Vec<D, T>* d_new_vel_ = nullptr;
    std::size_t* d_contactCounts_ = nullptr;
    std::size_t* d_contactOffsets_ = nullptr;
    CudaContact<D, T>* d_contacts_ = nullptr;
    T *d_residuals_ = nullptr;
    T* d_maxResidual_ = nullptr;

    std::size_t size_            = 0;
    std::size_t totalContacts_   = 0;
    std::size_t contactCapacity_ = 0;
    std::size_t residualCapacity_ = 0;
    bool contactDetected = false;

    void* d_temp_storage_           = nullptr;
    void* d_reduceTemp_ = nullptr;
    std::size_t temp_storage_bytes_ = 0;
    std::size_t reduceTempBytes_ = 0;

    int checkInterval = 2;

    // void ensureCapacity(std::size_t count);
    void computeContactCapacity();
    void allocateContactBuffer();
    void allocateResidualsBuffer();
    void release() noexcept;
};

template<typename T>
__global__ void countUniqueContacts2D(
    const Particle<2, T>* d_particles,
    std::size_t* d_contactCounts_,
    const std::size_t* d_values_,
    const std::size_t* d_cellStart_,
    const std::size_t* d_cellEnd_,
    std::size_t particleCount_,
    int nx,
    int ny,
    T invCellSize
);

template<typename T>
__global__ void countUniqueContacts3D(
    const Particle<3, T>* d_particles,
    std::size_t* d_contactCounts_,
    const std::size_t* d_values_,
    const std::size_t* d_cellStart_,
    const std::size_t* d_cellEnd_,
    std::size_t particleCount_,
    int nx,
    int ny,
    int nz,
    T invCellSize
);

template<typename T>
__global__ void fillContacts2D(
    const Particle<2, T>* d_particles,
    CudaContact<2, T>* d_contacts_,
    std::size_t* d_contactCounts_,
    std::size_t* d_contactOffsets_,
    const std::size_t* d_values_,
    const std::size_t* d_cellStart_,
    const std::size_t* d_cellEnd_,
    std::size_t particleCount_,
    int nx,
    int ny,
    T invCellSize,
    T restitution
);

template<typename T>
__global__ void fillContacts3D(
    const Particle<3, T>* d_particles,
    CudaContact<3, T>* d_contacts_,
    std::size_t* d_contactCounts_,
    std::size_t* d_contactOffsets_,
    const std::size_t* d_values_,
    const std::size_t* d_cellStart_,
    const std::size_t* d_cellEnd_,
    std::size_t particleCount_,
    int nx,
    int ny,
    int nz,
    T invCellSize,
    T restitution
);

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