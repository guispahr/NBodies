#include "simulation/physics/cuda/JacobiSolver.cuh"
#include "simulation/backend/cuda/CUDABackend.cuh"
#include "simulation/backend/cuda/CUDABackendParameters.h"

#include <stdexcept>
#include <iostream>
#include <stdio.h>
#include <cub/device/device_scan.cuh>
#include <cub/device/device_reduce.cuh>

#define CUDA_CHECK(call)                                              \
    do {                                                              \
        cudaError_t err = (call);                                     \
        if (err != cudaSuccess) {                                     \
            std::cerr << "CUDA ERROR in function " << __func__       \
                      << " at " << __FILE__ << ":" << __LINE__       \
                      << "\n  Call: " << #call                        \
                      << "\n  Message: " << cudaGetErrorString(err)   \
                      << std::endl;                                   \
            throw std::runtime_error(cudaGetErrorString(err));        \
        }                                                             \
    } while (0)


namespace {
    // constexpr float restitution = 1.0f;
    constexpr float velocityThreshold = 0.5f;
    constexpr float tolerance = 1e-3f;
    constexpr float jacobiRelaxation = 0.5;
}

template<int D, typename T>
JacobiSolver<D, T>::JacobiSolver(
    JacobiSolverParameters& solverParameters
)
    : solverParameters(solverParameters)
{
}

template<int D, typename T>
JacobiSolver<D, T>::~JacobiSolver()
{
    release();
}

template<int D, typename T>
JacobiSolver<D, T>::JacobiSolver(JacobiSolver&& other) noexcept
    : solverParameters(other.solverParameters)
{
    release();

    d_new_vel_ = other.d_new_vel_;
    d_residuals_ = other.d_residuals_;
    d_maxResidual_ = other.d_maxResidual_;
    d_reduceTemp_ = other.d_reduceTemp_;

    size_ = other.size_;
    residualCapacity_ = other.residualCapacity_;
    reduceTempBytes_ = other.reduceTempBytes_;

    other.d_new_vel_ = nullptr;
    other.d_residuals_ = nullptr;
    other.d_maxResidual_ = nullptr;
    other.d_reduceTemp_ = nullptr;
    
    other.size_ = 0;
    other.residualCapacity_ = 0;
    other.reduceTempBytes_ = 0;
}

template<int D, typename T>
JacobiSolver<D, T>& JacobiSolver<D, T>::operator=(JacobiSolver&& other) noexcept
{
    if (this == &other)
        return *this;
    
    release();

    d_new_vel_ = other.d_new_vel_;
    d_residuals_ = other.d_residuals_;
    d_maxResidual_ = other.d_maxResidual_;
    d_reduceTemp_ = other.d_reduceTemp_;

    size_ = other.size_;
    residualCapacity_ = other.residualCapacity_;
    reduceTempBytes_ = other.reduceTempBytes_;

    other.d_new_vel_ = nullptr;
    other.d_residuals_ = nullptr;
    other.d_maxResidual_ = nullptr;
    other.d_reduceTemp_ = nullptr;
    
    other.size_ = 0;
    other.residualCapacity_ = 0;
    other.reduceTempBytes_ = 0;

    return *this;
}


template<int D, typename T>
void JacobiSolver<D, T>::solve(
    Particle<D, T>* d_particles,
    CudaContact<D, T>* d_contacts_,
    std::size_t numContacts,
    std::size_t particleCount,
    int threadsPerBlock,
    int numBlocks
)
{
    static_assert(D == 2 || D == 3);

    if (particleCount == 0)
    {
        size_ = 0;
        return;
    }

    if (numContacts == 0)
        return;

    if (threadsPerBlock <= 0 || numBlocks <= 0)
        throw std::invalid_argument("Invalid CUDA launch dimensions.");

    if (particleCount != size_)
    {
        release();

        // Reserve memory for the new velocities buffer
        size_ = particleCount;
        const std::size_t bytesVel = particleCount * sizeof(Vec<D, T>);

        CUDA_CHECK(cudaMalloc(&d_new_vel_, bytesVel));
        
        // Allocate temporary storage
        CUDA_CHECK(cudaMalloc(
            &d_maxResidual_,
            sizeof(T)
        ));

        allocateResidualsBuffer(numContacts);
    }
    
    int numBlocksContact = static_cast<int>(
        (numContacts + threadsPerBlock - 1)
        / threadsPerBlock
    );

    CUDA_CHECK(cudaMemset(
        d_new_vel_,
        0,
        particleCount * sizeof(Vec<D, T>)
    ));

    // Iterate to find the final velocities
    for (int i = 0; i < solverParameters.numIter; ++i)
    {

        accumulateImpulse<D, T>
            <<<numBlocksContact, threadsPerBlock>>>(
            d_particles,
            d_new_vel_,
            d_contacts_,
            d_residuals_,
            numContacts
        );

        applyVelocityDeltas<D, T>
            <<<numBlocks, threadsPerBlock>>>(
            d_particles,
            d_new_vel_,
            particleCount
        );

        if ((i + 1) % checkInterval == 0)
        {
            CUDA_CHECK(cub::DeviceReduce::Max(
                d_reduceTemp_,
                reduceTempBytes_,
                d_residuals_,
                d_maxResidual_,
                numContacts
            ));

            T maxResidual = T(0);

            CUDA_CHECK(cudaMemcpy(
                &maxResidual,
                d_maxResidual_,
                sizeof(T),
                cudaMemcpyDeviceToHost
            ));

            if (maxResidual < tolerance)
                break;
        }
    }
}

template<int D, typename T>
void JacobiSolver<D, T>::allocateResidualsBuffer(std::size_t totalContacts_)
{

    std::size_t requiredMemory = 
        totalContacts_ * sizeof(T);

    if (requiredMemory == 0 || requiredMemory <= residualCapacity_)
        return; 

    // Geometrically increase capacity
    std::size_t newCapacity =
        (residualCapacity_ == 0) ? 1 : residualCapacity_;

    // while (newCapacity < requiredMemory)
    while (newCapacity < totalContacts_)
    {
        // Avoid overflow when doubling
        if (newCapacity >
            std::numeric_limits<std::size_t>::max() / 2)
        {
            newCapacity = requiredMemory;
            break;
        }

        newCapacity *= 2;
    }

    // const std::size_t newBytes =
    //     newCapacity * sizeof(T);
    const std::size_t newBytes = newCapacity * sizeof(T);

    T* d_newResiduals = nullptr;

    CUDA_CHECK(cudaMalloc(&d_newResiduals, newBytes));

    if (d_residuals_ != nullptr)
    {
        const std::size_t oldBytes =
            residualCapacity_ * sizeof(T);

        CUDA_CHECK(cudaMemcpy(
            d_newResiduals,       // Destination: new buffer
            d_residuals_,        // Source: old buffer
            oldBytes,
            cudaMemcpyDeviceToDevice
        ));

        CUDA_CHECK(cudaFree(d_residuals_));
    }

    d_residuals_ = d_newResiduals;
    residualCapacity_ = newCapacity;

    std::size_t newTempBytes = 0;

    cub::DeviceReduce::Max(
        nullptr,
        newTempBytes,
        d_residuals_,
        d_maxResidual_,
        totalContacts_
    );


    if (newTempBytes > reduceTempBytes_)
    {
        if (d_reduceTemp_ != nullptr)
            CUDA_CHECK(cudaFree(d_reduceTemp_));

        CUDA_CHECK(cudaMalloc(&d_reduceTemp_, newTempBytes));

        reduceTempBytes_ = newTempBytes;
    }
}

template<int D, typename T>
void JacobiSolver<D, T>::release() noexcept
{
    if (d_new_vel_)   cudaFree(d_new_vel_);
    if (d_residuals_) cudaFree(d_residuals_);
    if (d_maxResidual_) cudaFree(d_maxResidual_);
    if (d_reduceTemp_) cudaFree(d_reduceTemp_);
    
    d_new_vel_          = nullptr;
    d_residuals_        = nullptr;
    d_maxResidual_      = nullptr;
    d_reduceTemp_       = nullptr;
    
    size_               = 0;
    residualCapacity_   = 0;
    reduceTempBytes_    = 0;
}

template<int D, typename T>
__global__ void accumulateImpulse(
    const Particle<D, T>* d_particles,
    CudaContact<D, T>* d_contacts_,
    std::size_t numContacts
)
{
    const std::size_t i =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x
        + threadIdx.x;

    if (i >= numContacts)
        return;

    auto& contact = d_contacts_[i];

    auto& pA = d_particles[contact.a];
    auto& pB = d_particles[contact.b];

    T invMassA = T(1) / pA.mass;
    T invMassB = T(1) / pB.mass;

    const auto& normal = contact.normal;

    auto delta = pB.velocity - pA.velocity;

    T vn = dot(delta, normal);
    
    T deltaLambda = (contact.targetNormalVelocity- vn)
                  / (invMassA + invMassB);

    T oldLambda = contact.accumulatedImpulse;
    T newLambda = max(T(0), oldLambda + deltaLambda);

    // T appliedLambda = newLambda - oldLambda;
    contact.deltaImpulse = newLambda - oldLambda;
    contact.accumulatedImpulse = newLambda;
}

template<int D, typename T>
__global__ void accumulateImpulse(
    const Particle<D, T>* d_particles,
    Vec<D, T>* d_dv,
    CudaContact<D, T>* d_contacts_,
    T* d_residuals,
    std::size_t numContacts
)
{
    const std::size_t i =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x
        + threadIdx.x;

    if (i >= numContacts)
        return;

    auto& contact = d_contacts_[i];

    auto& pA = d_particles[contact.a];
    auto& pB = d_particles[contact.b];

    T invMassA = T(1) / pA.mass;
    T invMassB = T(1) / pB.mass;

    const auto& normal = contact.normal;

    auto delta = pB.velocity - pA.velocity;

    T vn = dot(delta, normal);

    // Constraint violation before this iteration's correction
    d_residuals[i] =
        max(T(0), contact.targetNormalVelocity - vn);

    // T deltaLambda =
    //     -vn / (invMassA + invMassB);

    // constexpr T restitution = T(1);
    // T deltaLambda = -(T(1) + restitution) * vn
    //               / (invMassA + invMassB);

    T omega = T(jacobiRelaxation); // Starting experimental value

    T deltaLambda = omega * (contact.targetNormalVelocity- vn)
                  / (invMassA + invMassB);

    T oldLambda = contact.accumulatedImpulse;
    T newLambda = max(T(0), oldLambda + deltaLambda);

    // T appliedLambda = newLambda - oldLambda;
    contact.deltaImpulse = newLambda - oldLambda;
    contact.accumulatedImpulse = newLambda;

    // end of accumulateImpulse, with an extra Vec<D,T>* d_dv parameter
    const T dl = contact.deltaImpulse;
    for (int d = 0; d < D; ++d)
    {
        atomicAdd(&d_dv[contact.a][d], -invMassA * dl * normal[d]);
        atomicAdd(&d_dv[contact.b][d], +invMassB * dl * normal[d]);
    }
}

// replaces updateParticleVelocities: O(1) per particle
template<int D, typename T>
__global__ void applyVelocityDeltas(Particle<D,T>* p, Vec<D,T>* dv, size_t n)
{
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i >= n) return;
    p[i].velocity += dv[i];
    dv[i] = Vec<D,T>{};          // reset for the next iteration
}

// je devrais faire une liste pour chaque particule pour savoir directement quel contact prendre
///// TO BE INVESTIGATED
template<int D, typename T>
__global__ void updateParticleVelocities(
    Particle<D, T>* d_particles,
    const CudaContact<D, T>* d_contacts,
    std::size_t numContacts,
    std::size_t particleCount
)
{
    const std::size_t i =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x
        + threadIdx.x;

    if (i >= particleCount)
        return;

    Vec<D, T> totalImpulse;

    // Find every contact involving this particle.
    for (std::size_t k = 0; k < numContacts; ++k)
    {
        const auto& contact = d_contacts[k];

        if (contact.a != i && contact.b != i)
            continue;

        const Vec<D, T> impulse =
            contact.deltaImpulse * contact.normal;

        if (contact.a == i)
            totalImpulse -= impulse;
        else
            totalImpulse += impulse;
    }

    const T invMass = T(1) / d_particles[i].mass;

    ////// SHOULD scale by /num contacts to avoid over correction //////
    d_particles[i].velocity += invMass * totalImpulse;
    // d_nextVelocities[i] =
    //     d_particles[i].velocity + invMass * totalImpulse;
}


template class JacobiSolver<2, float>;
template class JacobiSolver<2, double>;
template class JacobiSolver<3, float>;
template class JacobiSolver<3, double>;