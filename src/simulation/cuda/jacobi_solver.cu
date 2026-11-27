#include "cuda_physics_backend.cuh"
#include "jacobi_solver.cuh"
#include "cuda_backend_parameters.h"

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
void JacobiSolver<D, T>::solve(
    Particle<D, T>* d_particles,
    CudaContact<D, T>* d_contacts_,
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
        cudaMalloc(&d_temp_storage_, temp_storage_bytes_);
        CUDA_CHECK(cudaMalloc(
            &d_maxResidual_,
            sizeof(T)
        ));

        allocateResidualsBuffer();
    }
    
    int numBlocksContact = static_cast<int>(
        (totalContacts_ + threadsPerBlock - 1)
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
            totalContacts_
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
                totalContacts_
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
void JacobiSolver<D, T>::solve(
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
)
{
    static_assert(D == 2 || D == 3);

    if (particleCount == 0)
    {
        size_ = 0;
        return;
    }

    if (threadsPerBlock <= 0 || numBlocks <= 0)
        throw std::invalid_argument("Invalid CUDA launch dimensions.");

    if (particleCount != size_)
    {
        release();

        // Reserve memory for the new velocities buffer
        size_ = particleCount;
        const std::size_t bytesVel = particleCount * sizeof(Vec<D, T>);
        const std::size_t bytesContact = particleCount * sizeof(std::size_t);

        CUDA_CHECK(cudaMalloc(&d_new_vel_, bytesVel));
        CUDA_CHECK(cudaMalloc(&d_contactCounts_, bytesContact));
        CUDA_CHECK(cudaMalloc(&d_contactOffsets_, bytesContact));

        CUDA_CHECK(
            cub::DeviceScan::ExclusiveSum(
                d_temp_storage_, 
                temp_storage_bytes_,
                d_contactCounts_, 
                d_contactOffsets_, 
                size_
            )
        );
        // Allocate temporary storage
        cudaMalloc(&d_temp_storage_, temp_storage_bytes_);
        CUDA_CHECK(cudaMalloc(
            &d_maxResidual_,
            sizeof(T)
        ));
    }

    if constexpr (D==2)
        countUniqueContacts2D<T>
            <<<numBlocks, threadsPerBlock>>>(
            d_particles,
            d_contactCounts_,
            d_values_,
            d_cellStart_,
            d_cellEnd_,
            particleCount,
            nx,
            ny,
            invCellSize
        );
    else if constexpr (D==3)
        countUniqueContacts3D<T>
            <<<numBlocks, threadsPerBlock>>>(
            d_particles,
            d_contactCounts_,
            d_values_,
            d_cellStart_,
            d_cellEnd_,
            particleCount,
            nx,
            ny,
            nz,
            invCellSize
        );

    // Compute number of contacts
    computeContactCapacity();

    if (!contactDetected)
        return;

    // Fill contacts
    if constexpr (D==2)
        fillContacts2D<T>
            <<<numBlocks, threadsPerBlock>>>(
            d_particles,
            d_contacts_,
            d_contactCounts_,
            d_contactOffsets_,
            d_values_,
            d_cellStart_,
            d_cellEnd_,
            particleCount,
            nx,
            ny,
            invCellSize,
            (T)solverParameters.restitution
        );
    else if constexpr (D==3)
        fillContacts3D<T>
            <<<numBlocks, threadsPerBlock>>>(
            d_particles,
            d_contacts_,
            d_contactCounts_,
            d_contactOffsets_,
            d_values_,
            d_cellStart_,
            d_cellEnd_,
            particleCount,
            nx,
            ny,
            nz,
            invCellSize,
            (T)solverParameters.restitution
        );

    int numBlocksContact = static_cast<int>(
        (totalContacts_ + threadsPerBlock - 1)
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
            totalContacts_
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
                totalContacts_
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
void JacobiSolver<D, T>::computeContactCapacity()
{
    // Run exclusive prefix sum
    CUDA_CHECK(
        cub::DeviceScan::ExclusiveSum(
            d_temp_storage_, 
            temp_storage_bytes_,
            d_contactCounts_, 
            d_contactOffsets_,
            size_
        )
    );

    // Copy the last offset and count from device to host
    std::size_t lastOffset = 0;
    std::size_t lastCount = 0;

    CUDA_CHECK(cudaMemcpy(
        &lastOffset,
        d_contactOffsets_ + (size_ - 1),
        sizeof(std::size_t),
        cudaMemcpyDeviceToHost
    ));

    CUDA_CHECK(cudaMemcpy(
        &lastCount,
        d_contactCounts_ + (size_ - 1),
        sizeof(std::size_t),
        cudaMemcpyDeviceToHost
    ));

    totalContacts_ = lastOffset + lastCount;

    if (totalContacts_ == 0)
    {
        contactDetected = false;
        return;
    }
    
    contactDetected = true;

    allocateContactBuffer();
    allocateResidualsBuffer();
}

template<int D, typename T>
void JacobiSolver<D, T>::allocateContactBuffer()
{

    std::size_t requiredMemory = 
        totalContacts_ * sizeof(CudaContact<D, T>);

    if (requiredMemory == 0 || requiredMemory <= contactCapacity_)
        return; 

    // Geometrically increase capacity
    std::size_t newCapacity =
        (contactCapacity_ == 0) ? 1 : contactCapacity_;

    while (newCapacity < requiredMemory)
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

    const std::size_t newBytes =
        newCapacity * sizeof(CudaContact<D, T>);

    CudaContact<D, T>* d_newContact = nullptr;

    CUDA_CHECK(cudaMalloc(&d_newContact, newBytes));

    if (d_contacts_ != nullptr)
    {
        const std::size_t oldBytes =
            contactCapacity_ * sizeof(CudaContact<D, T>);

        CUDA_CHECK(cudaMemcpy(
            d_newContact,       // Destination: new buffer
            d_contacts_,        // Source: old buffer
            oldBytes,
            cudaMemcpyDeviceToDevice
        ));

        CUDA_CHECK(cudaFree(d_contacts_));
    }

    d_contacts_ = d_newContact;
    contactCapacity_ = newCapacity;
}

template<int D, typename T>
void JacobiSolver<D, T>::allocateResidualsBuffer()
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
    if (d_contactCounts_)   cudaFree(d_contactCounts_);
    if (d_contactOffsets_)   cudaFree(d_contactOffsets_);
    if (d_temp_storage_) cudaFree(d_temp_storage_);
    if (d_contacts_) cudaFree(d_contacts_);
    if (d_residuals_) cudaFree(d_residuals_);
    if (d_maxResidual_) cudaFree(d_maxResidual_);
    if (d_reduceTemp_) cudaFree(d_reduceTemp_);
    
    d_new_vel_          = nullptr;
    d_contactCounts_    = nullptr;
    d_contactOffsets_   = nullptr;
    d_temp_storage_     = nullptr;
    d_contacts_         = nullptr;
    d_residuals_        = nullptr;
    d_maxResidual_      = nullptr;
    d_reduceTemp_       = nullptr;
    
    size_               = 0;
    totalContacts_      = 0;
    contactCapacity_    = 0;
    residualCapacity_   = 0;
    temp_storage_bytes_ = 0;
    reduceTempBytes_    = 0;
}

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
)
{
    const std::size_t i =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x
        + threadIdx.x;

    if (i >= particleCount_)
        return;

    auto& particle = d_particles[i];

    const int  cx = static_cast<int>(
        floor(particle.position[0] * invCellSize));
    const int  cy = static_cast<int>(
        floor(particle.position[1] * invCellSize));

    // reset total number of counts before looping
    d_contactCounts_[i]= 0;

    for (int dy = -1; dy <= 1; ++dy) 
    {
        for (int dx = -1; dx <= 1; ++dx) 
        {
            const int x = cx + dx;
            const int y = cy + dy;
            // std::size_t z = cz + dz;
            if (x < 0 || x >= nx ||
                y < 0 || y >= ny 
                // z < 0 || z >= nz
            )
                continue;

            std::size_t cellID = y * static_cast<std::size_t>(nx) + x;
            std::size_t startCell = d_cellStart_[cellID];
            std::size_t endCell = d_cellEnd_[cellID];

            if (startCell == particleCount_)
                continue;

            for (std::size_t idx = startCell; idx < endCell; ++idx)
            {
                std::size_t pID = d_values_[idx];

                if (pID <= i)
                    continue;

                const auto& neighbor = d_particles[pID];

                // Overlap checking
                T distance = length(particle.position - neighbor.position);

                if (distance > particle.radius + neighbor.radius)
                    continue;

                d_contactCounts_[i] += 1;
            }
        }
    }
}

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
)
{
    const std::size_t i =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x
        + threadIdx.x;

    if (i >= particleCount_)
        return;

    auto& particle = d_particles[i];

    const int  cx = static_cast<int>(
        floor(particle.position[0] * invCellSize));
    const int  cy = static_cast<int>(
        floor(particle.position[1] * invCellSize));
    const int  cz = static_cast<int>(
        floor(particle.position[2] * invCellSize));

    // reset total number of counts before looping
    d_contactCounts_[i]= 0;
    for (int dz = -1; dz <= 1; ++dz)
    {
        for (int dy = -1; dy <= 1; ++dy) 
        {
            for (int dx = -1; dx <= 1; ++dx) 
            {
                const int x = cx + dx;
                const int y = cy + dy;
                const int z = cz + dz;
                if (x < 0 || x >= nx ||
                    y < 0 || y >= ny ||
                    z < 0 || z >= nz
                )
                    continue;

                std::size_t cellID = (static_cast<std::size_t>(z) * static_cast<std::size_t>(ny) 
                                   + static_cast<std::size_t>(y)) * static_cast<std::size_t>(nx) 
                                   + static_cast<std::size_t>(x);
                std::size_t startCell = d_cellStart_[cellID];
                std::size_t endCell = d_cellEnd_[cellID];

                if (startCell == particleCount_)
                    continue;

                for (std::size_t idx = startCell; idx < endCell; ++idx)
                {
                    std::size_t pID = d_values_[idx];

                    if (pID <= i)
                        continue;

                    const auto& neighbor = d_particles[pID];

                    // Overlap checking
                    T distance = length(particle.position - neighbor.position);

                    if (distance > particle.radius + neighbor.radius)
                        continue;

                    d_contactCounts_[i] += 1;
                }
            }
        }
    }
}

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
)
{
    const std::size_t i =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x
        + threadIdx.x;

    if (i >= particleCount_ || d_contactCounts_[i] == 0)
        return;

    auto& particle = d_particles[i];

    const int  cx = static_cast<int>(
        floor(particle.position[0] * invCellSize));
    const int  cy = static_cast<int>(
        floor(particle.position[1] * invCellSize));
    
    std::size_t numContactCounted = 0;

    for (int dy = -1; dy <= 1; ++dy) 
    {
        for (int dx = -1; dx <= 1; ++dx) 
        {
            const int x = cx + dx;
            const int y = cy + dy;
            // std::size_t z = cz + dz;
            if (x < 0 || x >= nx ||
                y < 0 || y >= ny 
                // z < 0 || z >= nz
            )
                continue;

            std::size_t cellID = y * static_cast<std::size_t>(nx) + x;
            std::size_t startCell = d_cellStart_[cellID];
            std::size_t endCell = d_cellEnd_[cellID];

            if (startCell == particleCount_)
                continue;

            for (std::size_t idx = startCell; idx < endCell; ++idx)
            {
                std::size_t pID = d_values_[idx];

                if (pID <= i)
                    continue;

                const auto& neighbor = d_particles[pID];

                const auto delta = neighbor.position - particle.position;
                const T dist2 = dot(delta, delta);
                const T distance = sqrt(dist2);

                // Overlap checking
                if (distance > particle.radius + neighbor.radius)
                    continue;
                
                Vec<2, T> normal;
                if (dist2 > T(1e-12))
                {
                    normal = delta / distance;
                }
                else
                {
                    // Deterministic fallback direction
                    normal = Vec<2, T>{T(1), T(0)};
                }

                auto deltaV = neighbor.velocity - particle.velocity;
                auto vn = dot(deltaV, normal);
                auto targetNormalVelocity =
                    vn < -(T)velocityThreshold
                        ? -restitution * vn
                        : T(0);
                

                CudaContact<2, T> contact = {
                    i, 
                    pID, 
                    normal, 
                    (T)0, 
                    T(0),
                    targetNormalVelocity
                };
                auto contactIdx = d_contactOffsets_[i] + numContactCounted;
                d_contacts_[contactIdx] = contact;

                ++numContactCounted;
            }
        }
    }
}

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
)
{
    const std::size_t i =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x
        + threadIdx.x;

    if (i >= particleCount_ || d_contactCounts_[i] == 0)
        return;

    auto& particle = d_particles[i];

    const int  cx = static_cast<int>(
        floor(particle.position[0] * invCellSize));
    const int  cy = static_cast<int>(
        floor(particle.position[1] * invCellSize));
    const int  cz = static_cast<int>(
        floor(particle.position[2] * invCellSize));
    
    std::size_t numContactCounted = 0;
    for (int dz = -1; dz <= 1; ++dz)
    {
        for (int dy = -1; dy <= 1; ++dy) 
        {
            for (int dx = -1; dx <= 1; ++dx) 
            {
                const int x = cx + dx;
                const int y = cy + dy;
                const int z = cz + dz;
                if (x < 0 || x >= nx ||
                    y < 0 || y >= ny ||
                    z < 0 || z >= nz
                )
                    continue;

                std::size_t cellID = (static_cast<std::size_t>(z) * static_cast<std::size_t>(ny) 
                                   + static_cast<std::size_t>(y)) * static_cast<std::size_t>(nx) 
                                   + static_cast<std::size_t>(x);
                std::size_t startCell = d_cellStart_[cellID];
                std::size_t endCell = d_cellEnd_[cellID];

                if (startCell == particleCount_)
                    continue;

                for (std::size_t idx = startCell; idx < endCell; ++idx)
                {
                    std::size_t pID = d_values_[idx];

                    if (pID <= i)
                        continue;

                    const auto& neighbor = d_particles[pID];

                    const auto delta = neighbor.position - particle.position;
                    const T dist2 = dot(delta, delta);
                    const T distance = sqrt(dist2);

                    // Overlap checking
                    if (distance > particle.radius + neighbor.radius)
                        continue;
                    
                    Vec<3, T> normal;
                    if (dist2 > T(1e-12))
                        normal = delta/distance;
                    else
                        normal = Vec<3, T>{T(1), T(0), T(0)};

                    auto deltaV = neighbor.velocity - particle.velocity;
                    auto vn = dot(deltaV, normal);
                    auto targetNormalVelocity =
                        vn < -(T)velocityThreshold
                            ? -restitution * vn
                            : T(0);
                    

                    CudaContact<3, T> contact = {
                        i, 
                        pID, 
                        normal, 
                        (T)0, 
                        T(0),
                        targetNormalVelocity
                    };
                    auto contactIdx = d_contactOffsets_[i] + numContactCounted;
                    d_contacts_[contactIdx] = contact;

                    ++numContactCounted;
                }
            }
        }
    }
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