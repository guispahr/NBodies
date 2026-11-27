#include "contact_generator.cuh"



template<int D, typename T>
ContactGenerator<D,T>::~ContactGenerator()
{
    release();
}


// template<int D, typename T>
// void ContactGenerator<D,T>::generateContacts(
//     Particle<D, T>* d_particles,
//     std::size_t particleCount
// )
// {
    
// }


template<int D, typename T>
void ContactGenerator<D,T>::generateContacts(
    Particle<D, T>* d_particles,
    UniformGridView<T> view,
    int threadsPerBlock
)
{
    static_assert(D == 2 || D == 3);

    auto d_values_     = view.values;
    auto d_cellStart_  = view.cellStart;
    auto d_cellEnd_    = view.cellEnd;
    auto particleCount = view.particleCount;
    auto invCellSize   = view.invCellSize;
    auto nx            = view.nx;
    auto ny            = view.ny;
    auto nz            = view.nz;

    const int numBlocks = static_cast<int>(
        (particleCount + threadsPerBlock - 1)
        / threadsPerBlock
    );

    if (particleCount == 0)
    {
        size_ = 0;
        return;
    }

    if (threadsPerBlock <= 0)
        throw std::invalid_argument("Invalid CUDA launch dimensions.");

    if (particleCount != size_)
    {
        release();

        // Reserve memory for the new velocities buffer
        size_ = particleCount;
        const std::size_t bytesContact = particleCount * sizeof(std::size_t);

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
}


template<int D, typename T>
void ContactGenerator<D, T>::computeContactCapacity()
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
}

template<int D, typename T>
void ContactGenerator<D, T>::allocateContactBuffer()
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
void ContactGenerator<D,T>::release()
{
    if (d_contactCounts_)   cudaFree(d_contactCounts_);
    if (d_contactOffsets_)   cudaFree(d_contactOffsets_);
    if (d_temp_storage_) cudaFree(d_temp_storage_);
    if (d_contacts_) cudaFree(d_contacts_);
    if (d_reduceTemp_) cudaFree(d_reduceTemp_);
    
    d_contactCounts_    = nullptr;
    d_contactOffsets_   = nullptr;
    d_temp_storage_     = nullptr;
    d_contacts_         = nullptr;
    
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