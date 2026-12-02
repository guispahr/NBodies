#include "simulation/physics/cuda/ContactGenerator.cuh"

#include <stdexcept>
#include <cub/device/device_scan.cuh>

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

    // template<int D, typename T>
    // __device__ float3 toFloat3(const Vec<D, T>& v)
    // {
    //     if constexpr (D == 2)
    //         return make_float3(
    //             static_cast<float>(v[0]),
    //             static_cast<float>(v[1]),
    //             0.0f
    //         );
    //     else
    //         return make_float3(
    //             static_cast<float>(v[0]),
    //             static_cast<float>(v[1]),
    //             static_cast<float>(v[2])
    //         );
    // }

    // __device__ bool intersects(
    //     const AABB& a,
    //     const AABB& b
    // )
    // {
    //     return 
    //         a.lo.x <= b.hi.x && a.hi.x >= b.lo.x &&
    //         a.lo.y <= b.hi.y && a.hi.y >= b.lo.y &&
    //         a.lo.z <= b.hi.z && a.hi.z >= b.lo.z;
    // }
}

template<int D, typename T>
ContactGenerator<D,T>::~ContactGenerator()
{
    release();
}

template<int D, typename T>
ContactGenerator<D, T>::ContactGenerator(ContactGenerator&& other) noexcept
    : size_(other.size_),
      totalContacts_(other.totalContacts_),
      contactCapacity_(other.contactCapacity_),
      temp_storage_bytes_(other.temp_storage_bytes_),
      contactDetected(other.contactDetected),
{
    release();

    d_contactCounts_ = other.d_contactCounts_;
    d_contactOffsets_ = other.d_contactOffsets_;
    d_contacts_ = other.d_contacts_;

    other.d_contactCounts_ = nullptr;
    other.d_contactOffsets_ = nullptr;
    other.d_contacts_ = nullptr;
    
    other.size_ = 0;
    other.totalContacts_ = 0;
    other.contactCapacity_ = 0;
    other.temp_storage_bytes_ = 0;
    other.contactDetected = false;
}

template<int D, typename T>
ContactGenerator<D, T>& ContactGenerator<D, T>::operator=(ContactGenerator&& other) noexcept
{
    if (this == &other)
        return *this;
    
    release();

    d_contactCounts_ = other.d_contactCounts_;
    d_contactOffsets_ = other.d_contactOffsets_;
    d_contacts_ = other.d_contacts_;
    size_ = other.size_;
    totalContacts_ = other.totalContacts_;
    contactCapacity_ = other.contactCapacity_;
    temp_storage_bytes_ = other.temp_storage_bytes_;
    contactDetected = other.contactDetected;

    other.d_contactCounts_ = nullptr;
    other.d_contactOffsets_ = nullptr;
    other.d_contacts_ = nullptr;
    
    other.size_ = 0;
    other.totalContacts_ = 0;
    other.contactCapacity_ = 0;
    other.temp_storage_bytes_ = 0;
    other.contactDetected = false;

    return *this;
}

template<int D, typename T>
void ContactGenerator<D,T>::generateContacts(
    Particle<D, T>* d_particles,
    UniformGridView<T> view,
    float restitution,
    int threadsPerBlock
)
{
    static_assert(D == 2 || D == 3);

    auto particleCount = view.particleCount;

    const int numBlocks = static_cast<int>(
        (particleCount + threadsPerBlock - 1)
        / threadsPerBlock
    );

    if (particleCount == 0)
    {
        release();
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

        CUDA_CHECK(cub::DeviceScan::ExclusiveSum(
            nullptr,
            temp_storage_bytes_,
            d_contactCounts_,
            d_contactOffsets_,
            size_
        ));

        // Allocate CUB temporary storage
        if (temp_storage_bytes_ > 0)
        {
            CUDA_CHECK(cudaMalloc(&d_temp_storage_, temp_storage_bytes_));
        }
    }

    CUDA_CHECK(cudaDeviceSynchronize());
    if constexpr (D==2)
        countUniqueContacts2D<T>
            <<<numBlocks, threadsPerBlock>>>(
            d_particles,
            d_contactCounts_,
            view
        );
    else if constexpr (D==3)
        countUniqueContacts3D<T>
            <<<numBlocks, threadsPerBlock>>>(
            d_particles,
            d_contactCounts_,
            view
        );

    // Compute number of contacts
    computeContactCapacity();
    CUDA_CHECK(cudaDeviceSynchronize());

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
            view,
            (T)restitution
        );
    else if constexpr (D==3)
        fillContacts3D<T>
            <<<numBlocks, threadsPerBlock>>>(
            d_particles,
            d_contacts_,
            d_contactCounts_,
            d_contactOffsets_,
            view,
            (T)restitution
        );

    CUDA_CHECK(cudaDeviceSynchronize());
}

template<int D, typename T>
void ContactGenerator<D,T>::generateContacts(
    Particle<D, T>* d_particles,
    LBVHView<T> view,
    float restitution,
    int threadsPerBlock
)
{
    static_assert(D == 2 || D == 3);

    auto particleCount = view.particleCount;

    const int numBlocks = static_cast<int>(
        (particleCount + threadsPerBlock - 1)
        / threadsPerBlock
    );

    if (particleCount == 0)
    {
        release();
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

        CUDA_CHECK(cub::DeviceScan::ExclusiveSum(
            nullptr,
            temp_storage_bytes_,
            d_contactCounts_,
            d_contactOffsets_,
            size_
        ));

        // Allocate CUB temporary storage
        if (temp_storage_bytes_ > 0)
        {
            CUDA_CHECK(cudaMalloc(&d_temp_storage_, temp_storage_bytes_));
        }
    }

    countUniqueContacts<D, T>
        <<<numBlocks, threadsPerBlock>>>(
        d_particles,
        d_contactCounts_,
        view
    );

    // Compute number of contacts
    computeContactCapacity();
    CUDA_CHECK(cudaDeviceSynchronize());

    if (!contactDetected)
        return;

    // Fill contacts
    fillContacts<D, T>
    <<<numBlocks, threadsPerBlock>>>(
        d_particles,
        d_contacts_,
        d_contactCounts_,
        d_contactOffsets_,
        view,
        (T)restitution
    );

    CUDA_CHECK(cudaDeviceSynchronize());
}

template<int D, typename T>
CudaContact<D, T>* ContactGenerator<D, T>::contacts() const
{
    return d_contacts_;
}

template<int D, typename T>
std::size_t ContactGenerator<D, T>::contactCount() const
{
    return totalContacts_;
}


template<int D, typename T>
void ContactGenerator<D, T>::computeContactCapacity()
{
    CUDA_CHECK(cudaDeviceSynchronize());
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
    
    d_contactCounts_    = nullptr;
    d_contactOffsets_   = nullptr;
    d_temp_storage_     = nullptr;
    d_contacts_         = nullptr;
    
    size_               = 0;
    totalContacts_      = 0;
    contactCapacity_    = 0;
    temp_storage_bytes_ = 0;
}

template<typename T>
__global__ void countUniqueContacts2D(
    const Particle<2, T>* d_particles,
    std::size_t* d_contactCounts_,
    UniformGridView<T> view
)
{
    const std::size_t i =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x
        + threadIdx.x;

    if (i >= view.particleCount)
        return;

    auto& particle = d_particles[i];

    const int  cx = static_cast<int>(
        floor(particle.position[0] * view.invCellSize));
    const int  cy = static_cast<int>(
        floor(particle.position[1] * view.invCellSize));

    // reset total number of counts before looping
    d_contactCounts_[i]= 0;

    for (int dy = -1; dy <= 1; ++dy) 
    {
        for (int dx = -1; dx <= 1; ++dx) 
        {
            const int x = cx + dx;
            const int y = cy + dy;
            
            if (x < 0 || x >= view.nx ||
                y < 0 || y >= view.ny 
            )
                continue;

            std::size_t cellID = y * static_cast<std::size_t>(view.nx) + x;


            // const std::size_t cellCount =
            //     static_cast<std::size_t>(view.nx) * view.ny;
            // if (cellID >= cellCount)
            // {
            //     printf("problems \n");
            //     return; // Temporary diagnostic
            // }
                

            std::size_t startCell = view.cellStart[cellID];
            std::size_t endCell = view.cellEnd[cellID];

            if (startCell == view.particleCount)
                continue;

            for (std::size_t idx = startCell; idx < endCell; ++idx)
            {
                std::size_t pID = view.values[idx];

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
    UniformGridView<T> view
)
{
    const std::size_t i =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x
        + threadIdx.x;

    if (i >= view.particleCount)
        return;

    auto& particle = d_particles[i];

    const int  cx = static_cast<int>(
        floor(particle.position[0] * view.invCellSize));
    const int  cy = static_cast<int>(
        floor(particle.position[1] * view.invCellSize));
    const int  cz = static_cast<int>(
        floor(particle.position[2] * view.invCellSize));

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
                if (x < 0 || x >= view.nx ||
                    y < 0 || y >= view.ny ||
                    z < 0 || z >= view.nz
                )
                    continue;

                std::size_t cellID = (static_cast<std::size_t>(z) * static_cast<std::size_t>(view.ny) 
                                   + static_cast<std::size_t>(y)) * static_cast<std::size_t>(view.nx) 
                                   + static_cast<std::size_t>(x);
                std::size_t startCell = view.cellStart[cellID];
                std::size_t endCell = view.cellStart[cellID];

                if (startCell == view.particleCount)
                    continue;

                for (std::size_t idx = startCell; idx < endCell; ++idx)
                {
                    std::size_t pID = view.values[idx];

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

template<int D, typename T>
__global__ void countUniqueContacts(
    const Particle<D, T>* d_particles,
    std::size_t* d_contactCounts_,
    LBVHView<T> view
)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= view.particleCount) return;

    const auto& particle = d_particles[tid];
    auto min = particle.position - Vec<D, T>(particle.radius);
    auto max = particle.position + Vec<D, T>(particle.radius);

    const AABB particleBox = {toFloat3(min), toFloat3(max)};

    int stack[64];
    int stackSize = 0;

    stack[stackSize++] = 0; // Root

    d_contactCounts_[tid] = 0;

    // Find all elements that have an intersection with particle AABB
    while (stackSize > 0)
    {
        int idx = stack[--stackSize];

        // const Node& node = nodes[idx];
        const auto& node = view.nodes[idx];

        if (!intersects(particleBox, node.box))
            continue;

        if (isLeaf(idx, view.particleCount))
        {
            if (node.primId <= tid)
                continue;
            // Check collision
            const auto& p = d_particles[node.primId];
            const auto delta = p.position - particle.position;
            const T dist2 = dot(delta, delta);
            const T distance = sqrt(dist2);

            if (distance > particle.radius + p.radius)
                continue;
            else
                ++d_contactCounts_[tid];

            // printf("Collision: %llu and %llu \n", (unsigned long long)tid, (unsigned long long)node.primId);
        }
        else
        {
            stack[stackSize++] = node.left;
            stack[stackSize++] = node.right;
        }
    }
}

// template<typename T>
// __global__ void countUniqueContacts3D(
//     const Particle<3, T>* d_particles,
//     std::size_t* d_contactCounts_,
//     LBVHView<T> view
// )
// {

// }

template<typename T>
__global__ void fillContacts2D(
    const Particle<2, T>* d_particles,
    CudaContact<2, T>* d_contacts_,
    std::size_t* d_contactCounts_,
    std::size_t* d_contactOffsets_,
    UniformGridView<T> view,
    T restitution
)
{
    const std::size_t i =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x
        + threadIdx.x;

    if (i >= view.particleCount || d_contactCounts_[i] == 0)
        return;

    auto& particle = d_particles[i];

    const int  cx = static_cast<int>(
        floor(particle.position[0] * view.invCellSize));
    const int  cy = static_cast<int>(
        floor(particle.position[1] * view.invCellSize));
    
    std::size_t numContactCounted = 0;

    for (int dy = -1; dy <= 1; ++dy) 
    {
        for (int dx = -1; dx <= 1; ++dx) 
        {
            const int x = cx + dx;
            const int y = cy + dy;
            
            if (x < 0 || x >= view.nx ||
                y < 0 || y >= view.ny 
            )
                continue;

            std::size_t cellID = y * static_cast<std::size_t>(view.nx) + x;
            std::size_t startCell = view.cellStart[cellID];
            std::size_t endCell = view.cellEnd[cellID];

            if (startCell == view.particleCount)
                continue;

            for (std::size_t idx = startCell; idx < endCell; ++idx)
            {
                std::size_t pID = view.values[idx];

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
    UniformGridView<T> view,
    T restitution
)
{
    const std::size_t i =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x
        + threadIdx.x;

    if (i >= view.particleCount || d_contactCounts_[i] == 0)
        return;

    auto& particle = d_particles[i];

    const int  cx = static_cast<int>(
        floor(particle.position[0] * view.invCellSize));
    const int  cy = static_cast<int>(
        floor(particle.position[1] * view.invCellSize));
    const int  cz = static_cast<int>(
        floor(particle.position[2] * view.invCellSize));
    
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
                if (x < 0 || x >= view.nx ||
                    y < 0 || y >= view.ny ||
                    z < 0 || z >= view.nz
                )
                    continue;

                std::size_t cellID = (static_cast<std::size_t>(z) * static_cast<std::size_t>(view.ny) 
                                   + static_cast<std::size_t>(y)) * static_cast<std::size_t>(view.nx) 
                                   + static_cast<std::size_t>(x);
                std::size_t startCell = view.cellStart[cellID];
                std::size_t endCell = view.cellEnd[cellID];

                if (startCell == view.particleCount)
                    continue;

                for (std::size_t idx = startCell; idx < endCell; ++idx)
                {
                    std::size_t pID = view.values[idx];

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
__global__ void fillContacts(
    const Particle<D, T>* d_particles,
    CudaContact<D, T>* d_contacts_,
    std::size_t* d_contactCounts_,
    std::size_t* d_contactOffsets_,
    LBVHView<T> view,
    T restitution
)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= view.particleCount) return;

    const auto& particle = d_particles[tid];
    auto min = particle.position - Vec<D, T>(particle.radius);
    auto max = particle.position + Vec<D, T>(particle.radius);

    const AABB particleBox = {toFloat3(min), toFloat3(max)};

    int stack[64];
    int stackSize = 0;

    stack[stackSize++] = 0; // Root

    std::size_t numContactCounted = 0;

    // Find all elements that have an intersection with particle AABB
    while (stackSize > 0)
    {
        int idx = stack[--stackSize];

        // const Node& node = nodes[idx];
        const auto& node = view.nodes[idx];

        if (!intersects(particleBox, node.box))
            continue;

        if (isLeaf(idx, view.particleCount))
        {
            if (node.primId <= tid)
                continue;
            // Check collision
            const auto& p = d_particles[node.primId];
            const auto delta = p.position - particle.position;
            const T dist2 = dot(delta, delta);
            const T distance = sqrt(dist2);

            if (distance > particle.radius + p.radius)
                continue;
            Vec<D, T> normal(T(0));
            if (dist2 > T(1e-12))
                normal = delta/distance;
            else
                normal[0] = T(1);

            auto deltaV = p.velocity - particle.velocity;
            auto vn = dot(deltaV, normal);
            auto targetNormalVelocity =
                vn < -(T)velocityThreshold
                    ? -restitution * vn
                    : T(0);
            
            CudaContact<D, T> contact = {
                tid, 
                node.primId, 
                normal, 
                (T)0, 
                T(0),
                targetNormalVelocity
            };
            auto contactIdx = d_contactOffsets_[tid] + numContactCounted;
            d_contacts_[contactIdx] = contact;

            ++numContactCounted;
        }
        else
        {
            stack[stackSize++] = node.left;
            stack[stackSize++] = node.right;
        }

        if (stackSize + 2 > 64)
        {
            printf("LBVH traversal stack overflow for particle %d\n", tid);
            return;
        }
    }
}


template class ContactGenerator<2, float>;
template class ContactGenerator<2, double>;
template class ContactGenerator<3, float>;
template class ContactGenerator<3, double>;