#include "simulation/backend/cuda/CUDABackend.cuh"
#include "simulation/backend/cuda/CUDABackendParameters.h"
#include "simulation/Particle.h"
#include "simulation/Vec.h"
#include "simulation/spatial/cuda/SortedUniformGrid.cuh"
#include "simulation/spatial/cuda/LBVH.cuh"
#include "simulation/physics/cuda/ContactGenerator.cuh"
#include "simulation/physics/cuda/JacobiSolver.cuh"


#include <cuda_runtime.h>
#include <stdexcept>
#include <iostream>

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
    constexpr float SOFTENING = 0.01f;
    
    template<int D, typename T>
    __device__  void handleBoundary2D(
        const std::size_t i,
        Particle<D, T>* particles,
        std::size_t count, 
        SimulationBounds bounds
    )
    {
        auto& particle = particles[i];

        const T minX = particle.radius;
        const T maxX = bounds.x - particle.radius;
        const T minY = particle.radius;
        const T maxY = bounds.y - particle.radius;

        if (particle.position[0] < minX) {
            particle.position[0] = minX;
            if (particle.velocity[0] < 0.0f)
                particle.velocity[0] = -particle.velocity[0];
        }
        else if (particle.position[0] > maxX) {
            particle.position[0] = maxX;
            if (particle.velocity[0] > 0.0f)
                particle.velocity[0] = -particle.velocity[0];
        }

        if (particle.position[1] < minY) {
            particle.position[1] = minY;
            if (particle.velocity[1] < 0.0f)
                particle.velocity[1] = -particle.velocity[1];
        }
        else if (particle.position[1] > maxY) {
            particle.position[1] = maxY;
            if (particle.velocity[1] > 0.0f)
                particle.velocity[1] = -particle.velocity[1];
        }
    }

    template<int D, typename T>
    __device__ void handleBoundary3D(
        const std::size_t i,
        Particle<D, T>* particles,
        std::size_t count, 
        SimulationBounds bounds
    )
    {
        auto& particle = particles[i];

        const T minX = particle.radius;
        const T maxX = bounds.x - particle.radius;
        const T minY = particle.radius;
        const T maxY = bounds.y - particle.radius;
        const T minZ = particle.radius;
        const T maxZ = bounds.z - particle.radius;

        if (particle.position[0] < minX) {
            particle.position[0] = minX;
            if (particle.velocity[0] < 0.0f)
                particle.velocity[0] = -particle.velocity[0];
        }
        else if (particle.position[0] > maxX) {
            particle.position[0] = maxX;
            if (particle.velocity[0] > 0.0f)
                particle.velocity[0] = -particle.velocity[0];
        }

        if (particle.position[1] < minY) {
            particle.position[1] = minY;
            if (particle.velocity[1] < 0.0f)
                particle.velocity[1] = -particle.velocity[1];
        }
        else if (particle.position[1] > maxY) {
            particle.position[1] = maxY;
            if (particle.velocity[1] > 0.0f)
                particle.velocity[1] = -particle.velocity[1];
        }

        if (particle.position[2] < minZ) {
            particle.position[2] = minZ;
            if (particle.velocity[2] < 0.0f)
                particle.velocity[2] = -particle.velocity[2];
        }
        else if (particle.position[2] > maxZ) {
            particle.position[2] = maxZ;
            if (particle.velocity[2] > 0.0f)
                particle.velocity[2] = -particle.velocity[2];
        }
    }

    template<int D, typename T>
    __device__ Vec<D, T> computeAcceleration(
        std::size_t particleIndex,
        const Particle<D, T>* particles,
        std::size_t count,
        T G
    ) 
    {
        using ParticleType = Particle<D, T>;
        const ParticleType & current = particles[particleIndex];

        Vec<D, T> acc{};

        for (std::size_t j = 0; j < count; ++j)
        {
            if (j == particleIndex) {
                continue;
            }

            const ParticleType& other = particles[j];

            const auto delta = other.position - current.position;

            const T distanceSquared = lengthSquared(delta, (T)SOFTENING);

            const T invDist = rsqrt(distanceSquared);
            const T inverseDistanceCubed = invDist * invDist * invDist;

            acc += G * other.mass * delta * inverseDistanceCubed;
        }

        return acc;
    }

    // TEST
    template<int D, typename T>
    __device__ Vec<D, T> computeAcceleration(
        std::size_t particleIndex,
        const Vec<D, T>& currentPosition,
        const Particle<D, T>* sharedParticles,
        std::size_t tileOffset,
        std::size_t tileCount,
        T G
    )
    {
        Vec<D, T> acc{};

        for (std::size_t k = 0; k < tileCount; ++k)
        {
            const std::size_t j = tileOffset + k;

            if (j == particleIndex)
                continue;

            const auto delta =
                sharedParticles[k].position - currentPosition;

            const T distanceSquared =
                lengthSquared(delta, (T)SOFTENING);

            const T inverseDistanceCubed =
                T(1) / (distanceSquared * std::sqrt(distanceSquared));

            acc += G * sharedParticles[k].mass
                * delta * inverseDistanceCubed;
        }

        return acc;
    }

    // We pass BLOCK_SIZE because shared memory size must be known at compile time
    template<int D, typename T, int BLOCK_SIZE>
    __global__ void veloAccVerletIntegration(
        Particle<D, T>* particles,
        std::size_t count,
        float dt,
        T G
    )
    {
        __shared__ Particle<D, T> sharedParticles[BLOCK_SIZE];

        const std::size_t tid = threadIdx.x;

        const std::size_t i =
            blockIdx.x * BLOCK_SIZE + tid;

        // if (i >= count)
        //     return;

        const bool valid = i < count;

        const Vec<D, T> currentPosition =
            valid ? particles[i].position : Vec<D, T>{};

        Vec<D, T> newAcceleration{};

        // Iterate over source tiles.
        for (std::size_t tileOffset = 0;
            tileOffset < count;
            tileOffset += BLOCK_SIZE)
        {
            const std::size_t j = tileOffset + tid;

            // Cooperatively load particles.
            if (j < count)
            {
                sharedParticles[tid] = particles[j];
            }

            const std::size_t tileCount =
                min((std::size_t)BLOCK_SIZE, count - tileOffset);

            __syncthreads();

            if (valid)
                // Calculate contribution from this tile.
                newAcceleration += computeAcceleration<D, T>(
                    i,
                    currentPosition,
                    sharedParticles,
                    tileOffset,
                    tileCount,
                    G
                );

            __syncthreads();
        }

        if (valid)
        {
            // Verlet velocity update.
            particles[i].velocity +=
                (T)(0.5f * dt) *
                (particles[i].acceleration + newAcceleration);

            particles[i].acceleration = newAcceleration;
        }
        
    }

    // END TEST

    template<int D, typename T>
    __global__  void positionVerletIntegration(
        Particle<D, T>* particles,
        std::size_t count,
        float dt,
        SimulationBounds bounds
    )
    {
        const std::size_t i =
            blockIdx.x * blockDim.x + threadIdx.x;

        if (i >= count)
            return;

        particles[i].position += particles[i].velocity * (T)dt
                            + (T)(0.5 * dt * dt) 
                            * particles[i].acceleration;


        if constexpr (D == 2)
            handleBoundary2D<D, T>(
                i,
                particles,
                count,
                bounds
            );
        
        else if constexpr (D == 3)
            handleBoundary3D<D, T>(
                i,
                particles,
                count,
                bounds
            );
    }

    template<int D, typename T>
    __global__ void veloAccVerletIntegration(
        Particle<D, T>* particles,
        std::size_t count,
        float dt,
        T G
    )
    {
        const std::size_t i =
            blockIdx.x * blockDim.x + threadIdx.x;

        if (i >= count)
            return;

        auto newAcceleration = computeAcceleration(i, particles, count, G);
        particles[i].velocity +=
            (T)(0.5f * dt) *
            (particles[i].acceleration + newAcceleration);

        particles[i].acceleration = newAcceleration;
    }
}

namespace EnergyCalculations {

    template<int D, typename T>
    __global__ void ComputeEnergyKernel(
        const Particle<D, T>* particles,
        int particleCount,
        double G,
        double* energy
    )
    {
        const int i = blockIdx.x * blockDim.x + threadIdx.x;

        if (i >= particleCount)
            return;

        const Particle<D, T>& a = particles[i];

        // Kinetic energy: 1/2 * m * |v|^2
        const double mass = static_cast<double>(a.mass);
        const double speedSquared =
            static_cast<double>(lengthSquared(a.velocity));

        const double kinetic =
            0.5 * mass * speedSquared;

        atomicAdd(&energy[0], kinetic);

        // Potential energy: count each pair exactly once
        double potential = 0.0;

        for (int j = i + 1; j < particleCount; ++j)
        {
            const Particle<D, T>& b = particles[j];

            const auto delta = b.position - a.position;
            const double dist2 =
                static_cast<double>(lengthSquared(delta, (T)SOFTENING));

            const double dist = std::sqrt(dist2);

            potential -=
                G
                * static_cast<double>(a.mass)
                * static_cast<double>(b.mass)
                / dist;
        }

        atomicAdd(&energy[1], potential);
    }
}

namespace Debug {

    template<int D, typename T>
    __global__ void countCollisionsKernel(
        const Particle<D, T>* particles,
        int n,
        unsigned long long* total
    )
    {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= n) return;

        const auto& pi = particles[i];
        unsigned long long local = 0;

        for (int j = i + 1; j < n; ++j)
        {
            const auto& pj = particles[j];
            const auto diff = pj.position - pi.position;
            const T dist2 = dot(diff, diff);
            const T rSum  = pi.radius + pj.radius;

            if (dist2 <= rSum * rSum)
                ++local;
        }

        if (local > 0)
            atomicAdd(total, local);
    }

    template<int D, typename T>
    unsigned long long countCollisionsBruteForce(
        const Particle<D, T>* d_particles,
        std::size_t particleCount
    )
    {
        unsigned long long* d_total;
        cudaMalloc(&d_total, sizeof(unsigned long long));
        cudaMemset(d_total, 0, sizeof(unsigned long long));

        const int threads = 256;
        const int blocks  = (static_cast<int>(particleCount) + threads - 1) / threads;

        countCollisionsKernel<D, T><<<blocks, threads>>>(
            d_particles, static_cast<int>(particleCount), d_total);

        cudaError_t err = cudaDeviceSynchronize();
        if (err != cudaSuccess)
            printf("[brute force] CUDA error: %s\n", cudaGetErrorString(err));

        unsigned long long h_total = 0;
        cudaMemcpy(&h_total, d_total, sizeof(h_total), cudaMemcpyDeviceToHost);
        cudaFree(d_total);

        return h_total;
    }


}

template<int D, typename T>
CudaPhysicsBackend<D, T>::CudaPhysicsBackend(CudaBackendParameters& parameters)
    : parameters(parameters),
      sortedUniformGrid(
            std::make_unique<SortedUniformGrid<D, T>>()),
      contactGenerator(std::make_unique<ContactGenerator<D, T>>()),
      jacobiSolver(
            std::make_unique<JacobiSolver<D, T>>(parameters.jacobiParameters)),
      lbvh(std::make_unique<LinearBoundingVolumeHierarchy<D, T>>())
{
    cudaMalloc(&d_energy_, 2 * sizeof(double));
}

template<int D, typename T>
CudaPhysicsBackend<D, T>::~CudaPhysicsBackend()
{
    // if (d_particles_) cudaFree(d_particles_);
    if (d_energy_) cudaFree(d_energy_);

    // d_particles_ = nullptr;
    d_energy_ = nullptr;
}

template<int D, typename T>
void CudaPhysicsBackend<D, T>::step(
    ParticleStorage<D, T>& storage,
    float dt,
    SimulationBounds bounds
)
{
    auto* cudaStorage =
        dynamic_cast<CudaParticleStorage<D, T>*>(&storage);

    if (!cudaStorage)
        throw std::runtime_error(
            "CudaPhysicsBackend requires CudaParticleStorage"
        );

    if constexpr (D == 2)
    {
        step2D(*cudaStorage, dt, bounds);
    }
    else if constexpr (D == 3)
    {
        step3D(*cudaStorage, dt, bounds);
    }
    else
    {
        static_assert(D == 2 || D == 3,
                        "Only 2D and 3D are supported");
    }
}

template<int D, typename T>
void CudaPhysicsBackend<D, T>::step2D(
    CudaParticleStorage<D, T>& storage,
    float dt,
    SimulationBounds bounds
)
{
    // std::cout << "Bounds : " << bounds.x <<  bounds.y <<  bounds.z << std::endl;
    // std::cout << "dt : " << dt << std::endl;

    std::size_t particleCount_ = storage.size();
    ParticleType* d_particles_ = storage.getDeviceData();

    if (particleCount_ <= 0)
        return;

    const int threadsPerBlock = 256;
    const int numBlocks = static_cast<int>(
        (particleCount_ + threadsPerBlock - 1)
        / threadsPerBlock
    );
    
    positionVerletIntegration<D, T>
        <<<numBlocks, threadsPerBlock>>>(
            d_particles_,
            particleCount_,
            dt,
            bounds
    );
    

    // veloAccVerletIntegration<D, T>
    //     <<<numBlocks, threadsPerBlock>>>(
    //         d_particles_,
    //         particleCount_,
    //         dt,
    //         (T)parameters.G
    // );
    
    veloAccVerletIntegration<D, T, threadsPerBlock>
        <<<numBlocks, threadsPerBlock>>>(
            d_particles_,
            particleCount_,
            dt,
            (T)parameters.G
    );

    if (parameters.debugEnergy)
    {
        // Debugging: measure energy after integration.
        cudaMemset(d_energy_, 0, 2 * sizeof(double));

        EnergyCalculations::ComputeEnergyKernel<D, T>
            <<<numBlocks, threadsPerBlock>>>(
                d_particles_,
                particleCount_,
                (double)parameters.G,
                d_energy_
            );

        double energy[2];
        cudaMemcpy(
            energy,
            d_energy_,
            2 * sizeof(double),
            cudaMemcpyDeviceToHost
        );

        const double kinetic = energy[0];
        const double potential = energy[1];
        const double total = kinetic + potential;

        // std::cout << "Kinetic " << kinetic 
        //           << ", Potential " << potential << ", Total "
        //           << total << '\n';

        std::cout << "Total " << total << '\n';
    }

    // cudaDeviceSynchronize();
    T invCellSize = T(1) / (T)parameters.cellSize;

    int nx = (int)ceil(bounds.x * invCellSize);
    int ny = (int)ceil(bounds.y * invCellSize);
    int nz = (int)ceil(bounds.z * invCellSize);
    
    sortedUniformGrid->build(
        d_particles_,
        particleCount_,
        nx,
        ny,
        nz,
        invCellSize,
        threadsPerBlock,
        numBlocks
    );

    std::vector<int> upperBounds = {bounds.x, bounds.y};
    lbvh->buildLBVH(d_particles_, upperBounds, particleCount_, threadsPerBlock);

    CUDA_CHECK(cudaDeviceSynchronize());
    // cudaDeviceSynchronize();

    contactGenerator->generateContacts(
        d_particles_,
        lbvh->getView(),
        parameters.jacobiParameters.restitution,
        threadsPerBlock
    );

    // contactGenerator->generateContacts(
    //     d_particles_,
    //     sortedUniformGrid->getView(),
    //     parameters.jacobiParameters.restitution,
    //     threadsPerBlock
    // );

    auto bf = Debug::countCollisionsBruteForce<D, T>(d_particles_, particleCount_);
    // printf("Brute-force collisions: %llu\n", bf);
    if (bf =! contactGenerator->contactCount())
        printf("Brute-force collisions: %llu ; LBVH : %llu \n", bf, (unsigned long long)contactGenerator->contactCount());
    jacobiSolver->solve(
        d_particles_,
        contactGenerator->contacts(),
        contactGenerator->contactCount(),
        particleCount_,
        threadsPerBlock,
        numBlocks
    );

    // auto d_values = sortedUniformGrid->values();
    // auto d_cellStart = sortedUniformGrid->cellStart();
    // auto d_cellEnd = sortedUniformGrid->cellEnd();

    // jacobiSolver->solve(
    //     d_particles_,
    //     d_values,
    //     d_cellStart,
    //     d_cellEnd,
    //     particleCount_,
    //     nx, 
    //     ny,
    //     nz,
    //     invCellSize,
    //     threadsPerBlock,
    //     numBlocks
    // );

    // std::vector<int> upperBounds = {bounds.x, bounds.y};
    // lbvh->buildLBVH(d_particles_, upperBounds, particleCount_, threadsPerBlock);
    // CUDA_CHECK(cudaGetLastError());
    // CUDA_CHECK(cudaDeviceSynchronize());

    // copyParticlesToCPU(particles);
}

template<int D, typename T>
void CudaPhysicsBackend<D, T>::step3D(
    CudaParticleStorage<D, T>& storage,
    float dt,
    SimulationBounds bounds
)
{
    std::size_t particleCount_ = storage.size();
    ParticleType* d_particles_ = storage.getDeviceData();

    if (particleCount_ <= 0)
        return;

    const int threadsPerBlock = 256;
    const int numBlocks = static_cast<int>(
        (particleCount_ + threadsPerBlock - 1)
        / threadsPerBlock
    );

    positionVerletIntegration<D, T>
        <<<numBlocks, threadsPerBlock>>>(
            d_particles_,
            particleCount_,
            dt,
            bounds
    );
    
    veloAccVerletIntegration<D, T>
        <<<numBlocks, threadsPerBlock>>>(
            d_particles_,
            particleCount_,
            dt,
            (T)parameters.G
    );

    if (parameters.debugEnergy)
    {
        // Debugging: measure energy after integration.
        cudaMemset(d_energy_, 0, 2 * sizeof(double));

        EnergyCalculations::ComputeEnergyKernel<D, T>
            <<<numBlocks, threadsPerBlock>>>(
                d_particles_,
                particleCount_,
                (double)parameters.G,
                d_energy_
            );

        double energy[2];
        cudaMemcpy(
            energy,
            d_energy_,
            2 * sizeof(double),
            cudaMemcpyDeviceToHost
        );

        const double kinetic = energy[0];
        const double potential = energy[1];
        const double total = kinetic + potential;

        // std::cout << "Kinetic " << kinetic 
        //           << ", Potential " << potential << ", Total "
        //           << total << '\n';

        std::cout << "Total " << total << '\n';
        if (total == NAN)
            exit(0);
    }

    // cudaDeviceSynchronize();

    T invCellSize = T(1) / (T)parameters.cellSize;

    int nx = (int)ceil(bounds.x * invCellSize);
    int ny = (int)ceil(bounds.y * invCellSize);
    int nz = (int)ceil(bounds.z * invCellSize);


    sortedUniformGrid->build(
        d_particles_,
        particleCount_,
        nx,
        ny,
        nz,
        invCellSize,
        threadsPerBlock,
        numBlocks
    );

    contactGenerator->generateContacts(
        d_particles_,
        sortedUniformGrid->getView(),
        parameters.jacobiParameters.restitution,
        threadsPerBlock
    );

    jacobiSolver->solve(
        d_particles_,
        contactGenerator->contacts(),
        contactGenerator->contactCount(),
        particleCount_,
        threadsPerBlock,
        numBlocks
    );

    // jacobiSolver->solve(
    //     d_particles_,
    //     d_values,
    //     d_cellStart,
    //     d_cellEnd,
    //     particleCount_,
    //     nx, 
    //     ny,
    //     nz,
    //     invCellSize,
    //     threadsPerBlock,
    //     numBlocks
    // );

    // CUDA_CHECK(cudaDeviceSynchronize());

    // copyParticlesToCPU(particles);
}


template class CudaPhysicsBackend<2, float>;
template class CudaPhysicsBackend<2, double>;
template class CudaPhysicsBackend<3, float>;
template class CudaPhysicsBackend<3, double>;

// template<int D, typename T>
// void CudaPhysicsBackend<D, T>::copyParticlesToGPU(
//     const std::vector<Particle<D, T>>& input
// )
// {
//     using ParticleType = Particle<D, T>;
//     particleCount_ = input.size();

//     if (particleCount_ > particleCapacity_) {
//         if (d_particles_ != nullptr) {
//             cudaFree(d_particles_);
//             d_particles_ = nullptr;
//         }

//         if (particleCount_ > 0) {
//             cudaError_t err = cudaMalloc(
//                 reinterpret_cast<void**>(&d_particles_),
//                 particleCount_ * sizeof(ParticleType)
//             );

//             if (err != cudaSuccess) {
//                 particleCapacity_ = 0;
//                 throw std::runtime_error(cudaGetErrorString(err));
//             }
//         }

//         particleCapacity_ = particleCount_;
//     }

//     if (particleCount_ > 0) {
//         cudaError_t err = cudaMemcpy(
//             d_particles_,
//             input.data(),
//             particleCount_ * sizeof(ParticleType),
//             cudaMemcpyHostToDevice
//         );

//         if (err != cudaSuccess)
//             throw std::runtime_error(cudaGetErrorString(err));
//     }
// }

// template<int D, typename T>
// void CudaPhysicsBackend<D, T>::copyParticlesToCPU(
//     std::vector<Particle<D, T>>& output) const
// {
//     if (output.size() != particleCount_)
//         output.resize(particleCount_);

//     if (particleCount_ == 0)
//         return;

//     cudaError_t err = cudaMemcpy(
//         output.data(),
//         d_particles_,
//         particleCount_ * sizeof(Particle<D, T>),
//         cudaMemcpyDeviceToHost
//     );

//     if (err != cudaSuccess)
//         throw std::runtime_error(cudaGetErrorString(err));
// }

