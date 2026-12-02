#pragma once

// #include "physics_backend.h"
#include "simulation/Particle.h"
#include "simulation/Vec.h"
#include "simulation/physics/cuda/CUDAContact.h"
#include "simulation/spatial/cuda/SortedUniformGrid.cuh"
#include "simulation/spatial/cuda/LBVH.cuh"

#include <cuda_runtime.h>
// #include <vector>
// #include <cstddef>



template<int D, typename T>
class ContactGenerator
{
public:

    ContactGenerator() = default;
    ~ContactGenerator();

    ContactGenerator(const ContactGenerator&) = delete;
    ContactGenerator& operator=(const ContactGenerator&) = delete;

    ContactGenerator(ContactGenerator&& other) noexcept;
    ContactGenerator& operator=(ContactGenerator&& other) noexcept;

    // void generateContacts(
    //     Particle<D, T>* d_particles,
    //     std::size_t particleCount
    // );

    void generateContacts(
        Particle<D, T>* d_particles,
        UniformGridView<T> view,
        float restitution,
        int threadsPerBlock
    );

    void generateContacts(
        Particle<D, T>* d_particles,
        LBVHView<T> view,
        float restitution,
        int threadsPerBlock
    );

    CudaContact<D, T>* contacts() const;
    std::size_t contactCount() const;

private:
    std::size_t* d_contactCounts_   = nullptr;
    std::size_t* d_contactOffsets_  = nullptr;
    CudaContact<D, T>* d_contacts_  = nullptr;

    void* d_temp_storage_           = nullptr;

    std::size_t size_               = 0;
    std::size_t totalContacts_      = 0;
    std::size_t contactCapacity_    = 0;
    std::size_t temp_storage_bytes_ = 0;

    bool contactDetected = false;

    // void prepareBuffers();
    void computeContactCapacity();
    void allocateContactBuffer();
    void release();
};


template<typename T>
__global__ void countUniqueContacts2D(
    const Particle<2, T>* d_particles,
    std::size_t* d_contactCounts_,
    UniformGridView<T> view
);

template<typename T>
__global__ void countUniqueContacts3D(
    const Particle<3, T>* d_particles,
    std::size_t* d_contactCounts_,
    UniformGridView<T> view
);

template<int D, typename T>
__global__ void countUniqueContacts(
    const Particle<D, T>* d_particles,
    std::size_t* d_contactCounts_,
    LBVHView<T> view
);

template<typename T>
__global__ void fillContacts2D(
    const Particle<2, T>* d_particles,
    CudaContact<2, T>* d_contacts_,
    std::size_t* d_contactCounts_,
    std::size_t* d_contactOffsets_,
    UniformGridView<T> view,
    T restitution
);

template<typename T>
__global__ void fillContacts3D(
    const Particle<3, T>* d_particles,
    CudaContact<3, T>* d_contacts_,
    std::size_t* d_contactCounts_,
    std::size_t* d_contactOffsets_,
    UniformGridView<T> view,
    T restitution
);


template<int D, typename T>
__global__ void fillContacts(
    const Particle<D, T>* d_particles,
    CudaContact<D, T>* d_contacts_,
    std::size_t* d_contactCounts_,
    std::size_t* d_contactOffsets_,
    LBVHView<T> view,
    T restitution
);