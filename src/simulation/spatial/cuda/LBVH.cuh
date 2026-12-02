#pragma once

#include "simulation/Particle.h"
#include "simulation/Vec.h"

#include <cuda_runtime.h>
#include <cstddef>
#include <vector>

struct AABB {
    float3 lo, hi;
};

struct Node {
    int  left, right;   // child indices (unused for leaves)
    int  parent;        // -1 for the root
    int  primId;        // only valid for leaves
    AABB box;
};

template<typename T>
struct LBVHView
{
    const Node* nodes;
    const std::size_t* sortedIndx;

    std::size_t particleCount;
    float gridResolution;
};

// Linear Bounding Volume Hierarchy

template<int D, typename T>
class LBVH
{
public:

    LBVH() = default;

    ~LBVH();

    LBVH(const LBVH&) = delete;
    LBVH& operator=(const LBVH&) = delete;

    LBVH(LBVH&& other) noexcept;
    LBVH& operator=(LBVH&& other) noexcept;

    void buildLBVH(
        const Particle<D, T>* d_particles,
        const std::vector<int>& upperBounds,
        std::size_t particleCount,
        int threadsPerBlock
    );

    const LBVHView<T> getView() const;

private:

    uint64_t  *d_morton_codes_ = nullptr;
    std::size_t* d_indexes_ = nullptr;

    uint64_t  *d_sorted_morton_codes_ = nullptr;
    std::size_t* d_sorted_indexes_ = nullptr;

    void* d_temp_storage_ = nullptr;

    Node* d_nodes_ = nullptr;

    int* d_flags_ = nullptr; 
    
    std::size_t temp_storage_bytes_ = 0;
    std::size_t particleCount_ = 0;

    float gridResolution = 1.0f;

private:

    // Prepare the buffers
    void prepareBuffers(
        const Particle<D, T>* d_particles,
        std::size_t particleCount
    );

    // Compute the number of bits for the codes for efficiency
    unsigned int computeMortonBits(const std::vector<int>& upperBounds);

    // Calculate Morton codes
    void computeMortonCodes(
        const Particle<D, T>* d_particles,
        const std::vector<int>& upperBounds,
        int threadsPerBlock
    );

    // Sort particles
    void radixSort();

    // Build the binary tree
    void buildBinaryTree(
        const Particle<D, T>* d_particles,
        int threadsPerBlock
    );

    // Check collisions
    void detectCollisions(
        const Particle<D, T>* d_particles,
        int threadsPerBlock
    );

    // Release cuda memory
    void release();

};


// template<int D, typename T>
// __global__ void mortonCodeKernel(
//     const Particle<D, T>* particles,
//     uint64_t  *d_morton_codes_,
//     const Vec<D, T>& upperBounds,
//     std::size_t particleCount_,
//     float resolution,
//     unsigned int numBits
// );

template<int D, typename T>
__global__ void mortonCodeKernel(
    const Particle<D, T>* particles,
    uint64_t  *d_morton_codes_,
    const std::vector<int>& upperBounds,
    std::size_t particleCount_,
    float resolution,
    unsigned int numBits
);

__global__ void internalNodeConstruction(
    const uint64_t  *d_sorted_morton_codes_,
    Node* nodes,
    std::size_t particleCount_
);

template<int D, typename T>
__global__ void buildBoxes(
    Node* nodes, 
    int* flags, 
    const Particle<D, T>* particles,
    const std::size_t* primIds, // sorted indexes
    int n
);

template<int D, typename T>
__global__ void traverse(
    Node* nodes, 
    const Particle<D, T>* particles,
    const std::size_t* primIds, // sorted indexes
    int n
);

template<int D, typename T>
__device__ inline float3 toFloat3(const Vec<D, T>& v)
{
    if constexpr (D == 2)
        return make_float3(
            static_cast<float>(v[0]),
            static_cast<float>(v[1]),
            0.0f
        );
    else
        return make_float3(
            static_cast<float>(v[0]),
            static_cast<float>(v[1]),
            static_cast<float>(v[2])
        );
}

__device__ inline bool intersects(
    const AABB& a,
    const AABB& b
)
{
    return 
        a.lo.x <= b.hi.x && a.hi.x >= b.lo.x &&
        a.lo.y <= b.hi.y && a.hi.y >= b.lo.y &&
        a.lo.z <= b.hi.z && a.hi.z >= b.lo.z;
}

__device__ inline bool isLeaf(
    int idx,
    int n
)
{
    return idx >= n - 1;
}