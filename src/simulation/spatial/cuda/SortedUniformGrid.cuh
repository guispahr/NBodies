#pragma once

// #include "physics_backend.h"
#include "simulation/Particle.h"
#include "simulation/Vec.h"

#include <cuda_runtime.h>
#include <cstddef>

template<typename T>
struct UniformGridView
{
    const std::size_t* values;
    const std::size_t* cellStart;
    const std::size_t* cellEnd;

    std::size_t particleCount;

    T invCellSize;
    int nx, ny, nz;
};

template<int D, typename T>
class SortedUniformGrid
{
public:

    SortedUniformGrid() = default;

    ~SortedUniformGrid();

    // These buffers are owned by this object.
    SortedUniformGrid(const SortedUniformGrid&) = delete;
    SortedUniformGrid& operator=(const SortedUniformGrid&) = delete;

    SortedUniformGrid(SortedUniformGrid&& other) noexcept;
    SortedUniformGrid& operator=(SortedUniformGrid&& other) noexcept;

    void build(
        const Particle<D, T>* d_particles,
        std::size_t particleCount,
        int nx,
        int ny,
        int nz,
        T invCellSize,
        int threadsPerBlock,
        int numBlocks);

    const std::size_t* keys() const;
    const std::size_t* values() const;
    const std::size_t* cellStart() const;
    const std::size_t* cellEnd() const;
    std::size_t size() const;

    const UniformGridView<T> getView() const;

private:
    std::size_t* d_keys_in_ = nullptr;
    std::size_t* d_keys_out_ = nullptr;
    std::size_t* d_values_in_ = nullptr;
    std::size_t* d_values_out_ = nullptr;

    std::size_t* d_cellStart_ = nullptr;
    std::size_t* d_cellEnd_ = nullptr;

    void* d_temp_storage_ = nullptr;
    std::size_t temp_storage_bytes_ = 0;

    std::size_t capacity_ = 0;
    std::size_t size_ = 0;
    std::size_t offsetsBuffersSize_ = 0;

    T invCellSize;
    int nx, ny, nz;

    void ensureCapacity(std::size_t count);
    
    void allocateOffsetsBuffers(
        int nx,
        int ny,
        int nz
    );
    void initOffsetsBuffers(
        int threadsPerBlock
        // int numBlocks
    );

    void release() noexcept;
    void releaseOffsetsBuffers() noexcept;
};

template<typename T>
__global__ void computeCellId2D(
    const Particle<2, T>* particles,
    std::size_t  *d_keys,
    std::size_t particleCount_,
    T invCellSize,
    int nx,
    int ny
);

template<typename T>
__global__ void computeCellId3D(
    const Particle<3, T>* particles, 
    std::size_t  *d_keys,
    std::size_t particleCount_,
    T invCellSize,
    int nx,
    int ny
);

__global__ void defineOffsetsBuffer(
    const std::size_t* d_sorted_keys, 
    std::size_t* d_cellStart, 
    std::size_t* d_cellEnd,
    std::size_t particleCount,
    std::size_t offsetsBuffersSize_
);

__global__ void initOffsetsKernel(
    std::size_t* d_cellStart_,
    std::size_t* d_cellEnd_,
    std::size_t offsetsBuffersSize_,
    std::size_t size_
);

// initOffsetsKernel<D, T><<<blocks, threads>>>(
//         d_cellStart_,
//         d_cellEnd_,
//         offsetsBuffersSize_,
//         size_);

// cub::DeviceRadixSort::SortPairs(
//     tempStorage,
//     tempStorageBytes,
//     keysIn,
//     keysOut,
//     idsIn,
//     idsOut,
//     N
// );

// SortPairs(void *d_temp_storage,
//             size_t &temp_storage_bytes,
//             const KeyT *d_keys_in,
//             KeyT *d_keys_out,
//             const ValueT *d_values_in,
//             ValueT *d_values_out,
//             NumItemsT num_items,
//             int begin_bit          = 0,
//             int end_bit            = sizeof(KeyT) * 8,
//             cudaStream_t stream    = 0)

// Algorithm SortedUniformGrid(points, cellSize)

//     // Step 1: Assign each point to a grid cell
//     for each point p in points do
//         cellX ← floor(p.x / cellSize)
//         cellY ← floor(p.y / cellSize)
//         p.cellID ← ComputeCellID(cellX, cellY)
//     end for

//     // Step 2: Sort points by their cell ID
//     Sort points in ascending order by cellID

//     // Step 3: Build the grid
//     grid ← empty list

//     for each point p in sorted points do
//         if grid does not contain p.cellID then
//             Create a new cell for p.cellID
//         end if

//         Add p to grid[p.cellID]
//     end for

//     return grid

// End Algorithm
