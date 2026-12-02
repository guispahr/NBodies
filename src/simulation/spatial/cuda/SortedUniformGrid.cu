#include "simulation/spatial/cuda/SortedUniformGrid.cuh"
#include <cub/device/device_radix_sort.cuh>

#include <vector>
#include <numeric>
#include <cstdint>
#include <stdexcept>
// #include <stdexcept>
// #include <iostream>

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


template<int D, typename T>
SortedUniformGrid<D, T>::~SortedUniformGrid()
{
    release();
}

template<int D, typename T>
SortedUniformGrid<D, T>::SortedUniformGrid(
    SortedUniformGrid&& other) noexcept
{
    release();

    d_keys_in_ = other.d_keys_in_;
    d_keys_out_ = other.d_keys_out_;
    d_values_in_ = other.d_values_in_;
    d_values_out_ = other.d_values_out_;
    d_cellStart_ = other.d_cellStart_;
    d_cellEnd_ = other.d_cellEnd_;
    d_temp_storage_ = other.d_temp_storage_;

    temp_storage_bytes_ = other.temp_storage_bytes_;
    capacity_ = other.capacity_;
    size_ = other.size_;
    offsetsBuffersSize_ = other.offsetsBuffersSize_;
    invCellSize = other.invCellSize;
    nx = other.nx;
    ny = other.ny;
    nz = other.nz;

    other.d_keys_in_ = nullptr;
    other.d_keys_out_ = nullptr;
    other.d_values_in_ = nullptr;
    other.d_values_out_ = nullptr;
    other.d_cellStart_ = nullptr;
    other.d_cellEnd_ = nullptr;
    other.d_temp_storage_ = nullptr;
    other.temp_storage_bytes_ = 0;
    other.capacity_ = 0;
    other.size_ = 0;
    other.offsetsBuffersSize_ = 0;
    other.invCellSize = 0;
    other.nx = 0;
    other.ny = 0;
    other.nz = 0;
}

template<int D, typename T>
SortedUniformGrid<D, T>&
SortedUniformGrid<D, T>::operator=(
    SortedUniformGrid&& other) noexcept
{
    if (this == &other)
        return *this;

    release();

    d_keys_in_ = other.d_keys_in_;
    d_keys_out_ = other.d_keys_out_;
    d_values_in_ = other.d_values_in_;
    d_values_out_ = other.d_values_out_;
    d_cellStart_ = other.d_cellStart_;
    d_cellEnd_ = other.d_cellEnd_;
    d_temp_storage_ = other.d_temp_storage_;

    temp_storage_bytes_ = other.temp_storage_bytes_;
    capacity_ = other.capacity_;
    size_ = other.size_;
    offsetsBuffersSize_ = other.offsetsBuffersSize_;
    invCellSize = other.invCellSize;
    nx = other.nx;
    ny = other.ny;
    nz = other.nz;

    other.d_keys_in_ = nullptr;
    other.d_keys_out_ = nullptr;
    other.d_values_in_ = nullptr;
    other.d_values_out_ = nullptr;
    other.d_cellStart_ = nullptr;
    other.d_cellEnd_ = nullptr;
    other.d_temp_storage_ = nullptr;
    other.temp_storage_bytes_ = 0;
    other.capacity_ = 0;
    other.size_ = 0;
    other.offsetsBuffersSize_ = 0;
    other.invCellSize = 0;
    other.nx = 0;
    other.ny = 0;
    other.nz = 0;

    return *this;
}

template<int D, typename T>
void SortedUniformGrid<D, T>::build(
    const Particle<D, T>* d_particles,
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

    if (particleCount > capacity_)
    {
        ensureCapacity(particleCount);
        
        
        // Initialize particle indices.
        std::vector<std::size_t> h_values(particleCount);
        std::iota(h_values.begin(), h_values.end(), std::size_t{0});
        CUDA_CHECK(cudaMemcpy(
            d_values_in_, h_values.data(),
            particleCount * sizeof(std::size_t),
            cudaMemcpyHostToDevice));
    }

    size_ = particleCount;
    this->invCellSize = invCellSize;
    this->nx = nx;
    this->ny = ny;
    this->nz = nz;

    allocateOffsetsBuffers(nx, ny, nz);
    
    // Compute cell IDs.
    if constexpr (D == 2)
    {
        computeCellId2D<T>
            <<<numBlocks, threadsPerBlock>>>(
                d_particles, d_keys_in_, particleCount,
                invCellSize, nx, ny);
    }
    else
    { 
        computeCellId3D<T>
            <<<numBlocks, threadsPerBlock>>>(
                d_particles, d_keys_in_, particleCount,
                invCellSize, nx, ny, nz);
    }

    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaGetLastError());

    CUDA_CHECK(cub::DeviceRadixSort::SortPairs(
        d_temp_storage_, temp_storage_bytes_,
        d_keys_in_, d_keys_out_,
        d_values_in_, d_values_out_,
        particleCount));

    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    // // Debug

    // std::vector<std::size_t> sortedKeys(particleCount);
    // std::vector<std::size_t> sortedValues(particleCount);

    // CUDA_CHECK(cudaMemcpy(
    //     sortedKeys.data(),
    //     d_keys_out_,
    //     particleCount * sizeof(std::size_t),
    //     cudaMemcpyDeviceToHost
    // ));

    // CUDA_CHECK(cudaMemcpy(
    //     sortedValues.data(),
    //     d_values_out_,
    //     particleCount * sizeof(std::size_t),
    //     cudaMemcpyDeviceToHost
    // ));

    // for (std::size_t idx = 0; idx < particleCount; ++idx) {
    //     std::cout << "idx=" << idx
    //             << " key=" << sortedKeys[idx]
    //             << " particleID=" << sortedValues[idx]
    //             << '\n';
    // }
    // //End debug

    initOffsetsBuffers(threadsPerBlock);
    // // Compute offset buffers
    defineOffsetsBuffer
        <<<numBlocks, threadsPerBlock>>>(
                d_keys_out_,
                d_cellStart_,
                d_cellEnd_,
                particleCount,
                offsetsBuffersSize_
            );

    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    // Debug

    // std::vector<std::size_t> cellStart_(offsetsBuffersSize_);
    // std::vector<std::size_t> cellEnd_(offsetsBuffersSize_);

    // CUDA_CHECK(cudaMemcpy(
    //     cellStart_.data(),
    //     d_cellStart_,
    //     offsetsBuffersSize_ * sizeof(std::size_t),
    //     cudaMemcpyDeviceToHost
    // ));

    // CUDA_CHECK(cudaMemcpy(
    //     cellEnd_.data(),
    //     d_cellEnd_,
    //     offsetsBuffersSize_ * sizeof(std::size_t),
    //     cudaMemcpyDeviceToHost
    // ));

    // for (std::size_t cell = 0; cell < offsetsBuffersSize_; ++cell) {
    //     if (cellStart_[cell] != particleCount) {
    //         std::cout << "cell=" << cell
    //                 << " start=" << cellStart_[cell]
    //                 << " end=" << cellEnd_[cell]
    //                 << '\n';
    //     }
    // }
    //End debug

    // CUDA_CHECK(cudaGetLastError());
    // CUDA_CHECK(cudaDeviceSynchronize());
}

template<int D, typename T>
const std::size_t* SortedUniformGrid<D, T>::keys() const
{
    return d_keys_out_;
}

template<int D, typename T>
const std::size_t* SortedUniformGrid<D, T>::values() const
{
    return d_values_out_;
}

template<int D, typename T>
const std::size_t* SortedUniformGrid<D, T>::cellStart() const
{
    return d_cellStart_;
}

template<int D, typename T>
const std::size_t* SortedUniformGrid<D, T>::cellEnd() const
{
    return d_cellEnd_;
}

template<int D, typename T>
std::size_t SortedUniformGrid<D, T>::size() const
{
    return size_;
}

template<int D, typename T>
const UniformGridView<T> SortedUniformGrid<D, T>::getView() const
{
    return {d_values_out_, d_cellStart_, d_cellEnd_, size_, invCellSize, nx, ny, nz};
}

template<int D, typename T>
void SortedUniformGrid<D, T>::ensureCapacity(std::size_t count)
{
    // Allocate new buffers first, preserving the old ones
    // if an allocation fails.
    std::size_t* keys_in    = nullptr;
    std::size_t* keys_out   = nullptr;
    std::size_t* values_in  = nullptr;
    std::size_t* values_out = nullptr;
    void* temp              = nullptr;
    std::size_t temp_bytes  = 0;

    const std::size_t bytes = count * sizeof(std::size_t);

    try
    {
        CUDA_CHECK(cudaMalloc(&keys_in, bytes));
        CUDA_CHECK(cudaMalloc(&keys_out, bytes));
        CUDA_CHECK(cudaMalloc(&values_in, bytes));
        CUDA_CHECK(cudaMalloc(&values_out, bytes));

        CUDA_CHECK(cub::DeviceRadixSort::SortPairs(
            nullptr, temp_bytes,
            keys_in, keys_out,
            values_in, values_out,
            count));

        if (temp_bytes > 0)
            CUDA_CHECK(cudaMalloc(&temp, temp_bytes));
    }
    catch (...)
    {
        if (keys_in)   cudaFree(keys_in);
        if (keys_out)  cudaFree(keys_out);
        if (values_in) cudaFree(values_in);
        if (values_out) cudaFree(values_out);
        if (temp)      cudaFree(temp);
        throw;
    }

    release();

    d_keys_in_ = keys_in;
    d_keys_out_ = keys_out;
    d_values_in_ = values_in;
    d_values_out_ = values_out;
    d_temp_storage_ = temp;
    temp_storage_bytes_ = temp_bytes;
    capacity_ = count;
}

template<int D, typename T>
void SortedUniformGrid<D, T>::allocateOffsetsBuffers(
    int nx,
    int ny,
    int nz
)
{
    std::size_t cellCount = 0;

    if (D==2)
        cellCount = nx * ny;
    else
        cellCount = nx * ny * nz;

    if (offsetsBuffersSize_ == cellCount)
        return;

    std::size_t* d_cellStart = nullptr;
    std::size_t* d_cellEnd = nullptr;

    const std::size_t bytes =
        cellCount * sizeof(std::size_t);

    try
    {
        CUDA_CHECK(cudaMalloc(&d_cellStart, bytes));
        CUDA_CHECK(cudaMalloc(&d_cellEnd, bytes));
    }
    catch (...)
    {
        if (d_cellStart)   cudaFree(d_cellStart);
        if (d_cellEnd)  cudaFree(d_cellEnd);
        throw;
    }

    releaseOffsetsBuffers();

    d_cellStart_ = d_cellStart;
    d_cellEnd_ = d_cellEnd;
    
    offsetsBuffersSize_ = cellCount;
}

template<int D, typename T>
void SortedUniformGrid<D, T>::initOffsetsBuffers(
    int threadsPerBlock
)
{
    const int numBlocks = static_cast<int>(
        (offsetsBuffersSize_ + threadsPerBlock - 1)
        / threadsPerBlock
    );

    initOffsetsKernel<<<numBlocks, threadsPerBlock>>>(
        d_cellStart_,
        d_cellEnd_,
        offsetsBuffersSize_,
        size_);

    CUDA_CHECK(cudaGetLastError());
}

template<int D, typename T>
void SortedUniformGrid<D, T>::release() noexcept
{
    if (d_keys_in_)   cudaFree(d_keys_in_);
    if (d_keys_out_)  cudaFree(d_keys_out_);
    if (d_values_in_) cudaFree(d_values_in_);
    if (d_values_out_) cudaFree(d_values_out_);
    if (d_cellStart_) cudaFree(d_cellStart_);
    if (d_cellEnd_) cudaFree(d_cellEnd_);
    if (d_temp_storage_) cudaFree(d_temp_storage_);

    d_keys_in_ = nullptr;
    d_keys_out_ = nullptr;
    d_values_in_ = nullptr;
    d_values_out_ = nullptr;
    d_cellStart_ = nullptr;
    d_cellEnd_ = nullptr;
    d_temp_storage_ = nullptr;

    temp_storage_bytes_ = 0;
    capacity_ = 0;
    size_ = 0;
}

template<int D, typename T>
void SortedUniformGrid<D, T>::releaseOffsetsBuffers() noexcept
{
    if (d_cellStart_) cudaFree(d_cellStart_);
    if (d_cellEnd_) cudaFree(d_cellEnd_);

    d_cellStart_ = nullptr;
    d_cellEnd_ = nullptr;

    offsetsBuffersSize_ = 0;
}

template<typename T>
__global__ void computeCellId2D(
    const Particle<2, T>* particles,
    std::size_t  *d_keys,
    std::size_t particleCount_,
    T invCellSize,
    int nx,
    int ny
)
{
    const std::size_t i =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x
        + threadIdx.x;

    if (i >= particleCount_)
        return;

    const auto& pos = particles[i].position;

    const int x = static_cast<int>(
        floor(pos[0] * invCellSize));

    const int y = static_cast<int>(
        floor(pos[1] * invCellSize));

    if (x < 0 || x >= nx || y < 0 || y >= ny)
    {
        // Temporary debugging: identify invalid particle positions.
        printf("Invalid cell coordinate: particle=%zu, x=%d, y=%d, nx=%d, ny=%d\n",
            i, x, y, nx, ny);
        d_keys[i] = static_cast<std::size_t>(nx) *
                    static_cast<std::size_t>(ny); // sentinel key
        return;
    }

    d_keys[i] = static_cast<std::size_t>(y) *
                static_cast<std::size_t>(nx) +
                static_cast<std::size_t>(x);
}

template<typename T>
__global__ void computeCellId3D(
    const Particle<3, T>* particles,
    std::size_t  *d_keys,
    std::size_t particleCount_,
    T invCellSize,
    int nx,
    int ny,
    int nz
)
{
    const std::size_t i =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x
        + threadIdx.x;

    if (i >= particleCount_)
        return;

    const auto& pos = particles[i].position;

    const int x = static_cast<int>(
        floor(pos[0] * invCellSize));

    const int y = static_cast<int>(
        floor(pos[1] * invCellSize));

    const int z = static_cast<int>(
        floor(pos[2] * invCellSize));

    if (x < 0 || x >= nx || 
        y < 0 || y >= ny ||
        z < 0 || z >= nz
    )
    {
        // Temporary debugging: identify invalid particle positions.
        // printf("Invalid cell coordinate: particle=%zu, x=%d, y=%d, z=%d, nx=%d, ny=%d\n, nz=%d",
        //     i, x, y, z, nx, ny, nz);
        printf("Invalid cell coordinate: particle=%llu, x=%d, y=%d, z=%d, nx=%d, ny=%d, nz=%d\n",
            (unsigned long long)i, x, y, z, nx, ny, nz);
        
        printf("Invalid cell coordinate: x=%f, y=%f, z=%f\n",
            pos[0], pos[1], pos[2]);

        d_keys[i] = static_cast<std::size_t>(nx) *
                    static_cast<std::size_t>(ny) *
                    static_cast<std::size_t>(nz);
        return;
    }

    d_keys[i] =
        (static_cast<std::size_t>(z) * static_cast<std::size_t>(ny) 
        + static_cast<std::size_t>(y)) * static_cast<std::size_t>(nx) 
        + x;
}

__global__ void defineOffsetsBuffer(
    const std::size_t* d_sorted_keys, 
    std::size_t* d_cellStart, 
    std::size_t* d_cellEnd,
    std::size_t particleCount,
    std::size_t cellCount
)
{
    const std::size_t i =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x
        + threadIdx.x;

    if (i >= particleCount)
        return;

    const std::size_t key = d_sorted_keys[i];

    // Never index the cell arrays with an invalid key.
    if (key >= cellCount)
        return;

    if (i == 0 || d_sorted_keys[i - 1] != key)
        d_cellStart[key] = i;

    if (i == particleCount - 1 || d_sorted_keys[i + 1] != key)
        d_cellEnd[key] = i + 1;
}

__global__ void initOffsetsKernel(
    std::size_t* d_cellStart_,
    std::size_t* d_cellEnd_,
    std::size_t offsetsBuffersSize_,
    std::size_t size_
)
{
    const std::size_t i =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x
        + threadIdx.x;

    if (i >= offsetsBuffersSize_)
        return;

    d_cellStart_[i] = size_;
    d_cellEnd_[i] = size_;
}

template class SortedUniformGrid<2, float>;
template class SortedUniformGrid<2, double>;
template class SortedUniformGrid<3, float>;
template class SortedUniformGrid<3, double>;
