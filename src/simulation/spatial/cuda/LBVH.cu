#include "simulation/spatial/cuda/LBVH.cuh"
#include <cub/device/device_radix_sort.cuh>

#include <vector>
#include <numeric>
#include <cstdint>
// #include <stdexcept>
// #include <bit>
#include <limits>

#include <queue>
#include <cstdio>
#include <cmath>
#include <algorithm>

namespace {

    unsigned int bitWidth(unsigned int x)
    {
        unsigned int bits = 0;

        while (x > 0)
        {
            bits++;
            x >>= 1;
        }

        return bits;
    }

    __global__ void initializeParents(Node* nodes, int numNodes)
    {
        int i = blockIdx.x * blockDim.x + threadIdx.x;

        if (i < numNodes)
            nodes[i].parent = -1;
    }

    __device__ int delta(
        const uint64_t *k,
        int n,
        int i,
        int j
    )
    {
        if (j < 0 || j >= n) return -1;
        uint64_t a = k[i], b = k[j];
        if (a != b) return __clzll(a ^ b);
        return 64 + __clzll((uint64_t)i ^ (uint64_t)j);   // tie-break on index
    }

    void debugLBVH(
        const Node* d_nodes,
        const int* d_flags,
        int n
    )
    {
        int repeatedNodes = 0;
        int visitedCount = 0;

        printf("\n");
        printf("====================================================\n");
        printf("                 LBVH DEBUG REPORT                  \n");
        printf("====================================================\n");

        if (n <= 0)
        {
            printf("[ERROR] Invalid particle count: %d\n", n);
            return;
        }

        if (n == 1)
        {
            printf("[INFO] Only one particle. No internal nodes.\n");
            return;
        }

        const int numInternal = n - 1;
        const int numLeaves = n;
        const int numNodes = 2 * n - 1;

        // --------------------------------------------------
        // 1. Copy GPU data to CPU
        // --------------------------------------------------

        std::vector<Node> h_nodes(numNodes);
        std::vector<int> h_flags(numInternal);

        cudaError_t err;

        err = cudaMemcpy(
            h_nodes.data(),
            d_nodes,
            numNodes * sizeof(Node),
            cudaMemcpyDeviceToHost
        );

        if (err != cudaSuccess)
        {
            printf("[ERROR] Copying nodes: %s\n", cudaGetErrorString(err));
            return;
        }

        err = cudaMemcpy(
            h_flags.data(),
            d_flags,
            numInternal * sizeof(int),
            cudaMemcpyDeviceToHost
        );

        if (err != cudaSuccess)
        {
            printf("[ERROR] Copying flags: %s\n", cudaGetErrorString(err));
            return;
        }

        printf("[INFO] Particles:       %d\n", n);
        printf("[INFO] Internal nodes:  %d\n", numInternal);
        printf("[INFO] Leaves:          %d\n", numLeaves);
        printf("[INFO] Total nodes:     %d\n", numNodes);


        // --------------------------------------------------
        // 2. Find root
        // --------------------------------------------------

        printf("\n--- ROOT VALIDATION ---\n");

        int rootCount = 0;
        int rootIndex = -1;

        for (int i = 0; i < numNodes; ++i)
        {
            if (h_nodes[i].parent == -1)
            {
                rootCount++;
                rootIndex = i;
            }
        }

        printf("Root count: %d\n", rootCount);

        if (rootCount == 1)
        {
            printf("[OK] Root found at node %d\n", rootIndex);
        }
        else
        {
            printf("[ERROR] Expected exactly one root!\n");
        }

        if (rootIndex >= 0 && rootIndex >= numInternal)
        {
            printf("[ERROR] Root is a leaf instead of an internal node!\n");
        }


        // --------------------------------------------------
        // 3. Validate child indices and parent relationships
        // --------------------------------------------------

        printf("\n--- TREE STRUCTURE VALIDATION ---\n");

        std::vector<int> childReferences(numNodes, 0);

        int invalidChildren = 0;
        int invalidParents = 0;
        int duplicateChildren = 0;
        int selfReferences = 0;

        for (int i = 0; i < numInternal; ++i)
        {
            int left = h_nodes[i].left;
            int right = h_nodes[i].right;

            // Check child indices
            if (left < 0 || left >= numNodes ||
                right < 0 || right >= numNodes)
            {
                printf("[ERROR] Node %d has invalid children: L=%d R=%d\n",
                    i, left, right);

                invalidChildren++;
                continue;
            }

            // Check self-reference
            if (left == i || right == i)
            {
                printf("[ERROR] Node %d references itself!\n", i);
                selfReferences++;
            }

            // Check duplicate children
            if (left == right)
            {
                printf("[ERROR] Node %d has identical children!\n", i);
                duplicateChildren++;
            }

            childReferences[left]++;
            childReferences[right]++;

            // Check parent-child consistency
            if (h_nodes[left].parent != i)
            {
                printf(
                    "[ERROR] Parent mismatch: node %d -> left %d, but parent=%d\n",
                    i, left, h_nodes[left].parent
                );

                invalidParents++;
            }

            if (h_nodes[right].parent != i)
            {
                printf(
                    "[ERROR] Parent mismatch: node %d -> right %d, but parent=%d\n",
                    i, right, h_nodes[right].parent
                );

                invalidParents++;
            }
        }

        // Check that each node has exactly one parent,
        // except for the root.

        int wrongReferenceCount = 0;

        for (int i = 0; i < numNodes; ++i)
        {
            int expected = (i == rootIndex) ? 0 : 1;

            if (childReferences[i] != expected)
            {
                printf(
                    "[ERROR] Node %d has %d child references (expected %d)\n",
                    i, childReferences[i], expected
                );

                wrongReferenceCount++;
            }

            if (h_nodes[i].parent < -1 ||
                h_nodes[i].parent >= numInternal)
            {
                printf(
                    "[ERROR] Node %d has invalid parent index: %d\n",
                    i, h_nodes[i].parent
                );

                invalidParents++;
            }
        }

        printf("Invalid children:       %d\n", invalidChildren);
        printf("Invalid parents:        %d\n", invalidParents);
        printf("Duplicate children:     %d\n", duplicateChildren);
        printf("Self references:        %d\n", selfReferences);
        printf("Wrong reference counts: %d\n", wrongReferenceCount);


        // --------------------------------------------------
        // 4. Check tree connectivity and cycles
        // --------------------------------------------------

        printf("\n--- TREE CONNECTIVITY VALIDATION ---\n");

        if (rootIndex >= 0 && rootIndex < numInternal)
        {
            std::vector<bool> visited(numNodes, false);

            // Store node index and depth
            std::queue<std::pair<int, int>> q;

            q.push({rootIndex, 0});

            int visitedCount = 0;
            int visitedLeaves = 0;
            int visitedInternal = 0;
            int maxDepth = 0;
            int repeatedNodes = 0;

            while (!q.empty())
            {
                auto [idx, depth] = q.front();
                q.pop();

                if (idx < 0 || idx >= numNodes)
                    continue;

                if (visited[idx])
                {
                    printf("[ERROR] Node %d visited more than once!\n", idx);
                    repeatedNodes++;
                    continue;
                }

                visited[idx] = true;
                visitedCount++;

                maxDepth = std::max(maxDepth, depth);

                if (idx < numInternal)
                {
                    visitedInternal++;

                    int left = h_nodes[idx].left;
                    int right = h_nodes[idx].right;

                    if (left >= 0 && left < numNodes)
                        q.push({left, depth + 1});

                    if (right >= 0 && right < numNodes)
                        q.push({right, depth + 1});
                }
                else
                {
                    visitedLeaves++;
                }
            }

            printf("Visited nodes:       %d / %d\n", visitedCount, numNodes);
            printf("Visited internal:    %d / %d\n", visitedInternal, numInternal);
            printf("Visited leaves:      %d / %d\n", visitedLeaves, numLeaves);
            printf("Maximum tree depth:  %d\n", maxDepth);
            printf("Repeated nodes:      %d\n", repeatedNodes);

            if (visitedCount == numNodes)
                printf("[OK] Every node is reachable from the root.\n");
            else
                printf("[ERROR] Some nodes are unreachable!\n");
        }
        else
        {
            printf("[ERROR] Cannot traverse tree without a valid root.\n");
        }


        // --------------------------------------------------
        // 5. Validate bounding boxes
        // --------------------------------------------------

        printf("\n--- BOUNDING BOX VALIDATION ---\n");

        auto validBox = [](const AABB& box)
        {
            return
                std::isfinite(box.lo.x) &&
                std::isfinite(box.lo.y) &&
                std::isfinite(box.lo.z) &&
                std::isfinite(box.hi.x) &&
                std::isfinite(box.hi.y) &&
                std::isfinite(box.hi.z) &&
                box.lo.x <= box.hi.x &&
                box.lo.y <= box.hi.y &&
                box.lo.z <= box.hi.z;
        };

        auto contains = [](const AABB& outer, const AABB& inner)
        {
            constexpr float eps = 1e-5f;

            return
                outer.lo.x <= inner.lo.x + eps &&
                outer.lo.y <= inner.lo.y + eps &&
                outer.lo.z <= inner.lo.z + eps &&

                outer.hi.x + eps >= inner.hi.x &&
                outer.hi.y + eps >= inner.hi.y &&
                outer.hi.z + eps >= inner.hi.z;
        };

        int invalidBoxes = 0;
        int invalidLeafBoxes = 0;
        int invalidInternalBoxes = 0;
        int containmentErrors = 0;

        for (int i = 0; i < numNodes; ++i)
        {
            if (!validBox(h_nodes[i].box))
            {
                printf("[ERROR] Invalid bounding box at node %d\n", i);

                invalidBoxes++;

                if (i < numInternal)
                    invalidInternalBoxes++;
                else
                    invalidLeafBoxes++;
            }
        }

        // Check that every internal box contains both children.

        for (int i = 0; i < numInternal; ++i)
        {
            int left = h_nodes[i].left;
            int right = h_nodes[i].right;

            if (left < 0 || left >= numNodes ||
                right < 0 || right >= numNodes)
                continue;

            if (!validBox(h_nodes[i].box) ||
                !validBox(h_nodes[left].box) ||
                !validBox(h_nodes[right].box))
                continue;

            if (!contains(h_nodes[i].box, h_nodes[left].box))
            {
                printf("[ERROR] Node %d does not contain its left child %d\n",
                    i, left);

                containmentErrors++;
            }

            if (!contains(h_nodes[i].box, h_nodes[right].box))
            {
                printf("[ERROR] Node %d does not contain its right child %d\n",
                    i, right);

                containmentErrors++;
            }
        }

        printf("Invalid boxes:           %d\n", invalidBoxes);
        printf("Invalid leaf boxes:      %d\n", invalidLeafBoxes);
        printf("Invalid internal boxes:  %d\n", invalidInternalBoxes);
        printf("Containment errors:      %d\n", containmentErrors);


        // --------------------------------------------------
        // 6. Validate atomic flags
        // --------------------------------------------------

        printf("\n--- ATOMIC FLAG VALIDATION ---\n");

        int flagsZero = 0;
        int flagsOne = 0;
        int flagsTwo = 0;
        int flagsUnexpected = 0;

        for (int i = 0; i < numInternal; ++i)
        {
            switch (h_flags[i])
            {
                case 0: flagsZero++; break;
                case 1: flagsOne++; break;
                case 2: flagsTwo++; break;

                default:
                    flagsUnexpected++;

                    printf(
                        "[ERROR] Node %d has unexpected flag value: %d\n",
                        i, h_flags[i]
                    );

                    break;
            }
        }

        printf("Flags = 0:       %d\n", flagsZero);
        printf("Flags = 1:       %d\n", flagsOne);
        printf("Flags = 2:       %d\n", flagsTwo);
        printf("Unexpected:      %d\n", flagsUnexpected);

        if (flagsTwo == numInternal)
            printf("[OK] Every internal node received both children.\n");
        else
            printf("[ERROR] Not every internal node received two arrivals!\n");


        // --------------------------------------------------
        // 7. Print complete tree
        // --------------------------------------------------

        // printf("\n--- COMPLETE TREE ---\n");

        // for (int i = 0; i < numNodes; ++i)
        // {
        //     const Node& node = h_nodes[i];

        //     printf(
        //         "[%4d] %s | parent=%4d",
        //         i,
        //         i < numInternal ? "INTERNAL" : "LEAF    ",
        //         node.parent
        //     );

        //     if (i < numInternal)
        //     {
        //         printf(
        //             " | left=%4d right=%4d",
        //             node.left,
        //             node.right
        //         );
        //     }
        //     else
        //     {
        //         printf(
        //             " | primId=%zu",
        //             static_cast<size_t>(node.primId)
        //         );
        //     }

        //     printf(
        //         " | box=[(%.3f %.3f %.3f), (%.3f %.3f %.3f)]\n",
        //         node.box.lo.x,
        //         node.box.lo.y,
        //         node.box.lo.z,
        //         node.box.hi.x,
        //         node.box.hi.y,
        //         node.box.hi.z
        //     );
        // }


        // --------------------------------------------------
        // 8. Summary
        // --------------------------------------------------

        printf("\n--- FINAL SUMMARY ---\n");

        bool topologyOK =
            rootCount == 1 &&
            rootIndex >= 0 &&
            rootIndex < numInternal &&
            invalidChildren == 0 &&
            invalidParents == 0 &&
            duplicateChildren == 0 &&
            selfReferences == 0 &&
            wrongReferenceCount == 0 &&
            repeatedNodes == 0;

        bool boxesOK =
            invalidBoxes == 0 &&
            containmentErrors == 0;

        bool flagsOK =
            flagsTwo == numInternal &&
            flagsZero == 0 &&
            flagsOne == 0 &&
            flagsUnexpected == 0;

        printf("Topology:       %s\n", topologyOK ? "PASS" : "FAIL");
        printf("Bounding boxes: %s\n", boxesOK ? "PASS" : "FAIL");
        printf("Atomic flags:   %s\n", flagsOK ? "PASS" : "FAIL");

        printf("====================================================\n\n");
    }

}

template<int D, typename T>
LBVH<D, T>::~LBVH()
{
    release();
}

template<int D, typename T>
LBVH<D, T>::LBVH(
    LBVH&& other) noexcept
{
    release();

    d_morton_codes_ = other.d_morton_codes_;
    d_indexes_ = other.d_indexes_;
    d_sorted_morton_codes_ = other.d_sorted_morton_codes_;
    d_sorted_indexes_ = other.d_sorted_indexes_;
    d_temp_storage_ = other.d_temp_storage_;
    d_nodes_ = other.d_nodes_;
    d_flags_ = other.d_flags_;

    temp_storage_bytes_ = other.temp_storage_bytes_;
    particleCount_ = other.particleCount_;

    other.d_morton_codes_ = nullptr;
    other.d_indexes_ = nullptr;
    other.d_sorted_morton_codes_ = nullptr;
    other.d_sorted_indexes_ = nullptr;
    other.d_temp_storage_ = nullptr;
    other.d_nodes_ = nullptr;
    other.d_flags_ = nullptr;
    other.temp_storage_bytes_ = 0;
    other.particleCount_ = 0;
}

template<int D, typename T>
LBVH<D, T>&
LBVH<D, T>::operator=(
    LBVH&& other) noexcept
{
    if (this == &other)
        return *this;

    release();

    d_morton_codes_ = other.d_morton_codes_;
    d_indexes_ = other.d_indexes_;
    d_sorted_morton_codes_ = other.d_sorted_morton_codes_;
    d_sorted_indexes_ = other.d_sorted_indexes_;
    d_temp_storage_ = other.d_temp_storage_;
    d_nodes_ = other.d_nodes_;
    d_flags_ = other.d_flags_;

    temp_storage_bytes_ = other.temp_storage_bytes_;
    particleCount_ = other.particleCount_;

    other.d_morton_codes_ = nullptr;
    other.d_indexes_ = nullptr;
    other.d_sorted_morton_codes_ = nullptr;
    other.d_sorted_indexes_ = nullptr;
    other.d_temp_storage_ = nullptr;
    other.d_nodes_ = nullptr;
    other.d_flags_ = nullptr;
    other.temp_storage_bytes_ = 0;
    other.particleCount_ = 0;

    return *this;
}

// LBVH& operator=(LBVH&& other) noexcept;

template<int D, typename T>
void LBVH<D, T>::buildLBVH(
    const Particle<D, T>* d_particles,
    const std::vector<int>& upperBounds,
    std::size_t particleCount,
    int threadsPerBlock
)
{

    // 1. Prepare buffers
    prepareBuffers(d_particles, particleCount);

    // 2. Calculate Morton codes
    computeMortonCodes(d_particles, upperBounds, threadsPerBlock);

    // 3. Sort particles
    radixSort();

    // 4. Construct binary radix tree
    buildBinaryTree(d_particles, threadsPerBlock);

    // 5. Detect collisions
    // detectCollisions(d_particles, threadsPerBlock);

    // debugLBVH(d_nodes_, d_flags_, particleCount);

    // // 4. Calculate bounding boxes
    // parallel_for each leaf:
    //     calculateParticleAABB()

    // parallel_bottom_up:
    //     mergeChildAABBs()
}

template<int D, typename T>
const LBVHView<T> LBVH<D, T>::getView() const
{
    return {d_nodes_, d_sorted_indexes_, particleCount_, gridResolution};
}

template<int D, typename T>
void LBVH<D, T>::prepareBuffers(
    const Particle<D, T>* d_particles,
    std::size_t particleCount
)
{
    if (particleCount == particleCount_)
        return;

    release();

    // Morton codes buffers
    std::size_t bytesCodes = particleCount * sizeof(uint64_t);

    cudaMalloc(&d_morton_codes_, bytesCodes);
    cudaMalloc(&d_sorted_morton_codes_, bytesCodes);

    std::size_t bytesIndx = particleCount * sizeof(std::size_t);

    cudaMalloc(&d_indexes_, bytesCodes);
    cudaMalloc(&d_sorted_indexes_, bytesCodes);

    std::vector<std::size_t> indx(particleCount);
    std::iota(indx.begin(), indx.end(), 0);

    cudaMemcpy(
        d_indexes_, 
        indx.data(), 
        bytesIndx, 
        cudaMemcpyHostToDevice
    );

    // Sorting memory alloc
    cub::DeviceRadixSort::SortPairs(
        nullptr, temp_storage_bytes_,
        d_morton_codes_, d_sorted_morton_codes_,
        d_indexes_, d_sorted_indexes_,
        particleCount
    );
    
    if (temp_storage_bytes_ > 0)
        cudaMalloc(&d_temp_storage_, temp_storage_bytes_);

    // Nodes buffer
    std::size_t bytesNodes = (2 * particleCount - 1) * sizeof(Node);
    cudaMalloc(&d_nodes_, bytesNodes);

    // Flages buffer
    std::size_t bytesFlags = (particleCount - 1) * sizeof(int);
    cudaMalloc(&d_flags_, bytesFlags);

    particleCount_ = particleCount;
}

template<int D, typename T>
unsigned int
LBVH<D, T>::computeMortonBits(const std::vector<int>& upperBounds)
{
    static_assert(D > 0, "Dimension must be positive");

    constexpr unsigned int TOTAL_BITS =
        std::numeric_limits<uint64_t>::digits;

    constexpr unsigned int MAX_BITS_PER_DIM = TOTAL_BITS / D;

    unsigned int maxCells = 0;

    for (size_t d = 0; d < D; ++d)
    {
        unsigned int cells = static_cast<unsigned int>(
            std::ceil(upperBounds[d] / gridResolution)
        );

        maxCells = std::max(maxCells, cells);
    }

    if (maxCells <= 1)
        return 0;

    // auto bits = std::bit_width(maxCells - 1);
    auto bits = bitWidth(maxCells - 1);

    if (bits > MAX_BITS_PER_DIM)
        std::cout << "Reduce resolution or size of the bounding box because otherwise Morton Code fails \n";

    return std::min(bits, MAX_BITS_PER_DIM);
}


template<int D, typename T>
void LBVH<D, T>::computeMortonCodes(
    const Particle<D, T>* d_particles,
    const std::vector<int>& upperBounds,
    int threadsPerBlock
)
{
    auto numBits = computeMortonBits(upperBounds);

    const int numBlocks = static_cast<int>(
        (particleCount_ + threadsPerBlock - 1)
        / threadsPerBlock
    );

    mortonCodeKernel<D, T>
        <<<numBlocks, threadsPerBlock>>>(
            d_particles,
            d_morton_codes_,
            upperBounds,
            particleCount_,
            gridResolution,
            numBits
        );
}

template<int D, typename T>
void
LBVH<D, T>::radixSort()
{
    if (particleCount_ == 0)
        return;

    cub::DeviceRadixSort::SortPairs(
        d_temp_storage_, temp_storage_bytes_,
        d_morton_codes_, d_sorted_morton_codes_,
        d_indexes_, d_sorted_indexes_,
        particleCount_
    );

}


template<int D, typename T>
void
LBVH<D, T>::buildBinaryTree(
    const Particle<D, T>* d_particles, 
    int threadsPerBlock
)
{
    if (particleCount_ <= 1)
        return;

    const int numBlocks = static_cast<int>(
        (particleCount_ + threadsPerBlock - 1)
        / threadsPerBlock
    );

    // int numNodes = 2 * particleCount_ - 1;

    // initializeParents<<<
    //     (numNodes + threadsPerBlock - 1) / threadsPerBlock,
    //     threadsPerBlock
    // >>>(d_nodes_, numNodes);

    internalNodeConstruction
        <<<numBlocks, threadsPerBlock>>>(
            d_sorted_morton_codes_,
            d_nodes_,
            particleCount_
    );

    // Set root parent (nodes[0].parent = -1;)
    cudaMemset(
        &d_nodes_[0].parent,
        0xFF,
        sizeof(d_nodes_[0].parent)
    );

    // flags must be zeroed
    cudaMemset(d_flags_, 0, (particleCount_-1)*sizeof(int));

    // Bounding boxes kernel
    buildBoxes<D, T>
        <<<numBlocks, threadsPerBlock>>>(
            d_nodes_,
            d_flags_,
            d_particles,
            d_sorted_indexes_,
            particleCount_
    );
}

template<int D, typename T>
void LBVH<D, T>::detectCollisions(
        const Particle<D, T>* d_particles,
        int threadsPerBlock
)
{
    const int numBlocks = static_cast<int>(
        (particleCount_ + threadsPerBlock - 1)
        / threadsPerBlock
    );
    
    traverse<D, T>
        <<<numBlocks, threadsPerBlock>>>(
            d_nodes_,
            d_particles,
            d_sorted_indexes_,
            particleCount_
    );

    cudaDeviceSynchronize();

    // printf("Finished detection \n");
}

template<int D, typename T>
void LBVH<D, T>::release()
{
    if (d_morton_codes_)   cudaFree(d_morton_codes_);
    if (d_indexes_)  cudaFree(d_indexes_);
    if (d_sorted_morton_codes_) cudaFree(d_sorted_morton_codes_);
    if (d_sorted_indexes_) cudaFree(d_sorted_indexes_);
    if (d_temp_storage_) cudaFree(d_temp_storage_);
    if (d_nodes_) cudaFree(d_nodes_);
    if (d_flags_) cudaFree(d_flags_);
    

    d_morton_codes_ = nullptr;
    d_indexes_ = nullptr;
    d_sorted_morton_codes_ = nullptr;
    d_sorted_indexes_ = nullptr;
    d_temp_storage_ = nullptr;
    d_nodes_ = nullptr;
    d_flags_ = nullptr;

    temp_storage_bytes_ = 0;
    particleCount_ = 0;
}


template<int D, typename T>
__global__ void mortonCodeKernel(
    const Particle<D, T>* particles,
    uint64_t  *d_morton_codes_,
    const std::vector<int>& upperBounds,
    std::size_t particleCount_,
    float resolution,
    unsigned int numBits
)
{
    const std::size_t i =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x
        + threadIdx.x;

    if (i >= particleCount_)
        return;

    const auto& position = particles[i].position;
    auto& mortonCode = d_morton_codes_[i];
    mortonCode = 0;

    // std::vector<uint64_t> quantizedCoord(D);
    uint64_t quantizedCoord[D];

    for (int d = 0; d < D; ++d)
    {
        // quantizedCoord[d] = static_cast<uint64_t>(
        //         floor(position[d]/resolution/upperBounds[d])
        //     );
        quantizedCoord[d] = static_cast<uint64_t>(
            floor(static_cast<double>(position[d]) / resolution)
        );

        // Clamp to the available Morton coordinate range
        uint64_t maxCoord = (1ULL << numBits) - 1;

        if (quantizedCoord[d] > maxCoord)
            quantizedCoord[d] = maxCoord;
    }
    
    // Interleave coordinate bits
    for (unsigned int bitIndex = 0;
         bitIndex < numBits;
         ++bitIndex)
    {
        for (unsigned int d = 0; d < D; ++d)
        {
            uint64_t bit =
                (quantizedCoord[d] >> bitIndex) & 1ULL;

            mortonCode |= bit << (bitIndex * D + d);
        }
    }
}

__global__ void internalNodeConstruction(
    const uint64_t  *k,
    Node* nodes,
    std::size_t particleCount_
)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int n = static_cast<int>(particleCount_);
    if (i >= n - 1) return;

    int d = (delta(k, n, i, i + 1) > delta(k, n, i, i - 1)) ? 1 : -1;

    // Compute upper bound for the length of the range
    int delta_min = delta(k, n, i, i - d);
    int l_max = 2;

    while (delta(k, n, i, i + l_max * d) > delta_min)
        l_max *=2;

    // Find the other end using binary search
    int l = 0;
    for (int t = l_max/2; t >= 1; t = t/2)
    {
        if (delta(k, n, i, i + (l + t) * d) > delta_min)
            l = l + t;
    }

    int j = i + l * d;

    // Find the split position using binary search
    int delta_node = delta(k, n, i, j);
    int s = 0;

    for (int t = (l + 1) / 2; t >= 1; t = (t + 1) / 2)
    {
        if (delta(k, n, i, i + (s + t) * d) > delta_node)
            s = s + t;
        
        if (t == 1)
            break;
    }

    int gamma =  i + s * d + min(d,0);

    int left = (min(i, j) == gamma) ? (n - 1) + gamma : gamma;
    int right = (max(i, j) == gamma + 1) ? (n - 1) + gamma + 1 : gamma + 1;

    nodes[i].left  = left;
    nodes[i].right = right;
    nodes[left].parent  = i;     // each node has exactly one parent,
    nodes[right].parent = i;     // so there are no write conflicts
}

template<int D, typename T>
__global__ void buildBoxes(
    Node* nodes, 
    int* flags, 
    const Particle<D, T>* particles,
    const std::size_t* primIds, // sorted indexes
    int n
)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n) return;

    // Bottom-up fashion from leaf to root
    int idx = (n - 1) + tid;
    nodes[idx].primId = primIds[tid];

    auto& particle = particles[primIds[tid]];
    auto min = particle.position - Vec<D, T>(particle.radius);
    auto max = particle.position + Vec<D, T>(particle.radius);

    nodes[idx].box.lo = toFloat3(min);
    nodes[idx].box.hi = toFloat3(max);

    while (idx != 0) 
    {     
        __threadfence();                       // make my box visible
        int p = nodes[idx].parent;
        if (p < 0 || p >= n - 1)
            return;
        if (atomicAdd(&flags[p], 1) == 0)      // first to arrive: stop
            return;
        __threadfence();                       // see the sibling's box

        const AABB& a = nodes[nodes[p].left ].box;
        const AABB& b = nodes[nodes[p].right].box;
        nodes[p].box.lo = make_float3(fminf(a.lo.x, b.lo.x), fminf(a.lo.y, b.lo.y), fminf(a.lo.z, b.lo.z));
        nodes[p].box.hi = make_float3(fmaxf(a.hi.x, b.hi.x), fmaxf(a.hi.y, b.hi.y), fmaxf(a.hi.z, b.hi.z));
        idx = p;
    }
}


template<int D, typename T>
__global__ void traverse(
    Node* nodes, 
    const Particle<D, T>* particles,
    const std::size_t* primIds, // sorted indexes
    int n
)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n) return;

    const auto& particle = particles[tid];
    auto min = particle.position - Vec<D, T>(particle.radius);
    auto max = particle.position + Vec<D, T>(particle.radius);

    const AABB particleBox = {toFloat3(min), toFloat3(max)};

    int stack[64];
    int stackSize = 0;

    stack[stackSize++] = 0; // Root

    // Find all elements that have an intersection with particle AABB
    while (stackSize > 0)
    {
        int idx = stack[--stackSize];

        // const Node& node = nodes[idx];
        const auto& node = nodes[idx];

        if (!intersects(particleBox, node.box))
            continue;

        if (isLeaf(idx, n))
        {
            if (node.primId <= tid)
                continue;
            // Check collision
            const auto& p = particles[node.primId];
            const auto delta = p.position - particle.position;
            const T dist2 = dot(delta, delta);
            const T distance = sqrt(dist2);

            if (distance > particle.radius + p.radius)
                continue;
            else
                printf("Collision between %i and %i \n", tid, node.primId);
        }
        else
        {
            stack[stackSize++] = node.left;
            stack[stackSize++] = node.right;
        }

        if (stackSize + 2 > 64)
        {
            printf("Stack overflow for particle %d\n", tid);
            return;
        }
    }
}


template class LBVH<2, float>;
template class LBVH<2, double>;
template class LBVH<3, float>;
template class LBVH<3, double>;

// template __device__
// float3 toFloat3<2, float>(const Vec<2, float>&);
// template __device__
// float3 toFloat3<2, double>(const Vec<2, double>&);
// template __device__
// float3 toFloat3<3, float>(const Vec<3, float>&);
// template __device__
// float3 toFloat3<3, double>(const Vec<3, double>&);


// __global__ void buildBoxes(Node* nodes, int* flags, const AABB* primBoxes,
//                            const int* primIds, int n)
// {
//     int tid = blockIdx.x * blockDim.x + threadIdx.x;
//     if (tid >= n) return;

//     int idx = (n - 1) + tid;
//     nodes[idx].primId = primIds[tid];
//     nodes[idx].box    = primBoxes[primIds[tid]];

//     while (idx != 0) {
//         __threadfence();                       // make my box visible
//         int p = nodes[idx].parent;
//         if (atomicAdd(&flags[p], 1) == 0)      // first to arrive: stop
//             return;
//         __threadfence();                       // see the sibling's box

//         const AABB& a = nodes[nodes[p].left ].box;
//         const AABB& b = nodes[nodes[p].right].box;
//         nodes[p].box.lo = make_float3(fminf(a.lo.x, b.lo.x), fminf(a.lo.y, b.lo.y), fminf(a.lo.z, b.lo.z));
//         nodes[p].box.hi = make_float3(fmaxf(a.hi.x, b.hi.x), fmaxf(a.hi.y, b.hi.y), fmaxf(a.hi.z, b.hi.z));
//         idx = p;
//     }
// }

// __device__ void traverse(
//     int objectIndex,
//     Node* nodes,
//     AABB query
// )
// {
//     int stack[64];
//     int top = 0;

//     stack[top++] = 0; // Root

//     while (top > 0)
//     {
//         int nodeIndex = stack[--top];

//         Node node = nodes[nodeIndex];

//         if (!overlaps(query, node.aabb))
//             continue;

//         if (isLeaf(nodeIndex))
//         {
//             if (nodeIndex != objectIndex)
//             {
//                 // Potential collision candidate
//             }
//         }
//         else
//         {
//             stack[top++] = node.left;
//             stack[top++] = node.right;
//         }
//     }
// }

// template<int D, typename T>
// unsigned int 
// LBVH<D, T>::computeMortonBits()
// {
//     unsigned int maxCells = 0;

//     for (size_t d = 0; d < D; ++d)
//     {
//         unsigned int cells = static_cast<unsigned int>(
//             std::ceil(
//                 upperBounds[d] / gridResolution
//             )
//         );

//         maxCells = std::max(maxCells, cells);
//     }

//     if (maxCells == 0)
//         return 0;

//     return static_cast<unsigned int>(
//         std::ceil(std::log2(maxCells))
//     );
// }

// __device__ AABB merge(AABB a, AABB b)
// {
//     AABB result;

//     result.min = make_float3(
//         min(a.min.x, b.min.x),
//         min(a.min.y, b.min.y),
//         min(a.min.z, b.min.z)
//     );

//     result.max = make_float3(
//         max(a.max.x, b.max.x),
//         max(a.max.y, b.max.y),
//         max(a.max.z, b.max.z)
//     );

//     return result;
// }