#include "simulation/storage/cuda/ParticleRenderKernels.cuh"

namespace {

    template<int D, typename T>
    __global__ void convertParticlesToRenderData(
        const Particle<D, T>* particles,
        RenderParticle* output,
        std::size_t count
    )
    {
        const std::size_t i =
            blockIdx.x * blockDim.x + threadIdx.x;

        if (i >= count)
            return;

        const auto& p = particles[i];

        output[i].x = static_cast<float>(p.position[0]);
        output[i].y = static_cast<float>(p.position[1]);

        if constexpr (D == 3)
            output[i].z = static_cast<float>(p.position[2]);
        else
            output[i].z = 0.0f;

        output[i].radius = static_cast<float>(p.radius);
    }
}

template<int D, typename T>
void launchConvertParticlesToRenderData(
    const Particle<D, T>* d_particles,
    RenderParticle* d_output,
    std::size_t count
    // cudaStream_t stream
)
{
    if (count == 0)
        return;

    constexpr int threads = 256;
    const int blocks = (count + threads - 1) / threads;

    convertParticlesToRenderData<D, T>
        <<<blocks, threads>>>(
            d_particles,
            d_output,
            count
        );

    // convertParticlesToRenderData<D, T>
    //     <<<blocks, threads, 0, stream>>>(
    //         d_particles,
    //         d_output,
    //         count
    //     );

    cudaGetLastError();
}

template void launchConvertParticlesToRenderData<2, float>(
    const Particle<2, float>*,
    RenderParticle*,
    std::size_t
);

template void launchConvertParticlesToRenderData<2, double>(
    const Particle<2, double>*,
    RenderParticle*,
    std::size_t
);

template void launchConvertParticlesToRenderData<3, float>(
    const Particle<3, float>*,
    RenderParticle*,
    std::size_t
);

template void launchConvertParticlesToRenderData<3, double>(
    const Particle<3, double>*,
    RenderParticle*,
    std::size_t
);