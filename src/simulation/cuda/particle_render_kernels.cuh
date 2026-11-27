#pragma once

#include "particle_storage.h"
#include "particle.h"
#include "render_particle.h"

#include <cuda_runtime.h>
#include <cstddef>

template<int D, typename T>
void launchConvertParticlesToRenderData(
    const Particle<D, T>* d_particles,
    RenderParticle* d_output,
    std::size_t count
    // cudaStream_t stream = nullptr
);