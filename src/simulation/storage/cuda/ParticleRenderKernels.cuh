#pragma once

#include "simulation/storage/ParticleStorage.h"
#include "simulation//Particle.h"
#include "renderer/RenderParticle.h"

#include <cuda_runtime.h>
#include <cstddef>

template<int D, typename T>
void launchConvertParticlesToRenderData(
    const Particle<D, T>* d_particles,
    RenderParticle* d_output,
    std::size_t count
    // cudaStream_t stream = nullptr
);