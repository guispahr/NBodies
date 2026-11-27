#pragma once

#include "particle_storage.h"
#include "simulation_parameters.h"

#include <memory>

template<int D, typename T>
std::unique_ptr<ParticleStorage<D, T>>
makeParticleStorage(
    ComputeType type
);