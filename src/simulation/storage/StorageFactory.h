#pragma once

#include "simulation/storage/ParticleStorage.h"
#include "simulation/SimulationParameters.h"

#include <memory>

template<int D, typename T>
std::unique_ptr<ParticleStorage<D, T>>
makeParticleStorage(
    ComputeType type
);