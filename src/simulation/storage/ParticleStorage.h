#pragma once

#include "simulation/Particle.h"

#include <vector>
#include <cstddef>

template<int D, typename T>
class ParticleStorage
{
public:

    using ParticleType = Particle<D, T>;

    virtual ~ParticleStorage() = default;

    virtual std::size_t size() const = 0;

    virtual void initialize(
        const std::vector<ParticleType>& particles
    ) = 0;

    virtual void copyToCPU(
        std::vector<ParticleType>& output
    ) const = 0;
};