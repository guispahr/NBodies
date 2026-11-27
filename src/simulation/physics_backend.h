
#pragma once

#include "particle.h"
#include "particle_storage.h"
#include "simulation_parameters.h"

#include <vector>

template<int D, typename T>
class PhysicsBackend {
public:
    using ParticleType = Particle<D, T>;

    virtual ~PhysicsBackend() = default;

    virtual void step(
        ParticleStorage<D, T>& storage,
        float dt,
        SimulationBounds bounds
    ) = 0;

private:
    bool monitorEnergy = false;
};