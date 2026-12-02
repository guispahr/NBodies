#pragma once

#include "simulation/storage/ParticleStorage.h"

template<int D, typename T>
class CpuParticleStorage final :
    public ParticleStorage<D, T>
{
public:

    using ParticleType = Particle<D, T>;

    // Unnecessary but for clarity
    CpuParticleStorage() = default;
    CpuParticleStorage(const CpuParticleStorage&) = default;
    CpuParticleStorage& operator=(const CpuParticleStorage&) = default;

    void initialize(
        const std::vector<ParticleType>& particles
    ) override
    {
        data = particles;
    }

    std::size_t size() const override
    {
        return data.size();
    }

    void copyToCPU(
        std::vector<ParticleType>& output
    ) const override
    {
        output = data;
    }

    std::vector<ParticleType>& getData()
    {
        return data;
    }

    const std::vector<ParticleType>& getData() const
    {
        return data;
    }

private:

    std::vector<ParticleType> data;
};