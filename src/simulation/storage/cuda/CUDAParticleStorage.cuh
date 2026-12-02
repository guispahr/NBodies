#pragma once

#include "simulation/storage/ParticleStorage.h"
#include "simulation/Particle.h"

#include <cuda_runtime.h>
#include <vector>

template<int D, typename T>
class ICudaParticleStorage
{
public:
    using ParticleType = Particle<D, T>;

    virtual ~ICudaParticleStorage() = default;

    virtual ParticleType* getDeviceData() = 0;
    virtual const ParticleType* getDeviceData() const = 0;
};

template<int D, typename T>
class CudaParticleStorage final :
    public ParticleStorage<D, T>,
    public ICudaParticleStorage<D, T>
{
public:

    using ParticleType = Particle<D, T>;

    CudaParticleStorage() = default;
    ~CudaParticleStorage()
    {
        if (d_particles_)
            cudaFree(d_particles_);

        d_particles_ = nullptr;
    }

    CudaParticleStorage(const CudaParticleStorage&) = delete;
    CudaParticleStorage& operator=(const CudaParticleStorage&) = delete;

    CudaParticleStorage(CudaParticleStorage&& other) noexcept
        : d_particles_(other.d_particles_),
        particleCount(other.particleCount)
    {
        other.d_particles_ = nullptr;
        other.particleCount = 0;
    }

    CudaParticleStorage& operator=(CudaParticleStorage&& other) noexcept
    {
        if (this == &other)
            return *this;

        if (d_particles_)
        {
            cudaFree(d_particles_);
        }

        d_particles_ = other.d_particles_;
        particleCount = other.particleCount;

        other.d_particles_ = nullptr;
        other.particleCount = 0;

        return *this;
    }

    void initialize(
        const std::vector<ParticleType>& particles
    ) override
    {
        particleCount = particles.size();

        if (particleCount == 0)
            return;

        if (d_particles_)
            cudaFree(d_particles_);

        d_particles_ = nullptr;

        cudaMalloc(
            &d_particles_,
            particleCount * sizeof(ParticleType)
        );

        cudaMemcpy(
            d_particles_,
            particles.data(),
            particleCount * sizeof(ParticleType),
            cudaMemcpyHostToDevice
        );
    }

    std::size_t size() const override
    {
        return particleCount;
    }

    void copyToCPU(
        std::vector<ParticleType>& output
    ) const override
    {
        output.resize(particleCount);

        if (particleCount == 0)
            return;

        cudaMemcpy(
            output.data(),
            d_particles_,
            particleCount * sizeof(ParticleType),
            cudaMemcpyDeviceToHost
        );
    }

    ParticleType* getDeviceData() override
    {
        return d_particles_;
    }

    const ParticleType* getDeviceData() const override
    {
        return d_particles_;
    }

private:

    ParticleType* d_particles_ = nullptr;
    std::size_t particleCount = 0;
};