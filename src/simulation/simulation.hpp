#ifndef SIMULATION_HPP
#define SIMULATION_HPP

#include "particle.h"
#include "particle_storage.h"
#include "physics_backend.h"
#include "ISimulation.h"
#include "render_particle.h"

#include "simulation_parameters.h"
#include "cpu/cpu_backend_parameters.h"
#include "cuda/cuda_backend_parameters.h"

#include <vector>
#include <memory>
// #include <utility>

template<int D, typename T>
class Simulation : public ISimulation
{
public:
    using ParticleType = Particle<D, T>;
    using StorageType = ParticleStorage<D, T>;
    using BackendType = PhysicsBackend<D, T>;

    // Simulation();

    Simulation(
        SimulationParameters parameters
    );

    virtual ~Simulation() = default;

    void step(float dt) override;
    void step() override;

    void initStorage() override;
    void initialize() override;

    SimulationParameters& getSimulationParameters() override;
    CpuBackendParameters& getCpuParameters() override;
    CudaBackendParameters& getCudaParameters() override;
    std::size_t getParticleCount() const override;
    SimulationBounds getBounds() const override;
    Dimensions getDimension() const override;

    bool isCuda() const;
    // const std::vector<ParticleType>& getParticles() const;
    
    void setBackend() override;

    void writeRenderData(
        std::vector<RenderParticle>& output
    ) const;

    void writeRenderDataToGPU(
        RenderParticle* deviceOutput
    ) const override;

private:

    SimulationParameters simParameters;
    // std::vector<ParticleType> particles;

    std::unique_ptr<StorageType> storage;
    std::unique_ptr<BackendType> backend = nullptr;

    CpuBackendParameters cpuBackendParameters;
    CudaBackendParameters cudaBackendParameters;
    
};

#endif
