// ISimulation.h
#pragma once

#include "simulation/SimulationParameters.h"
#include "renderer/RenderParticle.h"
#include "simulation/backend/cpu/CPUBackendParameters.h"
#include "simulation/backend/cuda/CUDABackendParameters.h"

#include <vector>
#include <utility>

class ISimulation {
public:
    virtual ~ISimulation() = default;

    virtual void step(float dt) = 0;
    virtual void step() = 0;

    virtual void initStorage() = 0;
    virtual void initialize() = 0;

    virtual SimulationParameters& getSimulationParameters() = 0;
    virtual CpuBackendParameters& getCpuParameters() = 0;
    virtual CudaBackendParameters& getCudaParameters() = 0;
    virtual std::size_t getParticleCount() const = 0;
    virtual SimulationBounds getBounds() const = 0;
    virtual Dimensions getDimension() const = 0;
    
    virtual bool isCuda() const = 0;
    
    virtual void setBackend() = 0;

    virtual void writeRenderData(
        std::vector<RenderParticle>& output
    ) const = 0;

    virtual void writeRenderDataToGPU(
        RenderParticle* deviceOutput
    ) const = 0;
};