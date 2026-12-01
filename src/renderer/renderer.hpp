#pragma once

#include "graphics/Shader.hpp"
#include "graphics/mesh/RectangleMesh.hpp"
#include "graphics/mesh/CuboidMesh.hpp"
#include "graphics/buffer/ParticleBuffer.cuh"
#include "simulation/ISimulation.h"
#include "renderer/RenderParticle.h"
#include "camera/Camera.hpp"
#include "simulation/SimulationParameters.h"

#include <memory>
#include <vector>

// #include <simulation.hpp>
// #include <glm/glm.hpp>

class Renderer
{
public:
    Renderer();
    Renderer(SimulationBounds bounds);
    void render(const ISimulation& sim, int windowWidth, int windowHeight);
    void render3d(const ISimulation& sim, Camera& cam, int windowHeight);
    void UpdateBounds(SimulationBounds bounds);

private:

    Shader backgroundShader;
    Shader particlesShader2d;
    Shader particlesShader3d;

    // RectangleMesh backgroundMesh;
    // Cuboid cuboidMesh;
    std::unique_ptr<RectangleMesh> backgroundMesh;
    std::unique_ptr<Cuboid> cuboidMesh;
    ParticleBuffer particleBuffer;

    std::vector<RenderParticle> renderParticles;
};