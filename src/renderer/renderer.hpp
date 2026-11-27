#ifndef RENDERER_H
#define RENDERER_H

#include "shader.hpp"
#include "rectangle_mesh.hpp"
#include "cuboid_mesh.hpp"
#include "particle_buffer.cuh"
#include "ISimulation.h"
#include "render_particle.h"
#include "camera.hpp"
#include "simulation_parameters.h"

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
  
#endif