#include "renderer/Renderer.hpp"

#include <iostream>
#include <algorithm>
#include <glad/gl.h>
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>

Renderer::Renderer()
    : backgroundShader("assets/shaders/background.vert", "assets/shaders/background.frag"),
      particlesShader2d("assets/shaders/particle2d.vert", "assets/shaders/particle2d.frag"),
      particlesShader3d("assets/shaders/particle3d.vert", "assets/shaders/particle3d.frag"),
      particleBuffer()
{
    glEnable(GL_DEPTH_TEST);
    glDepthFunc(GL_LESS);
    glEnable(GL_BLEND);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
}

Renderer::Renderer(SimulationBounds bounds)
    : backgroundShader("assets/shaders/background.vert", "assets/shaders/background.frag"),
      particlesShader2d("assets/shaders/particle2d.vert", "assets/shaders/particle2d.frag"),
      particlesShader3d("assets/shaders/particle3d.vert", "assets/shaders/particle3d.frag"),
      particleBuffer()
{
    glEnable(GL_DEPTH_TEST);
    glDepthFunc(GL_LESS);
    glEnable(GL_BLEND);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);

    auto rectangle_mesh = std::make_unique<RectangleMesh>(
          createRectangleMesh(bounds.x, bounds.y));

    auto cuboid_mesh = std::make_unique<Cuboid>(
          createCuboidMesh(bounds.x, bounds.y, bounds.z));

    backgroundMesh = std::move(rectangle_mesh);
    cuboidMesh = std::move(cuboid_mesh);
}

void Renderer::render(const ISimulation& sim, int windowWidth, int windowHeight)
{
    auto [x, y, z] = sim.getBounds();

    const std::size_t count = sim.getParticleCount();

    if (sim.isCuda())
    {
        particleBuffer.prepareGPU(count);

        if (count > 0)
        {
            RenderParticle* deviceOutput =
                particleBuffer.mapCUDA();

            sim.writeRenderDataToGPU(deviceOutput);

            particleBuffer.unmapCUDA();
        }
    }
    else
    {
        sim.writeRenderData(renderParticles);
        particleBuffer.uploadCPU(renderParticles);
    }

    float gridWidth  = static_cast<float>(x);
    float gridHeight = static_cast<float>(y);

    float gridAspect   = gridWidth / gridHeight;
    float windowAspect = static_cast<float>(windowWidth) / windowHeight;

    float viewWidth;
    float viewHeight;

    if (windowAspect > gridAspect)
    {
        // Window is relatively wider than the grid.
        viewHeight = gridHeight;
        viewWidth = viewHeight * windowAspect;
    }
    else
    {
        // Window is relatively taller than the grid.
        viewWidth = gridWidth;
        viewHeight = viewWidth / windowAspect;
    }

    glm::mat4 view = glm::mat4(1.0f);
    glm::mat4 model = glm::mat4(1.0f);
    glm::mat4 projection = glm::ortho(
        -viewWidth / 2.0f,
        viewWidth / 2.0f,
        -viewHeight / 2.0f,
        viewHeight / 2.0f,
        -1.0f,
        1.0f
    );

    // Background
    // Draw background, but don't write its depth.
    glEnable(GL_DEPTH_TEST);
    glDepthMask(GL_FALSE);

    glEnable(GL_BLEND);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);

    backgroundShader.use();

    backgroundShader.setMat4("view", view);
    backgroundShader.setMat4("model", model);
    backgroundShader.setMat4("projection", projection);

    backgroundMesh->draw();

    // glDepthMask(GL_TRUE);
    glDisable(GL_BLEND); // If particles are opaque
    glDepthMask(GL_TRUE);

    // Particles
    particlesShader2d.use();

    glm::vec3 translation = glm::vec3(
        -(float)x/2.0f,  
        -(float)y/2.0f, 
        0.0f
    );
    model = glm::translate(model, translation);

    float pixelsPerUnit =
    static_cast<float>(windowWidth) / viewWidth;

    particlesShader2d.setFloat("pixelsPerUnit", pixelsPerUnit);
    particlesShader2d.setMat4("view", view);
    particlesShader2d.setMat4("model", model);
    particlesShader2d.setMat4("projection", projection);
    particleBuffer.draw();
}

void Renderer::render3d(const ISimulation& sim, Camera& cam, int windowHeight)
{

    auto [x, y, z] = sim.getBounds();

    const std::size_t count = sim.getParticleCount();

    if (sim.isCuda())
    {
        particleBuffer.prepareGPU(count);

        if (count > 0)
        {
            RenderParticle* deviceOutput =
                particleBuffer.mapCUDA();

            sim.writeRenderDataToGPU(deviceOutput);

            particleBuffer.unmapCUDA();
        }
    }
    else
    {
        sim.writeRenderData(renderParticles);
        particleBuffer.uploadCPU(renderParticles);
    }
    // sim.writeRenderData(renderParticles);

    // particleBuffer.uploadCPU(renderParticles);

    float gridWidth  = static_cast<float>(x);
    float gridHeight = static_cast<float>(y);

    float gridAspect   = gridWidth / gridHeight;

    float cx = static_cast<float>(x) / 2.0f;
    float cy = static_cast<float>(y) / 2.0f;
    float cz = static_cast<float>(z) / 2.0f;

    float maxDim = static_cast<float>(
        std::max({x, y, z})
    );

    glm::mat4 view = cam.GetViewMatrix();
    glm::mat4 model = glm::mat4(1.0f);
    auto modelBackground = glm::translate(model, glm::vec3((float)x/2, (float)y/2, (float)z/2));
    glm::mat4 projection = cam.GetProjectionMatrix();

    // Background
    glEnable(GL_DEPTH_TEST);
    glDepthMask(GL_FALSE);

    glEnable(GL_BLEND);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);

    backgroundShader.use();
    

    backgroundShader.setMat4("view", view);
    backgroundShader.setMat4("model", modelBackground);
    backgroundShader.setMat4("projection", projection);

    // glPolygonMode(GL_FRONT_AND_BACK, GL_LINE);
    cuboidMesh->draw();
    // glPolygonMode(GL_FRONT_AND_BACK, GL_FILL);

    // Particles
    glDisable(GL_BLEND); // If particles are opaque
    glDepthMask(GL_TRUE);
    particlesShader3d.use();

    particlesShader3d.setFloat(
        "viewportHeight",
        static_cast<float>(windowHeight)
    );

    particlesShader3d.setFloat(
        "fovYRadians",
        glm::radians(45.0f)
    );
    particlesShader3d.setMat4("view", view);
    particlesShader3d.setMat4("model", model);
    particlesShader3d.setMat4("projection", projection);
    particleBuffer.draw();
}


void Renderer::UpdateBounds(SimulationBounds bounds)
{
    // backgroundMesh = createRectangleMesh(bounds.x, bounds.y);
    // cuboidMesh = createCuboidMesh(bounds.x, bounds.y, bounds.z);
    backgroundMesh = std::make_unique<RectangleMesh>(
        createRectangleMesh(bounds.x, bounds.y));

    cuboidMesh = std::make_unique<Cuboid>(
        createCuboidMesh(bounds.x, bounds.y, bounds.z));
}