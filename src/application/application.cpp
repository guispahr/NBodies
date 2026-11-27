#include "application.hpp"
#include "application_config.h"
#include "window_config.hpp"
#include "cpu/cpu_physics_backend.h"
// #include "cuda/cuda_physics_backend.cuh"
#include "simulation_factory.h"

#include <glad/gl.h>
#include <cuda_runtime.h>
#include <iostream>

Application::Application()
    : window(
        window_config::scr_width,
        window_config::scr_height,
        window_config::window_title
      ),
      gui(window, flags),
      renderer()
{
        auto sim = createSimulation();
        simulation = std::move(sim);

        renderer.UpdateBounds(simulation->getBounds());
}

//Time to make a step : 0.00125504
void Application::run()
{
    std::cout << "OpenGL Vendor:   "
          << glGetString(GL_VENDOR) << '\n';

    std::cout << "OpenGL Renderer: "
            << glGetString(GL_RENDERER) << '\n';

    std::cout << "OpenGL Version:  "
            << glGetString(GL_VERSION) << '\n';

    int device = -1;
    cudaGetDevice(&device);

    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, device);

    std::cout << "CUDA device: "
            << device << '\n';

    std::cout << "CUDA GPU: "
            << prop.name << '\n';

    float lastTime = glfwGetTime();
    float lastUpdate = glfwGetTime();
    double total_dt = 0.0;
    int count = 0;

    while (!window.shouldClose())
    {
        float currentTime = glfwGetTime();
        float dt = currentTime - lastTime;
        lastTime = currentTime;

        window.processInput();
        window.clearBuffers();

        simulation->step();

        auto [width, height] = window.getFramebufferSize();

        auto& simulationParameters = simulation->getSimulationParameters();
        
        // gui.beginFrame(simulationParameters);
        // gui.render();
        gui.render(
                simulationParameters, 
                simulation->getCpuParameters(),
                simulation->getCudaParameters()
        );

        if (1/(glfwGetTime() - lastUpdate + 1e-8) < simulationParameters.maxFPS)
        {
                // std::cout << "FPS : " << 1/(glfwGetTime() - lastUpdate + 1e-8) <<std::endl;
                if (simulation->getDimension() == D2)
                        renderer.render(*simulation, width, height);
                else if (simulation->getDimension() == D3)
                {
                        float aspect =
                                static_cast<float>(width) /
                                static_cast<float>(height);
                        camera.SetAspectRatio(aspect);
                        renderer.render3d(*simulation, camera, height);
                        // renderer.render3d(*simulation, width, height);
                }
                        
                lastUpdate = glfwGetTime();
                window.update();
        }

        total_dt += dt;
        ++count;
        if (count == 1000) {
                std::cout << "Average step time: "
                        << total_dt / count << " s\n";

                total_dt = 0.0;
                count = 0;
        }

        updateStatus();
        processInputs(dt);
    }
}

void Application::updateStatus()
{
        // auto [x, y, z] = simulation->getBounds();
        // auto count = simulation->getParticleCount();

        if (flags.reset)
        {
                auto parameters = simulation->getSimulationParameters();
                // simulation = std::move(createSimulation(parameters));
                simulation.reset();
                simulation = createSimulation(parameters);

                // rebuild meshes
                renderer.UpdateBounds(simulation->getBounds());

                flags.reset = false;
                flags.switchBackend = false;
                flags.updateParticles = false;
        }

        else if(flags.switchBackend)
        {
                // We could also make a switch backend method
                simulation->initialize();
                flags.switchBackend = false;
        }

        else if (flags.updateParticles)
        {
                // Update particles in simulation
                simulation->initialize();
                flags.updateParticles = false;
        }
}

void Application::processInputs(float deltaTime)
{
    double speed = deltaTime;

    // Increase speed if Shift pressed
    if (window.isKeyPressed(GLFW_KEY_LEFT_SHIFT))
        speed *= 5.0;

    if (window.isKeyPressed(GLFW_KEY_W))
        camera.ProcessKeyboard(FORWARD, speed);
    if (window.isKeyPressed(GLFW_KEY_S))
        camera.ProcessKeyboard(BACKWARD, speed);
    if (window.isKeyPressed(GLFW_KEY_A))
        camera.ProcessKeyboard(LEFT, speed);
    if (window.isKeyPressed(GLFW_KEY_D))
        camera.ProcessKeyboard(RIGHT, speed);
    if (window.isKeyPressed(GLFW_KEY_Q))
        camera.ProcessKeyboard(YAW_LEFT, speed);
    if (window.isKeyPressed(GLFW_KEY_E))
        camera.ProcessKeyboard(YAW_RIGHT, speed);
    if (window.isKeyPressed(GLFW_KEY_Z))
        camera.ProcessKeyboard(PITCH_LEFT, speed);
    if (window.isKeyPressed(GLFW_KEY_C))
        camera.ProcessKeyboard(PITCH_RIGHT, speed);

}