#ifndef APPLICATION_H
#define APPLICATION_H

#include "window.hpp"
#include "gui.hpp"
#include "flags.hpp"
// #include "simulation_parameters.h"
#include "ISimulation.h"
#include "camera.hpp"
#include "renderer.hpp"

#include <memory>

class Application
{
public:
    Application();
    void run();

private:
    Window window;
    Gui gui;
    Flags flags;
    // SimulationParameters simulationParameters;
    std::unique_ptr<ISimulation> simulation;
    Camera camera;
    Renderer renderer;

private:
    void updateStatus();
    void processInputs(float deltaTime);
};
  
#endif