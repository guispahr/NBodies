#pragma once

#include "window/Window.hpp"
#include "gui/Gui.hpp"
#include "Flags.hpp"
#include "simulation/ISimulation.h"
#include "camera/Camera.hpp"
#include "renderer/Renderer.hpp"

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