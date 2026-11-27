#pragma once

#include "simulation.hpp"
#include "simulation_parameters.h"

#include <memory>

template<int D, typename T>
std::unique_ptr<ISimulation>
makeSimulation(const SimulationParameters& p);

std::unique_ptr<ISimulation>
createSimulation(const SimulationParameters& params);

std::unique_ptr<ISimulation>
createSimulation();