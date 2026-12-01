// InitialConditions.h
#pragma once

#include "simulation/Particle.h"
#include "simulation/SimulationParameters.h"

#include <vector>

template<int D, typename T>
void initializeParticles(std::vector<Particle<D, T>>& particles, SimulationBounds bounds);