// InitialConditions.h
#pragma once

#include "particle.h"
#include "simulation_parameters.h"

#include <vector>

template<int D, typename T>
void initializeParticles(std::vector<Particle<D, T>>& particles, SimulationBounds bounds);