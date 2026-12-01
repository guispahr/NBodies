// InitialConditions.cpp
#include "simulation/InitialConditions.h"

#include <random>

template<int D, typename T>
void initializeParticles(std::vector<Particle<D, T>>& particles, SimulationBounds bounds) {
    std::mt19937 rng(42);

    std::uniform_real_distribution<T> positionDistX((T)0.0, (T)bounds.x);
    std::uniform_real_distribution<T> positionDistY((T)0.0, (T)bounds.y);
    std::uniform_real_distribution<T> positionDistZ((T)0.0, (T)bounds.z);

    std::vector<std::uniform_real_distribution<T>> 
        positionDist = {
            positionDistX,
            positionDistY,
            positionDistZ
        };
    std::uniform_real_distribution<T> velocityDist((T)-10.1, (T)10.1);
    std::uniform_real_distribution<T> radiusDist((T)1.0, (T)5.0);

    for (Particle<D, T>& p : particles) {
        for (int i = 0; i<D; ++i)
        {
            p.position[i] = positionDist[i](rng);
            p.velocity[i] = velocityDist(rng);
        }

        p.acceleration = Vec<D, T>{};
        p.radius = radiusDist(rng);
        if constexpr (D==2) p.mass = p.radius*p.radius;
        else if constexpr (D==3) p.mass = p.radius*p.radius*p.radius;
        // p.mass = p.radius*p.radius;
        // p.mass = T(3);
        // p.radius = T(3);
    }
}

// template<int D, typename T>
// void initializeParticles(
//     std::vector<Particle<D, T>>& particles,
//     SimulationBounds bounds)
// {
//     auto& p1 = particles[0];
//     auto& p2 = particles[1];
//     auto& p3 = particles[2];

//     const T centerX = static_cast<T>(bounds.x) / T(2);
//     const T offsetX = static_cast<T>(bounds.x) / T(6);
//     const T centerY = static_cast<T>(bounds.y) / T(2);

//     p1.position = {centerX - offsetX, centerY};
//     p2.position = {centerX + offsetX, centerY};
//     p3.position = {
//         centerX,
//         centerY + static_cast<T>(bounds.x) / T(6)
//     };

//     p1.velocity = {T(20), T(0)};
//     p2.velocity = {T(-20), T(0)};
//     p3.velocity = {T(0), T(-20)};

//     p1.acceleration = Vec<D, T>{};
//     p2.acceleration = Vec<D, T>{};
//     p3.acceleration = Vec<D, T>{};

//     p1.mass = p2.mass = p3.mass = T(3);
//     p1.radius = p2.radius = p3.radius = T(3);
// }

// Instanciation explicite
template void initializeParticles<2, float>(
    std::vector<Particle<2, float>>& particles,
    SimulationBounds bounds
);

template void initializeParticles<2, double>(
    std::vector<Particle<2, double>>& particles,
    SimulationBounds bounds
);

template void initializeParticles<3, float>(
    std::vector<Particle<3, float>>& particles,
    SimulationBounds bounds
);

template void initializeParticles<3, double>(
    std::vector<Particle<3, double>>& particles,
    SimulationBounds bounds
);