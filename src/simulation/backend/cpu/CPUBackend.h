
#pragma once

#include "simulation/backend/PhysicsBackend.h"
#include "simulation/SimulationParameters.h"
#include "simulation/storage/ParticleStorage.h"
#include "simulation/storage/cpu/CPUParticleStorage.h"
#include "simulation/Particle.h"
#include "simulation/spatial/cpu/SpatialHashing.h"
#include "simulation/spatial/cpu/Quadtree.h"

#include <cstddef>
#include <vector>
#include <memory>

enum class CollisionType {
    ParticleParticle,
    ParticleBoundary
};

struct CollisionEvent {
    float time;
    CollisionType type;

    std::size_t particleA;
    std::size_t particleB; // Unused for a boundary collision
};

template<int D, typename T>
struct Contact
{
    std::size_t a;
    std::size_t b;

    Vec<D, T> normal;

    T accumulatedImpulse = T(0);
    T targetNormalVelocity = T(0);
};

struct CpuBackendParameters;

// Primary template: declaration only.
template<int D, typename T>
class CpuPhysicsBackend;

// 2D specialization.
template<typename T>
class CpuPhysicsBackend<2, T> final
    : public PhysicsBackend<2, T>
{
public:
    using ParticleType = Particle<2, T>;
    // using ParticleStorageType = ParticleStorage<2, T>

    CpuPhysicsBackend(CpuBackendParameters& parameters);

    void step(
        ParticleStorage<2, T>& storage,
        float dt,
        SimulationBounds bounds
    ) override;

private:
    void step2D(
        CpuParticleStorage<2, T>& storage,
        float dt,
        SimulationBounds bounds
    );

    void rebuildSpatialHash(std::vector<ParticleType>& particles);
    std::vector<Contact<2, T>> 
        detectContacts(std::vector<ParticleType>& particles);

    Grid<2> grid;
    QuadTreeNode<T> quadtree;
    CpuBackendParameters& parameters;

};


// 3D specialization.
template<typename T>
class CpuPhysicsBackend<3, T> final
    : public PhysicsBackend<3, T>
{
public:
    using ParticleType = Particle<3, T>;

    CpuPhysicsBackend(CpuBackendParameters& parameters);

    void step(
        ParticleStorage<3, T>& storage,
        float dt,
        SimulationBounds bounds
    ) override;

private:
    void step3D(
        CpuParticleStorage<3, T>& storage,
        float dt,
        SimulationBounds bounds
    );

    CpuBackendParameters& parameters;

    // Add your 3D-specific data structures here.
};


// template<int D, typename T>
// class CpuPhysicsBackend final : public PhysicsBackend<D, T>
// {
// public:
//     using ParticleType = Particle<D, T>;
//     // using ParticleType = Particle<D, T>;

//     void step(
//         std::vector<ParticleType>& particles,
//         float dt,
//         SimulationBounds bounds
//     ) override
//     {
//         if constexpr (D == 2)
//         {
//             step2D(particles, dt, bounds);
//         }
//         else if constexpr (D == 3)
//         {
//             step3D(particles, dt, bounds);
//         }
//         else
//         {
//             static_assert(D == 2 || D == 3,
//                           "Only 2D and 3D are supported");
//         }
//     }

// private:

//     void step2D(
//         std::vector<ParticleType>& particles,
//         float dt,
//         SimulationBounds bounds
//     );

//     void step3D(
//         std::vector<ParticleType>& particles,
//         float dt,
//         SimulationBounds bounds
//     );

//     void rebuildSpatialHash(std::vector<ParticleType>& particles);
//     std::vector<Contact<D, T>> 
//         detectContacts(std::vector<ParticleType>& particles);

//     Grid<D> grid;
//     QuadTreeNode<T> quadtree;
//     // std::unique_ptr<QuadTreeNode<T>> quadtree;
// };

// // Find the earliest collision among all particle pairs within the remaining timestep.
// // Advance all particles to that collision time.
// // Resolve the collision and update the two velocities.
// // Recompute collision predictions for the remaining time.
// // Repeat until the timestep is exhausted.
// // Advance all particles through any remaining time.
// void resolveCollisions(
//     std::vector<Particle>& particles,
//     float dt
// );

