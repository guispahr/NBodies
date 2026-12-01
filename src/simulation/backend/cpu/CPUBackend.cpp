#include "simulation/backend/cpu/CPUBackend.h"
#include "simulation/backend/cpu/CPUBackendParameters.h"
#include "simulation/Vec.h"

#include <iostream>
#include <optional>
#include <utility>

#include <algorithm>
#include <cmath>
#include <chrono>

// #include <limits>

namespace {
    
    constexpr float SOFTENING = 0.001f;
    constexpr double epsilon = 1e-12;
    constexpr float timeEpsilon = 1e-6f;
    constexpr int maxCollisionEvents = 1000;
    constexpr float velocityThreshold = 0.5f;
    constexpr float slopCorrection = 1e-4f;
    constexpr float percentCorrection = 0.8f;
    

    // constexpr float G = 50.0f;
    // constexpr float THETA = 0.3f;

    // constexpr float restitutionCoeff = 0.8f;
    // 
    
    // constexpr double gridSize = 5.0;
    // constexpr int pgsIterations = 8;

    template<int D, typename T>
    Vec<D, T> computeAcceleration(
        std::size_t particleIndex,
        const std::vector<Particle<D, T>>& particles,
        T G
    ) 
    {
        using ParticleType = Particle<D, T>;
        const ParticleType & current = particles[particleIndex];

        Vec<D, T> acc{};

        for (std::size_t j = 0; j < particles.size(); ++j)
        {
            if (j == particleIndex) {
                continue;
            }

            const ParticleType& other = particles[j];

            const auto delta = other.position - current.position;

            const T distanceSquared = lengthSquared(delta, (T)SOFTENING);

            const T inverseDistanceCubed =
                1.0f / (distanceSquared * std::sqrt(distanceSquared));

            acc += G * other.mass * delta * inverseDistanceCubed;
        }

        return acc;
    }

    // Barnes-Hut traversal
    template<int D, typename T>
    void accumulateAcceleration(
        const QuadTreeNode<T>& node,
        std::size_t particleIndex,
        const std::vector<Particle<D, T>>& particles,
        Vec<D, T>& acceleration,
        T G,
        T theta
    ) {
        if (node.totalMass <= T{})
            return;

        const auto& current = particles[particleIndex];

        // Case 1: Leaf node — calculate direct interactions.
        if (node.isLeaf()) {
            for (std::size_t j : node.particleIndices) {
                if (j == particleIndex)
                    continue;

                const auto& other = particles[j];
                const auto delta = other.position - current.position;

                const T r2 = lengthSquared(
                    delta, static_cast<T>(SOFTENING)
                );

                if (r2 <= T{})
                    continue;

                const T invR = T{1} / std::sqrt(r2);

                acceleration += G * other.mass * delta
                            * invR * invR * invR;
            }

            return;
        }

        // Case 2: Internal node — compute distance to center of mass.
        const auto delta = node.centerOfMass - current.position;
        const T distanceSquared = dot(delta, delta);
        const T distance = std::sqrt(distanceSquared);

        // Bounds has min/max but no size() method.
        const T width  = node.bounds.max[0] - node.bounds.min[0];
        const T height = node.bounds.max[1] - node.bounds.min[1];
        const T size = std::max(width, height);

        // Approximate only if the node does not contain the target.
        if (!node.bounds.contains(current.position) &&
            distance > T{} &&
            size / distance < static_cast<T>(theta)) {

            const T r2 = distanceSquared
                    + static_cast<T>(SOFTENING)
                    * static_cast<T>(SOFTENING);

            const T invR = T{1} / std::sqrt(r2);

            acceleration += G * node.totalMass * delta
                        * invR * invR * invR;

            return;
        }

        // Case 3: Open the node and visit its children.
        for (const auto& child : node.children) {
            if (child) {
                accumulateAcceleration(
                    *child,
                    particleIndex,
                    particles,
                    acceleration,
                    G,
                    theta
                );
            }
        }
    }


    template<int D, typename T>
    Vec<D, T> computeAcceleration(
        std::size_t particleIndex,
        const std::vector<Particle<D, T>>& particles,
        const QuadTreeNode<T>& quadtree,
        T G,
        T theta
    ) 
    {
        using ParticleType = Particle<D, T>;
        const ParticleType & current = particles[particleIndex];

        Vec<D, T> acceleration{};

        accumulateAcceleration(
            quadtree,
            particleIndex,
            particles,
            acceleration,
            G,
            theta
        );

        return acceleration;
    }

    template<int D, typename T>
    void VerletIntegration(
        std::vector<Particle<D, T>>& particles,
        float dt,
        float G,
        float theta
    )
    {

        for (std::size_t i = 0; i < particles.size(); ++i)
        {
            auto& particle = particles[i];
            // Update position
            particle.position += particle.velocity * (T)dt
                              + (T)(0.5 * dt * dt) 
                                * particle.acceleration;
            
        }

        for (std::size_t i = 0; i < particles.size(); ++i)
        {
            auto& particle = particles[i];
            // Update new acceleration position
            auto new_acc = computeAcceleration<D, T>(i, particles, (T)G, (T)theta);

            // Update velocity
            particle.velocity += (T)(0.5 * dt) * 
                            (particle.acceleration + new_acc);

            particle.acceleration = new_acc;
        }
    }

    template<int D, typename T>
    void positionVerletIntegration(
        std::vector<Particle<D, T>>& particles,
        float dt
    )
    {

        for (std::size_t i = 0; i < particles.size(); ++i)
        {
            auto& particle = particles[i];
            // Update position
            particle.position += particle.velocity * (T)dt
                              + (T)(0.5 * dt * dt) 
                                * particle.acceleration;
            
        }
    }

    template<int D, typename T>
    std::optional<T> timeOfImpact(
        const Particle<D, T>& a,
        const Particle<D, T>& b,
        float maxTime)
    {
        const auto p = b.position - a.position;
        const auto v = b.velocity - a.velocity;
        const T radius = a.radius + b.radius;

        const auto c = lengthSquared(p) - radius * radius;

        const auto approach = dot(p, v);

        // Already touching/overlapping.
        // A separate overlap-resolution step may be needed.
        if (c <= 0.0f) {
            return std::nullopt;
        }

        // Already moving apart.
        if (approach >= 0.0f) {
            return std::nullopt;
        }

        const auto qa = lengthSquared(v);
        if (qa == 0.0f) {
            return std::nullopt;
        }

        const T qb = 2.0f * approach;
        const T discriminant = qb * qb - 4.0f * qa * c;

        if (discriminant < 0.0f) {
            return std::nullopt;
        }

        const T t =
            (-qb - std::sqrt(discriminant)) / (2.0f * qa);

        if (t < 0.0f || t > maxTime) {
            return std::nullopt;
        }

        return t;
    }

    template<int D, typename T>
    void solvePGS(
        std::vector<Particle<D, T>>& particles,
        std::vector<Contact<D, T>>& contacts,
        int numIter,
        float restitutionCoeff
    )
    {
        const T restitution = T(restitutionCoeff);
        const T vThreshold = T(velocityThreshold);

        // Phase 1: initialize each contact.
        // Capture restitution targets BEFORE solving any contacts.
        for (auto& c : contacts)
        {
            auto& a = particles[c.a];
            auto& b = particles[c.b];

            const T invA = a.mass > T(0)
                ? T(1) / a.mass : T(0);
            const T invB = b.mass > T(0)
                ? T(1) / b.mass : T(0);

            auto relVelo = b.velocity - a.velocity;
            auto normalRelativeVelocity = dot(relVelo, c.normal);

            c.accumulatedImpulse = T(0);

            c.targetNormalVelocity =
                normalRelativeVelocity < -vThreshold
                    ? -restitution * normalRelativeVelocity
                    : T(0);

        }

        // Phase 2: Projected Gauss-Seidel iterations.
        for (int iter = 0; iter < numIter; ++iter)
        {
            for (auto& c : contacts)
            {
                auto& a = particles[c.a];
                auto& b = particles[c.b];

                const T invA = a.mass > T(0)
                    ? T(1) / a.mass : T(0);
                const T invB = b.mass > T(0)
                    ? T(1) / b.mass : T(0);

                // auto relVelo = b.velocity - a.velocity;
                // auto normalRelativeVelocity = dot(relVelo, c.normal);
                // auto impulseIncr = 
                //     (c.targetNormalVelocity - normalRelativeVelocity)
                //     /(invA + invB);

                // auto j = c.accumulatedImpulse + impulseIncr;
                // auto jNew = std::max(T(0.0), j);
                // c.accumulatedImpulse = jNew;

                // a.velocity -= invA*jNew*c.normal;
                // b.velocity += invB*jNew*c.normal;

                const T invMassSum = invA + invB;

                if (invMassSum <= T(0))
                    continue;

                const auto relativeVelocity = b.velocity - a.velocity;
                const T vn = dot(relativeVelocity, c.normal);

                // Required impulse increment.
                const T deltaImpulse =
                    (c.targetNormalVelocity - vn) / invMassSum;

                // Project the accumulated impulse onto [0, infinity).
                const T oldImpulse = c.accumulatedImpulse;

                c.accumulatedImpulse =
                    std::max(T(0), oldImpulse + deltaImpulse);

                // Apply only the change in accumulated impulse.
                const T appliedImpulse =
                    c.accumulatedImpulse - oldImpulse;

                a.velocity -= invA * appliedImpulse * c.normal;
                b.velocity += invB * appliedImpulse * c.normal;
            }
        }
    }

    template<int D, typename T>
    void correctPositions(
        std::vector<Particle<D, T>>& particles,
        std::vector<Contact<D, T>> contacts
    )
    {
        const T slop = T(slopCorrection);
        const T percent = T(percentCorrection);

        for (auto& c : contacts)
        {
            auto& a = particles[c.a];
            auto& b = particles[c.b];

            const T invA = a.mass > T(0)
                    ? T(1) / a.mass : T(0);
            const T invB = b.mass > T(0)
                ? T(1) / b.mass : T(0);

            const T invMassSum = invA + invB;

            const T radius = a.radius + b.radius;
            const T distance = length(b.position - a.position);
            const T penetration = radius - distance;
            if (penetration <= slop)
                continue;
            const T correction =
                percent * (penetration - slop) / invMassSum;

            a.position -= (invA * correction) * c.normal;
            b.position += (invB * correction) * c.normal;

        }
    }

    template<int D, typename T>
    void correctOverlap(
        Particle<D, T>& a, 
        Particle<D, T>& b
    )
    {
        const auto delta = b.position - a.position;
        const T dist2 = lengthSquared(delta);
        const T radius = a.radius + b.radius;

        if (dist2 >= radius * radius)
            return;

        // A deterministic fallback is needed for coincident centers.
        if (dist2 <= T(epsilon))
            return; // Replace with a fallback normal in production.

        const T distance = std::sqrt(dist2);
        const auto normal = delta / distance;

        const T invMassA = 1.0 / a.mass;
        const T invMassB = 1.0 / b.mass;
        const T invMassSum = invMassA + invMassB;

        if (invMassSum <= (T)0.0)
            return;

        const T slop = T(slopCorrection);
        const T percent = T(percentCorrection);

        const T penetration = radius - distance;
        const T correction =
            percent * std::max(penetration - slop, 0.0)
            / invMassSum;

        a.position -= (invMassA * correction) * normal;
        b.position += (invMassB * correction) * normal;
    }

    template<int D, typename T>
    void handleBoundary2D(Particle<D, T>& particle, SimulationBounds bounds)
    {
        const T minX = particle.radius;
        const T maxX = bounds.x - particle.radius;
        const T minY = particle.radius;
        const T maxY = bounds.y - particle.radius;

        if (particle.position[0] < minX) {
            particle.position[0] = minX;
            if (particle.velocity[0] < 0.0f)
                particle.velocity[0] = -particle.velocity[0];
        }
        else if (particle.position[0] > maxX) {
            particle.position[0] = maxX;
            if (particle.velocity[0] > 0.0f)
                particle.velocity[0] = -particle.velocity[0];
        }

        if (particle.position[1] < minY) {
            particle.position[1] = minY;
            if (particle.velocity[1] < 0.0f)
                particle.velocity[1] = -particle.velocity[1];
        }
        else if (particle.position[1] > maxY) {
            particle.position[1] = maxY;
            if (particle.velocity[1] > 0.0f)
                particle.velocity[1] = -particle.velocity[1];
        }
    }

    template<int D, typename T>
    void handleBoundary3D(Particle<D, T>& particle, SimulationBounds bounds)
    {
        const T minX = particle.radius;
        const T maxX = bounds.x - particle.radius;
        const T minY = particle.radius;
        const T maxY = bounds.y - particle.radius;
        const T minZ = particle.radius;
        const T maxZ = bounds.z - particle.radius;

        if (particle.position[0] < minX) {
            particle.position[0] = minX;
            if (particle.velocity[0] < 0.0f)
                particle.velocity[0] = -particle.velocity[0];
        }
        else if (particle.position[0] > maxX) {
            particle.position[0] = maxX;
            if (particle.velocity[0] > 0.0f)
                particle.velocity[0] = -particle.velocity[0];
        }

        if (particle.position[1] < minY) {
            particle.position[1] = minY;
            if (particle.velocity[1] < 0.0f)
                particle.velocity[1] = -particle.velocity[1];
        }
        else if (particle.position[1] > maxY) {
            particle.position[1] = maxY;
            if (particle.velocity[1] > 0.0f)
                particle.velocity[1] = -particle.velocity[1];
        }

        if (particle.position[2] < minZ) {
            particle.position[2] = minZ;
            if (particle.velocity[2] < 0.0f)
                particle.velocity[2] = -particle.velocity[2];
        }
        else if (particle.position[2] > maxZ) {
            particle.position[2] = maxZ;
            if (particle.velocity[2] > 0.0f)
                particle.velocity[2] = -particle.velocity[2];
        }
    }

    template<int D, typename T>
    double computePotentialEnergy(
        const Particle<D, T>& a,
        const Particle<D, T>& b,
        const double G
    )
    {
        auto delta = b.position - a.position;
        double dist = static_cast<double>(length(delta));
        if (dist > epsilon)
            return -static_cast<double>(G* a.mass*b.mass) / dist;
        
        return -G* a.mass*b.mass / epsilon;
    }

    template<int D, typename T>
    double computeTotalPotentialEnergy(
        std::vector<Particle<D, T>>& particles,
        const double G
    )
    {
        double U = 0.0;

        for (std::size_t i = 0; i < particles.size(); ++i)
        {
            for (std::size_t j = i + 1; j < particles.size(); ++j)
            {
                U += computePotentialEnergy(particles[i], particles[j], G);
            }
        }
        return U;
    }

    template<int D, typename T>
    double computeTotalKineticEnergy(
        std::vector<Particle<D, T>>& particles
    )
    {
        double K = 0.0;

        for (std::size_t i = 0; i < particles.size(); ++i)
        {
            K += 0.5 * static_cast<double>(
                particles[i].mass * 
                lengthSquared(particles[i].velocity)
            );
        }
        return K;
    }

    template<int D, typename T>
    double computeTotalEnergy(
        std::vector<Particle<D, T>>& particles,
        float G
    )
    {
        double U = computeTotalPotentialEnergy(particles, (double)G);
        double K = computeTotalKineticEnergy(particles);

        return U + K;
    }
}

// 2D Constructor
template<typename T>
CpuPhysicsBackend<2, T>::CpuPhysicsBackend(CpuBackendParameters& parameters)
    : parameters(parameters)
{
}

// 3D Constructor
template<typename T>
CpuPhysicsBackend<3, T>::CpuPhysicsBackend(CpuBackendParameters& parameters)
    : parameters(parameters)
{
}

// 2D step.
template<typename T>
void CpuPhysicsBackend<2, T>::step(
    ParticleStorage<2, T>& storage,
    float dt,
    SimulationBounds bounds
)
{

    auto* cpuStorage =
        dynamic_cast<CpuParticleStorage<2, T>*>(&storage);

    if (!cpuStorage)
        throw std::runtime_error(
            "CudaPhysicsBackend requires CudaParticleStorage"
        );

    step2D(*cpuStorage, dt, bounds);
}

template<typename T>
void CpuPhysicsBackend<3, T>::step(
    ParticleStorage<3, T>& storage,
    float dt,
    SimulationBounds bounds
)
{
    auto* cpuStorage =
        dynamic_cast<CpuParticleStorage<3, T>*>(&storage);

    if (!cpuStorage)
        throw std::runtime_error(
            "CudaPhysicsBackend requires CudaParticleStorage"
        );

    step3D(*cpuStorage, dt, bounds);
}

template<typename T>
void CpuPhysicsBackend<2, T>::step2D(
    CpuParticleStorage<2, T>& storage,
    float dt,
    SimulationBounds bounds
)
{
    auto& particles = storage.getData();

    // auto t0 = std::chrono::steady_clock::now();
    quadtree = std::move(
        buildTree<T>(
            particles,
            bounds
        )
    );

    // auto t1 = std::chrono::steady_clock::now();

    // Predict all positions using old velocities/accelerations.
    positionVerletIntegration<2, T>(particles, dt);

    // Handle boundaries.
    for (auto& particle : particles)
    {
        handleBoundary2D(particle, bounds);
    }

    // auto t2 = std::chrono::steady_clock::now();
    T G = (T)parameters.G;
    T THETA = (T)parameters.THETA;
    
    // Finish the velocity Verlet update.
    for (size_t i = 0; i < particles.size(); ++i)
    {
        auto newAcceleration = computeAcceleration(i, particles, quadtree, G, THETA);
        particles[i].velocity +=
            (T)(0.5f * dt) *
            (particles[i].acceleration + newAcceleration);

        particles[i].acceleration = newAcceleration;
    }

    // auto t3 = std::chrono::steady_clock::now();
    // Rebuild the grid using the updated positions.
    rebuildSpatialHash(particles);

    // auto t4 = std::chrono::steady_clock::now();

    // Detect contacts.
    auto contacts = detectContacts(particles);

    // auto t5 = std::chrono::steady_clock::now();

    // Resolve contact impulses.
    solvePGS<2, T>(particles, contacts, parameters.pgsIterations, parameters.restitutionCoeff);

    // auto t6 = std::chrono::steady_clock::now();

    // Correct overlap
    correctPositions(
        particles,
        contacts
    );

    // auto t7 = std::chrono::steady_clock::now();

    for (auto& particle : particles)
    {
        handleBoundary2D(particle, bounds);
    }

    // auto t8 = std::chrono::steady_clock::now();

    // auto d1 = std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0);
    // auto d2 = std::chrono::duration_cast<std::chrono::microseconds>(t3 - t2);
    // auto d3 = std::chrono::duration_cast<std::chrono::microseconds>(t4 - t3);
    // auto d4 = std::chrono::duration_cast<std::chrono::microseconds>(t5 - t4);
    // auto d5 = std::chrono::duration_cast<std::chrono::microseconds>(t6 - t5);
    // auto d6 = std::chrono::duration_cast<std::chrono::microseconds>(t7 - t6);
    // auto d7 = std::chrono::duration_cast<std::chrono::microseconds>(t8 - t7);
    
    // std::cout << "Quadtree time : " << d1.count() << " microseconds" <<std::endl;
    // std::cout << "Acceleration time : " << d2.count() << " microseconds" <<std::endl;
    // std::cout << "Spatial hash time : " << d3.count() << " microseconds" <<std::endl;
    // std::cout << "Contacts time : " << d4.count() << " microseconds" <<std::endl;
    // std::cout << "PGS time : " << d5.count() << " microseconds" <<std::endl;
    // std::cout << "Position correction time : " << d6.count() << " microseconds" <<std::endl;
    // std::cout << "Boundaries time : " << d7.count() << " microseconds" <<std::endl;
}

template<typename T>
void CpuPhysicsBackend<3, T>::step3D(
    CpuParticleStorage<3, T>& storage,
    float dt,
    SimulationBounds bounds
)
{
    auto& particles = storage.getData();

    // Algorithm B
    for (std::size_t j = 0; j < particles.size(); ++j)
    {
        auto acc = computeAcceleration<3, T>(j, particles, parameters.G);
        auto& particle = particles[j];

        particle.velocity += acc * dt;
    }
}

template<typename T>
void CpuPhysicsBackend<2, T>::rebuildSpatialHash(
    std::vector<Particle<2, T>>& particles
)
{
    grid = buildGridHashing<2, T>(particles, parameters.gridSize);
}

template<typename T>
std::vector<Contact<2, T>> 
CpuPhysicsBackend<2, T>::detectContacts(
    std::vector<Particle<2, T>>& particles
)
{
    std::vector<Contact<2, T>> contacts;

    std::vector<std::size_t> neighbors;
    neighbors.reserve(64);

    for (std::size_t i = 0; i < particles.size(); ++i)
    {
        findNeighboringParticles<2, T>(
                i,
                particles[i], 
                grid, 
                parameters.gridSize,
                neighbors
        );
        
        for (std::size_t j : neighbors)
        {
            // Process each pair only once
            if (j <= i) continue;

            auto delta =
                particles[j].position - particles[i].position;

            T dist2 = dot(delta, delta);
            T minDist =
                particles[i].radius + particles[j].radius;

            if (dist2 >= minDist * minDist)
                continue;

            // Avoid undefined normal for coincident centers.
            if (dist2 <= T(epsilon))
                continue; // Handle degenerate contacts separately

            Contact<2, T> c;
            c.a = i;
            c.b = j;
            c.normal = delta / std::sqrt(dist2);

            contacts.push_back(c);
        }
    }
    return contacts;
}

template class CpuPhysicsBackend<2, float>;
template class CpuPhysicsBackend<2, double>;

template class CpuPhysicsBackend<3, float>;
template class CpuPhysicsBackend<3, double>;

// Objectives:

// void step(float dt)
// {
//     // 1. Predict all positions using old velocities/accelerations.
//     for (auto& p : particles)
//         predictPosition(p, dt);

//     // 2. Handle boundaries and rebuild spatial hash.
//     handleAllBoundaries();
//     rebuildSpatialHash();

//     // 3. Generate all unique overlapping/contact pairs.
//     auto contacts = detectContacts();

//     // 4. Solve coupled contact impulses.
//     initializeContactImpulses(contacts);
//     for (int iter = 0; iter < solverIterations; ++iter)
//         solveContactImpulses(contacts);

//     // 5. Correct remaining penetration.
//     correctPositions(contacts);

//     // 6. Apply boundary constraints after position correction.
//     handleAllBoundaries();

//     // 7. Compute new accelerations from consistent positions.
//     auto newAccelerations = computeAllAccelerations();

//     // 8. Finish the velocity Verlet update.
//     for (size_t i = 0; i < particles.size(); ++i)
//     {
//         particles[i].velocity +=
//             0.5f * dt *
//             (particles[i].acceleration + newAccelerations[i]);

//         particles[i].acceleration = newAccelerations[i];
//     }
// }

// SIMULATION_STEP:

//     build tree from current particle positions

//     compute total mass and center of mass for every node

//     parallel for each target particle:
//         acceleration = ACCELERATION_BH(target, root)

//     integrate velocities and positions



    // template<int D, typename T>
    // void resolveCollisions(
    //     std::vector<Particle<D, T>>& particles,
    //     float dt)
    // {
    //     float remainingTime = dt;
    //     int collisionEvents = 0;

    //     while (remainingTime > timeEpsilon &&
    //     collisionEvents < maxCollisionEvents)
    //     {
    //         float earliestTime = remainingTime;
    //         std::size_t collisionA = 0;
    //         std::size_t collisionB = 0;
    //         bool foundCollision = false;

    //         // Find the earliest collision across ALL pairs.
    //         for (std::size_t i = 0; i < particles.size(); ++i)
    //         {
    //             for (std::size_t j = i + 1; j < particles.size(); ++j)
    //             {
    //                 auto time = timeOfImpact(
    //                     particles[i],
    //                     particles[j],
    //                     remainingTime
    //                 );

    //                 if (time.has_value() && time.value() < earliestTime)
    //                 {
    //                     earliestTime = time.value();
    //                     collisionA = i;
    //                     collisionB = j;
    //                     foundCollision = true;
    //                 }
    //             }
    //         }

    //         // No collision in the remaining interval:
    //         // advance every particle to the end.
    //         if (!foundCollision)
    //         {
    //             for (auto& particle : particles)
    //             {
    //                 particle.position +=
    //                     particle.velocity * remainingTime;
    //             }

    //             break;
    //         }

    //         // Advance EVERY particle to the collision time.
    //         for (auto& particle : particles)
    //         {
    //             particle.position +=
    //                 particle.velocity * earliestTime;
    //         }

    //         remainingTime -= earliestTime;

    //         // Resolve the collision at the updated positions.
    //         applyCollisionImpulse(
    //             particles[collisionA],
    //             particles[collisionB]
    //         );
            
    //         ++collisionEvents;
    //     }
    // }