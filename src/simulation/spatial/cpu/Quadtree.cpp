#include "simulation/spatial/cpu/Quadtree.h"

#include <algorithm>

namespace {

    constexpr std::size_t CAPACITY = 8;
    constexpr int MAX_DEPTH = 10;
}

template<typename T>
QuadTreeNode<T> buildTree(
    std::vector<Particle<2, T>>& particles,
    SimulationBounds simBounds
)
{
    std::vector<std::size_t> indices(particles.size());
    std::size_t n = 0;
    std::generate(std::begin(indices), std::end(indices), [&]{ return n++; });

    QuadTreeNode<T> rootNode = 
    {
        .bounds = {
            .min = {(T)0.0, (T)0.0}, 
            .max = {(T)simBounds.x, (T)simBounds.y}
        },
        .particleIndices = std::move(indices)//std::vector<std::size_t>
    };

    // rootNode.defineChildrenBounds();

    for (std::size_t i = 0; i < particles.size(); ++i)
    {
        rootNode.insert(particles, i, 0);
    }

    rootNode.computeMassDistribution(particles);

    // 1. For each particle, determine which quadrant contains its position. Add its index to that child or to the current leaf.

    // 2. When a leaf exceeds its capacity, create four children and redistribute its existing particles among them. 
    //    Stop at the maximum depth.

    // 2. Given a position and a radius, skip every node whose bounds do not intersect the search area. Visit only the 
    //    relevant nodes and check the actual particle distances.

    return rootNode;
}

template<typename T>
void QuadTreeNode<T>::subdivide() 
{
    const auto min = bounds.min;
    const auto max = bounds.max;

    const auto mid = (min + max) / T(2);

    children[NW] = std::make_unique<QuadTreeNode<T>>();
    children[NE] = std::make_unique<QuadTreeNode<T>>();
    children[SW] = std::make_unique<QuadTreeNode<T>>();
    children[SE] = std::make_unique<QuadTreeNode<T>>();

    children[NW]->bounds = { min, mid };

    children[NE]->bounds = {
        .min = {mid[0], min[1]},
        .max = {max[0], mid[1]}
    };

    children[SW]->bounds = {
        .min = {min[0], mid[1]},
        .max = {mid[0], max[1]}
    };

    children[SE]->bounds = {
        .min = mid,
        .max = max
    };
}

template<typename T>
EQuadrant QuadTreeNode<T>::quadrantFor(const Vec<2, T>& p) const {
    const auto mid = (bounds.min + bounds.max) / T(2);

    const bool east = p[0] >= mid[0];
    const bool south = p[1] >= mid[1];

    if (!south && !east) return NW;
    if (!south &&  east) return NE;
    if ( south && !east) return SW;
    return SE;
}

template<typename T>
void QuadTreeNode<T>::insert(
    const std::vector<Particle<2, T>>& particles,
    std::size_t particleIndex,
    int depth
)
{
    const Particle<2, T>& p = particles[particleIndex];

    if (!bounds.contains(p.position)) return;
    
    if(isLeaf() && 
        (particleIndices.size() < CAPACITY ||
         depth >= MAX_DEPTH))
    {
        particleIndices.push_back(particleIndex);
        return;
    }

    if (isLeaf()) {
        subdivide();

        // Redistribute particles previously stored in this leaf.
        auto existing = std::move(particleIndices);

        for (std::size_t index : existing) {
            int child = quadrantFor(particles[index].position);
            children[child]->insert(particles, index, depth + 1);
        }
    }
}

template<typename T>
void QuadTreeNode<T>::computeMassDistribution(
    const std::vector<Particle<2, T>>& particles)
{
    totalMass = T{};
    centerOfMass = Vec<2, T>{};

    if (isLeaf()) {
        for (std::size_t i : particleIndices) {
            const auto& p = particles[i];

            totalMass += p.mass;
            centerOfMass += p.position * p.mass;
        }
    } else {
        for (const auto& child : children) {
            if (!child)
                continue;

            child->computeMassDistribution(particles);

            totalMass += child->totalMass;
            centerOfMass +=
                child->centerOfMass * child->totalMass;
        }
    }

    if (totalMass > T{}) {
        centerOfMass = centerOfMass / totalMass;
    }
}

template struct QuadTreeNode<float>;
template struct QuadTreeNode<double>;

template QuadTreeNode<float> buildTree(
    std::vector<Particle<2, float>>& particles,
    SimulationBounds simBounds
);

template QuadTreeNode<double> buildTree(
    std::vector<Particle<2, double>>& particles,
    SimulationBounds simBounds
);
