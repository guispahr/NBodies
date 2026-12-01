#pragma once


#include "simulation/Particle.h"
#include "simulation/Vec.h"
#include "simulation/spatial/cpu/SpatialHashing.h"
#include "simulation/SimulationParameters.h"

#include <cstddef>
#include <vector>
#include <array>
#include <memory>

// struct SimulationBounds
// {
//     // int min[3] = {};
//     // int max[3] = {};
//     int x = 0;
//     int y = 0;
//     int z = 0;
// };

enum EQuadrant
{
    NW = 0,
    NE = 1,
    SW = 2,
    SE = 3
    // NONE
};

template<typename T>
struct Bounds {
    Vec<2, T> min;
    Vec<2, T> max;

    bool contains(const Vec<2, T>& p) const {
        return p[0] >= min[0] && p[0] < max[0] &&
               p[1] >= min[1] && p[1] < max[1];
    }
};

template<typename T>
struct QuadTreeNode {
    Bounds<T> bounds;

    std::vector<std::size_t> particleIndices;

    std::array<std::unique_ptr<QuadTreeNode>, 4> children{};

    T totalMass{};
    Vec<2, T> centerOfMass{};

    bool isLeaf() const {
        return children[0] == nullptr;
    }

    void subdivide();
    EQuadrant quadrantFor(const Vec<2, T>& p) const;
    void insert(
        const std::vector<Particle<2, T>>& particles,
        std::size_t particleIndex,
        int depth
    );

    void computeMassDistribution(
        const std::vector<Particle<2, T>>& particles
    );

    
};

// void insert(QuadTreeNode& node,
//     const std::vector<Particle>& particles,
//     std::size_t particleIndex,
//     int depth
// );
// template<typename T>
// struct Quadtree
// {
//     SimulationBounds bounds;
//     std::array<std::unique_ptr<QuadTreeNode>, 4> children;
// };

template<typename T>
QuadTreeNode<T> buildTree(
    std::vector<Particle<2, T>>& particles,
    SimulationBounds simBounds
);