#pragma once

#include <simulation/Particle.h>

#include <array>
#include <vector>
#include <unordered_map>
#include <cstdint>
#include <cstddef>

template<int D>
struct CellHash
{
    std::size_t operator()(
        const std::array<std::int64_t, D>& cell
    ) const;
};

template<int D>
using Grid = std::unordered_map<
    std::array<std::int64_t, D>,
    std::vector<std::size_t>,
    CellHash<D>
>;

template<int D, typename T>
std::array<std::int64_t, D> cellCoordinate(
    const Vec<D, T>& position,
    double h
);

template<int D, typename T>
Grid<D> buildGridHashing(
    const std::vector<Particle<D, T>>& particles,
    double h
);

template<int D, typename T>
std::vector<std::size_t> findNeighboringParticles(
    std::size_t indx,
    const Particle<D, T>& particle,
    const Grid<D>& grid,
    double h
);

template<int D, typename T>
void findNeighboringParticles(
    std::size_t indx,
    const Particle<D, T>& particle,
    const Grid<D>& grid,
    double h,
    std::vector<std::size_t>& neighborBuffer
);