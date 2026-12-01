#pragma once

#include "simulation/spatial/cpu/SpatialHashing.h"
#include "simulation/Vec.h"

#include <cmath>
#include <functional>

// CellHash definition
template<int D>
std::size_t CellHash<D>::operator()(
    const std::array<std::int64_t, D>& cell
) const
{
    std::size_t hash = 0;

    for (int d = 0; d < D; ++d) {
        hash ^= std::hash<std::int64_t>{}(cell[d])
              + 0x9e3779b9
              + (hash << 6)
              + (hash >> 2);
    }

    return hash;
}

template<int D, typename T>
std::array<std::int64_t, D> cellCoordinate(
    const Vec<D, T>& position,
    double h
)
{
    std::array<std::int64_t, D> cell{};

    for (int d = 0; d < D; ++d) {
        cell[d] = static_cast<std::int64_t>(
            std::floor(position[d] / h)
        );
    }

    return cell;
}

template<int D, typename T>
Grid<D> buildGridHashing(
    const std::vector<Particle<D, T>>& particles,
    double h
)
{
    Grid<D> grid;

    for (std::size_t i = 0; i < particles.size(); ++i) {
        auto cell = cellCoordinate<D, T>(
            particles[i].position, h
        );

        grid[cell].push_back(i);
    }

    return grid;
}

// findNeighboringParticles definition
template<int D, typename T>
std::vector<std::size_t> findNeighboringParticles(
    std::size_t indx,
    const Particle<D, T>& particle,
    const Grid<D>& grid,
    double h
)
{
    auto center = cellCoordinate<D>(
        particle.position, h
    );

    std::vector<std::size_t> neighbors;

    std::size_t numNeighbors = 1;
    for (int d = 0; d < D; ++d) {
        numNeighbors *= 3;
    }

    for (std::size_t n = 0; n < numNeighbors; ++n) {
        auto cell = center;
        std::size_t code = n;

        for (int d = 0; d < D; ++d) {
            int offset = static_cast<int>(code % 3) - 1;
            code /= 3;
            cell[d] += offset;
        }

        auto it = grid.find(cell);

        if (it != grid.end()) {
            for (std::size_t j : it->second) {
                if (j != indx) {
                    neighbors.push_back(j);
                }
            }
        }
    }

    return neighbors;
}

template<int D, typename T>
void findNeighboringParticles(
    std::size_t indx,
    const Particle<D, T>& particle,
    const Grid<D>& grid,
    double h,
    std::vector<std::size_t>& neighborBuffer
)
{
    neighborBuffer.clear();

    auto center = cellCoordinate<D>(
        particle.position, h
    );


    std::size_t numNeighbors = 1;
    for (int d = 0; d < D; ++d) {
        numNeighbors *= 3;
    }

    for (std::size_t n = 0; n < numNeighbors; ++n) {
        auto cell = center;
        std::size_t code = n;

        for (int d = 0; d < D; ++d) {
            int offset = static_cast<int>(code % 3) - 1;
            code /= 3;
            cell[d] += offset;
        }

        auto it = grid.find(cell);

        if (it != grid.end()) {
            for (std::size_t j : it->second) {
                if (j != indx) {
                    neighborBuffer.push_back(j);
                }
            }
        }
    }
}


// CellHash
template struct CellHash<2>;
template struct CellHash<3>;

// cellCoordinate
template std::array<std::int64_t, 2>
cellCoordinate<2, float>(const Vec<2, float>&, double);

template std::array<std::int64_t, 2>
cellCoordinate<2, double>(const Vec<2, double>&, double);

// template std::array<std::int64_t, 3>
// cellCoordinate<3, float>(const Vec<3, float>&, double);

// template std::array<std::int64_t, 3>
// cellCoordinate<3, double>(const Vec<3, double>&, double);

// buildGridHashing
template Grid<2>
buildGridHashing<2, float>(
    const std::vector<Particle<2, float>>&, double
);

template Grid<2>
buildGridHashing<2, double>(
    const std::vector<Particle<2, double>>&, double
);

// template Grid<3>
// buildGridHashing<3, float>(
//     const std::vector<Particle>&, double
// );

// template Grid<3>
// buildGridHashing<3, double>(
//     const std::vector<Particle>&, double
// );

// findNeighboringParticles
template std::vector<std::size_t>
findNeighboringParticles<2, float>(
    std::size_t, const Particle<2, float>&, const Grid<2>&, double
);

template std::vector<std::size_t>
findNeighboringParticles<2, double>(
    std::size_t, const Particle<2, double>&, const Grid<2>&, double
);

template void 
findNeighboringParticles(
    std::size_t indx,
    const Particle<2, float>& particle,
    const Grid<2>& grid,
    double h,
    std::vector<std::size_t>& neighborBuffer
);

template void 
findNeighboringParticles(
    std::size_t indx,
    const Particle<2, double>& particle,
    const Grid<2>& grid,
    double h,
    std::vector<std::size_t>& neighborBuffer
);

// template std::vector<std::size_t>
// findNeighboringParticles<3>(
//     std::size_t, const Particle&, const Grid<3>&, double
// );

// #include <functional>

// namespace {

//     // Convert particle's position into a grid cell
//     // template<int D, typename T>
//     // std::array<std::int64_t, D> cellCoordinate(
//     //     const Vec<D, T>& position, 
//     //     double h
//     // ) 
//     // {
//     //     std::array<std::int64_t, D> cell{};

//     //     for (int d = 0; d < D; ++d)
//     //         cell[d] = static_cast<std::int64_t>(
//     //             std::floor(position[d] / h)
//     //         );

//     //     return cell;
//     // }

//     //OLD CODE
//     // Convert the cell coordinates into a hash
//     template<int D>
//     std::size_t hashCoordinate(
//         const std::array<std::int64_t, D>& cell
//     )
//     {
//         std::size_t hash = 0;
//         for (int d = 0; d < D; ++d) {
//             std::size_t h = std::hash<std::int64_t>{}(cell[d]);

//             hash ^= h + 0x9e3779b9 + (hash << 6) + (hash >> 2);
//         }

//         return hash;
//     }

// }


// // // Group particles by hash value
// // template<int D, typename T>
// // std::unordered_map<std::size_t, std::vector<std::size_t>> 
// // buildGridHashing(
// //     const std::vector<Particle>& particles,
// //     double h
// // )
// // {
// //     std::unordered_map<std::size_t, std::vector<std::size_t>> grid;

// //     for (std::size_t i = 0; i < particles.size(); ++i) {
// //         auto cell = cellCoordinate(particles[i].position, h);
// //         auto hash = hashCoordinate(cell);

// //         grid[hash].push_back(i);
// //     }
    
// //     return grid;
// // }

// // template<int D, typename T>
// // Grid<D> buildGridHashing(
// //     const std::vector<Particle>& particles,
// //     double h
// // )
// // {
// //     Grid<D> grid;

// //     for (std::size_t i = 0; i < particles.size(); ++i) {
// //         auto cell = cellCoordinate<D, T>(
// //             particles[i].position, h
// //         );

// //         grid[cell].push_back(i);
// //     }

// //     return grid;
// // }

// // template<int D>
// // std::vector<std::size_t> findNeighboringParticles(
// //     std::size_t indx,
// //     const Particle& particle,
// //     const Grid<D>& grid,
// //     double h
// // )
// // {
// //     auto center = cellCoordinate<D>(
// //         particle.position, h
// //     );

// //     std::vector<std::size_t> neighbors;

// //     std::size_t numNeighbors = 1;
// //     for (int d = 0; d < D; ++d)
// //         numNeighbors *= 3;

// //     for (std::size_t n = 0; n < numNeighbors; ++n) {
// //         auto cell = center;
// //         std::size_t code = n;

// //         // Decode each base-3 digit into an offset {-1, 0, 1}
// //         for (int d = 0; d < D; ++d) {
// //             int offset = static_cast<int>(code % 3) - 1;
// //             code /= 3;

// //             cell[d] += offset;
// //         }

// //         auto it = grid.find(cell);

// //         if (it != grid.end()) {
// //             for (std::size_t j : it->second) 
// //             {
// //                 if (j != i) {
// //                     neighbors.push_back(j);
// //                 }
// //             }
// //         }
// //     }

// //     return neighbors;
// // }

// // template<int D>
// // std::size_t hashCoordinate(
// //     const std::array<std::int64_t, D>& cell
// // ) {
// //     std::size_t hash = 0;

// //     constexpr std::size_t primes[] = {
// //         73856093, 19349663, 83492791
// //     };

// //     for (int d = 0; d < D; ++d)
// //         hash ^= static_cast<std::size_t>(cell[d]) * primes[d];

// //     return hash;
// // }

