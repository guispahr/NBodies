#pragma once

#include "simulation/Vec.h"

template<int D, typename T>
struct Particle {
    Vec<D, T> position{};
    Vec<D, T> velocity{};
    Vec<D, T> acceleration{};

    T mass = T(1);
    T radius = T(1);
};

template struct Particle<2, float>;
template struct Particle<2, double>;

template struct Particle<3, float>;
template struct Particle<3, double>;

