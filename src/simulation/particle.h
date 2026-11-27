#ifndef PARTICLE_H
#define PARTICLE_H

#include "vec.h"

template<int D, typename T>
struct Particle {
    Vec<D, T> position{};
    Vec<D, T> velocity{};
    Vec<D, T> acceleration{};

    // float mass = 1.0f;
    // float radius = 1.0f;

    T mass = T(1);
    T radius = T(1);
};

template struct Particle<2, float>;
template struct Particle<2, double>;

template struct Particle<3, float>;
template struct Particle<3, double>;
// using Particle2f = Particle<2, float>;
// using Particle2d = Particle<2, double>;
// using Particle3f = Particle<3, float>;
// using Particle3d = Particle<3, double>;

#endif
