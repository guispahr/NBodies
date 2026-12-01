#pragma once

#include "simulation/Vec.h"
#include <cstddef>


template<int D, typename T>
struct CudaContact
{
    std::size_t a;
    std::size_t b;

    Vec<D, T> normal;

    T accumulatedImpulse = T(0);
    T deltaImpulse = T(0);
    T targetNormalVelocity = T(0);
};