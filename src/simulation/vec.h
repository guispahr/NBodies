#pragma once

#include <cmath>
#include <type_traits>

#ifdef __CUDACC__
    #include <cuda_runtime.h>
    #define HD __host__ __device__
#else
    #define HD
#endif

template<int D, typename T>
struct Vec {
    T array[D] = {};

    HD inline Vec() = default;

    HD inline Vec(T val) {
        for (int i = 0; i < D; ++i) {
            array[i] = val;
        }
    }

    HD Vec(T x, T y) {
        static_assert(D >= 2);
        array[0] = x;
        array[1] = y;
    }

    HD Vec(T x, T y, T z) {
        static_assert(D >= 3);
        array[0] = x;
        array[1] = y;
        array[2] = z;
    }

    HD inline Vec operator+(const Vec& other) const {
        Vec result;
        for (int i = 0; i < D; ++i) {
            result.array[i] = array[i] + other.array[i];
        }
        return result;
    }

    HD inline Vec operator-(const Vec& other) const {
        Vec result;
        for (int i = 0; i < D; ++i) {
            result.array[i] = array[i] - other.array[i];
        }
        return result;
    }

    HD inline Vec operator*(T s) const {
        Vec result;
        for (int i = 0; i < D; ++i) {
            result.array[i] = s*array[i];
        }
        return result;
    }

    HD inline Vec operator/(T s) const {
        Vec result;
        for (int i = 0; i < D; ++i) {
            result.array[i] = array[i]/s;
        }
        return result;
    }

    HD inline Vec& operator+=(const Vec& other) {
        for (int i = 0; i < D; ++i) {
            array[i] += other.array[i];
        }
        return *this;
    }

    HD inline Vec& operator-=(const Vec& other) {
        for (int i = 0; i < D; ++i) {
            array[i] -= other.array[i];
        }
        return *this;
    }

    HD T& operator[](int i) {
        return array[i];
    }

    HD const T& operator[](int i) const {
        return array[i];
}
    
};

template<int D, typename T>
HD inline Vec<D, T> operator*(T s, const Vec<D, T>& v) {
    return v * s;
}

// template<int D, typename T, typename S>
// HD inline Vec<D, T> operator*(S s, const Vec<D, T>& v) {
//     return v * static_cast<T>(s);
// }

template<int D, typename T>
HD inline T dot(const Vec<D, T>& a,
                const Vec<D, T>& b) 
{
    T result = 0;
    for (int i = 0; i < D; ++i) {
        result += a.array[i] * b.array[i];
    }
    return result;
}

template<int D, typename T>
HD inline T lengthSquared(const Vec<D, T>& a) 
{
    return dot(a, a);
}

template<int D, typename T>
HD inline T lengthSquared(const Vec<D, T>& a, T eps) 
{
    return dot(a, a) + eps*eps;
}

template<int D, typename T,
         typename = std::enable_if_t<std::is_floating_point_v<T>>>
HD inline T length(const Vec<D, T>& a) {
    return sqrt(lengthSquared(a));
}

template<int D, typename T,
         typename = std::enable_if_t<std::is_floating_point_v<T>>>
HD inline T length(const Vec<D, T>& a, T eps) {
    return sqrt(lengthSquared(a, eps));
}

template<int D, typename T,
         typename = std::enable_if_t<std::is_floating_point_v<T>>>
HD inline Vec<D, T> normalize(const Vec<D, T>& a) {
    T len = length(a);
    if (len == T(0))
        return {};
    return a * (T(1) / len);
}

using Vec2f = Vec<2, float>;
using Vec3f = Vec<3, float>;

using Vec2d = Vec<2, double>;
using Vec3d = Vec<3, double>;

#undef HD