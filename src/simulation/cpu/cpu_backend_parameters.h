// cpu_backend_parameters.h

#pragma once

struct CpuBackendParameters
{
    float G = 50.0f;
    float THETA = 0.3f;
    float restitutionCoeff = 0.8f;
    float gridSize = 5.0;
    int pgsIterations = 8;
};
