// cuda_backend_parameters.h

#pragma once

struct UniformGridParameters
{
    float a = 1.0f;
};

struct JacobiSolverParameters
{
    float restitution = 1.0f;
    int numIter = 20;
    
};


struct CudaBackendParameters
{
    float G = 50.0f;
    float cellSize = 5.0f;
    bool debugEnergy = false;

    UniformGridParameters uniformGridParameters;
    JacobiSolverParameters jacobiParameters;
};
