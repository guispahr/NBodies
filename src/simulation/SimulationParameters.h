// simulation_parameters.h

#pragma once

struct SimulationBounds
{
    // int min[3] = {};
    // int max[3] = {};
    int x = 0;
    int y = 0;
    int z = 0;
};

enum Dimensions
{
    D2,
    D3
};

enum Precision
{
    Float,
    Double
};

enum class ComputeType {
    CPU,
    CUDA
};

struct SimulationParameters
{
    int count = 500;
    float timeStep = 0.0005f;
    float maxFPS = 30.0f;
    SimulationBounds bounds = {800, 600, 300};
    Dimensions dimension = Dimensions::D2;
    Precision precision = Precision::Float;
    ComputeType computeType = ComputeType::CUDA;
};
