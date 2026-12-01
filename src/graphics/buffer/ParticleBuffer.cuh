#pragma once

// #include "particle.h"
#include "renderer/RenderParticle.h"

#include <vector>
#include <glad/gl.h>
#include <cuda_gl_interop.h>

class ParticleBuffer
{
public:
    ParticleBuffer();
    ~ParticleBuffer();

    // OpenGL resources must not be copied.
    ParticleBuffer(const ParticleBuffer&) = delete;
    ParticleBuffer& operator=(const ParticleBuffer&) = delete;

    // Upload the current particle positions to the GPU.
    void uploadCPU(const std::vector<RenderParticle>& particles);

    // Ensure the VBO has enough capacity and register it with CUDA
    void prepareGPU(std::size_t particleCount);

    // Map the VBO and return its device pointer
    RenderParticle* mapCUDA();

    // Release the mapped resource so OpenGL can use it
    void unmapCUDA();

    // Draw all particles as OpenGL points.
    void draw() const;

private:
    GLuint VAO = 0;
    GLuint VBO = 0;

    cudaGraphicsResource* cudaResource = nullptr;

    GLsizei particleCount = 0;
    std::size_t bufferCapacity = 0;

};