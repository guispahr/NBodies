#include "graphics/buffer/ParticleBuffer.cuh"

#include <iostream>
#include <cstddef>

ParticleBuffer::ParticleBuffer()
{
    glGenVertexArrays(1, &VAO);
    glGenBuffers(1, &VBO);

    glBindVertexArray(VAO);
    glBindBuffer(GL_ARRAY_BUFFER, VBO);

    // Each particle stores position, velocity and mass.
    // We only need the position and radius for rendering.
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(
        0,
        3,
        GL_FLOAT,
        GL_FALSE,
        sizeof(RenderParticle),
        reinterpret_cast<void*>(offsetof(RenderParticle, x))
    );

    glEnableVertexAttribArray(1);	
    glVertexAttribPointer(
        1, 
        1, 
        GL_FLOAT, 
        GL_FALSE, 
        sizeof(RenderParticle), 
        reinterpret_cast<void*>(offsetof(RenderParticle, radius))
    );

    glBindVertexArray(0);
    glBindBuffer(GL_ARRAY_BUFFER, 0);

}

ParticleBuffer::~ParticleBuffer()
{
    if (cudaResource)
    {
        cudaGraphicsUnregisterResource(cudaResource);
        cudaResource = nullptr;
    }
    
    if (VBO != 0) glDeleteBuffers(1, &VBO);

    if (VAO != 0) glDeleteVertexArrays(1, &VAO);

}

void ParticleBuffer::uploadCPU(
const std::vector<RenderParticle>& renderParticles)
{
    particleCount = static_cast<GLsizei>(renderParticles.size());

    const std::size_t requiredBytes =
        renderParticles.size() * sizeof(RenderParticle);

    glBindBuffer(GL_ARRAY_BUFFER, VBO);

    // Reallocate only when the current capacity is insufficient.
    if (requiredBytes > bufferCapacity)
    {
        bufferCapacity = requiredBytes;

        glBufferData(
            GL_ARRAY_BUFFER,
            static_cast<GLsizeiptr>(bufferCapacity),
            nullptr,
            GL_DYNAMIC_DRAW
        );
    }

    if (requiredBytes > 0)
    {
        glBufferSubData(
            GL_ARRAY_BUFFER,
            0,
            static_cast<GLsizeiptr>(requiredBytes),
            renderParticles.data()
        );
    }

    glBindBuffer(GL_ARRAY_BUFFER, 0);
}


void ParticleBuffer::prepareGPU(std::size_t count)
{
    particleCount = static_cast<GLsizei>(count);

    if (count == 0)
        return;

    const std::size_t requiredBytes =
        count * sizeof(RenderParticle);

    // 1. Resize if necessary.
    if (requiredBytes > bufferCapacity)
    {
        // Unregister before reallocating.
        if (cudaResource)
        {
            cudaGraphicsUnregisterResource(cudaResource);
            cudaResource = nullptr;
        }

        bufferCapacity = requiredBytes;

        glBindBuffer(GL_ARRAY_BUFFER, VBO);

        glBufferData(
            GL_ARRAY_BUFFER,
            static_cast<GLsizeiptr>(bufferCapacity),
            nullptr,
            GL_DYNAMIC_DRAW
        );

        glBindBuffer(GL_ARRAY_BUFFER, 0);
    }

    // 2. Register if not already registered.
    if (!cudaResource)
    {
        cudaGraphicsGLRegisterBuffer(
            &cudaResource,
            VBO,
            cudaGraphicsRegisterFlagsWriteDiscard
        );
    }
}

// Map the VBO and return its device pointer
RenderParticle* ParticleBuffer::mapCUDA()
{
    cudaGraphicsMapResources(1, &cudaResource);

    RenderParticle* deviceOutput = nullptr;

    std::size_t size = 0;

    cudaGraphicsResourceGetMappedPointer(
        reinterpret_cast<void**>(&deviceOutput),
        &size,
        cudaResource
    );

    return deviceOutput;
}

// Release the mapped resource so OpenGL can use it
void ParticleBuffer::unmapCUDA()
{
    cudaGraphicsUnmapResources(1, &cudaResource);
}

void ParticleBuffer::draw() const
{   
    if (particleCount == 0) return;

    glEnable(GL_PROGRAM_POINT_SIZE);

    glBindVertexArray(VAO);

    glDrawArrays(
        GL_POINTS,
        0,
        particleCount
    );

    glBindVertexArray(0);

}
