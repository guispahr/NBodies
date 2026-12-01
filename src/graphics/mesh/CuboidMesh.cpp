#include "graphics/mesh/CuboidMesh.hpp"

#include <utility>
#include <glad/gl.h>
// #include <glm/gtc/constants.hpp>
#include <iostream>

Cuboid::Cuboid(
    std::vector<Vertex> vertices, 
    std::vector<unsigned int> indices
)
{
    this->vertices = vertices;
    this->indices = indices;

    indexCount_ = indices.size();

    // unsigned int VBO, VAO, EBO;
    glGenVertexArrays(1, &VAO);
    glGenBuffers(1, &VBO);
    glGenBuffers(1, &EBO);
    
    glBindVertexArray(VAO);

    glBindBuffer(GL_ARRAY_BUFFER, VBO);
    
    glBufferData(
        GL_ARRAY_BUFFER,
        vertices.size() * sizeof(Vertex),
        &vertices[0],
        GL_STATIC_DRAW
    );

    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, EBO);
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, indexCount_ * sizeof(unsigned int), 
                 &indices[0], GL_STATIC_DRAW);

    // vertex positions
    glEnableVertexAttribArray(0);	
    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, sizeof(Vertex), (void*)0);
    // vertex texture coords
    glEnableVertexAttribArray(1);	
    glVertexAttribPointer(1, 2, GL_FLOAT, GL_FALSE, sizeof(Vertex), (void*)offsetof(Vertex, TexCoords));

    glBindVertexArray(0);

    std::cout << "Created Grid mesh" << std::endl;
}

Cuboid::~Cuboid()
{
    std::cout << "Destroying Grid mesh" << std::endl;

    if (EBO != 0)
        glDeleteBuffers(1, &EBO);

    if (VBO != 0)
        glDeleteBuffers(1, &VBO);

    if (VAO != 0)
        glDeleteVertexArrays(1, &VAO);
}

Cuboid::Cuboid(Cuboid&& other) noexcept
    : VAO(std::exchange(other.VAO, 0)),
      VBO(std::exchange(other.VBO, 0)),
      EBO(std::exchange(other.EBO, 0)),
      vertices(std::move(other.vertices)),
      indices(std::move(other.indices)),
      indexCount_(std::exchange(other.indexCount_, 0))
{
}

Cuboid& Cuboid::operator=(Cuboid&& other) noexcept
{
    if (this == &other)
        return *this;

    // Release resources currently owned by this object
    if (EBO != 0)
        glDeleteBuffers(1, &EBO);

    if (VBO != 0)
        glDeleteBuffers(1, &VBO);

    if (VAO != 0)
        glDeleteVertexArrays(1, &VAO);

    // Transfer ownership
    VAO = std::exchange(other.VAO, 0);
    VBO = std::exchange(other.VBO, 0);
    EBO = std::exchange(other.EBO, 0);

    vertices = std::move(other.vertices);
    indices = std::move(other.indices);

    indexCount_ = std::exchange(other.indexCount_, 0);

    return *this;
}

std::vector<Vertex> Cuboid::getVertices() const
{
    return vertices;
}
std::vector<unsigned int> Cuboid::getIndices() const
{
    return indices;
}

void Cuboid::draw() const{

    glBindVertexArray(VAO);
    glDrawElements(
        GL_TRIANGLES,
        indexCount_,
        GL_UNSIGNED_INT,
        nullptr
    );
    glBindVertexArray(0);   // optional, but keeps state tidy while debugging
}

Cuboid createCuboidMesh(int x, int y, int z)
{
    float xFloat = static_cast<float>(x);
    float yFloat = static_cast<float>(y);
    float zFloat = static_cast<float>(z);

    float hx = xFloat / 2.0f;
    float hy = yFloat / 2.0f;
    float hz = zFloat / 2.0f;

    std::vector<Vertex> vertices = {
        // Front face (+Z)
        {{-hx,  hy,  hz}, {0.0f, 0.0f}}, // 0 (left top)
        {{ hx,  hy,  hz}, {1.0f, 0.0f}}, // 1 (right top)
        {{-hx, -hy,  hz}, {0.0f, 1.0f}}, // 2 (left bottom)
        {{ hx, -hy,  hz}, {1.0f, 1.0f}}, // 3 (right bottom)

        // Back face (-Z)
        {{ hx,  hy, -hz}, {0.0f, 0.0f}}, // 4 (right top)
        {{-hx,  hy, -hz}, {1.0f, 0.0f}}, // 5 (left top)
        {{ hx, -hy, -hz}, {0.0f, 1.0f}}, // 6 (right bottom)
        {{-hx, -hy, -hz}, {1.0f, 1.0f}}, // 7 (left bottom)
    };

    std::vector<unsigned int> indices = {
        // Front
        0, 1, 3,
        3, 2, 0,

        // Back
        4, 5, 6,
        6, 5, 7,

        // Top
        5, 4, 1,
        1, 0, 5,

        // Bottom
        2, 3, 7,
        7, 3, 6,

        // Left
        5, 0, 7,
        7, 0, 2,

        // Right
        1, 4, 3,
        3, 4, 6
    };

    return Cuboid(vertices, indices);
}