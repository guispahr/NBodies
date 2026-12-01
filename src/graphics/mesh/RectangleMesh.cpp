#include "graphics/mesh/RectangleMesh.hpp"

#include <utility>
#include <glad/gl.h>

// #include <glm/gtc/constants.hpp>
#include <iostream>

RectangleMesh::RectangleMesh(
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

RectangleMesh::~RectangleMesh()
{
    std::cout << "Destroying Grid mesh" << std::endl;

    if (EBO != 0)
        glDeleteBuffers(1, &EBO);

    if (VBO != 0)
        glDeleteBuffers(1, &VBO);

    if (VAO != 0)
        glDeleteVertexArrays(1, &VAO);
}

RectangleMesh::RectangleMesh(RectangleMesh&& other) noexcept
    : VAO(std::exchange(other.VAO, 0)),
      VBO(std::exchange(other.VBO, 0)),
      EBO(std::exchange(other.EBO, 0)),
      vertices(std::move(other.vertices)),
      indices(std::move(other.indices)),
      indexCount_(std::exchange(other.indexCount_, 0))
{
}

RectangleMesh& RectangleMesh::operator=(RectangleMesh&& other) noexcept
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

std::vector<Vertex> RectangleMesh::getVertices() const
{
    return vertices;
}
std::vector<unsigned int> RectangleMesh::getIndices() const
{
    return indices;
}

void RectangleMesh::draw() const{

    glBindVertexArray(VAO);
    glDrawElements(
        GL_TRIANGLES,
        indexCount_,
        GL_UNSIGNED_INT,
        nullptr
    );
    glBindVertexArray(0);   // optional, but keeps state tidy while debugging
}

RectangleMesh createRectangleMesh(int width, int height)
{
    float widthFloat = static_cast<float>(width);
    float heightFloat = static_cast<float>(height);

    std::vector<Vertex> vertices = {
        {{-widthFloat / 2,  heightFloat / 2, 0.0f}, {0.0f, 0.0f}},
        {{ widthFloat / 2,  heightFloat / 2, 0.0f}, {1.0f, 0.0f}},
        {{-widthFloat / 2, -heightFloat / 2, 0.0f}, {0.0f, 1.0f}},
        {{ widthFloat / 2, -heightFloat / 2, 0.0f}, {1.0f, 1.0f}}
    };

    std::vector<unsigned int> indices = {
        0, 1, 2,
        2, 3, 1,
    };

    return RectangleMesh(vertices, indices);
}