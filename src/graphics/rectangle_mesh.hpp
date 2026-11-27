#ifndef RECTANGLE_MESH_HPP
#define RECTANGLE_MESH_HPP

#include "vertex.h"

#include <vector>
#include <string>

// #include <glad/gl.h>
// #include <glm/glm.hpp>

// struct Vertex {
//     glm::vec3 Position;
//     glm::vec2 TexCoords;
// };

class RectangleMesh
{
public:
    RectangleMesh(
        std::vector<Vertex> vertices, 
        std::vector<unsigned int> indices 
    );
    ~RectangleMesh();

    RectangleMesh(const RectangleMesh&) = delete; //doesn't allow copies
    RectangleMesh& operator=(const RectangleMesh&) = delete; // copy assignment operator deleted (avoids a = b when both objects exist)

    RectangleMesh(RectangleMesh&& other) noexcept;
    RectangleMesh& operator=(RectangleMesh&& other) noexcept;

    // GridMesh(GridMesh&& other) noexcept;
    // GridMesh& operator=(GridMesh&& other) noexcept;
    std::vector<Vertex> getVertices() const;
    std::vector<unsigned int> getIndices() const;

    void draw() const;

private:
    unsigned int VAO;
    unsigned int VBO;
    unsigned int EBO;

    std::vector<Vertex> vertices;
    std::vector<unsigned int> indices;
    unsigned int indexCount_;
};

RectangleMesh createRectangleMesh(int width, int height);

#endif