#ifndef CUBOID_MESH_HPP
#define CUBOID_MESH_HPP

#include "vertex.h"

#include <vector>
#include <string>

class Cuboid
{
public:
    Cuboid(
        std::vector<Vertex> vertices, 
        std::vector<unsigned int> indices 
    );
    ~Cuboid();

    Cuboid(const Cuboid&) = delete; //doesn't allow copies
    Cuboid& operator=(const Cuboid&) = delete; // copy assignment operator deleted (avoids a = b when both objects exist)

    Cuboid(Cuboid&& other) noexcept;
    Cuboid& operator=(Cuboid&& other) noexcept;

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

Cuboid createCuboidMesh(int x, int y, int z);

#endif