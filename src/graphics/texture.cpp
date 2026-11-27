#include "texture.hpp"
// #include <stb/stb_image.h>

#include <iostream>

Texture::Texture()
{
    glGenTextures(1, &id);
}

Texture::Texture(
    int width,
    int height,
    GLint internalFormat,
    GLenum format,
    GLenum type
)
{
    glGenTextures(1, &id);

    glBindTexture(GL_TEXTURE_2D, id);

    glTexParameteri(
        GL_TEXTURE_2D,
        GL_TEXTURE_MIN_FILTER,
        GL_NEAREST
    );

    glTexParameteri(
        GL_TEXTURE_2D,
        GL_TEXTURE_MAG_FILTER,
        GL_NEAREST
    );

    glTexParameteri(
        GL_TEXTURE_2D,
        GL_TEXTURE_WRAP_S,
        GL_CLAMP_TO_EDGE
    );

    glTexParameteri(
        GL_TEXTURE_2D,
        GL_TEXTURE_WRAP_T,
        GL_CLAMP_TO_EDGE
    );

    glTexImage2D(
        GL_TEXTURE_2D,
        0,
        internalFormat,
        width,
        height,
        0,
        format,
        type,
        nullptr
    );

    glBindTexture(GL_TEXTURE_2D, 0);
}


Texture::~Texture()
{
    glDeleteTextures(1, &id);
    std::cout << "Destroying Textures" << std::endl;
}

Texture::Texture(Texture&& other) noexcept
    : id(other.id),
      width(other.width),
      height(other.height),
      internalFormat(other.internalFormat)
{
    other.id = 0;
    other.width = 0;
    other.height = 0;
}

Texture& Texture::operator=(Texture&& other) noexcept
{
    if (this == &other)
        return *this;

    if (id != 0)
    {
        glDeleteTextures(1, &id);
    }

    id = other.id;
    width = other.width;
    height = other.height;
    internalFormat = other.internalFormat;

    other.id = 0;
    other.width = 0;
    other.height = 0;

    return *this;
}

GLuint Texture::getId() const
{
    return id;
}

void Texture::bind(unsigned int unit) const
{
    glActiveTexture(GL_TEXTURE0 + unit);
    glBindTexture(GL_TEXTURE_2D, id);
}

void Texture::allocate(
    int width,
    int height,
    GLenum internalFormat,
    GLenum format,
    GLenum type
)
{
    this->width = width;
    this->height = height;
    this->internalFormat = internalFormat;

    glBindTexture(GL_TEXTURE_2D, id);

    glTexImage2D(
        GL_TEXTURE_2D,
        0,
        static_cast<GLint>(internalFormat),
        width,
        height,
        0,
        format,
        type,
        nullptr
    );

    glTexParameteri(
        GL_TEXTURE_2D,
        GL_TEXTURE_MIN_FILTER,
        GL_NEAREST
    );

    glTexParameteri(
        GL_TEXTURE_2D,
        GL_TEXTURE_MAG_FILTER,
        GL_NEAREST
    );

    glTexParameteri(
        GL_TEXTURE_2D,
        GL_TEXTURE_WRAP_S,
        GL_CLAMP_TO_EDGE
    );

    glTexParameteri(
        GL_TEXTURE_2D,
        GL_TEXTURE_WRAP_T,
        GL_CLAMP_TO_EDGE
    );
}

void Texture::upload(
    const void* data,
    GLenum format,
    GLenum type
)
{
    glBindTexture(GL_TEXTURE_2D, id);

    glTexSubImage2D(
        GL_TEXTURE_2D,
        0,
        0,
        0,
        width,
        height,
        format,
        type,
        data
    );
}


int Texture::getwidth() const
{
    return width;
}

int Texture::getheight() const
{
    return height;
}

