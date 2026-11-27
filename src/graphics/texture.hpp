#ifndef TEXTURE_H
#define TEXTURE_H

#include <string>
#include <glad/gl.h>

class Texture {
public:
    Texture();
    Texture(
        int width,
        int height,
        GLint internalFormat,
        GLenum format,
        GLenum type
    );
    ~Texture();

    Texture(const Texture&) = delete; //doesn't allow copies
    Texture& operator=(const Texture&) = delete;

    Texture(Texture&& other) noexcept;
    Texture& operator=(Texture&& other) noexcept;

    GLuint getId() const;

    void allocate(
        int width,
        int height,
        GLenum internalFormat,
        GLenum format,
        GLenum type
    );

    void upload(
        const void* data,
        GLenum format,
        GLenum type
    );

    void bind(unsigned int unit) const;

    // void setFilter(GLenum minFilter, GLenum magFilter);
    // void setWrap(GLenum wrapS, GLenum wrapT);

    // unsigned int id() const;
    int getwidth() const;
    int getheight() const;

private:
    GLuint id;

    int width = 0;
    int height = 0;

    GLenum internalFormat = GL_RGBA8;
};

#endif