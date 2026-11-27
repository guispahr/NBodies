#ifndef SHADER_H
#define SHADER_H

#include <string>
#include <glm/glm.hpp>

// e.g

// Shader ourShader("path/to/shaders/shader.vs", "path/to/shaders/shader.fs");
// [...]
// while(...)
// {
//     ourShader.use();
//     ourShader.setFloat("someUniform", 1.0f);
//     DrawStuff();
// }
  

class Shader
{
public:
  
    // constructor reads and builds the shader
    Shader(const char* vertexPath, const char* fragmentPath);
    ~Shader();
    
    // use/activate the shader
    void use();
    
    // utility uniform functions

    void setBool(const std::string &name, bool value) const;  
    void setInt(const std::string &name, int value) const;   
    void setFloat(const std::string &name, float value) const;
    void setMat4(const std::string &name, glm::mat4 mat) const;

private: 
    // the program ID
    unsigned int ID;
};
  
#endif