#version 330 core
out vec4 FragColor;

const vec3 backgroundColor = vec3(0.8, 0.8, 0.8);

void main()
{   
    FragColor = vec4(backgroundColor, 0.3);
}