#version 330 core
layout (location = 0) in vec3 aPos;
layout (location = 1) in float aSize;

uniform mat4 model;
uniform mat4 view;
uniform mat4 projection;

uniform float pixelsPerUnit;

void main()
{   
    gl_Position = projection * view * model * vec4(aPos, 1.0);
    gl_PointSize = 2*aSize*pixelsPerUnit;
} 