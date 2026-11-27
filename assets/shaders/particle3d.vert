#version 330 core
layout (location = 0) in vec3 aPos;
layout (location = 1) in float aSize;

uniform mat4 model;
uniform mat4 view;
uniform mat4 projection;

uniform float viewportHeight;
uniform float fovYRadians;

void main()
{   
    // gl_Position = projection * view * model * vec4(aPos, 1.0);
    // gl_PointSize = 2*aSize*pixelsPerUnit;
    vec4 worldPos = model * vec4(aPos, 1.0);
    vec4 viewPos = view * worldPos;

    gl_Position = projection * viewPos;

    // Positive distance in front of the camera.
    float depth = -viewPos.z;

    // Project world-space diameter into pixels.
    gl_PointSize =
        (2.0 * aSize * viewportHeight) /
        (2.0 * depth * tan(fovYRadians * 0.5));
} 