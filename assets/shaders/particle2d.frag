#version 330 core
out vec4 FragColor;

const vec3 particleColor = vec3(1.0, 0.0, 0.0);

void main()
{   
    // Center the square/point to (0,0) because OpenGL
    // gives for each point values between [0,1] regardless 
    // of the point's size in pixels.
    vec2 coord = gl_PointCoord * 2.0 - 1.0;

    // Keeps only pixels that satisfy x^2 + y^2 = 1
    if (dot(coord, coord) > 1.0)
        discard; // Do not draw this fragment
        
    // float dist = length(coord);

    // float alpha = 1.0 - smoothstep(0.90, 1.0, dist);

    // if (alpha <= 0.0)
    //     discard;

    // FragColor = vec4(particleColor, 1.0);
    FragColor = vec4(1.0, 0.0, 1.0, 1.0);
    // FragColor = vec4(particleColor, alpha);
}