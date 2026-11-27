#ifndef CAMERA_H
#define CAMERA_H

#include <camera_config.hpp>
#include <glm/glm.hpp>

// Defines several possible options for camera movement. Used as abstraction to stay away from window-system specific input methods
enum Camera_Movement {
    FORWARD,
    BACKWARD,
    LEFT,
    RIGHT,
    YAW_LEFT,
    YAW_RIGHT,
    PITCH_LEFT,
    PITCH_RIGHT
};

// COnvention : 
//      Y = +1 is in front of the camera, 
//      Z is up
//      X is right
//      Yaw     :   around Z
//      pitch   :   around X
//      Roll    :   around Y

class Camera
{
public:
    // constructor with vectors 
    Camera(
        glm::vec3 position = camera_config::initial_position,
        glm::vec3 front = camera_config::front, 
        glm::vec3 up = camera_config::up, 
        float yaw = camera_config::yaw, 
        float pitch = camera_config::pitch
    );

    glm::mat4 GetViewMatrix() const;
    glm::mat4 GetProjectionMatrix() const;
    void SetAspectRatio(float newRatio);
    void ProcessKeyboard(Camera_Movement direction, float deltaTime);
    // void ProcessMouseScroll(float yoffset);
    // void ProcessMouseMovement(float xoffset, float yoffset, GLboolean constrainPitch = true);

private:
    // camera Attributes
    glm::vec3 Position;
    glm::vec3 Front;
    glm::vec3 Up;
    glm::vec3 Right;
    glm::vec3 WorldUp;
    
    // euler Angles
    float Yaw;
    float Pitch;

    // camera options
    float MovementSpeed;
    float rotationSensitivity;
    float MouseSensitivity;
    float Zoom;

    // Aspect ratio
    float aspectRatio;

    // calculates the front vector from the Camera's (updated) Euler Angles
    void updateCameraVectors();
};
  
#endif