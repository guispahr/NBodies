#include <iostream>

#include "camera/Camera.hpp"
#include "window/WindowConfig.hpp"
#include <glm/gtc/matrix_transform.hpp>


Camera::Camera(
    glm::vec3 position,
    glm::vec3 front, 
    glm::vec3 up, 
    float yaw, 
    float pitch
) 
    : MovementSpeed(camera_config::speed), 
    rotationSensitivity(camera_config::sensitivity),
    MouseSensitivity(camera_config::sensitivity), 
    Zoom(camera_config::zoom),
    aspectRatio((float)window_config::scr_width/(float)window_config::scr_height)
{
    Position = position;
    Front = front; 
    WorldUp = up;
    Yaw = yaw;
    Pitch = pitch;
    updateCameraVectors();
}

// Camera::Camera(float posX, float posY, float posZ, float upX, float upY, float upZ, float yaw, float pitch) 
//     : Front(glm::vec3(0.0f, 0.0f, -1.0f)), MovementSpeed(SPEED), MouseSensitivity(SENSITIVITY), Zoom(ZOOM)
// {
//     Position = glm::vec3(posX, posY, posZ);
//     WorldUp = glm::vec3(upX, upY, upZ);
//     Yaw = yaw;
//     Pitch = pitch;
//     updateCameraVectors();
// }

glm::mat4 Camera::GetViewMatrix() const
{
    return glm::lookAt(Position, Position + Front, Up);
}

void Camera::SetAspectRatio(float newRatio)
{
    aspectRatio = newRatio;
}

glm::mat4 Camera::GetProjectionMatrix() const
{
    return glm::perspective(
        glm::radians(Zoom),
        aspectRatio,
        0.1f,
        100000.0f
    );
}

void Camera::ProcessKeyboard(Camera_Movement direction, float deltaTime)
{
    float velocity = MovementSpeed * deltaTime;
    if (direction == FORWARD)
        Position += Front * velocity;
    if (direction == BACKWARD)
        Position -= Front * velocity;
    if (direction == LEFT)
        Position -= Right * velocity;
    if (direction == RIGHT)
        Position += Right * velocity;
    if (direction == YAW_LEFT){
        Yaw -= rotationSensitivity;
        updateCameraVectors();
    }
    if (direction == YAW_RIGHT){
        Yaw += rotationSensitivity;
        updateCameraVectors();
    }
    if (direction == PITCH_LEFT){
        Pitch -= rotationSensitivity;
        updateCameraVectors();
    }
    if (direction == PITCH_RIGHT){
        Pitch += rotationSensitivity;
        updateCameraVectors();
    }
    // std::cout << "Position : " << Position.x << " "<< Position.y << " " << Position.z << " " <<std::endl;
}

// void Camera::ProcessMouseMovement(float xoffset, float yoffset, GLboolean constrainPitch)
// {
//     xoffset *= MouseSensitivity;
//     yoffset *= MouseSensitivity;

//     Yaw   += xoffset;
//     Pitch += yoffset;

//     // make sure that when pitch is out of bounds, screen doesn't get flipped
//     if (constrainPitch)
//     {
//         if (Pitch > 89.0f)
//             Pitch = 89.0f;
//         if (Pitch < -89.0f)
//             Pitch = -89.0f;
//     }

//     // update Front, Right and Up Vectors using the updated Euler angles
//     updateCameraVectors();
// }

// void Camera::ProcessMouseScroll(float yoffset)
// {
//     Zoom -= (float)yoffset;
//     if (Zoom < 1.0f)
//         Zoom = 1.0f;
//     if (Zoom > 45.0f)
//         Zoom = 45.0f;
// }

// Private

void Camera::updateCameraVectors()
{
    // calculate the new Front vector
    glm::vec3 front;
    front.x = sin(glm::radians(Yaw)) * cos(glm::radians(Pitch));
    front.y = cos(glm::radians(Yaw)) * cos(glm::radians(Pitch));
    front.z = sin(glm::radians(Pitch));
    Front = glm::normalize(front);
    // also re-calculate the Right and Up vector
    Right = glm::normalize(glm::cross(Front, WorldUp));  // normalize the vectors, because their length gets closer to 0 the more you look up or down which results in slower movement.
    Up    = glm::normalize(glm::cross(Right, Front));
}

// void Camera::updateCameraVectors()
// {
//     // calculate the new Front vector
//     glm::vec3 front;
//     front.x = cos(glm::radians(Yaw)) * cos(glm::radians(Pitch));
//     front.y = sin(glm::radians(Pitch));
//     front.z = sin(glm::radians(Yaw)) * cos(glm::radians(Pitch));
//     Front = glm::normalize(front);
//     // also re-calculate the Right and Up vector
//     Right = glm::normalize(glm::cross(Front, WorldUp));  // normalize the vectors, because their length gets closer to 0 the more you look up or down which results in slower movement.
//     Up    = glm::normalize(glm::cross(Right, Front));
// }