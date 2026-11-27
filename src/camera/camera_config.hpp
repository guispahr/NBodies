// camera_config.hpp

#pragma once

#include <glm/glm.hpp>

namespace camera_config {

inline const glm::vec3 initial_position{0.0f, 0.0f, 0.0f};
inline const glm::vec3 front{0.0f, 1.0f, 0.0f};
inline const glm::vec3 up{0.0f, 0.0f, 1.0f};

inline constexpr float yaw = 0.0f;
inline constexpr float pitch = 0.0f;

inline constexpr float speed = 200.5f;
inline constexpr float sensitivity = 0.1f;
inline constexpr float zoom = 45.0f;

}