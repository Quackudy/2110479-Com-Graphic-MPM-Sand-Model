#pragma once
#include "scene.hpp"
#include "simulation_config.hpp"
#include <string_view>

struct GLFWwindow;
class VulkanContext;

namespace commands {

struct Window {
    GLFWwindow *handle = nullptr;
    ~Window();
};

struct Controls {
    scene::Camera camera;
    bool captured = false, paused = false, livePhysics = false, restart = false;
    bool gridButton = false, switchGrid = false;
    double time = 0, lastX = 0, lastY = 0;
};

void configureControls(GLFWwindow *window, Controls &controls);
void moveCamera(GLFWwindow *window, Controls &controls, double delta);
void drawGridButton(GLFWwindow *window, VulkanContext &context, std::string_view label,
                    GridStorage storage);
} // namespace commands
