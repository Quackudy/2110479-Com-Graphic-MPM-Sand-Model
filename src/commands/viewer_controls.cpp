#include "viewer_controls.hpp"
#include "vulkan_context.hpp"
#define GLFW_INCLUDE_NONE
#include <GLFW/glfw3.h>
#include <algorithm>
#include <cctype>
#include <cmath>
#include <glm/gtc/quaternion.hpp>

namespace commands {

Window::~Window() {
    if (handle)
        glfwDestroyWindow(handle);
    glfwTerminate();
}

namespace {
constexpr int gridButtonX = 12, gridButtonY = 12;
constexpr int gridButtonWidth = 216, gridButtonHeight = 34;
}

// Translate window input into camera movement and viewer commands.
void configureControls(GLFWwindow *window, Controls &controls) {
    glfwSetWindowUserPointer(window, &controls);
    glfwSetKeyCallback(window, [](GLFWwindow *w, int key, int, int action, int) {
        if (action != GLFW_PRESS)
            return;
        auto &c = *static_cast<Controls *>(glfwGetWindowUserPointer(w));
        if (key == GLFW_KEY_ESCAPE)
            glfwSetWindowShouldClose(w, true);
        if (key == GLFW_KEY_SPACE)
            c.paused = !c.paused;
        if ((key == GLFW_KEY_R || key == GLFW_KEY_HOME)) {
            c.time = 0;
            c.restart = true;
        }
        if (!c.livePhysics && key == GLFW_KEY_LEFT)
            c.time = std::max(0.0, c.time - 0.5);
        if (!c.livePhysics && key == GLFW_KEY_RIGHT)
            c.time += 0.5;
        if (c.livePhysics && key == GLFW_KEY_G)
            c.switchGrid = true;
        if (key == GLFW_KEY_TAB) {
            c.captured = !c.captured;
            glfwSetInputMode(w, GLFW_CURSOR,
                             c.captured ? GLFW_CURSOR_DISABLED : GLFW_CURSOR_NORMAL);
            glfwGetCursorPos(w, &c.lastX, &c.lastY);
        }
    });
    glfwSetMouseButtonCallback(window, [](GLFWwindow *w, int button, int action, int) {
        auto &c = *static_cast<Controls *>(glfwGetWindowUserPointer(w));
        if (!c.livePhysics || c.captured || button != GLFW_MOUSE_BUTTON_LEFT || action != GLFW_PRESS)
            return;
        double x, y;
        glfwGetCursorPos(w, &x, &y);
        if (x >= gridButtonX && x < gridButtonX + gridButtonWidth &&
            y >= gridButtonY && y < gridButtonY + gridButtonHeight)
            c.switchGrid = true;
    });
    glfwSetCursorPosCallback(window, [](GLFWwindow *w, double x, double y) {
        auto &c = *static_cast<Controls *>(glfwGetWindowUserPointer(w));
        double dx = x - c.lastX, dy = y - c.lastY;
        c.lastX = x;
        c.lastY = y;
        if (!c.captured)
            return;
        auto dir = c.camera.target - c.camera.position;
        auto yaw = glm::angleAxis(float(-dx * 0.002), c.camera.up);
        dir = yaw * dir;
        auto right = glm::normalize(glm::cross(dir, c.camera.up));
        auto rotated = glm::angleAxis(float(-dy * 0.002), right) * dir;
        if (std::abs(glm::dot(glm::normalize(rotated), c.camera.up)) < 0.995f)
            c.camera.target = c.camera.position + rotated;
    });
}
// Draw the live storage mode as a clickable overlay.
void drawGridButton(GLFWwindow *window, VulkanContext &context, std::string_view label, GridStorage storage) {
    int width, height;
    glfwGetWindowSize(window, &width, &height);
    if (width <= 0 || height <= 0) return;
    const auto extent = context.extent();
    const double scaleX = double(extent.width) / width, scaleY = double(extent.height) / height;
    auto rect = [&](int x, int y, int w, int h) {
        int left = std::clamp(int(x * scaleX), 0, int(extent.width));
        int top = std::clamp(int(y * scaleY), 0, int(extent.height));
        int right = std::clamp(int((x + w) * scaleX), left, int(extent.width));
        int bottom = std::clamp(int((y + h) * scaleY), top, int(extent.height));
        return vk::ClearRect{{{left, top}, {uint32_t(right-left), uint32_t(bottom-top)}}, 0, 1};
    };
    const auto background = rect(gridButtonX, gridButtonY, gridButtonWidth, gridButtonHeight);
    if (!background.rect.extent.width || !background.rect.extent.height) return;
    vk::ClearAttachment fill{vk::ImageAspectFlagBits::eColor, 0, {}};
    fill.clearValue.color = vk::ClearColorValue(
        storage == GridStorage::Sparse ? std::array{.06f,.16f,.29f,1.f} :
        storage == GridStorage::Shared ? std::array{.025f,.19f,.14f,1.f} :
                                         std::array{.16f,.11f,.25f,1.f});
    context.command().clearAttachments(fill, background);
    static constexpr uint8_t glyphs[][7]{
        {14,17,17,31,17,17,17}, {30,17,17,30,17,17,30}, {30,17,17,17,17,17,30},
        {31,16,16,30,16,16,31}, {31,16,16,30,16,16,16}, {17,17,17,31,17,17,17},
        {30,17,17,30,16,16,16}, {30,17,17,30,20,18,17}, {15,16,16,14,1,1,30},
        {31,4,4,4,4,4,4}, {17,17,17,17,17,17,14},
        {14,17,16,16,16,17,14}, {17,18,20,24,20,18,17},
        {16,16,16,16,16,16,31}, {14,17,17,17,17,17,14}};
    static constexpr std::string_view alphabet = "ABDEFHPRSTUCKLO";
    std::vector<vk::ClearRect> strokes;
    strokes.reserve(256);
    int x = gridButtonX + (gridButtonWidth - int(label.size()) * 12 + 2) / 2;
    for (char c : label) {
        const auto index = alphabet.find(char(std::toupper(static_cast<unsigned char>(c))));
        if (index != std::string_view::npos) {
            const auto &glyph = glyphs[index];
            for (int row = 0; row < 7; ++row)
                for (int col = 0; col < 5; ++col)
                    if (glyph[row] & (16 >> col)) {
                        auto pixel = rect(x + 2*col, gridButtonY + 10 + 2*row, 2, 2);
                        if (pixel.rect.extent.width && pixel.rect.extent.height)
                            strokes.push_back(pixel);
                    }
        }
        x += 12;
    }
    fill.clearValue.color = vk::ClearColorValue(std::array{.92f,.96f,1.f,1.f});
    if (!strokes.empty()) context.command().clearAttachments(fill, strokes);
}
// Move the camera in the direction it faces using the current key state.
void moveCamera(GLFWwindow *window, Controls &controls, double delta) {
    auto &c = controls.camera;
    glm::vec3 forward = glm::normalize(c.target - c.position),
              right = glm::normalize(glm::cross(forward, c.up)), movement(0);
    if (glfwGetKey(window, GLFW_KEY_W) == GLFW_PRESS)
        movement += forward;
    if (glfwGetKey(window, GLFW_KEY_S) == GLFW_PRESS)
        movement -= forward;
    if (glfwGetKey(window, GLFW_KEY_D) == GLFW_PRESS)
        movement += right;
    if (glfwGetKey(window, GLFW_KEY_A) == GLFW_PRESS)
        movement -= right;
    if (glfwGetKey(window, GLFW_KEY_E) == GLFW_PRESS)
        movement += c.up;
    if (glfwGetKey(window, GLFW_KEY_Q) == GLFW_PRESS)
        movement -= c.up;
    c.position += float(delta) * 0.6f * movement;
    c.target += float(delta) * 0.6f * movement;
}
} // namespace commands
