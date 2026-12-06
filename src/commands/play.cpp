#include "common.hpp"
#include "viewer_controls.hpp"
#include "renderer.hpp"
#include "scene_cache.hpp"
#define GLFW_INCLUDE_NONE
#include <GLFW/glfw3.h>
#include <algorithm>
#include <cmath>
#include <future>
#include <iomanip>
#include <iostream>
#include <sstream>

namespace commands {
void play(uint32_t stopAfter) {
    // Validate the saved scene and create a renderer for its particle positions.
    SceneCacheReader cache(cachePath);
    const auto transfer = cache.metadata.value("transfer", std::string("unknown"));
    if (transfer != "affine")
        throw std::runtime_error("saved scene uses obsolete " + transfer +
                                 " transfer; run ./run.py calculate to create an affine scene");
    const float floor = cache.metadata.at("settings").at("boundary");
    if (!std::isfinite(floor) || floor < 0 || floor >= .2f)
        throw std::runtime_error("invalid cached rendering settings");
    Window window;
    if (!glfwInit()) throw std::runtime_error("play requires a desktop display session");
    glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);
    window.handle = glfwCreateWindow(1280, 720, "CK-MPM saved affine sand", nullptr, nullptr);
    if (!window.handle) throw std::runtime_error("cannot create playback window");
    Controls controls;
    controls.camera.position = {1.15f, .7f, 1.35f};
    controls.camera.target = {.5f, .22f, .5f};
    controls.camera.nearPlane = .01f;
    controls.camera.farPlane = 10;
    configureControls(window.handle, controls);
    VulkanContext context(window.handle);
    const float radius = .0018f * std::cbrt(65536.f / cache.header.particles);
    Renderer renderer(context, std::filesystem::path(PROJECT_BINARY_DIRECTORY),
                      cache.header.particles, radius, floor);
    uint32_t loaded = UINT32_MAX, rendered = 0;
    std::vector<float> a, b;
    std::future<std::vector<float>> prefetched;
    const double duration = double(cache.header.frames-1) / cache.header.fps;
    auto previous = Clock::now(), start = previous;
    std::cout << "Saved scene: affine transfer | " << cache.header.particles << " particles\n"
                 "Space pause | R/Home replay | Left/Right seek | Tab mouse | WASD/Q/E move | Esc close\n";
    while (!glfwWindowShouldClose(window.handle) && (!stopAfter || rendered < stopAfter)) {
        const double seconds = elapsed(previous);
        previous = Clock::now();
        glfwPollEvents();
        if (!controls.paused) controls.time += seconds;
        controls.time = std::clamp(controls.time, 0.0, duration);
        moveCamera(window.handle, controls, std::min(seconds,.1));
        // Convert playback time to a saved frame index and interpolation fraction.
        const float frame = controls.time * cache.header.fps;
        const uint32_t index = std::min(uint32_t(frame), cache.header.frames-1);
        if (!context.beginFrame({.035f,.045f,.065f,1})) continue;
        // Keep two adjacent snapshots on the GPU and prefetch the following one.
        if (index != loaded) {
            if (loaded != UINT32_MAX && index == loaded+1 && prefetched.valid()) {
                a = std::move(b);
                b = prefetched.get();
            } else {
                if (prefetched.valid()) prefetched.get();
                a = cache.frame(index);
                b = cache.frame(std::min(index+1,cache.header.frames-1));
            }
            renderer.setFrames(a,b);
            loaded = index;
            if (index+2 < cache.header.frames)
                prefetched = std::async(std::launch::async,[&cache,index]{return cache.frame(index+2);});
        }
        // Interpolate the cached positions and draw the scene.
        context.beginRendering({.035f,.045f,.065f,1});
        renderer.draw(controls.camera,frame-index);
        context.endFrame();
        ++rendered;
        std::ostringstream title;
        title << "CK-MPM saved affine sand | " << std::fixed << std::setprecision(2)
              << controls.time << " / " << duration << " s | "
              << (controls.paused ? "paused" : "playing");
        glfwSetWindowTitle(window.handle,title.str().c_str());
    }
    context.device().waitIdle();
    if (context.validationMessages()) throw std::runtime_error("playback produced Vulkan validation messages");
    logRun({{"status","particle_playback"},{"created_utc",timestamp()},
            {"transfer",transfer},{"rendered_frames",rendered},
            {"mean_render_fps",rendered/std::max(elapsed(start),1e-9)}});
    std::cout << "Processed " << rendered << " frame(s).\n";
}
} // namespace commands
