#include "common.hpp"
#include "viewer_controls.hpp"
#include "renderer.hpp"
#include "simulation.hpp"
#define GLFW_INCLUDE_NONE
#include <GLFW/glfw3.h>
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <sstream>

namespace commands {
void live(const std::filesystem::path &executable, uint32_t stopAfter, GridStorage storage) {
    std::filesystem::create_directories(output);
    Json log{{"status", "live_started"},
             {"started_utc", timestamp()},
             {"backend", "Vulkan"},
             {"transfer", "affine"}};
    auto setup = Clock::now();
    try {
        // Load initial particles and open the window used for physics and drawing.
        const auto config = SimulationConfig::load(root / "live.json", true);
        const auto initial = config.loadParticles();
        const float grainRadius = 0.0018f * std::cbrt(65536.0f / initial.size());
        log["settings"] = config.json();
        log["rendering"] = "particle_spheres";
        log["particle_radius"] = grainRadius;
        log["particle_count"] = initial.size();
        Window window;
        if (!glfwInit())
            throw std::runtime_error("live mode requires a desktop display");
        glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);
        window.handle = glfwCreateWindow(1024, 640, "CK-MPM live sand", nullptr, nullptr);
        if (!window.handle)
            throw std::runtime_error("cannot create live window");
        Controls controls;
        controls.livePhysics = true;
        controls.gridButton = config.kernel == "ck";
        controls.camera.position = {1.05f, .65f, 1.25f};
        controls.camera.target = {.5f, .22f, .6f};
        controls.camera.nearPlane = .01f;
        controls.camera.farPlane = 10;
        configureControls(window.handle, controls);
        VulkanContext context(window.handle, true, true);
        Simulation simulation(context, executable.parent_path(), config, initial, storage);
        const float defaultDt = config.timestep();
        log["dt_seconds"] = defaultDt;
        log["simulated_seconds_per_frame"] = double(defaultDt) * config.stepsPerFrame;
        if (!std::isfinite(defaultDt) || defaultDt <= 0)
            throw std::runtime_error("invalid live timestep");
        // Warm up the GPU passes, then let the renderer read the solver's particle buffer.
        simulation.advance(1, defaultDt);
        simulation.reset(initial);
        Renderer renderer(context, executable.parent_path(), initial.size(), grainRadius,
                          config.boundary, &simulation.particleBuffer());
        log["gpu"] = {{"name", context.properties().deviceName.data()},
                      {"driver_version", context.properties().driverVersion},
                      {"api_version", context.properties().apiVersion},
                      {"validation", context.validationEnabled()},
                      {"sync_validation", context.syncValidationEnabled()}};
        log["setup_wall_seconds"] = elapsed(setup);
        log["initial_grid_mode"] = simulation.gridMode();
        log["grid_mode_buffer_bytes"][simulation.gridMode()] = simulation.bufferMemory();
        // Track timing for each storage mode visited during this run.
        struct ModeTiming {
            uint64_t steps = 0, updates = 0, frames = 0;
            double gpuMs = 0, physicsWall = 0, frameWall = 0;
        };
        std::array<ModeTiming, 3> modeTimings{};
        auto recordMemory = [&] {
            log["grid_mode_buffer_bytes"][simulation.gridMode()] = simulation.bufferMemory();
            if (simulation.gridStorage() == GridStorage::Sparse)
                log["sparse_grid"] = simulation.sparseStatistics();
        };
        uint32_t switches = 0;
        double switchWall = 0;
        uint32_t rendered = 0, particleUpdates = 0, resets = 0, maxObservedSteps = 0;
        uint64_t totalSteps = 0;
        double totalSimulated = 0, activeWall = 0, physicsWall = 0, readbackWall = 0;
        std::array<double, Simulation::stageNames.size()> gpuMs{};
        double displayFps = 0, displaySpeed = 1, lastReportWall = 0, lastReportSim = 0,
               lastReportActive = 0;
        uint32_t lastReportFrames = 0;
        auto start = Clock::now(), previous = start;
        std::cout << "Live affine physics + particle spheres: " << initial.size() << " particles, "
                  << config.grid
                  << "^3 physics grid, dt=" << defaultDt << " s, "
                  << config.stepsPerFrame << " steps/frame, uncapped rendering.\nClick buffer button or press G to switch CK buffer storage | Space pause | R/Home reset | Tab mouse | WASD/Q/E camera | Esc close"
                  << std::endl;
        while (!glfwWindowShouldClose(window.handle) && (!stopAfter || rendered < stopAfter)) {
            auto frameStart = Clock::now();
            const double frameSeconds = elapsed(previous);
            previous = Clock::now();
            // Handle input between frames so buffer changes happen between physics updates.
            glfwPollEvents();
            if (controls.switchGrid) {
                const auto switchStart = Clock::now();
                try {
                    recordMemory();
                    auto mode = simulation.gridStorage();
                    simulation.setGridStorage(mode == GridStorage::Shared ? GridStorage::Dual :
                        mode == GridStorage::Dual ? GridStorage::Sparse : GridStorage::Shared);
                    ++switches;
                    recordMemory();
                    std::cout << "CK storage: " << simulation.gridBufferLabel() << " | "
                              << simulation.bufferBytes() / 1048576.0 << " MiB solver buffers\n";
                } catch (const vk::SystemError &e) {
                    std::cerr << "Grid switch failed: " << e.what() << '\n';
                } catch (const std::runtime_error &e) {
                    std::cerr << "Grid switch failed: " << e.what() << '\n';
                }
                switchWall += elapsed(switchStart);
                controls.switchGrid = false;
                frameStart = Clock::now();
            }
            auto &mode = modeTimings[size_t(simulation.gridStorage())];
            moveCamera(window.handle, controls, std::min(frameSeconds, .1));
            if (controls.restart) {
                simulation.reset(initial);
                controls.restart = false;
                controls.time = 0;
                ++resets;
            }
            // Advance exactly the configured substeps unless the simulation is paused.
            const bool advancing = !controls.paused;
            if (advancing) {
                const uint32_t steps = config.stepsPerFrame;
                const float dt = defaultDt;
                const double advance = double(steps) * dt;
                const auto before = simulation.gpuMilliseconds;
                auto clock = Clock::now();
                simulation.advance(steps, dt);
                const double physicsSeconds = elapsed(clock);
                physicsWall += physicsSeconds;
                maxObservedSteps = std::max(maxObservedSteps, steps);
                for (size_t i = 0; i < gpuMs.size(); ++i) {
                    const double delta = simulation.gpuMilliseconds[i] - before[i];
                    gpuMs[i] += delta;
                    mode.gpuMs += delta;
                }
                mode.steps += steps;
                mode.physicsWall += physicsSeconds;
                ++mode.updates;
                totalSteps += steps;
                totalSimulated += advance;
                controls.time += advance;
                clock = Clock::now();
                // Read only a small GPU health summary before drawing the new state.
                const auto health = simulation.health();
                if (health.flags || !std::isfinite(health.maxSpeed))
                    throw std::runtime_error("invalid live physics state: GPU flags=" +
                        std::to_string(health.flags) + " particle=" + std::to_string(health.firstBadParticle));
                log["max_particle_speed"] = health.maxSpeed;
                readbackWall += elapsed(clock);
                ++particleUpdates;
            }
            // Draw spheres directly from the GPU particle buffer, then present the frame.
            if (!context.beginFrame({.035f, .045f, .065f, 1})) {
                if (advancing) activeWall += elapsed(frameStart);
                continue;
            }
            renderer.prepareFrame();
            context.beginRendering({.035f, .045f, .065f, 1});
            renderer.draw(controls.camera, 0);
            if (controls.gridButton)
                drawGridButton(window.handle, context, simulation.gridBufferLabel(), simulation.gridStorage());
            context.endFrame();
            if (advancing) {
                ++mode.frames;
                mode.frameWall += elapsed(frameStart);
            }
            ++rendered;
            if (advancing) activeWall += elapsed(frameStart);
            const double wall = elapsed(start);
            if (wall - lastReportWall >= .5) {
                displayFps = (rendered - lastReportFrames) / (wall - lastReportWall);
                displaySpeed = (totalSimulated - lastReportSim) /
                               std::max(activeWall - lastReportActive, 1e-9);
                std::cout << "dt=" << defaultDt << " s | " << config.stepsPerFrame
                          << " steps/frame | sim/frame=" << double(defaultDt)*config.stepsPerFrame
                          << " s | " << displayFps << " FPS | physics " << displaySpeed << "x"
                          << " | " << simulation.gridBufferLabel()
                          << (controls.paused ? " | paused" : "") << std::endl;
                lastReportWall = wall;
                lastReportFrames = rendered;
                lastReportSim = totalSimulated;
                lastReportActive = activeWall;
            }
            // Show the current simulation time, FPS, and storage mode in the title.
            std::ostringstream title;
            title << "CK-MPM LIVE affine | " << std::fixed << std::setprecision(2) << controls.time
                  << " s | " << std::setprecision(1) << displayFps << " FPS | physics "
                  << std::setprecision(2) << displaySpeed << "x | "
                  << (controls.paused ? "paused | " : "")
                  << simulation.gridBufferLabel();
            glfwSetWindowTitle(window.handle, title.str().c_str());
        }
        // Finish the last frame before writing the run summary.
        context.device().waitIdle();
        log["status"] = "live_complete";
        log["wall_seconds"] = elapsed(start);
        log["active_wall_seconds"] = activeWall;
        log["simulated_seconds"] = totalSimulated;
        log["effective_simulation_speed"] = totalSimulated / std::max(activeWall, 1e-9);
        log["rendered_frames"] = rendered;
        log["mean_render_fps"] = rendered / std::max(elapsed(start), 1e-9);
        log["substeps"] = totalSteps;
        log["particle_updates"] = particleUpdates;
        log["resets"] = resets;
        log["max_observed_substeps_per_frame"] = maxObservedSteps;
        log["physics_wall_seconds"] = physicsWall;
        log["health_check_seconds"] = readbackWall;
        log["particle_readback_bytes"] = 0;
        log["particle_upload_bytes"] = 0;
        log["health_readback_bytes"] = uint64_t(particleUpdates) * sizeof(Simulation::Health);
        log["gpu_resident_particles"] = true;
        for (size_t i = 0; i < gpuMs.size(); ++i)
            log["gpu_profile_ms"][Simulation::stageNames[i]] = gpuMs[i];
        log["raster_frames"] = rendered;
        recordMemory();
        log["final_grid_mode"] = simulation.gridMode();
        log["grid_switches"] = switches;
        log["grid_switch_wall_seconds"] = switchWall;
        log["solver_buffer_bytes"] = simulation.bufferMemory();
        log["physics_buffer_bytes"] = simulation.bufferBytes();
        for (size_t i = 0; i < modeTimings.size(); ++i) {
            const auto &mode = modeTimings[i];
            if (!mode.steps) continue;
            const auto name = i == size_t(GridStorage::Sparse) ? "sparse" :
                              i == size_t(GridStorage::Shared) ? "reuse" :
                              config.kernel == "ck" ? "dual" : "quadratic";
            log["grid_mode_timing"][name] = {
                {"substeps", mode.steps}, {"physics_updates", mode.updates},
                {"rendered_active_frames", mode.frames},
                {"mean_substep_gpu_ms", mode.gpuMs / mode.steps},
                {"mean_substep_wall_ms", 1000 * mode.physicsWall / mode.steps},
                {"mean_physics_frame_wall_ms", 1000 * mode.physicsWall / mode.updates}};
            if (mode.frames)
                log["grid_mode_timing"][name]["mean_active_rendered_frame_ms"] =
                    1000 * mode.frameWall / mode.frames;
            std::cout << (i == size_t(GridStorage::Sparse) ? "Sparse blocks" :
                          i == size_t(GridStorage::Shared) ? "Shared buffer" :
                          config.kernel == "ck" ? "Separate buffers" : "Quadratic buffer")
                      << ": " << mode.gpuMs / mode.steps << " ms GPU/step | "
                      << 1000 * mode.physicsWall / mode.updates << " ms physics wall/frame";
            if (mode.frames)
                std::cout << " | " << 1000 * mode.frameWall / mode.frames << " ms rendered frame";
            std::cout << '\n';
        }
        log["gpu_particle_buffer_bytes"] = renderer.particleBufferBytes();
        log["scene_cache_bytes_written"] = 0;
        log["validation_messages"] = context.validationMessages();
        log["all_checked_state_finite"] = true;
        if (context.validationMessages())
            throw std::runtime_error("live mode produced Vulkan validation messages");
        logRun(log);
        std::cout << "dt=" << defaultDt << " s | " << config.stepsPerFrame
                  << " steps/frame | sim/frame=" << double(defaultDt)*config.stepsPerFrame
                  << " s\nLive: " << log["mean_render_fps"] << " FPS | physics "
                  << log["effective_simulation_speed"]
                  << "x wall time | cache bytes written: 0\nProcessed " << rendered
                  << " frame(s).\n";
    } catch (const std::exception &e) {
        log["status"] = "live_failed";
        log["error"] = e.what();
        logRun(log);
        throw;
    }
}
} // namespace commands
