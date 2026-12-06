#include "commands.hpp"
#include "simulation.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <numeric>
#include <stdexcept>

namespace commands {
namespace {
using Clock = std::chrono::steady_clock;

double milliseconds(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

// Summarize the distribution of measured frame times.
Json timing(std::vector<double> samples) {
    std::sort(samples.begin(), samples.end());
    return {{"mean", std::accumulate(samples.begin(), samples.end(), 0.0) / samples.size()},
            {"median", samples[samples.size() / 2]},
            {"p95", samples[size_t(std::ceil(.95 * samples.size())) - 1]},
            {"max", samples.back()}};
}

// Measure motion of the two armadillos using the original particle ordering.
Json groupMotion(const std::vector<Particle> &particles) {
    double center[2]{}, speed[2]{};
    const auto half = particles.size() / 2;
    for (size_t i = 0; i < particles.size(); ++i) {
        size_t group = i / half;
        center[group] += particles[i].position.z;
        speed[group] += particles[i].velocity.z;
    }
    return {{"center_z", {center[0] / half, center[1] / half}},
            {"mean_velocity_z", {speed[0] / half, speed[1] / half}}};
}

// Compare matching particle IDs against the separate dense grid baseline.
Json compareParticles(const std::vector<Particle> &dual, const std::vector<Particle> &reuse,
                      uint32_t grid) {
    double dx2 = 0, maxDx = 0, dv2 = 0, df2 = 0, f2 = 0;
    glm::dvec3 momentumDelta(0);
    for (size_t i = 0; i < dual.size(); ++i) {
        const glm::dvec3 dx = glm::dvec3(reuse[i].position) - glm::dvec3(dual[i].position);
        const glm::dvec3 dv = glm::dvec3(reuse[i].velocity) - glm::dvec3(dual[i].velocity);
        dx2 += glm::dot(dx, dx);
        maxDx = std::max(maxDx, glm::length(dx));
        dv2 += glm::dot(dv, dv);
        momentumDelta += dv;
        const std::array f{dual[i].f0, dual[i].f1, dual[i].f2};
        const std::array g{reuse[i].f0, reuse[i].f1, reuse[i].f2};
        for (size_t j = 0; j < f.size(); ++j) {
            const glm::dvec3 diff = glm::dvec3(g[j]) - glm::dvec3(f[j]);
            df2 += glm::dot(diff, diff);
            f2 += glm::dot(glm::dvec3(f[j]), glm::dvec3(f[j]));
        }
    }
    return {{"rms_position_error_cells", grid * std::sqrt(dx2 / dual.size())},
            {"max_position_error_cells", grid * maxDx},
            {"rms_velocity_difference", std::sqrt(dv2 / dual.size())},
            {"relative_deformation_l2", std::sqrt(df2 / std::max(f2, 1e-30))},
            {"momentum_difference_per_unit_mass", glm::length(momentumDelta) / dual.size()}};
}
}

void benchmarkGrids(const std::filesystem::path &shaders, const std::filesystem::path &settings,
                    const std::filesystem::path &reportPath) {
    // Set up one headless workload with the same step size and count for each layout.
    const auto config = SimulationConfig::load(settings);
    if (config.kernel != "ck") throw std::runtime_error("grid comparison requires the CK kernel");
    const auto initial = config.loadParticles();
    const auto frames = uint32_t(std::ceil(config.seconds * config.fps));
    const float dt = config.timestep();
    const double simSeconds = static_cast<double>(frames) * config.stepsPerFrame * dt;
    VulkanContext context(nullptr, true);
    const auto device = context.properties();
    Json report{{"settings", config.json()}, {"gpu", device.deviceName.data()},
                {"driver_version", device.driverVersion}, {"validation", context.validationEnabled()},
                {"sync_validation", context.syncValidationEnabled()}, {"frames", frames},
                {"particles", initial.size()}, {"dt_seconds", dt},
                {"initial_group_motion", groupMotion(initial)},
                {"simulated_seconds", simSeconds}, {"warmup_steps", 4},
                {"timing_scope", "Headless fixed-step batches with per-frame GPU health checks. "
                                 "Final comparison readback, rendering and disk I/O are excluded."}};
    std::vector<Particle> dual;
    // Create and measure one layout at a time so their allocations do not overlap.
    for (auto storage : {GridStorage::Dual, GridStorage::Shared, GridStorage::Sparse}) {
        Simulation simulation(context, shaders, config, initial, storage);
        // Warm up GPU passes and allow the sparse pool to grow before timing.
        simulation.advance(4, dt);
        if (storage == GridStorage::Sparse)
            report["sparse_warmup"] = simulation.sparseStatistics();
        simulation.reset(initial);
        std::vector<double> physicsTimes, frameTimes;
        physicsTimes.reserve(frames);
        frameTimes.reserve(frames);
        float maxSpeed = 0;
        // Time physics first, then include the health check in a separate frame measurement.
        for (uint32_t frame = 0; frame < frames; ++frame) {
            const auto begin = Clock::now();
            simulation.advance(config.stepsPerFrame, dt);
            physicsTimes.push_back(milliseconds(begin));
            const auto health = simulation.health();
            frameTimes.push_back(milliseconds(begin));
            if (health.flags || !std::isfinite(health.maxSpeed))
                throw std::runtime_error("invalid benchmark state in " +
                                         std::string(simulation.gridBufferLabel()) + " mode at frame " +
                                         std::to_string(frame + 1));
            maxSpeed = std::max(maxSpeed, health.maxSpeed);
        }
        auto &mode = report["modes"][simulation.gridMode()];
        const double gpuMs = std::accumulate(simulation.gpuMilliseconds.begin(),
                                             simulation.gpuMilliseconds.end(), 0.0);
        mode = {{"solver_buffer_bytes", simulation.bufferMemory()}, {"substeps", simulation.substeps},
                {"mean_substep_gpu_ms", gpuMs / simulation.substeps},
                {"mean_physics_frame_gpu_ms", gpuMs / frames},
                {"physics_wall_ms_per_frame", timing(std::move(physicsTimes))},
                {"wall_ms_per_frame_with_health_check", timing(std::move(frameTimes))},
                {"max_particle_speed", maxSpeed}};
        mode["mean_substep_wall_ms"] =
            mode["physics_wall_ms_per_frame"]["mean"].get<double>() / config.stepsPerFrame;
        for (size_t i = 0; i < Simulation::stageNames.size(); ++i)
            mode["gpu_stage_ms_per_step"][Simulation::stageNames[i]] =
                simulation.gpuMilliseconds[i] / simulation.substeps;
        std::cout << simulation.gridBufferLabel() << ": " << simulation.bufferBytes() / 1048576.0
                  << " MiB | " << gpuMs / simulation.substeps << " ms GPU/step | "
                  << mode["wall_ms_per_frame_with_health_check"]["mean"] << " ms wall/frame\n";
        // Read particles after timing so the state comparison does not affect measured frame time.
        auto final = simulation.readParticles();
        mode["final_group_motion"] = groupMotion(final);
        if (storage == GridStorage::Dual) dual = std::move(final);
        else if (storage == GridStorage::Shared)
            report["final_state_difference"] = compareParticles(dual, final, config.grid);
        else {
            report["sparse_final_state_difference"] = compareParticles(dual, final, config.grid);
            mode["sparse_grid"] = simulation.sparseStatistics();
        }
    }
    report["validation_messages"] = context.validationMessages();
    if (context.validationMessages()) throw std::runtime_error("grid benchmark had Vulkan validation messages");
    std::filesystem::create_directories(reportPath.parent_path());
    std::ofstream out(reportPath);
    out.exceptions(std::ios::badbit | std::ios::failbit);
    out << report.dump(2) << '\n';
    std::cout << "Grid benchmark report: " << reportPath << '\n';
}
} // namespace commands
