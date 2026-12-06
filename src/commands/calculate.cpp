#include "common.hpp"
#include "scene_cache.hpp"
#include "simulation.hpp"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <numeric>

namespace commands {
void calculate(const std::filesystem::path &executable, const std::filesystem::path &configPath, GridStorage storage) {
    CalculationLock lock;
    Json log{{"started_utc", timestamp()},
             {"settings_file", std::filesystem::absolute(configPath).string()},
             {"status", "started"},
             {"backend", "Vulkan"},
             {"transfer", "affine"},
             {"scene", "sand_armadillo"}};
    auto begin = Clock::now();
    try {
        // Check the settings and numerical reference before starting the offline scene.
        const auto config = SimulationConfig::load(configPath);
        log["settings"] = config.json();
        const int evaluationStatus = runReferenceChecks(executable);
        log["evaluation"] = {{"status", "failed_to_run"}};
        {
            std::ifstream report(output / "evaluation.json");
            if (report)
                report >> log["evaluation"];
        }
        if (evaluationStatus)
            throw std::runtime_error("reference checks failed; see output/evaluation.json");
        // Run physics without a window or renderer.
        VulkanContext context(nullptr, true);
        log["gpu"] = {{"name", context.properties().deviceName.data()},
                      {"vendor_id", context.properties().vendorID},
                      {"device_id", context.properties().deviceID},
                      {"driver_version", context.properties().driverVersion},
                      {"api_version", context.properties().apiVersion},
                      {"validation", context.validationEnabled()},
                      {"sync_validation", context.syncValidationEnabled()}};
        const auto initial = config.loadParticles();
        Simulation simulation(context, executable.parent_path(), config, initial, storage);
        log["grid_mode"] = simulation.gridMode();
        log["solver_buffer_bytes"] = simulation.bufferMemory();
        const float maxDt = config.timestep();
        // Warm pipelines and allocations, then restore exactly the initial state.
        simulation.advance(4, maxDt);
        simulation.reset(initial);
        const uint32_t intervals = static_cast<uint32_t>(std::ceil(config.seconds * config.fps));
        const uint32_t frames = intervals + 1;
        const double duration = double(intervals) / config.fps;
        log["actual_simulated_seconds"] = duration;
        log["saved_frames"] = frames;
        log["particle_count"] = initial.size();
        log["sound_cfl_dt_seconds"] = maxDt;
        // Save positions at the requested frame rate, starting with the initial state.
        Json metadata{{"settings", config.json()},
                      {"created_utc", log["started_utc"]},
                      {"particle_count", initial.size()},
                      {"transfer", "affine"},
                      {"source", "author sand_armadillo assets and Drucker-Prager material"},
                      {"duration", duration},
                      {"grid_mode", simulation.gridMode()}};
        SceneCacheWriter cache(cachePath, static_cast<uint32_t>(initial.size()), frames, config.fps,
                               metadata);
        cache.append(initial);
        double physicsWall = 0, ioWall = 0;
        float maxSpeed = 1, minimumDt = maxDt, maximumDt = 0, maxObservedSpeed = 0;
        Json bounds;
        for (uint32_t frame = 1; frame < frames; ++frame) {
            // Also limit travel to 0.25 cell per substep based on the last saved frame.
            const float limit = std::min(maxDt, 0.25f / config.grid / std::max(maxSpeed, 1e-6f));
            const double requiredSteps = std::ceil((1.0 / config.fps) / limit);
            if (!std::isfinite(requiredSteps) || requiredSteps > 1000000)
                throw std::runtime_error(
                    "timestep requires too many substeps per frame; inspect settings/state");
            const uint32_t steps = static_cast<uint32_t>(requiredSteps);
            const float dt = static_cast<float>(1.0 / (config.fps * double(steps)));
            minimumDt = std::min(minimumDt, dt);
            maximumDt = std::max(maximumDt, dt);
            auto start = Clock::now();
            simulation.advance(steps, dt);
            physicsWall += elapsed(start);
            start = Clock::now();
            // Read and validate the snapshot before writing it to the cache.
            auto state = simulation.readParticles();
            glm::vec3 low(1e9f), high(-1e9f), center(0);
            maxSpeed = 0;
            for (const auto &p : state) {
                const float *values = reinterpret_cast<const float *>(&p);
                for (size_t i = 0; i < sizeof(Particle) / sizeof(float); ++i)
                    if (!std::isfinite(values[i]))
                        throw std::runtime_error(
                            "non-finite physics state; previous scene retained");
                for (int a = 0; a < 3; ++a)
                    if (p.position[a] < 1.5f / config.grid ||
                        p.position[a] > 1 - 1.5f / config.grid)
                        throw std::runtime_error("particle escaped safe interpolation domain; "
                                                 "reduce dt or increase resolution");
                low = glm::min(low, glm::vec3(p.position));
                high = glm::max(high, glm::vec3(p.position));
                center += glm::vec3(p.position);
                maxSpeed = std::max(maxSpeed, glm::length(glm::vec3(p.velocity)));
            }
            center /= float(state.size());
            maxObservedSpeed = std::max(maxObservedSpeed, maxSpeed);
            bounds = {{"min", {low.x, low.y, low.z}},
                      {"max", {high.x, high.y, high.z}},
                      {"center_of_mass", {center.x, center.y, center.z}},
                      {"max_particle_speed", maxSpeed}};
            cache.append(state);
            ioWall += elapsed(start);
            std::cout << "Frame " << frame << '/' << intervals
                      << " | t=" << double(frame) / config.fps << " | steps=" << steps
                      << " | max speed=" << maxSpeed << std::endl;
        }
        if (context.validationMessages())
            throw std::runtime_error(
                "Vulkan validation reported warnings/errors; previous scene retained");
        // Report compute timing separately from snapshot readback and disk writes.
        log["substeps"] = simulation.substeps;
        log["solver_buffer_bytes"] = simulation.bufferMemory();
        if (simulation.gridStorage() == GridStorage::Sparse)
            log["sparse_grid"] = simulation.sparseStatistics();
        log["dt_range_seconds"] = {minimumDt, maximumDt};
        log["physics_wall_seconds"] = physicsWall;
        log["snapshot_readback_check_write_seconds"] = ioWall;
        double gpuMs = std::accumulate(simulation.gpuMilliseconds.begin(),
                                       simulation.gpuMilliseconds.end(), 0.0);
        log["physics_gpu_seconds"] = gpuMs / 1000;
        log["mean_substep_gpu_ms"] = gpuMs / simulation.substeps;
        log["mean_substep_wall_ms"] = 1000 * physicsWall / simulation.substeps;
        log["mean_physics_frame_wall_ms"] = 1000 * physicsWall / intervals;
        log["mean_physics_frame_gpu_ms"] = gpuMs / intervals;
        log["mean_frame_with_snapshot_wall_ms"] = 1000 * (physicsWall + ioWall) / intervals;
        for (size_t s = 0; s < Simulation::stageNames.size(); ++s)
            log["profiling"][Simulation::stageNames[s]] = {
                {"total_gpu_ms", simulation.gpuMilliseconds[s]},
                {"mean_substep_gpu_ms", simulation.gpuMilliseconds[s] / simulation.substeps}};
        log["profiling_note"] =
            "GPU timestamps include barriers between passes; four warmup substeps excluded; "
            "rendering disabled; validation enabled when available";
        log["scene_checks"] = {{"all_saved_state_finite", true},
                               {"all_saved_particles_in_safe_domain", true},
                               {"validation_messages", context.validationMessages()},
                               {"final", bounds},
                               {"max_saved_particle_speed", maxObservedSpeed}};
        log["status"] = "success";
        log["finished_utc"] = timestamp();
        log["total_wall_seconds"] = elapsed(begin);
        log["cache_bytes"] =
            sizeof(CacheHeader) + metadata.dump().size() + uint64_t(frames) * initial.size() * 12;
        // Log before publishing, so a log write failure cannot overwrite the old scene.
        log["cache_publication"] = "pending_atomic_rename";
        logRun(log);
        cache.commit();
        logRun({{"started_utc", log["started_utc"]},
                {"status", "cache_published"},
                {"cache", cachePath.string()}});
        std::cout << "Saved " << cachePath << " (" << log["cache_bytes"]
                  << " bytes).\nPhysics GPU: " << gpuMs / 1000
                  << " s | physics wall: " << physicsWall
                  << " s | " << simulation.gridBufferLabel() << " | "
                  << simulation.bufferBytes() / 1048576.0 << " MiB solver buffers\n"
                  << "Mean: " << log["mean_substep_gpu_ms"] << " ms GPU/step | "
                  << log["mean_frame_with_snapshot_wall_ms"] << " ms wall/frame with snapshot"
                  << "\nPerformance log: " << output / "performance.jsonl"
                  << "\nRun ./run.py play to view.\n";
    } catch (const std::exception &e) {
        log["status"] = "failed";
        log["error"] = e.what();
        log["total_wall_seconds"] = elapsed(begin);
        log["finished_utc"] = timestamp();
        logRun(log);
        throw;
    }
}
} // namespace commands
