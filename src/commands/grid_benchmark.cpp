#include "commands.hpp"
#include "simulation.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <stdexcept>

namespace commands {
namespace {
using Clock = std::chrono::steady_clock;
constexpr uint32_t warmupSteps = 4, trials = 3;

double median(std::vector<double> samples) {
    std::sort(samples.begin(), samples.end());
    const size_t mid = samples.size() / 2;
    return samples.size() % 2 ? samples[mid] : (samples[mid - 1] + samples[mid]) / 2;
}

const char *modeName(GridStorage storage) {
    return storage == GridStorage::Sparse ? "sparse" : storage == GridStorage::Shared ? "shared" : "separate";
}
}

void benchmarkGrids(const std::filesystem::path &shaders, const std::filesystem::path &settings,
                    const std::filesystem::path &reportPath) {
    // Run the same headless workload for each layout; validation stays off so it cannot skew timing.
    const auto config = SimulationConfig::load(settings);
    if (config.kernel != "ck") throw std::runtime_error("grid comparison requires the CK kernel");
    const auto initial = config.loadParticles();
    const auto frames = uint32_t(std::ceil(config.seconds * config.fps));
    const float dt = config.timestep();
    VulkanContext context(nullptr, true, false, false);
    Json report{{"settings", config.json()}, {"gpu", context.properties().deviceName.data()},
                {"particles", initial.size()}, {"frames", frames}, {"dt_seconds", dt},
                {"steps_per_trial", frames * config.stepsPerFrame}, {"trials", trials}};
    // Create and measure one layout at a time so their allocations do not overlap.
    for (auto storage : {GridStorage::Dual, GridStorage::Shared, GridStorage::Sparse}) {
        Simulation simulation(context, shaders, config, initial, storage);
        const bool sparse = storage == GridStorage::Sparse;
        // Sparse runs every stage; the dense layouts stop before the block passes.
        const size_t stages = sparse ? Simulation::stageNames.size() : size_t(Simulation::ClearBlocks);
        // Warm up GPU passes and let the sparse pool grow before timing.
        simulation.advance(warmupSteps, dt);
        uint32_t peakBlocks = 0, growths = 0;
        auto recordSparse = [&] {
            const auto stats = simulation.sparseStatistics();
            peakBlocks = std::max(peakBlocks, stats["peak_active_blocks"].get<uint32_t>());
            growths += stats["pool_growths"].get<uint32_t>();
        };
        if (sparse) recordSparse();
        std::vector<double> wall, gpuTotal;
        std::vector<std::vector<double>> gpuStage(stages);
        for (uint32_t trial = 0; trial < trials; ++trial) {
            simulation.reset(initial);
            Clock::duration physics{};
            for (uint32_t frame = 0; frame < frames; ++frame) {
                const auto begin = Clock::now();
                simulation.advance(config.stepsPerFrame, dt);
                physics += Clock::now() - begin;
            }
            // Check the final state once, outside the timed region.
            const auto health = simulation.health();
            if (health.flags || !std::isfinite(health.maxSpeed))
                throw std::runtime_error(std::string("invalid benchmark state in ") + modeName(storage) +
                                         " mode, trial " + std::to_string(trial + 1));
            const double steps = double(simulation.substeps);
            wall.push_back(std::chrono::duration<double, std::milli>(physics).count() / steps);
            double total = 0;
            for (size_t i = 0; i < stages; ++i) {
                gpuStage[i].push_back(simulation.gpuMilliseconds[i] / steps);
                total += simulation.gpuMilliseconds[i];
            }
            gpuTotal.push_back(total / steps);
            if (sparse) recordSparse();
        }
        const auto memory = simulation.bufferMemory();
        auto &mode = report["modes"][modeName(storage)];
        mode["memory_bytes"] = {{"total", memory["total"]}, {"particles", memory["particles"]},
                                {"grid", memory["grid"]}, {"partial_transfer", memory["partial_transfer"]},
                                {"sparse_index", memory["sparse_index"]}};
        mode["gpu_ms_per_step"]["total"] = median(gpuTotal);
        for (size_t i = 0; i < stages; ++i)
            mode["gpu_ms_per_step"][Simulation::stageNames[i]] = median(gpuStage[i]);
        mode["wall_ms_per_step"] = median(wall);
        if (sparse)
            mode["sparse_blocks"] = {{"capacity", simulation.sparseStatistics()["capacity_blocks"]},
                                     {"peak_active", peakBlocks}, {"pool_growths", growths}};
        std::cout << modeName(storage) << ": " << memory["total"].get<double>() / 1048576.0 << " MiB | "
                  << mode["gpu_ms_per_step"]["total"] << " ms GPU/step | " << mode["wall_ms_per_step"]
                  << " ms wall/step\n";
    }
    std::filesystem::create_directories(reportPath.parent_path());
    std::ofstream out(reportPath);
    out.exceptions(std::ios::badbit | std::ios::failbit);
    out << report.dump(2) << '\n';
    std::cout << "Grid benchmark report: " << reportPath << '\n';
}
} // namespace commands
