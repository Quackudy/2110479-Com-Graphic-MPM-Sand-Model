#include "common.hpp"
#include "simulation.hpp"
#include <fstream>
#include <stdexcept>

namespace commands {
// Run the Python evaluator for both standalone checks and offline calculation.
int runReferenceChecks(const std::filesystem::path &executable) {
    std::filesystem::remove(output / "evaluation.json");
    return platform::runProcess({EVALUATION_PYTHON, root / "tools/evaluate.py", executable,
                                 output / "evaluation.json"});
}

int evaluate(const std::filesystem::path &executable) {
    CalculationLock lock;
    return runReferenceChecks(executable);
}

namespace {
template <class T> void dump(const std::filesystem::path &file, const std::vector<T> &values) {
    std::ofstream out(file, std::ios::binary);
    out.exceptions(std::ios::badbit | std::ios::failbit);
    out.write(reinterpret_cast<const char *>(values.data()), values.size() * sizeof(T));
}
}

void fixtures(const std::filesystem::path &directory, const std::filesystem::path &shaders, bool healthOnly) {
    // Read a small particle fixture supplied by the Python evaluator.
    auto config = SimulationConfig::load(directory / "config.json");
    auto path = directory / "input.bin";
    auto bytes = std::filesystem::file_size(path);
    if (bytes == 0 || bytes % sizeof(Particle) || bytes > 4096 * sizeof(Particle))
        throw std::runtime_error("invalid fixture input");
    std::vector<Particle> input(bytes / sizeof(Particle));
    std::ifstream in(path, std::ios::binary);
    in.read(reinterpret_cast<char *>(input.data()), bytes);
    if (!in)
        throw std::runtime_error("fixture read failed");
    VulkanContext context(nullptr, true);
    Simulation simulation(context, shaders, config, input);
    auto health = simulation.health();
    Json healthResult{{"max_speed", health.maxSpeed}, {"flags", health.flags},
                      {"first_bad_particle", health.firstBadParticle},
                      {"validation_messages", context.validationMessages()}};
    std::ofstream(directory / "health.json") << healthResult.dump(2);
    if (healthOnly) {
        if (context.validationMessages()) throw std::runtime_error("health fixture validation errors");
        return;
    }
    simulation.stage(Simulation::Material, config.timestep());
    // Save pass outputs so the CPU reference can locate any transfer error.
    dump(directory / "material.bin", simulation.readParticles());
    simulation.stage(Simulation::Clear, config.timestep());
    simulation.stage(Simulation::P2G, config.timestep());
    dump(directory / "p2g.bin", simulation.readGrid());
    simulation.stage(Simulation::GridUpdate, config.timestep());
    dump(directory / "grid.bin", simulation.readGrid());
    simulation.stage(Simulation::G2P, config.timestep());
    dump(directory / "g2p.bin", simulation.readParticles());
    simulation.stage(Simulation::Material, config.timestep());
    dump(directory / "final.bin", simulation.readParticles());
    simulation.stage(Simulation::Clear, config.timestep());
    simulation.stage(Simulation::P2G, config.timestep());
    dump(directory / "second_p2g.bin", simulation.readGrid());
    simulation.stage(Simulation::GridUpdate, config.timestep());
    dump(directory / "second_grid.bin", simulation.readGrid());
    simulation.stage(Simulation::G2P, config.timestep());
    simulation.stage(Simulation::Material, config.timestep());
    dump(directory / "second_final.bin", simulation.readParticles());
    // Compare both alternate grid layouts against the dense two-step result.
    if (config.kernel == "ck") {
        // Check that changing storage preserves the live particle state.
        simulation.reset(input);
        simulation.stage(Simulation::Material, config.timestep());
        simulation.setGridStorage(GridStorage::Shared);
        simulation.advance(2, config.timestep());
        dump(directory / "reuse_final.bin", simulation.readParticles());
        simulation.setGridStorage(GridStorage::Sparse);
        dump(directory / "reuse_switched_final.bin", simulation.readParticles());
        simulation.setGridStorage(GridStorage::Dual);
        simulation.reset(input);
        simulation.stage(Simulation::Material, config.timestep());
        simulation.setGridStorage(GridStorage::Sparse);
        simulation.advance(2, config.timestep());
        if (simulation.substeps != 2)
            throw std::runtime_error("sparse retry changed the number of substeps");
        dump(directory / "sparse_final.bin", simulation.readParticles());
        std::ofstream(directory / "sparse.json") << simulation.sparseStatistics().dump(2);
    }
    Json metadata{{"gpu", context.properties().deviceName.data()},
                  {"validation", context.validationEnabled()},
                  {"sync_validation", context.syncValidationEnabled()},
                  {"validation_messages", context.validationMessages()}};
    std::ofstream(directory / "device.json") << metadata.dump(2);
    if (context.validationMessages())
        throw std::runtime_error("fixture validation errors");
}
} // namespace commands
