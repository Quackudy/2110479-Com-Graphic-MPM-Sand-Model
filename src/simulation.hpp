#pragma once
#include "simulation_config.hpp"
#include "vulkan_context.hpp"
#include <array>

class Simulation {
  public:
    enum Stage { Clear = 0, P2G = 1, GridUpdate = 2, G2P = 3, Material = 4 };
    static constexpr std::array<const char *, 5> stageNames{"clear_grid", "p2g", "grid_update",
                                                            "g2p", "material_update"};
    Simulation(VulkanContext &context, const std::filesystem::path &shaders,
               const SimulationConfig &config, const std::vector<Particle> &particles,
               bool reuseGrid = false);
    ~Simulation();
    bool reusesGrid() const { return reuseGrid; }
    const char *gridMode() const;
    const char *gridBufferLabel() const;
    void setGridReuse(bool reuse);
    Json bufferMemory() const;
    uint64_t bufferBytes() const;
    void advance(uint32_t steps, float dt);
    void stage(Stage stage, float dt);
    std::vector<Particle> readParticles();
    std::vector<glm::vec4> readGrid();
    struct Health {
        float maxSpeed;
        uint32_t flags, firstBadParticle, padding;
    };
    static_assert(sizeof(Health) == 16);
    Health health();
    const Buffer &particleBuffer() const { return particles; }
    void reset(const std::vector<Particle> &particles);
    std::array<double, 5> gpuMilliseconds{};
    uint64_t substeps = 0;

  private:
    VulkanContext &context;
    Parameters parameters;
    Buffer particles, grid, partial, healthBuffer;
    bool reuseGrid = false;
    uint64_t bufferPeakBytes = 0;
    void *healthMapped = nullptr;
    vk::raii::Pipeline healthPipeline = nullptr;
    vk::raii::DescriptorSetLayout descriptors = nullptr;
    vk::raii::DescriptorPool pool = nullptr;
    vk::raii::DescriptorSet set = nullptr;
    vk::raii::PipelineLayout layout = nullptr;
    std::vector<vk::raii::Pipeline> pipelines;
    vk::raii::QueryPool queries = nullptr;
    void recordStage(Stage stage, uint32_t gridPass = 0);
    void barrier();
};
