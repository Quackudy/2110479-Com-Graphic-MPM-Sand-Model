#pragma once
#include "simulation_config.hpp"
#include "vulkan_context.hpp"
#include <array>
#include <span>

class Simulation {
  public:
    enum Stage { Clear, P2G, GridUpdate, G2P, Material, ClearBlocks, ActivateBlocks };
    static constexpr std::array<const char *, 7> stageNames{
        "clear_grid", "p2g", "grid_update", "g2p", "material_update", "clear_blocks", "activate_blocks"};
    Simulation(VulkanContext &context, const std::filesystem::path &shaders,
               const SimulationConfig &config, const std::vector<Particle> &particles,
               GridStorage storage = GridStorage::Dual);
    ~Simulation();
    GridStorage gridStorage() const { return storage; }
    const char *gridMode() const;
    const char *gridBufferLabel() const;
    void setGridStorage(GridStorage mode);
    Json sparseStatistics() const;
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
    std::array<double, stageNames.size()> gpuMilliseconds{};
    uint64_t substeps = 0;

  private:
    VulkanContext &context;
    Parameters parameters;
    Buffer particles, grid, partial, healthBuffer, blockIndex;
    GridStorage storage = GridStorage::Dual;
    struct SparseStats { uint32_t active, peak, completed, reserved; };
    static_assert(sizeof(SparseStats) == sizeof(Health));
    uint32_t sparsePeakBlocks = 0, sparseGrowths = 0;
    uint64_t sparseStatusBytes = 0;
    void allocateGrid(GridStorage mode, uint32_t capacity);
    void copySparseStatus();
    uint64_t bufferPeakBytes = 0;
    void *healthMapped = nullptr;
    vk::raii::Pipeline healthPipeline = nullptr;
    vk::raii::DescriptorSetLayout descriptors = nullptr;
    vk::raii::DescriptorPool pool = nullptr;
    vk::raii::DescriptorSet set = nullptr;
    vk::raii::PipelineLayout layout = nullptr;
    std::vector<vk::raii::Pipeline> pipelines;
    vk::raii::QueryPool queries = nullptr;
    struct Pass { Stage stage; GridPass grid = GridPass::AllGrids; };
    void recordStage(Stage stage, GridPass gridPass = GridPass::AllGrids);
    void accumulateGpuTimings(std::span<const Pass> passes, uint32_t batch);
    void barrier();
};
