#include "simulation.hpp"
#include <algorithm>
#include <cstring>
#include <iostream>
#include <stdexcept>

// Create the solver's persistent buffers, shader bindings, pipelines, and timers.
Simulation::Simulation(VulkanContext &context, const std::filesystem::path &shaders,
                       const SimulationConfig &config, const std::vector<Particle> &initial,
                       GridStorage mode)
    : context(context),
      parameters(config.parameters(static_cast<uint32_t>(initial.size()), config.timestep())) {
    if (initial.empty())
        throw std::runtime_error("simulation has no particles");
    const auto limits = context.properties().limits;
    if (std::min(limits.maxPerStageDescriptorStorageBuffers,
                 limits.maxDescriptorSetStorageBuffers) < 5)
        throw std::runtime_error("simulation requires five compute storage buffer bindings");
    if (initial.size() * sizeof(Particle) > limits.maxStorageBufferRange)
        throw std::runtime_error("particles exceed GPU storage buffer limits");
    particles = context.createBuffer(initial.size() * sizeof(Particle),
                                     vk::BufferUsageFlagBits::eStorageBuffer |
                                         vk::BufferUsageFlagBits::eTransferDst |
                                         vk::BufferUsageFlagBits::eTransferSrc,
                                     vk::MemoryPropertyFlagBits::eDeviceLocal);
    healthBuffer = context.createBuffer(sizeof(Health), vk::BufferUsageFlagBits::eStorageBuffer |
                                                        vk::BufferUsageFlagBits::eTransferDst,
                                        vk::MemoryPropertyFlagBits::eHostVisible |
                                            vk::MemoryPropertyFlagBits::eHostCoherent);
    // Each binding number must match the corresponding storage buffer in the shaders.
    std::array<vk::DescriptorSetLayoutBinding, 5> bindings{};
    for (uint32_t i = 0; i < bindings.size(); ++i)
        bindings[i] = {i, vk::DescriptorType::eStorageBuffer, 1, vk::ShaderStageFlagBits::eCompute};
    vk::DescriptorSetLayoutCreateInfo di{};
    di.bindingCount = bindings.size();
    di.pBindings = bindings.data();
    descriptors = vk::raii::DescriptorSetLayout(context.device(), di);
    vk::DescriptorPoolSize size{vk::DescriptorType::eStorageBuffer, uint32_t(bindings.size())};
    vk::DescriptorPoolCreateInfo pi{};
    pi.flags = vk::DescriptorPoolCreateFlagBits::eFreeDescriptorSet;
    pi.maxSets = 1;
    pi.poolSizeCount = 1;
    pi.pPoolSizes = &size;
    pool = vk::raii::DescriptorPool(context.device(), pi);
    auto raw = *descriptors;
    vk::DescriptorSetAllocateInfo ai{};
    ai.descriptorPool = *pool;
    ai.descriptorSetCount = 1;
    ai.pSetLayouts = &raw;
    set = std::move(vk::raii::DescriptorSets(context.device(), ai).front());
    setGridStorage(mode);
    reset(initial);
    vk::PushConstantRange push{vk::ShaderStageFlagBits::eCompute, 0, sizeof(Parameters)};
    vk::PipelineLayoutCreateInfo li{};
    li.setLayoutCount = 1;
    li.pSetLayouts = &raw;
    li.pushConstantRangeCount = 1;
    li.pPushConstantRanges = &push;
    layout = vk::raii::PipelineLayout(context.device(), li);
    for (const auto *name : stageNames) {
        auto module = context.loadShader(shaders / (std::string(name) + ".comp.spv"));
        vk::ComputePipelineCreateInfo info{};
        info.stage = {{}, vk::ShaderStageFlagBits::eCompute, *module, "main"};
        info.layout = *layout;
        pipelines.emplace_back(context.device(), nullptr, info);
    }
    auto healthModule = context.loadShader(shaders / "particle_health.comp.spv");
    vk::ComputePipelineCreateInfo healthInfo{};
    healthInfo.stage = {{}, vk::ShaderStageFlagBits::eCompute, *healthModule, "main"};
    healthInfo.layout = *layout;
    healthPipeline = vk::raii::Pipeline(context.device(), nullptr, healthInfo);
    vk::QueryPoolCreateInfo qi{};
    qi.queryType = vk::QueryType::eTimestamp;
    qi.queryCount = 10 * 128;
    queries = vk::raii::QueryPool(context.device(), qi);
    healthMapped = healthBuffer.memory.mapMemory(0, sizeof(Health));
}
Simulation::~Simulation() {
    try {
        context.device().waitIdle();
        if (healthMapped)
            healthBuffer.memory.unmapMemory();
    } catch (const std::exception &e) {
        std::cerr << "Simulation shutdown: " << e.what() << '\n';
    }
}
namespace {
uint64_t allocationBytes(const Buffer &buffer) {
    return *buffer.handle ? buffer.handle.getMemoryRequirements().size : 0;
}
}
// Keep short report keys separate from the labels displayed to the user.
const char *Simulation::gridMode() const {
    return parameters.kernel != 0 ? "quadratic" : storage == GridStorage::Sparse ? "sparse" :
           storage == GridStorage::Shared ? "reuse" : "dual";
}
const char *Simulation::gridBufferLabel() const {
    return parameters.kernel != 0 ? "Quadratic buffer" :
           storage == GridStorage::Sparse ? "Sparse blocks" :
           storage == GridStorage::Shared ? "Shared buffer" : "Separate buffers";
}
// Count Vulkan buffer allocations for the solver, including reserved sparse capacity.
uint64_t Simulation::bufferBytes() const {
    return allocationBytes(particles) + allocationBytes(grid) + allocationBytes(partial) +
           allocationBytes(healthBuffer) + allocationBytes(blockIndex);
}
Json Simulation::bufferMemory() const {
    return {{"particles", allocationBytes(particles)}, {"grid", allocationBytes(grid)},
            {"partial_transfer", allocationBytes(partial)}, {"health", allocationBytes(healthBuffer)},
            {"sparse_index", allocationBytes(blockIndex)}, {"total", bufferBytes()},
            {"peak_including_mode_switch", bufferPeakBytes}};
}
Json Simulation::sparseStatistics() const {
    return {{"capacity_blocks", parameters.blockCapacity}, {"peak_active_blocks", sparsePeakBlocks},
            {"pool_growths", sparseGrowths}, {"status_readback_bytes", sparseStatusBytes}};
}
// Pick the initial grid allocation for the requested storage mode.
void Simulation::setGridStorage(GridStorage mode) {
    if (parameters.kernel != 0) mode = GridStorage::Dual;
    if (*grid.handle && mode == storage) return;
    const uint32_t side = (parameters.gridResolution + 3) / 4, pageCount = 2 * side * side * side;
    const uint32_t capacity = mode == GridStorage::Sparse
        ? std::min(pageCount, std::max(32u, (parameters.particleCount + 127) / 128)) : 0u;
    allocateGrid(mode, capacity);
}
// Replace grid and scratch buffers while preserving particle state.
void Simulation::allocateGrid(GridStorage mode, uint32_t capacity) {
    const uint32_t n = parameters.gridResolution;
    const uint32_t side = (n + 3) / 4, pageCount = 2 * side * side * side;
    const bool reuse = mode == GridStorage::Shared;
    const uint32_t nodes = capacity ? capacity * 64 :
        n * n * n * (parameters.kernel == 0 && !reuse ? 2 : 1);
    const auto gridBytes = vk::DeviceSize(nodes) * sizeof(glm::vec4);
    // Bind small valid placeholders for buffers unused by a storage mode.
    constexpr auto partialStride = 4 * sizeof(glm::vec4);
    const auto partialBytes = vk::DeviceSize(reuse ? parameters.particleCount : 1u) * partialStride;
    const auto blockIndexBytes = sizeof(SparseStats) +
        vk::DeviceSize(capacity ? pageCount + capacity : 0u) * sizeof(uint32_t);
    const auto limit = context.properties().limits.maxStorageBufferRange;
    if (gridBytes > limit || partialBytes > limit || blockIndexBytes > limit)
        throw std::runtime_error("grid storage exceeds GPU buffer limits; reduce grid resolution");

    context.device().waitIdle();
    auto newGrid = context.createBuffer(
        gridBytes, vk::BufferUsageFlagBits::eStorageBuffer | vk::BufferUsageFlagBits::eTransferSrc,
        vk::MemoryPropertyFlagBits::eDeviceLocal);
    auto newPartial = context.createBuffer(partialBytes, vk::BufferUsageFlagBits::eStorageBuffer,
                                           vk::MemoryPropertyFlagBits::eDeviceLocal);
    auto newIndex = context.createBuffer(
        blockIndexBytes, vk::BufferUsageFlagBits::eStorageBuffer | vk::BufferUsageFlagBits::eTransferDst |
                         vk::BufferUsageFlagBits::eTransferSrc,
        vk::MemoryPropertyFlagBits::eDeviceLocal);
    bufferPeakBytes = std::max(bufferPeakBytes, bufferBytes() + allocationBytes(newGrid) +
                                               allocationBytes(newPartial) + allocationBytes(newIndex));
    std::array<vk::DescriptorBufferInfo, 5> buffers{
        {{*particles.handle, 0, vk::DeviceSize(parameters.particleCount) * sizeof(Particle)},
         {*newGrid.handle, 0, gridBytes},
         {*healthBuffer.handle, 0, sizeof(Health)},
         {*newPartial.handle, 0, partialBytes},
         {*newIndex.handle, 0, blockIndexBytes}}};
    std::array<vk::WriteDescriptorSet, 5> writes{};
    for (uint32_t i = 0; i < writes.size(); ++i) {
        writes[i].dstSet = *set;
        writes[i].dstBinding = i;
        writes[i].descriptorCount = 1;
        writes[i].descriptorType = vk::DescriptorType::eStorageBuffer;
        writes[i].pBufferInfo = &buffers[i];
    }
    context.device().updateDescriptorSets(writes, {});
    std::swap(grid, newGrid);
    std::swap(partial, newPartial);
    std::swap(blockIndex, newIndex);
    parameters.nodeCount = nodes;
    parameters.blockCapacity = capacity;
    parameters.batchStep = 0;
    parameters.pageCount = pageCount;
    parameters.blocksPerAxis = side;
    storage = mode;
}
// Restore the starting particles and clear the accumulated timing counters.
void Simulation::reset(const std::vector<Particle> &initial) {
    if (initial.size() != parameters.particleCount)
        throw std::runtime_error("reset particle count differs");
    auto staging = context.createBuffer(
        initial.size() * sizeof(Particle), vk::BufferUsageFlagBits::eTransferSrc,
        vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent);
    context.writeBuffer(staging, initial.data(), initial.size() * sizeof(Particle));
    context.beginCommands();
    context.command().copyBuffer(*staging.handle, *particles.handle,
                                 vk::BufferCopy{0, 0, initial.size() * sizeof(Particle)});
    vk::MemoryBarrier2 mb{};
    mb.srcStageMask = vk::PipelineStageFlagBits2::eCopy;
    mb.srcAccessMask = vk::AccessFlagBits2::eTransferWrite;
    mb.dstStageMask = vk::PipelineStageFlagBits2::eComputeShader;
    mb.dstAccessMask = vk::AccessFlagBits2::eShaderRead | vk::AccessFlagBits2::eShaderWrite;
    vk::DependencyInfo dep{};
    dep.memoryBarrierCount = 1;
    dep.pMemoryBarriers = &mb;
    context.command().pipelineBarrier2(dep);
    context.submitAndWait();
    gpuMilliseconds.fill(0);
    substeps = 0;
    sparsePeakBlocks = 0;
    sparseStatusBytes = 0;
    sparseGrowths = 0;
}
// Make the outputs of one compute pass visible to the next pass.
void Simulation::barrier() {
    vk::MemoryBarrier2 mb{};
    mb.srcStageMask = vk::PipelineStageFlagBits2::eComputeShader;
    mb.srcAccessMask = vk::AccessFlagBits2::eShaderRead | vk::AccessFlagBits2::eShaderWrite;
    mb.dstStageMask = vk::PipelineStageFlagBits2::eComputeShader;
    mb.dstAccessMask = vk::AccessFlagBits2::eShaderRead | vk::AccessFlagBits2::eShaderWrite;
    vk::DependencyInfo dep{};
    dep.memoryBarrierCount = 1;
    dep.pMemoryBarriers = &mb;
    context.command().pipelineBarrier2(dep);
}
// Bind one shader and dispatch enough GPU threads for its input.
void Simulation::recordStage(Stage s, GridPass gridPass) {
    parameters.gridPass = gridPass;
    auto &cmd = context.command();
    cmd.bindPipeline(vk::PipelineBindPoint::eCompute, *pipelines[s]);
    cmd.bindDescriptorSets(vk::PipelineBindPoint::eCompute, *layout, 0, *set, {});
    cmd.pushConstants<Parameters>(*layout, vk::ShaderStageFlagBits::eCompute, 0, parameters);
    const uint32_t count = (s == Clear || s == GridUpdate) ? parameters.nodeCount :
                           s == ClearBlocks ? parameters.pageCount : parameters.particleCount;
    const uint32_t groups = (count + 127) / 128;
    // Keep every dispatch below Vulkan's portable group count limit per axis.
    const uint32_t rows = (groups + 65534) / 65535;
    cmd.dispatch((groups + rows - 1) / rows, rows, 1);
    barrier();
}
// Run a single dense pass for the numerical test fixtures.
void Simulation::stage(Stage s, float dt) {
    if (storage == GridStorage::Sparse)
        throw std::runtime_error("sparse grid storage requires a full substep");
    parameters.dt = dt;
    context.beginCommands();
    recordStage(s);
    context.submitAndWait();
}
// Copy the sparse pool counters to the host without reading particle data.
void Simulation::copySparseStatus() {
    auto &cmd = context.command();
    vk::MemoryBarrier2 mb{};
    mb.srcStageMask = vk::PipelineStageFlagBits2::eComputeShader;
    mb.srcAccessMask = vk::AccessFlagBits2::eShaderWrite;
    mb.dstStageMask = vk::PipelineStageFlagBits2::eCopy;
    mb.dstAccessMask = vk::AccessFlagBits2::eTransferRead;
    vk::DependencyInfo dep{};
    dep.memoryBarrierCount = 1;
    dep.pMemoryBarriers = &mb;
    cmd.pipelineBarrier2(dep);
    cmd.copyBuffer(*blockIndex.handle, *healthBuffer.handle, vk::BufferCopy{0, 0, sizeof(SparseStats)});
    mb.srcStageMask = vk::PipelineStageFlagBits2::eCopy;
    mb.srcAccessMask = vk::AccessFlagBits2::eTransferWrite;
    mb.dstStageMask = vk::PipelineStageFlagBits2::eHost;
    mb.dstAccessMask = vk::AccessFlagBits2::eHostRead;
    cmd.pipelineBarrier2(dep);
}
void Simulation::accumulateGpuTimings(std::span<const Pass> passes, uint32_t batch) {
    const uint32_t timestamps = uint32_t(passes.size()) + 1;
    const uint32_t count = batch * timestamps;
    std::vector<uint64_t> times(count);
    auto result = vkGetQueryPoolResults(
        static_cast<VkDevice>(*context.device()), static_cast<VkQueryPool>(*queries), 0, count,
        times.size() * 8, times.data(), 8, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
    if (result != VK_SUCCESS)
        throw std::runtime_error("cannot read GPU timestamps");
    const uint32_t bits = context.timestampBits();
    const uint64_t mask = bits == 64 ? UINT64_MAX : ((uint64_t(1) << bits) - 1);
    for (uint32_t k = 0; k < batch; ++k)
        for (uint32_t s = 0; s < passes.size(); ++s)
            gpuMilliseconds[passes[s].stage] +=
                double((times[timestamps * k + s + 1] - times[timestamps * k + s]) & mask) *
                                  context.properties().limits.timestampPeriod / 1e6;
}
// Select a substep schedule and process the requested steps in GPU batches.
void Simulation::advance(uint32_t steps, float dt) {
    parameters.dt = dt;
    using enum GridPass;
    static constexpr Pass separate[] = {
        {Clear}, {P2G}, {GridUpdate}, {G2P}, {Material}};
    static constexpr Pass shared[] = {
        {Clear, GridAOnly}, {P2G, GridAOnly}, {GridUpdate, GridAOnly}, {G2P, GridAOnly},
        {Clear, GridBOnly}, {P2G, GridBOnly}, {GridUpdate, GridBOnly}, {G2P, GridBOnly},
        {Material}};
    static constexpr Pass sparse[] = {
        {ClearBlocks}, {ActivateBlocks},
        {Clear}, {P2G}, {GridUpdate}, {G2P}, {Material}};
    const bool isSparse = storage == GridStorage::Sparse;
    const std::span<const Pass> passes = isSparse ? std::span<const Pass>(sparse) :
        storage == GridStorage::Shared ? std::span<const Pass>(shared) : std::span<const Pass>(separate);
    const uint32_t timestamps = uint32_t(passes.size()) + 1;
    while (steps) {
        const uint32_t batch = std::min(steps, 128u), count = batch * timestamps;
        context.beginCommands();
        context.command().resetQueryPool(*queries, 0, count);
        if (isSparse) {
            context.command().fillBuffer(*blockIndex.handle, 0, sizeof(SparseStats), 0);
            vk::MemoryBarrier2 mb{};
            mb.srcStageMask = vk::PipelineStageFlagBits2::eClear;
            mb.srcAccessMask = vk::AccessFlagBits2::eTransferWrite;
            mb.dstStageMask = vk::PipelineStageFlagBits2::eComputeShader;
            mb.dstAccessMask = vk::AccessFlagBits2::eShaderRead | vk::AccessFlagBits2::eShaderWrite;
            vk::DependencyInfo dep{};
            dep.memoryBarrierCount = 1;
            dep.pMemoryBarriers = &mb;
            context.command().pipelineBarrier2(dep);
        }
        // Record timestamps around each pass so wait time on the CPU stays separate.
        for (uint32_t k = 0; k < batch; ++k) {
            parameters.batchStep = k;
            context.command().writeTimestamp2(vk::PipelineStageFlagBits2::eAllCommands, *queries,
                                              timestamps * k);
            for (uint32_t s = 0; s < passes.size(); ++s) {
                recordStage(passes[s].stage, passes[s].grid);
                context.command().writeTimestamp2(vk::PipelineStageFlagBits2::eAllCommands,
                                                  *queries, timestamps * k + s + 1);
            }
        }
        if (isSparse) copySparseStatus();
        context.submitAndWait();
        accumulateGpuTimings(passes, batch);
        // Count completed steps and grow the sparse pool if the batch ran out of blocks.
        uint32_t finished = batch;
        if (isSparse) {
            SparseStats stats{};
            std::memcpy(&stats, healthMapped, sizeof(stats));
            sparseStatusBytes += sizeof(stats);
            sparsePeakBlocks = std::max({sparsePeakBlocks, stats.peak, stats.active});
            finished = stats.completed;
            if (finished > batch || (finished < batch && stats.active <= parameters.blockCapacity))
                throw std::runtime_error("invalid sparse-grid step counter");
            if (finished < batch) {
                if (stats.active > parameters.pageCount)
                    throw std::runtime_error("invalid sparse-grid active count");
                // The failed step and the remaining dispatches left the particles untouched.
                const uint32_t capacity = std::min(parameters.pageCount,
                    std::max(stats.active, 2 * parameters.blockCapacity));
                allocateGrid(GridStorage::Sparse, capacity);
                ++sparseGrowths;
            }
        }
        substeps += finished;
        steps -= finished;
    }
}
// Full particle readback is used by offline saves, benchmarks, and tests.
std::vector<Particle> Simulation::readParticles() {
    std::vector<Particle> result(parameters.particleCount);
    context.readBuffer(particles, result.data(), result.size() * sizeof(Particle));
    return result;
}
std::vector<glm::vec4> Simulation::readGrid() {
    if (storage == GridStorage::Sparse)
        throw std::runtime_error("readGrid requires dense grid storage");
    std::vector<glm::vec4> result(parameters.nodeCount);
    context.readBuffer(grid, result.data(), result.size() * sizeof(glm::vec4));
    return result;
}

// Reduce the current state to maximum speed, error flags, and the first invalid ID.
Simulation::Health Simulation::health() {
    // Wait before touching mapped storage that the previous GPU dispatch may
    // still own.
    context.beginCommands();
    const Health initial{0, 0, UINT32_MAX, 0};
    std::memcpy(healthMapped, &initial, sizeof(initial));
    vk::MemoryBarrier2 mb{};
    mb.srcStageMask = vk::PipelineStageFlagBits2::eHost |
                      vk::PipelineStageFlagBits2::eComputeShader |
                      vk::PipelineStageFlagBits2::eCopy;
    mb.srcAccessMask = vk::AccessFlagBits2::eHostWrite | vk::AccessFlagBits2::eShaderWrite |
                       vk::AccessFlagBits2::eTransferWrite;
    mb.dstStageMask = vk::PipelineStageFlagBits2::eComputeShader;
    mb.dstAccessMask = vk::AccessFlagBits2::eShaderRead | vk::AccessFlagBits2::eShaderWrite;
    vk::DependencyInfo dep{};
    dep.memoryBarrierCount = 1;
    dep.pMemoryBarriers = &mb;
    context.command().pipelineBarrier2(dep);
    context.command().bindPipeline(vk::PipelineBindPoint::eCompute, *healthPipeline);
    context.command().bindDescriptorSets(vk::PipelineBindPoint::eCompute, *layout, 0, *set, {});
    context.command().pushConstants<Parameters>(*layout, vk::ShaderStageFlagBits::eCompute, 0,
                                                parameters);
    context.command().dispatch((parameters.particleCount + 127) / 128, 1, 1);
    mb.srcStageMask = vk::PipelineStageFlagBits2::eComputeShader;
    mb.srcAccessMask = vk::AccessFlagBits2::eShaderWrite;
    mb.dstStageMask = vk::PipelineStageFlagBits2::eHost;
    mb.dstAccessMask = vk::AccessFlagBits2::eHostRead;
    context.command().pipelineBarrier2(dep);
    context.submitAndWait();
    Health result;
    std::memcpy(&result, healthMapped, sizeof(result));
    return result;
}
