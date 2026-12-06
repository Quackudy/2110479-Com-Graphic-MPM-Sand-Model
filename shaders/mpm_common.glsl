// std430 layout: every particle member occupies exactly 16 bytes.
struct Particle {
    vec4 position;
    vec4 velocity;
    vec4 f0; vec4 f1; vec4 f2;
    vec4 s0; vec4 s1; vec4 s2;
    vec4 plastic;
    vec4 c0; vec4 c1; vec4 c2;
};
// Particles persist across steps. The grid stores XYZ momentum or velocity and mass.
layout(std430, set=0, binding=0) buffer Particles { Particle particles[]; };
layout(std430, set=0, binding=1) buffer Grid { vec4 nodes[]; };
// The sparse lookup maps logical blocks to slots and slots back to logical blocks.
layout(std430, set=0, binding=4) buffer SparseIndex {
    uint activeBlocks, peakActiveBlocks, completedSteps, reserved;
    uint pages[];
};
// The CPU sends these settings with each dispatch. See Parameters in simulation_config.hpp.
layout(push_constant) uniform Parameters {
    uint particleCount, gridResolution, kernel, nodeCount;
    float dt, dx, particleMass, particleVolume;
    float shearModulus, lameLambda, gravity, boundaryCells;
    float sinFrictionAngle, massCutoff;
    uint gridPass, reserved;
    uint blockCapacity, batchStep, pageCount, blocksPerAxis;
} params;

const uint AllGrids = 0u, GridAOnly = 1u, GridBOnly = 2u;
// Reassemble the padded matrix columns stored in each particle.
mat3 deformation(Particle p) { return mat3(p.f0.xyz, p.f1.xyz, p.f2.xyz); }
mat3 stress(Particle p) { return mat3(p.s0.xyz, p.s1.xyz, p.s2.xyz); }
mat3 affine(Particle p) { return mat3(p.c0.xyz, p.c1.xyz, p.c2.xyz); }
bool validNode(ivec3 c) { return all(greaterThanEqual(c, ivec3(0))) && all(lessThan(c, ivec3(params.gridResolution))); }
// Resolve coordinates for dense grids and the sparse block pool.
bool sparseEnabled() { return params.blockCapacity != 0; }
bool poolOverflow() { return sparseEnabled() && activeBlocks > params.blockCapacity; }
uint blockKey(uvec3 b, uint g) {
    uint n = params.blocksPerAxis;
    return ((g*n + b.z)*n + b.y)*n + b.x;
}
uint gridWorkNodes() { return sparseEnabled() ? activeBlocks*64 : params.nodeCount; }
uvec3 sparseNodePosition(uint node) {
    uint n = params.blocksPerAxis;
    uint block = pages[params.pageCount + node/64];
    return 4*uvec3(block%n, (block/n)%n, (block/(n*n))%n) +
           uvec3(node%4, (node/4)%4, (node/16)%4);
}
uint nodeIndex(ivec3 c, uint g) {
    if (sparseEnabled()) {
        uvec3 coord = uvec3(c);
        uvec3 offset = coord % 4;
        return 64*pages[blockKey(coord/4,g)] + (offset.z*4 + offset.y)*4 + offset.x;
    }
    uint n = params.gridResolution;
    return ((g*n + uint(c.z))*n + uint(c.y))*n + uint(c.x);
}

// Flatten the two dispatch dimensions used for large grids.
uint gridInvocation(uint groupWidth) {
    return gl_GlobalInvocationID.x + gl_GlobalInvocationID.y * gl_NumWorkGroups.x * groupWidth;
}
