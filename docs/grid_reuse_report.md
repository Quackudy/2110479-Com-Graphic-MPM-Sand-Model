# CK-MPM grid storage benchmark

At (256^3) with 511,902 particles, the sparse layout lowered solver
allocations from **606 MiB (separate dense buffers)** or **381 MiB (shared
dense buffer)** to **104 MiB**. GPU step time was **4.05 ms** with sparse
blocks, **10.19 ms** with separate dense buffers, and **10.93 ms** with a
shared dense buffer. At (64^3), separate dense buffers were faster.
The one-buffer variant implements the independent grid processing suggested
in [CK-MPM, §6.2.1](https://arxiv.org/html/2412.10399v4#S6.SS2.SSS1).
The paper's CUDA implementation already uses sparse blocks.

## What changes

**Separate buffers** (dual in the benchmark JSON) stores both grids and runs
one dispatch for each of clear, particle-to-grid, grid update, grid-to-particle
and material update.
**Shared buffer** (reuse in the JSON) runs the first four passes for grid A,
then repeats them for grid B using the same grid buffer. Grid A saves the weighted velocity and affine
velocity moment (B_A) per particle. Grid B adds to those sums and calculates
the combined position moment (D_A + D_B) from weights and offsets.
The solver updates velocity, deformation, position and material once, after
both grids have used the old particle state.

**Sparse blocks** keeps both grids in a packed pool of (4×4×4) node
blocks. It identifies the blocks touched by either grid's particle transfer
before P2G. A lookup table maps each logical block coordinate to a pool slot.
Clear and grid update operate on that pool and G2P gathers from both grids.
This avoids the per-particle partial sums used by the shared buffer.

The pool grows when a substep needs more slots. In that case the solver leaves
the particles at the last completed substep, reads a 16-byte status record,
allocates a larger pool, and retries. The next submission starts again from
the same particle positions for the failed step. The status readback happens
once per submitted batch, including batches that fit. Allocation totals
include both the reserved pool capacity and the block lookup tables.

Grid nodes hold three momentum/velocity components and mass (16 bytes per
node). The first grid's partial sum takes 64 bytes per particle with the padded
GLSL storage layout. At small resolutions this additional allocation can exceed
the grid buffer it replaces. At (256^3), the second grid would take 256 MiB
and the scratch buffer takes 31.24 MiB. The paper uses sparse CUDA grids.
The comparisons below measure the storage layouts in the same Vulkan solver.

## Full-size armadillos

RTX 4060 Laptop GPU, Release build, with Vulkan and synchronization validation
enabled. All layouts use the same 511,902 armadillo points, opposing initial
speeds of 0.5, (E=10^4), (
u=0.4), density 2, friction 30°, gravity −2,
boundary thickness (1/24), and a fixed step of 0.000015 s. The first four
steps warm up each layout and prepare its pool, then the initial particle state
is restored. Each timed trial advances six frames of 16 substeps, or 0.00144
simulated seconds. Timing entries are medians of three trials, each running
separate, shared, then sparse in that order.

| Resolution | Layout | Solver MiB | GPU ms/step | Wall ms/frame with health check |
|---|---|---:|---:|---:|
| (64^3) | Separate | 101.73 | 4.39 | 72.42 |
| (64^3) | Shared | 128.98 | 5.70 | 93.80 |
| (64^3) | Sparse | 97.68 | 6.12 | 100.18 |
| (128^3) | Separate | 157.73 | 4.45 | 73.38 |
| (128^3) | Shared | 156.98 | 5.35 | 88.78 |
| (128^3) | Sparse | 97.90 | 4.72 | 77.97 |
| (256^3) | Separate | 605.73 | 10.19 | 165.51 |
| (256^3) | Shared | 380.98 | 10.93 | 177.90 |
| (256^3) | Sparse | **103.58** | **4.05** | **67.72** |

At (256^3), the sparse layout allocated **82.9% less solver memory** than
separate buffers and **72.8% less** than the shared buffer. The warmup grew
the sparse pool once from 4,000 to 8,000 slots. Over the timed steps, a peak
of 4,592 blocks were active across both grids. Of the 103.58 MiB allocated,
93.73 MiB stored particles, 7.81 MiB held the reserved grid pool, and 2.03 MiB
held the sparse index. The sparse solver peak during the warmup reallocation
was 109.50 MiB. The median trial p95 frame wall times including health checks
at (256^3) were 176.93 ms (separate), 179.36 ms (shared), and 69.02 ms
(sparse). With six frames per trial, the p95 is the slowest frame.

| GPU stage at (256^3) (ms/step) | Separate | Shared | Sparse |
|---|---:|---:|---:|
| Clear block lookup | — | — | 0.007 |
| Activate blocks | — | — | 0.175 |
| Clear grid | 2.168 | 2.084 | 0.009 |
| Particle to grid | 1.725 | 1.942 | 2.230 |
| Grid update | 4.669 | 4.477 | 0.025 |
| Grid to particle | 0.912 | 1.706 | 0.825 |
| Material update | 0.735 | 0.723 | 0.724 |

Stage medians are taken independently. GPU timestamps include barriers and sum
the two passes in shared mode. Sparse storage adds work to mark and look up
blocks, but reduces clearing and grid updates substantially at high resolution.
At (64^3), the dense grid is already cheap to clear and update, so that extra
work makes the sparse step slower.

Allocation totals use the sizes Vulkan requires for particles, grids, partial
transfers, sparse index and health buffer. They exclude render targets, driver
allocations and upload/readback staging. Live switching and pool growth
temporarily retain the old buffers until new allocations are ready. The live
log includes this peak.

## Agreement through a collision

The full-size timing trials end before the collision. A separate (64^3) run
used 80,000 particles, a 0.000075 s step, and 9,000 steps (0.675 simulated
seconds). Each armadillo's average Z velocity reversed sign in all three
layouts. The comparison matches particle IDs at the last simulated frame.

| Compared with separate buffers | RMS position difference (cells) | Largest position difference (cells) | Relative deformation gradient L2 difference |
|---|---:|---:|---:|
| Shared buffer | 0.00059 | 0.00318 | 0.0188% |
| Sparse blocks | 0.00050 | 0.00296 | 0.0177% |

All layouts passed GPU health checks with zero Vulkan validation messages.
The worst sparse RMS position difference across the short full-size trials
was (7.0×10^{-8}) cells. Small differences can accumulate because
particle-to-grid atomics can add contributions in a different floating-point
order. The full-size collision was not measured.

A (65^3) check with 8,192 particles also exercised a grid whose resolution
is not a multiple of four. The sparse pool grew in warmup and again during
the timed steps (263 → 526 slots). The final positions matched the separate
layout at float32 precision, and Vulkan validation emitted no messages.

## Offline and live checks

All five CTest tests passed on Linux. The numerical fixtures compare particle
positions, velocities, affine matrices, deformation and stress after two
substeps, and force a sparse pool resize. They also verify that changing
storage preserves the particle state exactly.

An offline smoke test saved and played a sparse CK scene with 8,192 particles.
The cache used the same format as the two dense layouts. A 250-frame live run
started directly in sparse mode and cycled through all three layouts using the
button. It recorded three switches, zero resets, zero validation messages,
and no particle readback. Its sparse pool held up to 570 active blocks. Linux
was tested on the RTX 4060 Laptop GPU. Windows was not tested.

## Reproducing the measurements

Run `./run.py benchmark-grids my.json` and save
`output/grid_reuse_benchmark.json` after each trial. Start from `sand.json`
and set the values from the workload table. Point `assets` to the asset
directory relative to your settings file. For the benchmark command,
`ceil(seconds × fps)` gives the number of timed frames and
`dt × steps_per_frame` gives the simulated time in each frame. Offline
`calculate` instead chooses the number of substeps needed for each output frame.

| Settings key | Full-size timing | Collision check |
|---|---:|---:|
| `grid` | 64, 128, 256 | 64 |
| `particles_per_model` | 255951 | 40000 |
| `dt` | 0.000015 | 0.000075 |
| `steps_per_frame` | 16 | 300 |
| `fps` | 24 | 50 |
| `seconds` | 0.25 | 0.60 |
| `young_modulus` | 10000 | 10000 |
| `poisson_ratio` | 0.4 | 0.4 |
| `density` | 2 | 2 |
| `gravity` | −2 | −2 |
| `friction_angle` | 30 | 30 |
| `cfl` | 0.5 | 0.5 |
| `boundary` | 0.041666666666666664 | 0.041666666666666664 |
| `kernel` | ck | ck |

For offline end-to-end timing, run `calculate` with either storage flag or
with the shared-buffer default. The performance log records wall time per
simulated frame before and after snapshot readback, checking and writing.
For live runs, it records per-mode GPU step time, physics wall time per
update, and wall time per active rendered frame. Live switches are timed
separately. Use the same initial state and settings for a controlled comparison.
