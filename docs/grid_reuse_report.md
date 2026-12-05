# CK-MPM grid reuse benchmark

At (256^3) with 511,902 particles, reusing one grid reduced the measured
allocation for the solver buffers from **605.73 to 380.98 MiB** (37.1%).
A physics step took **10.52 → 11.49 ms** on the GPU (9.2% longer).
The experiment implements the independent grid processing suggested in
[CK-MPM, §6.2.1](https://arxiv.org/html/2412.10399v4#S6.SS2.SSS1).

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

Grid nodes hold three momentum/velocity components and mass (16 bytes per
node). The first grid's partial sum takes 64 bytes per particle with the padded
GLSL storage layout. At small resolutions this additional allocation can exceed
the grid buffer it replaces. At (256^3), the second grid would take 256 MiB
and the scratch buffer takes 31.24 MiB. The paper uses sparse CUDA grids.
The measurements below compare two dense Vulkan layouts on the same GPU.

## Full-size armadillos

RTX 4060 Laptop GPU, Release build, Vulkan and synchronization validation enabled.
Both modes use the same 511,902 armadillo points, opposing initial speeds of
0.5, (E=10^4), (
u=0.4), density 2, friction 30°, gravity −2, boundary
thickness (1/24), and a fixed step of 0.000015 s. Four warmup steps were
discarded and the initial state restored before timing. Each trial advances
6 frames of 16 substeps each, or 0.00144 simulated seconds. The timing entries
are medians of three trials per resolution, with dual then reuse in each trial.

| Resolution | Solver MiB, dual → reuse | MiB saved | GPU ms/step, dual → reuse | Physics wall ms/frame, dual → reuse | Wall ms/frame with health check, dual → reuse |
|---|---:|---:|---:|---:|---:|
| (64^3) | 101.73 → 128.98 | −27.24 | 4.31 → 5.50 | 69.91 → 89.88 | 70.82 → 90.83 |
| (128^3) | 157.73 → 156.98 | 0.76 | 4.30 → 5.43 | 69.95 → 88.54 | 70.95 → 89.67 |
| (256^3) | 605.73 → 380.98 | **224.76** | 10.52 → 11.49 | 169.59 → 185.37 | 170.62 → 186.43 |

At (256^3), the median trial p95 frame wall times including health checks
were **180.19 → 196.68 ms**. Each trial had six frames, so this p95 is
effectively the slowest frame in each trial.

| GPU stage at (256^3) (ms/step) | Dual | Reuse |
|---|---:|---:|
| Clear grid | 2.254 | 2.220 |
| Particle to grid | 1.773 | 1.986 |
| Grid update | 4.859 | 4.776 |
| Grid to particle | 0.870 | 1.728 |
| Material update | 0.765 | 0.780 |

Stage medians are taken independently. GPU timestamps include barriers and
sum both passes in reuse mode. The extra gather and recomputation show up
mostly in grid-to-particle time. The allocation totals include particles,
grid, scratch and the health buffer, using the allocation size Vulkan requires.
They exclude render targets, driver allocations and staging during upload or
readback. Live switching keeps the old buffers until the new ones are ready,
so it temporarily needs both layouts. The live log records that peak.

## Agreement through a collision

The short full-size trials end before the collision. A separate (64^3) run
used 80,000 particles, a 0.000075 s step and 9,000 steps (0.675 simulated
seconds). Each armadillo's average Z velocity reversed sign in both modes.
The final RMS position difference was **0.00056 grid cells** and the largest
particle displacement difference was **0.00304 cells**. Relative deformation
gradient L2 difference was **0.018%**. Both modes passed the GPU health checks
with zero Vulkan validation messages. The worst RMS position difference across
the short trials was (7.8\times10^{-8}) cells.

This is a comparison between executions of the same Vulkan equations. Small
differences can accumulate because particle-to-grid atomic sums run in a
different floating-point order. The full-size collision was not measured.

## Offline and live checks

All five CTest tests passed on Linux. The numerical fixtures compare positions,
velocities, affine matrices, deformation and stress after two substeps, and
verify that replacing the grid buffers preserves the particle state exactly.

A (64^3) offline smoke test with 8,192 particles saved the initial state and
one simulated frame in each mode. Both caches reported the requested grid mode
and played successfully. The single-frame wall times including snapshots were
111 ms (dual) and 132 ms (reuse). Those timings serve as an end-to-end check
with file output enabled.

A 360-frame live smoke test used (64^3), 80,000 particles, a 0.0004 s step,
and 25 substeps per frame. Two mouse clicks switched reuse → dual → reuse
without resetting. The reported two switches took 1.83 ms of wall time combined,
and peak solver allocations during a switch reached 31.53 MiB.

| Live mode | Active frames | Solver MiB | GPU ms/step | Physics wall ms/frame | Wall ms/rendered frame |
|---|---:|---:|---:|---:|---:|
| Dual | 48 | 22.65 | 0.524 | 15.34 | 16.58 |
| Reuse | 312 | 23.53 | 0.588 | 17.57 | 19.14 |

The live numbers cover different parts of one trajectory. The matched headless
trials above provide the controlled comparison.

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

For offline end-to-end timing, run `calculate` with and without
`--separate-grid-buffers`. The performance log records wall time per simulated
frame before and after snapshot readback, checking and writing. For live runs,
the same log records per-mode GPU step time, physics wall time per update,
and wall time per active rendered frame. Switch overhead gets its own timing.
Use identical initial states and settings for a controlled A/B comparison.
