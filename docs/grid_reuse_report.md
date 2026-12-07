# CK-MPM grid storage benchmark

NVIDIA GeForce RTX 3060 Laptop GPU, Arch Linux, Release build, Vulkan
validation off. Settings are in [`benchmarks/`](../benchmarks): 511,902
armadillo particles, a fixed step of 0.000015 s, 10 frames of 125 steps
(1,250 steps, 0.01875 simulated seconds, per trial). Each layout runs 4 warmup
steps, then 3 trials from the same initial state. Times are medians over the
trials.

- **Memory** is the size Vulkan requires for the solver buffers: particles,
  grid, partial transfer, sparse index and health. Particles take 93.73 MiB in
  every layout. Sparse grid memory is the reserved pool, not only the active
  blocks.
- **GPU ms/step** sums the timestamps of every pass in one step, including
  the barriers between them.
- **Wall ms/step** is CPU time across `advance` calls divided by steps. The CPU
  waits for the GPU after every frame of 125 steps.

## Memory and time per step

| Grid | Layout | Total MiB | Grid MiB | Partial transfer MiB | GPU ms/step | Wall ms/step |
|---|---|---:|---:|---:|---:|---:|
| 64³ | Separate | 101.73 | 8.00 | 0.00 | 4.28 | 4.29 |
| 64³ | Shared | 128.98 | 4.00 | 31.24 | 5.53 | 5.54 |
| 64³ | Sparse | 97.68 | 3.91 | 0.00 | 5.71 | 5.73 |
| 128³ | Separate | 157.73 | 64.00 | 0.00 | 4.09 | 4.10 |
| 128³ | Shared | 156.98 | 32.00 | 31.24 | 4.95 | 4.96 |
| 128³ | Sparse | 97.90 | 3.91 | 0.00 | 4.40 | 4.42 |
| 256³ | Separate | 605.73 | 512.00 | 0.00 | 8.40 | 8.41 |
| 256³ | Shared | 380.98 | 256.00 | 31.24 | 9.11 | 9.12 |
| 256³ | Sparse | 103.58 | 7.81 | 0.00 | 4.00 | 4.01 |

Differences under 5% are within the measurement error (see below). At 64³,
Shared and Sparse are not distinguishable.

## GPU time per stage at 256³ (ms/step)

| Stage | Separate | Shared | Sparse |
|---|---:|---:|---:|
| Clear block lookup | — | — | 0.008 |
| Activate blocks | — | — | 0.187 |
| Clear grid | 1.670 | 1.671 | 0.014 |
| Particle to grid | 1.843 | 2.013 | 2.244 |
| Grid update | 3.397 | 3.393 | 0.032 |
| Grid to particle | 0.829 | 1.351 | 0.825 |
| Material update | 0.661 | 0.684 | 0.690 |

Shared-buffer stages sum the grid A and grid B passes.

## Sparse blocks

| Grid | Pool capacity | Peak active | Pool growths |
|---|---:|---:|---:|
| 64³ | 4,000 | 289 | 0 |
| 128³ | 4,000 | 1,060 | 0 |
| 256³ | 8,000 | 4,622 | 1 |

Growths include warmup. The 256³ pool grew once during warmup.

## Why these settings

**Taken from the CK-MPM author's sand-armadillo scene**
(`third_party/CK-MPM/tests/sand_armadillo/test_sand_armadillo.cuh`), so the
material and workload match the paper's:

| Key | Value | Source |
|---|---|---|
| `particles_per_model` | 255951 | `kParticleCount`; every point in each armadillo file |
| `young_modulus` | 10000 | `kE_ = 1e4` |
| `poisson_ratio` | 0.4 | `kNu_ = 0.4f` |
| `density` | 2 | `kRho_ = 2.0f` |
| `gravity` | −2 | `GetGravityImpl()` |
| `cfl` | 0.5 | `kCfl_ = 0.5f` |
| initial z velocity | ±0.5 | the scene's initial velocities, set in `loadParticles` |
| `grid` 256 | | `kDx_ = 1/256` |

**Chosen for this benchmark**

| Key | Value | Reason |
|---|---|---|
| `grid` 64, 128 | | Added to show where each layout wins. Sparse costs more than the dense layouts at 64³ and less at 256³. |
| `dt` | 0.000015 | The solver rejects steps above `cfl / grid / sound speed`, which is 1.89e-5 at 256³. The author's scene uses 5e-5, which this check rejects at 128³ and 256³. One `dt` is used for every grid so all three simulate the same motion. |
| `boundary` | 1/24 | Must be at least `2 / grid` (0.031 at 64³). 1/24 passes at every grid, so the walls sit at the same place in each. Not taken from the author's scene. |
| `friction_angle` | 30 | Not taken from the author's scene, which sets none that we found. A moderate sand friction angle. |
| `steps_per_frame`, `fps`, `seconds` | 125, 10, 1 | `ceil(seconds × fps)` = 10 frames of 125 steps, which is 1,250 steps. `seconds` and `fps` only set the frame count here; simulated time is steps × `dt`. |

**Why 1,250 steps per trial.** A longer run does not change the result much.
A separate one-off run (not part of the repo) simulated 0.5 s (31,250 steps) at
128³ with `dt` = 1.6e-5, and at 256³ for sparse only. It showed:

- The mean GPU time per step over the whole 0.5 s was 4.00, 5.06 and 4.47 ms
  for Separate, Shared and Sparse at 128³, and 3.98 ms for Sparse at 256³.
  The mean over only the first 0.02 s was within 4% of these (−3.9% to
  +2.5%). The armadillos collide at about 0.17 s, so this covers a short
  period before the collision.
- Sparse peak active blocks at 128³ rose from 1,060 to 1,109 and stopped
  changing after about 0.15 s. The pool capacity did not change after warmup
  at either grid, so memory does not depend on run length.
- A sustained run reads Shared and Sparse about 5% slower than the short
  benchmark. We did not find the cause.

Five repeats of an earlier 96-step benchmark at 128³ varied by about 1%.
Two full runs of the current settings agreed within 1% everywhere except
Shared at 64³, which read 5.82 and 5.53 ms. 1,250 steps per trial keeps the
time to about 3 minutes for all three grids, and 3 trials give a median that
ignores one outlier. Running longer would not reduce the measurement error
below the 2–5% offset above.

## Reproducing

```sh
./run.py benchmark-grids benchmarks/grid_64.json
./run.py benchmark-grids benchmarks/grid_128.json
./run.py benchmark-grids benchmarks/grid_256.json
```

Each run writes `output/grid_benchmark/grid_<N>.json`, which records the GPU
name. Expect about 3 minutes for all three on the GPU above. Results from
another GPU are not comparable with these tables.
