# CK-MPM Vulkan sand

3D sand simulation using native Vulkan compute shaders and particle-sphere
rendering. Both live simulation and offline calculation use affine transfer
following the author's CUDA G2P2G implementation, with Drucker–Prager /
StVK-Hencky sand material.

Start with the [simulation walkthrough](docs/paper_math/simulation_walkthrough.pdf)
to follow one physics step through the C++ and shaders. The
[paper and mathematics guides](docs/paper_math/README.md) cover the equations
and their derivations.

## Read the code

Start at [src/main.cpp](src/main.cpp). It parses the arguments and calls one
command. Each command has its own file in `src/commands/`.

| If you want to understand… | Start here |
|---|---|
| How the three storage layouts are measured | [grid_benchmark.cpp](src/commands/grid_benchmark.cpp) |
| What happens in one live frame | [live.cpp](src/commands/live.cpp) |
| How an offline simulation saves a scene | [calculate.cpp](src/commands/calculate.cpp) |
| How the saved scene is played | [play.cpp](src/commands/play.cpp) |
| How the tests get data out of the GPU | [reference.cpp](src/commands/reference.cpp) |

For the research project, start with `benchmarkGrids()`. It loads the scene
once, then gives each layout its own solver with the same initial particles.
After a short warmup, it resets the particles and runs three timed trials.
Each trial calls `simulation.advance(steps, dt)` and checks particle health
once at the end, outside the timed region.
[Simulation::advance](src/simulation.cpp) selects the pass schedule and
dispatches the shaders in `shaders/`.

Follow the shaders in this order: [P2G](shaders/p2g.comp) writes particle
mass and momentum to the grid, [grid update](shaders/grid_update.comp)
computes node velocities, and [G2P](shaders/g2p.comp) writes the updated
particle state. [Material update](shaders/material_update.comp) computes the
sand stress used by the next step. Sparse mode first
[marks the blocks](shaders/activate_blocks.comp) these transfers will need.
Live runs use [the renderer](src/renderer.cpp) after the physics update.
Playback reads positions from [the scene cache](src/scene_cache.cpp).

## Requirements

- C++20 compiler, CMake 3.24+, Vulkan 1.3 SDK and `glslc`.
- GLFW 3.3+, GLM and nlohmann/json 3.10+. CMake uses installed packages when
  found (Arch: `pacman -S glfw glm nlohmann-json`); otherwise it downloads
  pinned versions (GLFW 3.4, GLM 1.0.1, nlohmann/json 3.11.3) at configure
  time, which needs network access and Git.
- GPU supporting Vulkan buffer float32 atomic addition, GPU timestamps, and at
  least five storage buffer bindings per compute stage.
- Python 3 with NumPy for numerical checks.
- A desktop display for interactive viewing; Khronos validation layers for
  the validation checks.
- Git and Git LFS. The author's CK-MPM repo is a submodule in
  `third_party/CK-MPM`; `run.py` fetches it and only the two sand-armadillo
  particle files it needs.

If you use clangd, configure the project once with `./run.py --help` or
`cmake -S . -B build`. With Ninja or Makefiles, CMake writes
`build/compile_commands.json`, which gives clangd the build's include paths
and flags. Restart clangd if it still shows errors from before configuration.

## Windows (experimental, not yet tested)

The C++ sources avoid POSIX-only calls (`src/platform.cpp` holds the Linux and
Windows variants), but the Windows path has not been built yet. Use a Developer
PowerShell for Visual Studio:

1. Install Visual Studio Build Tools (C++ workload), CMake 3.24+, Git with Git LFS,
   Python 3 and the LunarG Vulkan SDK (provides `glslc` and the validation layers).
   GLFW, GLM and nlohmann/json are downloaded automatically by CMake.
2. Run `py run.py live`. It fetches the assets, builds and launches; the
   other commands work the same way, e.g. `py run.py test`.

## Run

Run commands from this folder. `run.py` checks the required tools, fetches the
particle assets, then configures and builds the application before launching it.
On Windows use `py run.py ...` instead of `./run.py ...`.

```sh
./run.py live                    # Simulate and view using live.json
./run.py calculate               # Calculate sand.json, reusing one CK grid buffer
./run.py calculate --separate-grid-buffers   # Keep one dense buffer per CK grid
./run.py calculate --sparse-grid-buffers     # Keep only active blocks of both grids
./run.py calculate my.json       # Calculate a custom configuration
./run.py play                    # Replay the saved affine particle scene
./run.py evaluate                # Run numerical reference checks
./run.py benchmark-grids         # Compare CK grid modes headlessly
./run.py report-grids            # Build an HTML report from the saved benchmark results
```

To calculate and immediately replay:

```sh
./run.py calculate && ./run.py play
```

For a bounded viewing run, use `./run.py live --frames 180` or
`./run.py play --frames 180`.

## Controls

| Key | Action |
|---|---|
| Tab | Toggle mouse look |
| Click the buffer label / G | Switch CK buffer storage while live |
| WASD | Move camera |
| Q / E | Move down / up |
| Space | Pause / resume |
| R / Home | Reset live physics or restart saved playback |
| Left / Right | Seek saved playback by half a second |
| Esc | Close |

## CK grid memory and timing

All three storage modes process two staggered CK grids per physics step.
**Shared buffer** is the default for live and offline simulation. It processes
grid A, saves its contributions, then clears and reuses the same buffer for
grid B. **Separate buffers** keeps one dense buffer per grid. **Sparse blocks**
keeps the active blocks of both grids in one pool and grows the pool if the
sand reaches more blocks.

In live mode, click the buffer label in the top left or press **G** to cycle
through Shared buffer → Separate buffers → Sparse blocks. Press **Tab** to
release the cursor for clicking. Use `./run.py live --sparse-grid-buffers`
to start with sparse storage. Switching keeps the current
particle state and simulation time. The quadratic kernel uses one grid and has
no switch.

Pass `--separate-grid-buffers` or `--sparse-grid-buffers` to `calculate` to
select a different layout offline. All modes use the same saved scene format.
Calculation logs
include solver buffer bytes, GPU and wall time per substep and physics frame,
and wall time including snapshot work. Live logs break down timing by storage
mode and record the temporary memory peak while switching buffers.

Run `./run.py benchmark-grids my.json` to compare the modes without rendering
or replacing the saved scene. It runs the same initial state, timestep and
step count in all three modes with Vulkan validation off, and writes solver
memory plus median GPU and wall time per step over three trials to
`output/grid_benchmark/my.json`. The settings used in the
[grid storage benchmark](docs/grid_reuse_report.md) are in `benchmarks/`.
Run `./run.py report-grids` to turn the saved results into
`output/grid_benchmark/report.html`, a single page with charts that opens
without a server. Pass several JSON files or folders to put results from
more than one GPU in the same page.

## Live configuration

Edit [live.json](live.json), then restart the application. Config changes take
effect at startup without rebuilding. The main stepping controls are:

```json
{
  "particles_per_model": 40000,
  "dt": 0.0004,
  "steps_per_frame": 25
}
```

These entries belong in the existing configuration alongside its material,
grid and asset settings.

| Setting | Meaning |
|---|---|
| `particles_per_model` | Particles sampled from each of the two models; integer 1–255951. Total count is twice this value. |
| `dt` | Simulated seconds per numerical step. A positive value is used exactly in live mode; `0` selects the acoustic CFL timestep. |
| `steps_per_frame` | Physics steps per live update; integer 1–4096. |
| `grid` | Grid resolution along each axis; integer 16–256, subject to GPU buffer limits. |
| `kernel` | `ck` for two staggered grids, or `quadratic` for one grid. |
| `young_modulus` | Material stiffness; positive. |
| `poisson_ratio` | Elastic compression response; greater than −1 and less than 0.5. |
| `density` | Material density; positive. |
| `gravity` | Vertical gravitational acceleration; negative values pull downward. |
| `friction_angle` | Internal sand friction angle in degrees; greater than 0 and less than 90. |
| `cfl` | Factor for automatic timestep selection; greater than 0 and at most 0.5. |
| `boundary` | Thickness of sticky grid boundaries in domain units; at least `2/grid` and less than 0.2. |
| `assets` | Particle asset directory, resolved relative to the configuration file. |

Live mode runs the configured steps at the selected dt as fast as computation
and presentation allow. It selects mailbox or immediate presentation where
available, with FIFO as a platform fallback.

```
simulated seconds/frame = dt × steps_per_frame
simulation speed ≈ dt × steps_per_frame × measured FPS
```

For example, `dt=0.0004` and 25 steps advance 0.01 simulated seconds per frame.
At 60 FPS, simulation advances at approximately 0.6× real time. Increasing the
step count adds work per frame and may reduce FPS. Larger dt values advance
more time per step but can destabilize the solver.

The terminal periodically prints dt, steps/frame, simulated seconds/frame,
measured FPS and simulation speed, followed by a final summary on closing.
The window title also shows simulated time, FPS and speed.

Particles stay in GPU storage and the renderer reads their positions directly.
A GPU reduction checks finite state, domain and grid-stencil bounds and maximum
speed; the CPU reads its 16-byte summary. Invalid state stops the simulation
and reports error flags and the first affected particle index.

## Offline calculation and playback

[sand.json](sand.json) configures offline calculation. It uses the same asset,
material and grid settings, plus:

| Setting | Meaning |
|---|---|
| `seconds` | Requested simulation duration; greater than 0 and at most 300. |
| `fps` | Saved-frame sampling rate; integer 1–240. |
| `dt` | Automatic acoustic CFL step when zero; a positive override must satisfy the CFL limit. A particle-travel limit can reduce the step further. |

`calculate` runs numerical reference checks, simulates the scene and stores
sampled particle positions. It publishes one saved scene at
`output/scene.bin` by atomic replacement after a successful calculation.
A failed calculation preserves the previous completed scene. Only one offline
calculation runs at a time.

`play` streams and interpolates positions from the saved affine scene into
the particle renderer. Playback follows the saved sampling rate and supports
camera movement, pause, restart and seeking.

## Profiling and checks

`output/performance.jsonl` records settings, particle count, GPU information,
physics timings and run results. Five physics passes have GPU timestamp
measurements: clear grid, P2G, grid update, G2P and material update. Live reports
also include GPU-safety-check wall time, step counts, transfer byte counters,
rendered FPS and measured simulation speed. Evaluation results are written to
`output/evaluation.json`.

Run the tests with `run.py`:

```sh
./run.py test                   # all tests
./run.py test -LE gpu           # CPU-only subset (no GPU or display)
./run.py play --frames 120      # manual saved-scene playback check (after calculate)
```

`particle_render` also requires the Khronos validation layers
(`vulkan-validation-layers` on Arch) and fails without them.

Tests cover camera transforms, configuration validation, saved-scene replacement
and rollback, CK/quadratic transfer stages, affine-state reuse over two steps,
analytic translation/rotation/shear, GPU max-speed reduction and invalid-state
detection. Numerical checks require a suitable GPU; interactive checks also
require a desktop display.

NumPy supplies the CPU stage reference. The Taichi reference uses
`.venv-reference/bin/python` with packages from
[tools/requirements-reference.txt](tools/requirements-reference.txt). When the
CUDA toolkit and author source are available, CMake builds a reference executable
calling the author's material function and SVD. Missing optional references
are reported explicitly. These checks verify implementation behavior; they do
not establish full-scene equivalence to the author's fused CUDA solver.

The author source and assets use Apache-2.0; see
[the included license](licenses/CK-MPM-Apache-2.0.txt). AI assistance is recorded
in [AI_USE.md](AI_USE.md), and the project/prompt log is `../PROJECT_LOG.txt`.
