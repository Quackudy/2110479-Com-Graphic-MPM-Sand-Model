#set document(title: "Follow one CK-MPM step")
#set page(paper: "a4", margin: (x: 17mm, y: 17mm), numbering: "1")
#set text(font: "DejaVu Sans", size: 10pt, fill: rgb("#17252d"))
#set par(leading: 0.55em)
#set heading(numbering: none)
#show heading.where(level: 1): set text(size: 23pt, fill: rgb("#154853"))
#show heading.where(level: 2): set text(size: 13pt, fill: rgb("#154853"))
#show raw: set text(font: "DejaVu Sans Mono", size: 8pt)

#let excerpt(path, first, last: none) = {
  let lines = read("../../" + path).split("\n")
  let from = lines.position(line => line.trim() == first)
  assert(from != none, message: "Missing start line in " + path + ": " + first)
  let selected = lines.slice(from)
  let end = if last == none { 0 } else { selected.position(line => line.trim() == last) }
  assert(end != none, message: "Missing end line in " + path + ": " + last)
  let code = selected.slice(0, end + 1)
  let indent = calc.min(..code.filter(line => line.trim() != "").map(line => line.match(regex("^ *")).text.len()))
  let label = if end == 0 { "line " + str(from + 1) } else { "lines " + str(from + 1) + "–" + str(from + end + 1) }
  block(width: 100%, fill: rgb("#f0f5f6"), inset: (x: 9pt, y: 7pt), breakable: false)[
    #text(size: 8pt, weight: "bold", fill: rgb("#154853"))[#path · #label]
    #v(3pt)
    #raw(code.map(line => if line.trim() == "" { "" } else { line.slice(indent) }).join("\n"), lang: if path.ends-with(".cpp") { "cpp" } else { "glsl" }, block: true)
  ]
}

= Follow one CK-MPM step

From `./run.py benchmark-grids`, `src/main.cpp` calls `benchmarkGrids`
in `src/commands/grid_benchmark.cpp`. The benchmark starts each of the
three storage layouts from the same initial particles and calls the same
solver to advance them. Follow the highlighted call into `src/simulation.cpp`.

#excerpt("src/commands/grid_benchmark.cpp",
  "simulation.advance(config.stepsPerFrame, dt);")

The initial positions come from the two sand-armadillo point clouds.
`SimulationConfig::loadParticles` in `src/simulation_config.cpp` samples both
clouds and gives them opposite velocities.

A *step* advances simulated time by `dt`. A *frame* can group several
steps. For example, `live.json` requests 25 steps at `dt = 0.0004` seconds,
so each unpaused frame advances 0.01 simulated seconds. The frame also
handles input, checks the state, and displays it, so its wall-clock duration
is a separate measurement.

== What moves between the particle and grid?

The particles move with the sand (the Lagrangian view). The grid stays
fixed in space (the Eulerian view) and lets nearby particles exchange
momentum. Each particle deposits into nearby nodes, the nodes change under
gravity and wall constraints, then the particles use the new node velocities
to move and deform.

#block(width: 100%, fill: rgb("#e5f0f1"), inset: 10pt)[
  *Clear grid → P2G → Grid update → G2P → Sand material update*
]

#table(
  columns: (1fr, 2.2fr),
  inset: 8pt,
  stroke: (bottom: 0.5pt + rgb("#b8c9cd")),
  table.header([*Buffer*], [*What it holds*]),
  [`particles[]`],
  [Persistent state. Position $x$, velocity $v$, local velocity variation $C$,
   elastic deformation $F$, stress, and a plastic history value.],
  [`nodes[]`],
  [Temporary values. Each node has four numbers. `xyz` hold momentum during P2G
   and velocity after grid update. `w` holds mass.],
)

Look for these two arrays in `shaders/mpm_common.glsl`. The CPU declaration
of a particle is in `src/simulation_config.hpp`.

== Where does the CPU hand off to the GPU?

In `src/simulation.cpp`, `Simulation::advance` selects a list of passes and
repeats it once per step. `recordStage` binds the shader and its buffers,
passes in values such as `dt` and grid spacing `dx`, and dispatches its threads.
A barrier after each pass makes its writes visible to the next pass.

#pagebreak()

= Clear the grid and deposit particles

== 1. Clear mass and momentum

The grid receives fresh contributions every step. Each thread zeros one node
before any particles start adding to it.

#excerpt("shaders/clear_grid.comp",
  "uint i=gridInvocation(gl_WorkGroupSize.x);",
  last: "if (!poolOverflow() && i<gridWorkNodes()) nodes[i]=vec4(0);")

== 2. P2G spreads mass and momentum to nearby nodes

P2G means *particle to grid*. Away from the walls, each particle visits
eight nearby nodes on each of the two shifted grids, for 16 node visits.
Both transfers use the same compact kernel (CK) through `interpolation`
and `kernelWeight`.

#excerpt("shaders/interpolation.glsl",
  "float shift = grid == 0 ? -0.25 : 0.25;",
  last: "weights = mat3(w, vec3(1)-w, vec3(0));")

`xp` is the particle's position in grid cells and `d` is its fractional
position between a lower and upper node on each axis. The sine formula
gives the lower node's weight and `1-w` gives the upper one's weight.
`kernelWeight` multiplies the three axis weights to get the weight of a 3D node.
At the midpoint on an axis, both weights are 0.5.

#excerpt("shaders/p2g.comp",
  "mat3 contribution=params.step.z*affine(particle)",
  last: "-params.step.x*params.step.w*inverseMoment(particle.position.xyz)*stress(particle);")

#excerpt("shaders/p2g.comp",
  "float weight=kernelWeight(o,w);",
  last: "vec3 momentum=weight*(params.step.z*particle.velocity.xyz+contribution*r);")

Here `params.step.z` is particle mass, `params.step.x` is `dt`,
`params.step.w` is particle volume, and `r` points from the particle to the
node in simulation length units. A node receives a share of the particle's momentum.
The $C$ term lets that momentum vary with the direction and distance to the
node. The stress term adds the effect of the sand's internal forces.

Each node receives `weight * mass`. For example, a particle of mass 1
moving at speed 2 deposits mass 0.75 and momentum 1.5 at a node of weight 0.75,
when the affine and stress terms are zero. The `atomicAdd` calls add all
particles' contributions even when multiple threads target the same node.

#pagebreak()

= Update the grid and move particles

== 3. Turn accumulated momentum into velocity

Each occupied node divides its total momentum by its total mass, then
adds gravity times `dt` to its vertical velocity. The following lines
zero velocity near the domain walls and store the result back in `nodes[i].xyz`.
Nodes with negligible mass keep zero velocity.

#excerpt("shaders/grid_update.comp",
  "vec3 velocity=vec3(0);",
  last: "}")

For example, if several particles deposit a total mass of 2 and horizontal
momentum of 3 at one node, the resulting horizontal grid velocity is 1.5.

== 4. G2P gathers the new motion and computes trial deformation

G2P means *grid to particle*. Each particle visits its neighbors again and
reads their updated velocities. A node with a larger weight has more
influence on that particle. The shader averages the weighted velocity sums
from the two grids.

#excerpt("shaders/g2p.comp",
  "vec3 u=nodes[nodeIndex(cell,pass == 0 ? g : 0)].xyz;",
  last: "B+=outerProduct(u,weight*r);")

The same velocities also tell us *how motion varies around the particle*.
`B` accumulates products of node velocities and offsets. `D`, accumulated
a few lines earlier, uses the offsets alone. Combining them gives $C$, a
local fit for how velocity changes with position. If two sides move toward
each other, $C$ captures compression even if the particle's center barely moves.

#excerpt("shaders/g2p.comp",
  "float average=1.0/float(grids);",
  last: "particle.velocity.xyz=velocity;")

In the code, `mat3(1)` is the identity matrix. The line updating `F` applies the
local motion over `dt` to the particle's previous elastic deformation. The
result is the *trial* deformation, which the sand rule will correct.
The position update then moves the particle by `dt` times its new velocity.
This line is the advection step.

#pagebreak()

= Apply the sand material rule

== 5. Limit elastic deformation and store stress

G2P has predicted how the sand deforms. The material pass decides how
much of that deformation can stay elastic. Elastic deformation can
produce a restoring force. Permanent deformation lets the sand rearrange
when the forces exceed its frictional strength.

#excerpt("shaders/material_update.comp",
  "mat3 F=deformation(particle), PF;",
  last: "particles[p]=particle;")

Open `sandMaterial` in `shaders/material.glsl` to see the rule.

#excerpt("shaders/material.glsl", "svd3(F,U,S,V);",
  last: "vec3 epsilon=log(max(abs(S),vec3(1e-4)));")

+ `svd3` finds stretch magnitudes and directions from the trial `F`.
  This gives the material rule individual stretches to work with.
+ The Drucker–Prager rule corrects stretches that would produce
  stress the sand cannot sustain. It uses the friction angle in the
  compression branch and updates the plastic volume history.
+ It rebuilds the corrected `F` and calculates the stress product
  `PF` ($P F^T$). The shader stores it in `s0`, `s1`, and `s2`.
  The next step reads it as `stress(particle)` in P2G.

The next step starts from that updated particle state. The grid can be
cleared again because the particles already have the motion and material
values they will need.

== What happens outside the physics step?

#table(
  columns: (0.75fr, 2.25fr),
  inset: 8pt,
  stroke: (bottom: 0.5pt + rgb("#b8c9cd")),
  table.header([*Command*], [*Where to follow it*]),
  [`live`],
  [`src/commands/live.cpp` advances the solver, asks for a small GPU health
   summary, then draws. `src/renderer.cpp` reads the GPU particle buffer.],
  [`calculate`],
  [`src/commands/calculate.cpp` advances the solver and reads particle
   states back to save frames. `src/commands/play.cpp` displays those saved
   frames.],
  [`benchmark-grids`],
  [`src/commands/grid_benchmark.cpp` times physics and the health check
   separately. It reads back full particle states after timing to compare
   layouts.],
)

Per-pass GPU timing is recorded inside `Simulation::advance`. A live frame's
total time also includes work such as input and drawing, and the timed
headless frame in the benchmark also includes the health check.

#pagebreak()

= How the grid layouts differ

All layouts use the two logical CK grids. The difference is where their
node data lives and when each grid is processed.

#excerpt("src/simulation.cpp",
  "// Grid pass 0 uses both grids, 1 uses grid A, and 2 uses grid B.",
  last: "const bool isSparse = storage == GridStorage::Sparse;")

== Separate dense regions

`separate[]` stores both complete grids in separate regions of one GPU
allocation. Each transfer pass visits both grids, and G2P combines their
contributions before updating the particles.

== Shared dense buffer

`shared[]` runs clear → P2G → grid update → G2P on grid A, then repeats the
sequence on grid B using the same node storage. The first G2P saves a
weighted velocity sum and `B` for every particle (64 bytes per particle).
The second G2P combines those sums with grid B's contributions and computes
`D` from the original particle position. It updates the particles once.

#excerpt("shaders/g2p.comp",
  "if (pass == 1) {",
  last: "}")

== Sparse blocks

`sparse[]` clears the block lookup and then runs `activate_blocks.comp`
to find which $4 times 4 times 4$ blocks contain nodes a particle will visit.
`nodeIndex` in `shaders/mpm_common.glsl` translates the grid ID and node
coordinates to a slot in the block pool. Both grids can stay in the pool at
the same time, so each transfer pass can process them together. If the pool
fills, `Simulation::advance` grows it and retries the unfinished steps.
This saves node storage when much of the domain is empty, with extra work to
build and look up the block mapping.

#v(4pt)
For the equations behind these shaders, open
#link("paper_code_map.pdf")[`paper_code_map.pdf`].
For the algebra and continuum mechanics, use
#link("math_foundations.pdf")[`math_foundations.pdf`].
