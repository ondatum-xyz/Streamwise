# Streamwise

Flow, heat and stress on the GPU, straight from a distance field: give it a part, get an answer, with no meshing by hand.

<p align="center">
  <a href="https://streamwise.ondatum.xyz"><img src="docs/live.png" alt="Three phone screens: water falling through pegs and turning a wheel, ink sinking through still water, and the wake of a cylinder"></a>
</p>

***[Try it live](https://streamwise.ondatum.xyz)** in your browser, best on a phone: tilt it to steer falling water, or drag a cylinder through a stream. Small 2D solvers made for the page ([web/](web/README.md)), not the ones below.*

![Air through a converging-diverging nozzle, coloured by Mach number: slow in the chamber, sonic at the throat, Mach 2 at the exit, with crossing shocks in the jet](docs/nozzle.png)

*Air at 12 bar through a round nozzle into still air: Mach 2.05 at the exit (2.09 in one-dimensional flow), 12,600 cells, about half a minute on an Apple M4.*

<p align="center">
  <img src="docs/passage.png" height="400" alt="Streamlines through an S-shaped cooling passage in a block, coloured by speed">
  <img src="docs/gyroid.png" height="400" alt="Water speed on a slice through a gyroid lattice">
</p>

*Left: water-glycol through a 5 mm cooling passage, 1 m/s. Right: water through a gyroid lattice, 10 mm/s, on a slice; 700,000 cells. Both solved from the model's own distance
field. Pictures drawn with [FluidForm](https://github.com/ondatum-xyz/FluidForm).*

The solvers are Rust and WGSL and run through wgpu (Metal on a Mac, Vulkan elsewhere); Python sets a case up and reads it back.
It works on any signed distance field, and takes [FluidForm](https://github.com/ondatum-xyz/FluidForm) models directly.
Early days: only tried on an Apple M4, and the interface may still change.

- **Compressible flow** for nozzles, jets and plumes: planar or axisymmetric on a cut grid or cells fitted to the wall, and in three dimensions.
- **Liquids**, steady or followed in time, with heat, smooth or rough walls, and properties that follow temperature.
- **Conduction and linear stress** in solids.
- k-omega SST turbulence throughout. 32-bit numbers, because Apple's GPUs have no 64-bit ones.

Every table below compares it with an exact answer, a measurement or another solver, misses included. `docs/classics.md` has the published cases.

    git clone https://github.com/ondatum-xyz/Streamwise && cd Streamwise
    pip install -e .              # needs a Rust toolchain; the solver builds itself on the first run
    python -m pytest -s tests

Cantera is needed only for the reactions, which are paused.

`examples/` has six short scripts to start from: a pipe, a cooling passage, a gyroid, a nozzle, a pump wheel and a stressed plate ([what each shows](examples/README.md)).

## One call

    import streamwise
    r = streamwise.flow(part, 3.0, along="y")                 # water at 3 m/s through a FluidForm part, along y
    r = streamwise.flow(void, mdot=0.1, fluid=streamwise.Fluid.of("ethanol", 300, 20e5), along="y", void=True)    # the fluid's own shape
    print(r); r.drop, r.film, r.at(12.0); r.draw("flow.png")
    s = streamwise.stress(part, load_case, material)          # a fluidform.physics LoadCase in, its FEAResult out
    r = streamwise.impeller(r1=8, r2=20, b=2, beta1=30, beta2=40, blades=6, t=0.8, gap=0.3, rpm=20000, mdot=0.5, fluid=streamwise.Fluid())    # a pump wheel

`flow` picks the mesh, the turbulence, the thin cells on the wall and when to stop. The one setting of accuracy is `across`, the cells to a
passage's width: raise it and see whether the answer moves. It warns when something is thinner than a cell, when wall layers do not fit or
when the answer has not settled. `watch=True` opens a page that draws it settling, live; `python -m streamwise.watch FOLDER` does so for a case
kept with `keep=FOLDER`, running or done. One liquid, walls at one temperature; everything below is for what that does not cover.

Where the steady solve goes round a level in place of settling, `flow` follows the flow in time from there, and every figure is then a mean: `r.span` says over how
many ms, `r.passes` how often the fluid was replaced meanwhile, `r.moved` how unsure the means still are, as a share, and `r.shake` how much the speeds come and go. It
stops at 1 %, or after `passes=20`, and warns if that was not enough; `passes=0` leaves the flow as the steady solve did, with a warning.

| Check (`tests/test_fluidform.py`; the channels are 0.8 mm square, Re 8000) | Here | Reference |
|---|---|---|
| Laminar pipe, friction x Re and Nusselt number | 62.9, 3.62 | 64, 3.66 |
| Turbulent pipe, Re 20,000, friction and Nusselt number, `across=10` and 16 | +6 %, 0 %; +3 %, -1 % | Petukhov, Gnielinski |
| Straight channel (before omega's change, below), pressure drop and film coefficient | 9.35 bar/m, 14,100 | OpenFOAM 9.98, 14,300 |
| Bumped channel (likewise before it) | 16.8 bar/m, 17,700 | OpenFOAM 18.1, 17,000 |
| Bent and pulled bars, how far the end moves | within 0.2 % | FluidForm, voxels a third the size |

The two channels took 75 and 93 s, sharing the GPU, against 4 and 10 minutes in OpenFOAM. Without the wall layers they read up to a third high.
A sharp-edged step in a pipe did not settle in 3,000 rounds (108 s) and said so. Square-edged holes need `across=24` or more (`docs/classics.md`), and wall layers do not go round their edges. There is no counterpart of
FluidForm's two-fluid conjugate heat case (`export_cht_case`).

**A gyroid, and a flow that does not hold steady.** `tests/test_fluidform.py` solves one labyrinth of the gyroid in FluidForm's printed heat exchanger (7 mm cells,
three of them between open ends), the section FluidForm checks in OpenFOAM. At a tenth of the exchanger's speed (Reynolds number 50) it settles in 500 rounds and the mesh
hardly matters. At the exchanger's own speed (Reynolds number 500) two things are needed, and neither will do alone: means over time, as the speeds shake by 30 %, and thin
cells on the wall, `layers=True`. With both, two meshes agree within 1 % on pressure drop and 3 % on heat; heat still climbs a little with each finer mesh.

| Between planes two cells apart | Smallest cells, mm | Pressure drop, Pa | Transfer units | Settled |
|---|---|---|---|---|
| A tenth of the speed, `across=16`, 24, 32 | 0.35, 0.25, 0.18 | 0.8365, 0.8345, 0.8340 | 0.214, 0.247, 0.255 | yes |
| The exchanger's speed, no layers, steady solve, `across=16`, 24, 32, 48 | 0.35, 0.25, 0.18, 0.13 | 21.4, 28.2, 32.4, 36.9 | 0.235, 0.314, 0.367, 0.413 | only the first |
| The same, layers, no open ends, `across=7` | 0.44 | 38.0 | 0.303 | yes, steady |
| `across=9`, means over 4 passes, 1.2 s | 0.35 | 37.1 | 0.315 | to 0.4 % |
| `across=11`, means over 5 passes, 1.5 s | 0.29 | 37.1 | 0.323 | to 0.5 % |
| OpenFOAM, steady, open ends, at that speed | 0.125 | 35.6 | 0.342 | |

Wall layers do not go round the sharp rims where the open ends cut the gyroid (`flow` warns and goes on without), so the layered runs take the three whole cells alone, at the
same mass flow. With the ends, the mesh still sets the answer at that speed. The last mesh has 159,000 cells and took 18 to 50 minutes, sharing the machine; run again, the two gave 37.1 and 36.8 Pa, 0.314 and 0.322. The open ends count
toward the passage's width, so there `across` is about twice what the gyroid alone would need; and `across=12` and 16 make the same mesh, the cubes being fitted to
the box: `r.cell` gives their size.

## Nozzles, and FluidForm models

    from streamwise import nozzle, shape
    x, r, spread = shape.bore(model, 0.0, 80.0)          # the wall read off a FluidForm object's own distance field, no export
    nozzle.write(out, x, r, Pc=2e6, Tc=3000, W=25, gamma=1.2, Pa=101325)
    nozzle.settle(out); print(nozzle.report(out))        # mass flow, thrust, exit Mach, separation, heat
    w = shape.loads(out)                                 # pressure and film coefficient along the wall, for the sizing
    scene = [model, *shape.skin(w["x"], w["r"], w["heat"])]   # painted on the model

`shape.gap` says how far a flow case's outline has drifted from the live model. `streamwise.shape_loop.scan` runs a FluidForm model over a
set of dimensions and ranks them; it changes no design. The gas has one fixed gamma, does not react and has no film cooling.

## Fitted meshes: layers, refinement, merging and the start

    from streamwise import fitted
    m = fitted.solve(out, x, r, Pc=2e6, Tc=3000, W=25, gamma=1.2, Pa=101325, yplus=1, refine=1, coarse=2)
    print(fitted.report(out, m)); fitted.draw(out, m, "mach.png")

`fitted.Field(out, m, along="x")` is the same answer as a flow in space: `near(points)` [mm] gives velocity, Mach number, pressure and
temperature anywhere in the bore and the jet, for drawing it on a model.

`streamwise/mesh.py` and `src/mesh.wgsl` solve on cells that follow the wall, in place of the cut grid above.

- **Wall layers.** `yplus` sets the first cell and `grow` each layer over the last. 1 resolves the layer (what heat flux wants);
  30 and up leans on the wall law and is quicker. Avoid 5 to 30.
- **Refinement.** `refine` times over, the `share` of cells where pressure, density or Mach number jumps most are split in four, the
  answer is carried over and settled again. Layers split only along the wall.
- **Merging.** `coarse=2` joins cells past the exit up to 4 x 4 where little happens, for long plumes and big air boxes. Never inside
  the nozzle: merging there read throat heat 16 % high.
- **The start.** `begin="climb"` (turbulent flow only, the default): a smooth start on a quick mesh with thick layers, settled, then
  moved to the real one. `"smooth"`: Laplace's equation for the passage, as ANSYS's hybrid start, with ready-made wall layers.
  `"line"`: one-dimensional. The smooth field takes 0.04 s to make; the time goes on settling the thin layers, which is what "climb" saves.
- **The chamber's turbulence.** `stir=(share of its speed, eddy size)`. The default is almost calm, which read one rocket chamber wall's heat
  11 % below a lively inlet's.
- **Settled or not.** Every cell has its own time step, so only a settled answer counts: read `settled` in the report. It watches mass
  flow, thrust and throat heat, not the far plume. A deeply separated nozzle never settles; use `nozzle` for that.

| Check | Here | Exact |
|---|---|---|
| Mach 2.5 on a 15 degree wedge, shock refined | 2.4676 | 2.4680 |
| Mach 2.5 on a 15 degree cone, shock refined | 1.8054 | 1.8052 |
| Flat plate friction, Mach 2, y+ 1 / 10 / 40 | +7 / +17 / +5 % | Van Driest II |
| Flat plate friction, Mach 5, cooled, y+ 1 / 8 | +2 / -3 % | Van Driest II |
| Flat plate friction, y+ 2 against 0.3, Mach 2 and 5 | +1, -2 % | the same model on finer cells |
| Temperature of an unheated wall as a recovery factor, Mach 2 and 5, y+ 1 | 0.87, 0.85 | about 0.89 |
| Cone nozzle, no friction, thrust efficiency | 0.987 | 0.985 (one-dimensional, less spreading) |

| 15 degree cone nozzle, y+ 1, by start | climb | smooth | line |
|---|---|---|---|
| Cells times steps, millions | 258 | 469 | 635 |

On a bell nozzle with a domain 40 exit diameters long, `coarse=2` halves the cells (34,400 to 16,900) and takes 19 s instead of 50 s.
Thrust and throat heat move under 0.01 %; Mach number in the plume by 2 to 6 %, and 8 % where a shock crosses the axis.

Small laminar nozzles (throat Reynolds number 60,000) settle slowly: 120,000 steps left throat heat still drifting.

## Three dimensions

    from streamwise import mesh3
    m = mesh3.Cut(mesh3.gas(model), lo, hi, h, deep=2, wall=mesh3.SLIP, sides=dict(south=mesh3.CHAMBER, north=mesh3.OPEN))
    m = mesh3.Bricks(ni, nj, nk, place, sides, loop=(False, False, False))
    mesh3.write(out, m, W, K, steady=1, **gas); mesh3.run(out, steps, steps); s = mesh3.Saved(out, m); mesh3.force(s, pa)

`src/mesh3.wgsl` is the fitted solver's scheme in x, y, z, on any mesh of cells that meet at faces. Two meshes come with it:

- **`Cut`**: cubes, halved toward the wall and where `size` asks, cut by a FluidForm model's own distance field. No export, no meshing by
  hand. For pressure, thrust, mass flow and shocks. `thin` counts walls or gaps thinner than the smallest cube, which it cannot see.
  `near` lets walls away from what matters keep larger cubes: a sharp-edged hole gave the same flow to 0.1 % on a third of the cells. Where a
  bore's cubes change size its cut area changes a little and the pressure with it (0.07 dynamic heads from 8 to 16 cubes across), not a loss.
- **`Bricks`**: a mapped lattice that can carry thin wall layers. For friction and heat, on shapes a lattice can follow.

| Check | Here | Exact |
|---|---|---|
| Stream along a tilted flat wall cutting every cube | even to 2 parts in 10 million | even |
| Vortex once round a wavy looped box | error falls with cell size to the power 2.0 | 2 |
| Mach 2.5 on a 15 degree wedge, 25 mm then 12.5 mm cubes | -0.05 %, 0.00 % | 2.4675 |
| Mach 2.5 on a 15 degree cone | -0.1 % | 1.8052 |
| Sphere at Mach 2.5, nose pressure, 4 then 8 cubes from shock to nose | -7.5 %, -3.4 % | 8.526 |
| Slice of a nozzle, wall layers at y+ 1, against the 2D solver on the same cells | flow 0.06 %, heat typically 0.06 % | |
| Quarter nozzle cut from a distance field, no friction, 38,000 and 174,000 cells | flow and thrust within 0.2 % | 2D, refined |

A `Cut` mesh carries wall layers of its own, so heat and friction can be read on it. A Mach 5 plate tilted through the cubes reads
4 to 5 % low against Van Driest II, a Mach 2 plate 8 to 9 % low (both before omega's change, see Liquids, which lifts friction); a layered nozzle slice gives flow -0.2 %, thrust -0.4 % and throat heat +1 %
against the 2D solver, but 10 to 13 % more heat at the chamber end. Without layers, heat on a `Cut` mesh is wrong (56 % high at a throat).

Three helpers for both kinds of case:

    W = mesh3.start(m, P, T)                               # a smooth start: finds the throat and the speeds from the shape alone
    m, s = mesh3.adapt(out, lambda spots: mesh3.Cut(..., spots=spots), m, W, times=4, most=200_000, **gas)
    m = mesh3.Bricks(..., loop=(False, False, True), turn=((1, 0, 0), angle))

- **`start`** needs a `CHAMBER` side and an `OPEN` one, and no outside air in the box. A cut nozzle's mass flow is within 0.05 % after
  1,000 steps, against 2,500 from one-dimensional flow. In the nozzle's middle its pressure is typically 0.3 % from one-dimensional.
- **`adapt`** runs, puts smaller cubes where pressure, density or Mach number jumps most, merges them where little happens, carries the
  answer over, and again. A blunt body at Mach 2.5: 32,000 cells give the nose pressure of 72,000 to 0.01 % and the drag to 0.6 %.
- **`turn`** joins two sides by a turn about an axis, so one element or blade of a ring stands for all, swirl included. Gas and liquids,
  `Bricks` only. A sixth of a ring matches the whole: liquid speeds to 1 part in 10,000; swirling gas differs by less than the whole
  ring's own sixths do from each other.

What it does not do yet:

- A curved wall is made of flats, so a stream along one picks up noise in the pressure: 1.8 % at worst with 6 cubes to a radius of a
  tube, halving with the cube.
- Cells away from the wall can be as small as the wall's own (`deep`), no smaller. One gas of fixed gamma.

Speed on an M4 sharing the machine with another job: about 15 million cells times steps a second at 174,000 cells, so 8,000 steps in
90 s. Larger meshes are untried.

## Liquids

    from streamwise import liquid as L
    w = L.Fluid.constant(rho, mu, lam, cp)                 # or L.Fluid.coolprop(name, p, T0, T1)
    L.write(out, m, w, T_in=300, own=..., U=10); L.run(out, 1500); s = L.Saved(out, m, w); L.walls(s)
    L.march(out, 90, 0.25); s = L.Saved(out, m, w, mean=True)            # or in time: to 90 ms, a save every 0.25; the mean since the last save

Flow and heat on the same meshes, steady (`run`) or in time (`march`): SIMPLE with a multigrid pressure solve, k-omega SST, rough walls, properties from a table over
enthalpy (`src/liquid.wgsl`, `src/simple.wgsl`, `src/amg.wgsl`). `run` stops at `tol` or after `rounds`: read which.

| Check | Here | Reference |
|---|---|---|
| Laminar pipe, friction x Re | 64.02 | 64 |
| Smooth turbulent pipe, Re 20,000, wall laws | friction +2.3 %, heat +5 % at Prandtl number 7, +8 % at 1 | Petukhov, Gnielinski |
| The same with the first cell at y+ 0.5, 1 and 2 | bulk speed -0.6 to -0.9 % | the same SST in one dimension |
| Rough pipe, Re 100,000 | friction +0.1 %, heat -1 % | Colebrook, Dipprey & Sabersky |
| Straight pipe on a mesh twisted once in 8 mm | heat out equals heat in within 1 % | the same |
| In time: vortices carried by a stream, 16, 32, 64 cells across and two steps a cell | speeds off by 9.1, 2.0, 0.4 %; with `keen=1` 5.1, 0.9, 0.13 % | exact answer |
| In time: round bar, Re 100, 80 cells round it: beats (Strouhal), drag, side push | 0.161, 1.32, 0.30 | 0.165, 1.33 to 1.35, 0.33 |

- **Rough walls: keep the first cell above the sand grains**, y+ of at least 1.7 ks+. A finer first cell reads the friction low.
- **Omega beside a wall falls as 1 / y2**, and straight lines between cells spread too much of it: friction then read an eighth low with the first
  cell at y+ 1, and only a cell at 0.05 cured it. Here omega^-1/2 is taken as straight instead (`src/simple.wgsl`). So do the
  gas solvers for fitted and 3D meshes (`mesh`, `mesh3`): straight lines read plate friction 4 to 7 % and a nozzle's throat heat 7 to 8 % low.
  `step` leans on its wall law and keeps straight lines.
- Turbulence carries heat by Kays's turbulent Prandtl number, 0.85 + 0.7 / Pe_t. In one dimension that puts SST within about 6 % of Gnielinski for
  Prandtl numbers 0.7 to 20, and 10 to 17 % low at 100.
  The gas solvers keep a plain 0.85: Kays's number took the recovery factor of an unheated wall from 0.87 to 0.92 at Mach 2, past the measured 0.89.
- `run` starts at `ease=0.8` and starts again with less if it breaks down. With `W=None` the start is a smooth one that loses no mass.
- **In time** (`march`): one step for all cells, second order, from `cfl` or given as `dt`; `rounds` of the steady solver's work in each, each with its own pressure solve.
  Three will do. It says what share of the mass was astray. A long step blurs what it steps over but does not blow up. `keen=1` carries the speeds more sharply, at third order;
  the steady solver settles less well with it. `carry=True` goes on where the last one stopped.
- A steady solve that goes round a level need not mean that the flow does. The gyroid above on `across=24` swung by 2 % in the steady solver and came to rest in time.
- `loss` in `write`: what a swirler or screen takes, in dynamic pressures a metre. `streamwise.foam` reads an OpenFOAM case's own cells.
- **Moving walls**: `drift` in `write` gives each wall face a speed of its own. **Turning parts**: `spin=(0, 0, w)` turns the mesh and every wall
  with it, but the walls marked `still`. Speeds stay the liquid's own. Nothing is remeshed: it is the steady flow seen from the part, so what
  passes it (a volute's tongue, a guide vane) must be left out or be even all round.
- A `STREAM` side with a speed below 0 draws liquid off at that speed.
- Liquid throughout, or two phases moving as one. No slip between them, no nucleate boiling, no burnout.

How the moving parts check out (`tests/moving.py`, `tests/test_pump.py`; the wheels are run without friction, whose slip factor Wiesner's rule gives):

| Case | Streamwise | Expected |
|---|---|---|
| Liquid between a turning and a still cylinder: speed | within 1.4 % | exact answer |
| the same: torque / pressure rise | -1.4 % / -3 % | exact answer |
| Wheel, 6 blades at 40 degrees: slip factor | 0.767 | 0.771 |
| 12 blades at 40 degrees | 0.842 | 0.859 |
| 6 blades at 25 degrees | 0.748 | 0.815, **-8 %** |
| 6 radial blades | 0.826 (0.827 on a coarser mesh) | 0.715, **+16 %**: not the mesh, cause not found |

With friction on, a wheel's pressure rise still moves with the mesh (by a fifth between 0.1 and 0.5 million cells): run two before quoting one. The blades are not checked
against a measured pump yet, and `impeller` has no volute.

## Solids

    from streamwise import solid as S                         # mm, N, MPa, W/mm/K
    s = S.Solid(S.fractions(field, lo, hi, h), h, lo)
    T, _ = s.conduct(lam, film=[(wet, coefficient, fluid_T)]); U, _ = s.stretch(E, nu, load=s.pressure(wet, p), held=held, alpha=al, T=T - T0)
    S.von_mises(s.window(s.stress(U, E, nu, al, T - T0), 1.2))

Conduction and linear stress on equal cubes that the part's surface may cut anywhere (`src/solid.wgsl`). Growth of a thick tube under
pressure -0.1 to +0.5 %, beams within 0.1 %, thermal stress within 2 %. Peak stress in thin cooled walls took
20 to 40 cubes a mm to settle, or an average over a window: the cubes a wall cuts are noisy. Hold planes of symmetry, not single points, where the part has them.

`streamwise.stress(part, case, material, partial=True)` has FluidForm measure each cube's share of metal; `easy.stress_grid(grid, loads,
material, stiffness, tol, x0=)` takes a FluidForm voxel grid and its loads directly, with a stiffness for every cube and displacements to
start from, which is how `fluidform.physics.optimise_topology(..., solver="streamwise")` runs each iteration from the last
(a quarter fewer iterations; the design within 1 % of the voxels of FluidForm's own solver's, in a quarter of the time at 12 000 cubes).

## Settings worth knowing

- `hush` [ms]: the outer edges let sound out instead of throwing it back (4 % returned instead of 90 %). 0 holds them at ambient.
- `cold=1`: OpenFOAM's wall law, which takes the gas at the wall's temperature. Only for comparing with OpenFOAM: see the plates below.
- `case.walls(save)`: pressure, friction, heat and y+ in every wall cell.

## Checks

| Case | Here | Exact | Fluidcraft's published figure |
|---|---|---|---|
| Sod tube, density error, 200 cells | 0.0042 | 0 | 0.0034 |
| Sod tube, density error, 400 cells | 0.0024 | 0 | 0.0018 |
| Mach 2 on a 10 degree ramp, wall pressure ratio | 1.715 | 1.7066 | 1.7067 |
| Mach 2.5 on a 15 degree wedge | 2.481 | 2.468 | |
| Mach 2.5 on a 15 degree cone | 1.807 | 1.805 | |
| Cone nozzle without friction, thrust efficiency | 0.983 | 0.985 (one-dimensional, less spreading) | |

Friction on a flat plate against Van Driest II, at two places along it. y+ is the wall cell's:

| Plate | y+ | Here | With `cold=1` |
|---|---|---|---|
| Mach 2, uncooled wall | 46 | -8 to -9 % | -13 % |
| Mach 5, wall at the stream's temperature | 69 | -3 % | +34 to +36 % |
| Mach 5, uncooled wall | 9 | -20 to -22 % | |

So keep the wall cell's y+ above 30. Between 5 and 30 neither law holds and friction and heat read about 20 % low.

The pressure in the cells a sloping wall cuts is about 0.5 % high, on any grid. Fluidcraft's cells follow the wall.

## Comparing two solvers on a plume

The still air round a jet rings for several milliseconds after the start and moves the jet's pressures by 10 %. Start both from the
same fields and average over the same time, or the difference seen is the ringing.

## Reactions: paused, not working

`streamwise/chem.py` turns a Chemkin mechanism into tables by burning each mix at each density and energy; `look` in the shader reads
them. The first design (rates looked up at any temperature) burnt exhaust in air far too slowly, because fast reactions going both
ways swamp the net rate away from the burn's own temperature, and was replaced. The replacement has not passed a check:
`tests/test_chem.py` is skipped. Known to do next: its limit on the progress falling back (3 %) is met by dissociating exhaust and
N2O mixes, which overshoot by about 4 %.

## Licence

Apache License 2.0; see [LICENSE](LICENSE).
