# Streamwise against published flow cases

Run 2026-12-30 on an Apple M4 shared with other jobs. Scripts: `tests/classics.py` (one function a case; limits written there before the first run),
short tests: `tests/test_classics.py`, figure: `docs/classics.png`. "Coarse" and "fine" are the last two meshes run; the verdict is on the fine one.

| Case | Streamwise coarse | Streamwise fine | Reference | Limit | Verdict |
|---|---|---|---|---|---|
| 1. Box with a sliding lid, Re 1000: strongest backflow on the middle line, over the lid's speed | - | -0.3832 (96 x 96 cells) | -0.3829 (Ghia 1982) | 1 % | Pass, 0.1 % |
| 1. the same: worst miss at 15 tabled heights, over the lid's speed | - | 0.004 | 0 | 0.01 | Pass |
| 2. Slow flow over a step, Re 800: lands at (channel heights) | 5.901 | 5.905 | 6.10 [1] | 3 % | **Fail**, -3.2 % |
| 2. the same: upper wall, leaves / lands | 4.66 / 10.54 | 4.66 / 10.57 | 4.85 / 10.48 [1] | 3 % | **Fail** -3.9 % / pass +0.8 % |
| 3. Fast flow over a step: lands at (step heights) | 6.50 | 6.49 | 6.26 ± 0.10 measured [2] | 10 % | Pass, +3.7 % |
| 3. the same, against NASA's own k-omega SST | 6.50 | 6.49 | 6.50 [2] | - | Same |
| 4. Thin plate in a pipe, half the diameter: flow coefficient, corner taps | 0.607 | 0.603 | 0.609 [3] | 3 % | Pass, -0.9 % |
| 4. the same, taps 1 and 1/2 diameter away | 0.607 | 0.604 | 0.608 [3] | 3 % | Pass, -0.7 % |
| 4. Square-edged hole, 2 diameters long, cells along the wall | 0.773 | 0.774 | 0.809 ± 0.02 [4] | 4 % | **Fail**, -4.3 % |
| 4. The same hole on cut cubes, 16 and 24 across it | 0.861 | 0.836 | 0.809 ± 0.02 [4] | 4 % | Pass at 24 only (+3.3 %), still falling; **+6.4 % at 16, +22 % at 8** |
| 5. Sonic jet, 20 times the outside pressure: shock at (diameters) | 3.02 | 2.75 | 3.00 [5] | 5 % | **Fail**, -8.2 % |
| 5. Sonic jet, 60 times | 5.59 | 5.04 | 5.19 [5] | 5 % | Pass, -2.8 % |
| 6. Mach 3 duct with a step, time 4: front at the floor | 0.304 | 0.306 | 0.312 [6] | 0.03 | Pass |
| 6. three shocks meet at | 0.595, 0.769 | 0.579, 0.747 | 0.592, 0.752 [6] | 0.03 | Pass |
| 6. shock back at the step / the roof | 1.288 / 2.538 | 1.294 / 2.500 | 1.30 / 2.45 [6] | 0.06 | Pass |
| 7. Measured nozzle: wall pressure over supply, typical miss | 0.0051 | 0.0051 | 31 taps [7] | 0.02 | Pass (worst 0.015, just before the throat) |
| 7. the same: heat coefficient, mean of 20 places | -17 % | -17 % | [7] | 20 % | Pass on the mean only: **-22 to -43 % after the throat** |
| 8. Round bar, Re 100: beats (Strouhal) | 0.154 | 0.160 | 0.165 [8] | 3 % | **Fail**, narrowly, -3.1 % |
| 8. drag | 1.325 | 1.337 | 1.35 [8] | 5 % | Pass, -1.0 % |
| 9. Blunt bar end, Mach 2.46: mean pressure on it, over the stream's | 0.381 | 0.398 | 0.567 measured [9] | 10 % | **Fail**, -30 % |
| 9. the same: backflow closes at (bar radii) | 2.20 | 2.27 | 2.65 measured [10] | 10 % | **Fail**, -14.5 % |
| 9. fastest backflow on the axis, over the stream's speed | 0.438 at 0.82 | 0.421 at 0.88 | 0.275 at 1.43 measured [10] | 20 % | **Fail**, +53 % |
| 9. highest pressure on the axis, over the stream's | 1.361 at 3.60 | 1.349 at 3.68 | no measurement found | - | No verdict |
| 10. Two streams side by side, density ratio 5: worst gain or loss of either | 0.001 % | 0.004 % | 0 | 1 % | Pass |
| 10. ratio 10 | 0.005 % | 0.003 % | 0 | 1 % | Pass |
| 10. ratio 20, 50, 100, 500 | 226, 74, 89 %, reversed | 6, 176, 213, 29 % | 0 | 1 % | **Fail**: never settles |
| 10. Heavy stream through the floor, ratio 5 / 10 | 0.10 / 0.62 % | 0.11 / 0.36 % | 0 | 1 % | Pass, but flickers |
| 10. the same, ratio 20 / 50 | 1.7 / 2.1 % | 0.6 / 1.7 % | 0 | 1 % | 20 passes on the fine mesh only; **50 fails** |
| 10. the same, ratio 500 | reversed | reversed | 0 | 1 % | **Fail**: the light stream leaves by its own inlet |

## What the misses mean

- **Behind blunt ends (plug tips).** Streamwise's backflow is too short and half again too fast, and the pressure on the end is 30 % too low; it is also uneven, 0.48 on the axis
  against a measured, nearly flat 0.55 to 0.58. Finer meshes help slowly (0.344, 0.381, 0.398; these point to about 0.41), so the mesh is not the main cause. The likely one is the turbulence model:
  it has no correction for high speed, and a NASA study of this same test [9] got about 0.39 from a plain k-epsilon model and about 0.50 with a correction. That is not proven here: no
  published k-omega SST answer for this test could be read, so a fault in the solver is not ruled out. The pressure peak on the axis hardly moves with the mesh (1.366, 1.361, 1.349), but nothing measured was
  found to hold it against, so this case gives no verdict on it.
- **Two streams of different density.** Trust the steady liquid solver to a ratio of about 5: every layout tried there held its mass to 0.11 %. **At 10 it depends on the layout**: fine in the two
  tabled, but with the light stream's push cut to a tenth it never settled (87 % of the light stream lost). At 20 it depends on layout and mesh, and from 50 every run failed. Where it
  settles, each stream's mass adds up to 0.005 %. Where it does not, the whole mass still nearly adds up but the split between the streams wanders, so check that the run settled and count each stream.

- **Injector holes.** The kind of mesh matters most. With cells along the walls the answer is 0.774 however fine the mesh, about 4 % low; the likely cause is the turbulence
  model making the bubble inside the hole too large, which was not tested. On cut cubes too few cells hide the flow leaving the sharp edge
  and the coefficient is too high: 0.986 with 8 cells across the hole, 0.861 with 16, 0.836 with 24. It has not levelled off at 24. Use at least 24, confirm with a finer
  run, and treat a flow coefficient as good to about 5 %.
- **Long bubbles.** Landing places are good to about 4 %; on the fast step Streamwise gives what NASA's own runs of this turbulence model give.
- **Chambers and nozzles.** Pressure is very good. Heat is within 6 % just before the throat, 13 to 16 % low at it, and about a third low in the widening part, where the mesh
  made no difference. (These two meshes differ along the nozzle and in the middle, not in the first cell at the wall.)
- **Plumes.** The jet's shock is within 3 % at one pressure and 8 % at the other. It drifts: the mean over the last quarter of the run is 2 to 3 % from the quarter before. A finer
  mesh moved it 9 to 10 %, so allow about 10 % for shock places in plumes.
- **Beating flows.** 40 cells round the bar do not beat at all; 80 give 0.154, 120 give 0.160 and still rising. Flows that beat need far more cells than steady ones.

## Set-ups worth knowing

- Case 2: the inlet is at the step, as in the reference. Published answers together give 5.975 ± 0.145, 4.796 ± 0.109, 10.382 ± 0.133 [1]; Streamwise's first is
  inside that, the other two just outside. The first mesh of three gave 5.69. Three times as many rounds on the second gave the same 5.901.
- Case 3: the duct's heights (8 and 9 steps) and length before the step (110) are from memory; the source gives them only in a drawing. The layer 4 steps ahead came out
  at momentum Reynolds number 4900 (5000 measured), 1.28 steps thick (1.5 measured).
- Case 4: water, no cavitation, Re 100 000 in the pipe and 19 000 to 25 000 in the hole. The plate is 0.02 pipe diameters thick; that this is within ISO's allowance is from memory.
- Case 5: the first set-up had no friction or mixing (`jet20_plain`) and put the shock at 2.34 (-22 %), with a ring of flow going backward behind it. The turbulence model was then
  switched on for both pressures, as real jets are turbulent. That change was made after seeing the first answer; the limit was not changed.
- Case 6: the reference has a special treatment at the step's corner, Streamwise none. No table of shock places was found; these were read off a picture, to about 0.01.
- Case 7: 30 degrees in and 15 out, not the 45-15 nozzle asked for. The outline is a fit to the areas in the report, within 0.008 in after the first tap (0.043 in there).
  Test 317: 101 psia, 1510 °R, no cooled pipe ahead. One wall temperature, 480 K, where 400 to 540 K was measured.
- Case 8: by the gas solver at Mach 0.2, as the liquid solver is steady only.
- Case 9: 7.7 radii of bar ahead of the end, chosen to give the measured slowed layer, 0.10 radii thick (0.099 came out), before the mesh runs in the table. The wall is held at 278 K, the
  warmth of air slowed on it, as the turbulence model needs a wall temperature. First tried as a timed run (10 radii of bar, coarsest mesh): 0.370 and still drifting after 100 radii of
  travel; the steady march was then used for all. The coarser two settled to 0.05 %, the finest moved 0.3 % over its last quarter. First cell at y+ 29, 14 and about 7.
- Case 10: 1000 kg/m3 at 2 m/s in the heavy stream, the light one driven by the same push (twice it when crossing), in a duct 10 mm high with 24 and 48 cells across. The streams are told apart by their heat: the
  solver knows no other mixture, so the light one enters at 600 K through an open side and the heavy one at 300 K. One run each, at the last round; where unsettled, the figure is one moment of a wandering answer.

## Faults and gaps found in the solver

1. (Mended) Walls could not move. They can now: `drift`, `spin` and `still` in `liquid.write`; `tests/moving.py` has the checks.
2. **Breaks down on a fine wall mesh.** `python -m tests.classics step_turbulent 2`: "the solution broke down by round 20", at each ease tried (0.8, 0.6, 0.4). The same case
   runs through at 0.7, 1 and 1.5. No smaller case was looked for.
3. **Wall layers cannot go round a hole's sharp edges**: `classics.short_cut(out, 1, layers=True)` stops with "42 wall cells are inside out", 117 at twice the cells.
4. **Most of the finer liquid runs never reach the 5e-5 asked for**: they flicker at 2e-4 to 8e-3 in speed. In the two cases run on to 12 000 rounds the answer itself did not
   move (5.901; 0.861).
5. **Two streams of density ratio 20 and up do not settle in the steady liquid solver.** Smallest case, 2304 cells, about 45 s: `python -m tests.classics mix_50 1`. After 4000 rounds
   the answer still moves by 90 % of its spread every 20 rounds, and the light stream leaves with 74 % more than entered. At 50, half the ease (0.4) and a fluid table of 1024 instead of 8192 rows
   did not help, nor did a slower light stream.
   The smallest ratio seen to fail is 10: `classics._mix(out, 1, 10, share=0.1)`, at ease 0.8 and 0.4; the same at 5 settles in 600 rounds. Without the turbulence model even ratio 10 breaks down. The cause was not looked for.

## Sources

Read directly: 7 (the report's own tables), the NASA pages of 2, and 9 (a NASA paper that plots the measured points). 1, 3 to 6, 8 and the measured values of 2, 9 and 10 are second-hand, from
the works named; the original papers were not read. That includes Herrin & Dutton 1994: the copies found were closed.


1. Gartling 1990 (Int. J. Numer. Methods Fluids), as quoted in the comparison table of arXiv 2511.18820, which also gives the spread.
2. Driver & Seegmiller 1985, and the SST answer: NASA Turbulence Modeling Resource, tmbwg.github.io/turbmodels/backstep_val.html and backstep_val_sst.html.
3. ISO 5167-2, Reader-Harris/Gallagher equation, as printed on Wikipedia, "Orifice plate"; the standard itself was not seen.
4. Lichtarowicz, Duggins & Markland 1965 (J. Mech. Eng. Sci. 7, 210), from the equations and values quoted in github.com/thiemom/combaero/pull/411; the paper was not readable. The full
   equation's last term is from a second quotation; with it the equation gives both values printed in the first (0.7446 and 0.8081).
5. Ashkenas & Sherman, 0.67 diameters times the root of the pressure ratio, as quoted in arXiv astro-ph/0701854 and arXiv 1211.6649.
6. Set-up: Woodward & Colella 1984. Places read off Fig. 12 of arXiv 1808.04960 (768 x 256 cells); a public code review (TensorMesh pull request 135) puts the triple point near (0.6, 0.75).
7. Back, Massier & Gier, JPL Technical Report 32-415 Rev. 1 (1965), NASA NTRS 19650010083: Tables B-2 and B-3, read directly.
8. Henderson; Barkley & Henderson; Williamson, as tabulated in arXiv 1609.04364, Table 3.
9. Herrin & Dutton 1994 (AIAA J. 32, 77), as given in Tucker, NASA Marshall, 1993, "Validation of a CFD code for supersonic axisymmetric base flow", NASA NTRS 19950017232: stream (74.7 psia and
   532.8 °R at rest) p. 884, slowed layer p. 885, pressure on the end p. 900, read off the plot to about 0.005.
10. The same test, speed on the axis: read off Fig. 5 of arXiv 2102.06705, to about 0.03 radii and 0.005 of the speed. Its Fig. 6 gives a pressure coefficient of -0.103 on the end, which is 0.564, in line with 9.
