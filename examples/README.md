# Examples

Each is one short script that prints its figures and saves a picture in `examples/out`. They need Streamwise and nothing else:

    pip install -e .
    python examples/pipe.py

The first run also builds the solver, which takes a minute or two. Times are for an Apple M4 that was busy with other work.

| Script | What it solves | Checked against | Time |
|---|---|---|---|
| [`pipe.py`](pipe.py) | Oil through a round hole. Start here | The exact answer: pressure drop within 2 % | 45 s |
| [`cooling_passage.py`](cooling_passage.py) | A wavy cooling passage against a straight one: pressure and heat | Finer cells (178,000 for 31,000) on the wavy one: pressure drop 5 % higher, heat 2 % higher | 100 s |
| [`gyroid.py`](gyroid.py) | Water through a gyroid lattice at three speeds | Finer cells (114,000 for 35,000): pressure drop 2 % higher, heat 3 % lower | 160 s |
| [`nozzle.py`](nozzle.py) | Air through a nozzle to Mach 2, and its jet | One-dimensional flow: Mach 2.05 at the exit for 2.09 | 95 s |
| [`impeller.py`](impeller.py) | A pump wheel at 20,000 rpm | Wiesner's formula: slip factor 0.773 for 0.771 | 65 s |
| [`plate.py`](plate.py) | Stress round a hole in a pulled plate | Howland's figure: 3.14 times the pull, for 3.14 | 15 s |

Speed in the wavy passage, with the slow water after each bend:

![Speed in a wavy cooling passage](../docs/example_passage.png)

The pump wheel's pressure, and the water's speed against the blades:

![Pressure and speed in a pump wheel](../docs/example_impeller.png)

To try a shape of your own, change `metal` in `pipe.py`: any function from points to the distance from the metal's surface, in mm and below 0 inside it.
A [FluidForm](https://github.com/ondatum-xyz/FluidForm) part can be given instead. To see whether an answer depends on the cells, raise `across` and run it again.
