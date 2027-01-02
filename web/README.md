# Streamwise live

A page of small 2D flow solvers to touch and tilt, for phones first: [streamwise.ondatum.xyz](https://streamwise.ondatum.xyz). Plain files, no build step, no outside services.

| Scene | What it does | Solver |
|---|---|---|
| Falls | Water falls through pegs and turns a wheel; the phone's tilt steers it | particles and a grid (FLIP), on the processor |
| Slosh | The phone is a tank | the same |
| Ink | Heavy ink sinks through still water, whichever way is down | lattice Boltzmann, on the graphics chip |
| Wake | A cylinder to drag about, with its drag and how often it sheds | the same |
| Wing | Pitch it by tilt or touch until it stalls, with its lift and drag | the same |
| Gyroid | A slice through a gyroid lattice | the same |

Draw adds walls to any of them. Without a motion sensor, a dial (or the arrow keys on it) sets which way is down.

These are not Streamwise's own solvers, which are three-dimensional or axisymmetric and need minutes and a desktop GPU. They share its way of taking walls from a distance field and its colours.

## Work on it

    python web/serve.py            # then http://localhost:8790/public/index.html

An iPhone only gives its tilt to a page served over https, so try that on a deployed preview.

`node web/test/tilt.mjs` checks which way is down for iPhones and Androids, with the screen turned or not. `/test/check.html` runs both solvers against known answers (`?deep` solves in 32 bits in place of 16). Last run, cylinder 14 cells across in a stream 16 wide:

| | Here | Published, endless stream |
|---|---|---|
| Re 40, drag coefficient | 1.67 | 1.50 to 1.57 |
| Re 100, drag coefficient | 1.45 | 1.32 to 1.38 |
| Re 100, Strouhal number | 0.169 | 0.164 to 0.167 |
| Re 100, lift coefficient, root mean square | 0.29 | 0.22 to 0.24 |
| Tank tipped 30 degrees, slope of the water after a minute | 0.575 | 0.577 |

Forces read high, mostly because the stream is narrow and its inlet near: cells half the size changed the drag by 1.4 %. The page's own stream is narrower still (7 cylinders), so its figures are higher again. They are for feel, not for design.

## Put it up

    cd web && npx wrangler deploy

`wrangler.jsonc` names the Worker `streamwise-live` and attaches `streamwise.ondatum.xyz`; `ondatum.xyz` has to be in the same Cloudflare account. To deploy on every push, connect the repository to that Worker in the
Cloudflare dashboard (Workers Builds) with `web` as the root folder and `npx wrangler deploy` as the command.

Fonts: Inter and IBM Plex Mono, SIL Open Font License 1.1.
