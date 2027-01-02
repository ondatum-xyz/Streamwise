// What the page's two solvers get against known answers. Serve with `python web/serve.py` and open /test/check.html (add ?deep for 32 bits).
import { GL } from "../public/js/gl.js";
import { Field } from "../public/js/field.js";
import { Liquid } from "../public/js/liquid.js";
import { circle } from "../public/js/shapes.js";

const deep = location.search.includes("deep"), g = new GL(document.getElementById("c"), deep), results = [];
const page = new MessageChannel(), turn = () => new Promise((r) => { page.port1.onmessage = r; page.port2.postMessage(0); });
function report(name, got, want, lo, hi) {
  const ok = got >= lo && got <= hi; results.push({ name, got, ok });
  const tr = document.createElement("tr"); for (const t of [name, got.toFixed(3), want, ok ? "ok" : "NO"]) tr.append(Object.assign(document.createElement("td"), { textContent: t, className: ok ? "" : "no" }));
  document.getElementById("rows").append(tr);
}

// A cylinder 14 cells across in a stream 16 of itself wide. Drag and shedding over the last half of the run.
async function cylinder(re, flows, D = 14, wide = 16, long = 26, more = {}, on = g) {
  const w = D * long, h = D * wide, f = new Field(on, w, h, { way: 1, speed: .1, nu: .1 * D / re }), o = f.body;
  o.x = D * 8; o.y = h / 2 + (more.off ?? .3); Object.assign(f, more); f.setBody(circle(o.x, o.y, D / 2)); f.view = 2;
  const end = flows * D / .1, seen = [], t0 = performance.now();
  for (let k = 0; f.count < end; k++) {
    if (f.count < 20 * D / .1 && re > 50) { f.touch.set([o.x + 2 * D, o.y + D / 2, D, 1]); f.drag.set([.1, .05, 0, 0]); } else f.touch.fill(0);      // a nudge, so the shedding starts soon
    f.run(50);
    const a = f.weighNow();
    if (a.at > end / 2) seen.push([a.at, a.x, a.y]);
    if (k % 20 === 0) f.show();
    document.getElementById("state").textContent = `Re ${re}: ${Math.round(100 * f.count / end)} %, ${((performance.now() - t0) / f.count).toFixed(2)} ms a step`;
    await turn();
  }
  const q = .5 * .01 * D, mean = (i) => seen.reduce((a, b) => a + b[i], 0) / seen.length, lift = mean(2), up = [];
  for (let i = 1; i < seen.length; i++) if (seen[i - 1][2] < lift && seen[i][2] >= lift) { const [a, b] = [seen[i - 1], seen[i]]; up.push(a[0] + (b[0] - a[0]) * (lift - a[2]) / (b[2] - a[2])); }
  const swing = Math.sqrt(seen.reduce((a, b) => a + (b[2] - lift) ** 2, 0) / seen.length) / q;
  const out = { re, drag: mean(1) / q, lift: lift / q, swing, strouhal: up.length > 2 ? (up.length - 1) / (up.at(-1) - up[0]) * D / .1 : 0, weighed: seen.length, ms: (performance.now() - t0) / f.count };
  f.end(); return out;
}

function tank() {
  const l = new Liquid(50, 80, { gravity: 110 }); l.pour(0, 48, 50, 80); l.g = [.5, .866];
  const n = l.n; for (let i = 0; i < 60 * 60; i++) l.step(1 / 60);
  const top = new Float32Array(50).fill(80), full = []; let lost = 0;
  for (let i = 0; i < l.n; i++) { const c = Math.min(49, l.x[i] | 0); top[c] = Math.min(top[c], l.y[i]); if (!(l.x[i] >= 0 && l.x[i] <= 50 && l.y[i] >= 0 && l.y[i] <= 80)) lost++; }
  for (let c = 0; c < 4000; c++) if (l.kind[c] === 1 && l.dense[c] > 2) full.push(l.dense[c]);
  let a = 0, b = 0; for (let c = 3; c < 47; c++) { a += (c - 24.5) * top[c]; b += (c - 24.5) ** 2; }
  return { n, kept: l.n - lost, slope: -a / b, packed: full.reduce((x, y) => x + y, 0) / full.length / l.full };
}

window.cylinder = cylinder; window.GL = GL;
if (!location.search.includes("hand")) {                  // ?hand: only the functions, to call from the console
const t = tank();
report("Tank tipped 30 degrees: slope of the water after a minute", t.slope, "0.577", .52, .64);
report("Water still in the tank, share of what was poured", t.kept / t.n, "1", 1, 1);
report("How tightly the water is packed, against full", t.packed, "1", .93, 1.07);
await turn();
const s = await cylinder(40, 70), u = await cylinder(100, 170);
// The references are for an endless stream. This one is 16 diameters wide with its inlet 8 ahead, which reads high: at Re 40, 1.67 here, 1.64 when 30
// wide, and only 1.4 % less with cells half the size. The steady lift is how the cylinder happens to sit on the cells: 0.0005 centred on them.
report("Cylinder, Re 40: drag coefficient", s.drag, "1.50 to 1.57, more in a narrow stream", 1.5, 1.7);
report("Cylinder, Re 40: lift, steady", Math.abs(s.lift) + s.swing, "0, but for the cells", 0, .05);
report("Cylinder, Re 100: drag coefficient", u.drag, "1.32 to 1.38, more in a narrow stream", 1.32, 1.49);
report("Cylinder, Re 100: Strouhal number", u.strouhal, "0.164 to 0.167", .158, .176);
report("Cylinder, Re 100: lift coefficient, root mean square", u.swing, "0.22 to 0.24, more in a narrow stream", .2, .3);
window.checks = { deep, tank: t, s, u, results };
document.getElementById("state").textContent = `${results.every((r) => r.ok) ? "all ok" : "FAILED"} (${deep ? 32 : 16} bits, ${u.ms.toFixed(2)} ms a step)`;
}
