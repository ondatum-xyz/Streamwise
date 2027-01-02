import { GL } from "./gl.js";
import { SCENES } from "./scenes.js";
import { canTilt, mustAsk, startTilt, stopTilt, tilt } from "./tilt.js";

const $ = (id) => document.getElementById(id);
const canvas = $("stage"), frame = $("frame");
const still = matchMedia("(prefers-reduced-motion: reduce)").matches;
let g, run = null, scene = null, view = 0, paused = still, drawing = false, last = 0, frames = 0;
const fingers = new Map();

const ctx = {
  tilt, quality: 1, pixels: [1, 1], small: false,
  get g() { return g; },
  knob(v) { $("knob").value = v; label(v); },
};

// ---- the slider ----
const real = (k, t) => k.log ? Math.round(k.min * (k.max / k.min) ** (t / 1000)) : +t;
const place = (k, v) => k.log ? 1000 * Math.log(v / k.min) / Math.log(k.max / k.min) : v;
const label = (v) => { $("knob-value").textContent = `${v}${scene.knob.unit ?? ""}`; $("knob").setAttribute("aria-valuetext", $("knob-value").textContent); };
const given = (v) => scene.knob.to ? scene.knob.to(v) : v;
$("knob").addEventListener("input", () => { const v = real(scene.knob, $("knob").value); scene.now = v; label(v); run?.set(given(v)); });

// ---- scenes ----
function size() {
  const b = frame.getBoundingClientRect(), px = Math.min(devicePixelRatio || 1, 2);
  canvas.width = Math.max(2, Math.round(b.width * px)); canvas.height = Math.max(2, Math.round(b.height * px));
  ctx.pixels = [canvas.width, canvas.height]; ctx.small = Math.min(b.width, b.height) < 560 || matchMedia("(pointer: coarse)").matches;
}

function build() {
  run?.end(); run = null; fingers.clear(); size();
  run = new scene.make(ctx, given(scene.now ?? scene.knob.value));
  for (let i = 0; i < (still ? 90 : 0); i++) run.frame(1 / 60, []);       // no motion asked for: start from a formed picture
  run.show(view); $("read").replaceChildren(); readout();
}

function open(id) {
  scene = SCENES.find((s) => s.id === id) ?? SCENES[0];
  const k = scene.knob, r = $("knob");
  r.min = k.log ? 0 : k.min; r.max = k.log ? 1000 : k.max; r.step = 1; r.value = place(k, scene.now ?? k.value); $("knob-name").textContent = k.name; label(scene.now ?? k.value);
  view = scene.view ?? 0;
  for (const a of $("scenes").children) { const on = a.hash === `#${scene.id}`; on ? a.setAttribute("aria-current", "true") : a.removeAttribute("aria-current"); if (on) a.scrollIntoView({ block: "nearest", inline: "center" }); }
  $("views").hidden = !scene.views; $("views").replaceChildren(...(scene.views ?? []).map(([name, v]) => {
    const b = document.createElement("button"); b.type = "button"; b.textContent = name; b.setAttribute("aria-pressed", v === view);
    b.onclick = () => { view = v; for (const c of $("views").children) c.setAttribute("aria-pressed", c === b); legend(); if (paused) run.show(view); };
    return b;
  }));
  document.title = `${scene.name} | Streamwise live`;
  setDraw(false); legend(); tiltState(); needle(); hint(); build();
}

function legend() {
  const l = scene.views ? [null, ["0", "speed", `${scene.top ?? 2} × inflow`], ["one way", "spin", "other"], ["low", "pressure", "high"]][view] : scene.legend && [scene.legend[0], "speed", scene.legend[1]];
  $("legend").hidden = !l;
  if (l) { $("legend").dataset.ramp = scene.views && view > 1 ? "two" : "one"; $("legend-text").replaceChildren(...l.map((t) => Object.assign(document.createElement("span"), { textContent: t }))); }
}

function hint() {
  $("hint").textContent = (tilt.live && scene.hint.tilt) || scene.hint.touch; $("hint").classList.remove("gone");
  clearTimeout(hint.t); hint.t = setTimeout(() => $("hint").classList.add("gone"), 7000);
}

function readout() {
  const rows = run?.read() ?? [], box = $("read");
  if (box.children.length !== rows.length) box.replaceChildren(...rows.map(() => { const d = document.createElement("div"); d.append(document.createElement("dt"), document.createElement("dd")); return d; }));
  rows.forEach(([k, v], i) => { box.children[i].children[0].textContent = k; box.children[i].children[1].textContent = v; });
  box.hidden = !rows.length;
}

// ---- tilt ----
function tiltState() {
  const b = $("tilt"), wants = scene.tilts || scene.tiltsBody;
  b.hidden = !wants || !mustAsk(); b.textContent = tilt.live ? "Tilt is on" : "Use tilt"; b.setAttribute("aria-pressed", tilt.live);
  $("dial").hidden = !scene.tilts; $("dial").classList.toggle("live", tilt.live);
}
$("tilt").onclick = async () => {
  if (tilt.live) { stopTilt(); tiltState(); hint(); return; }
  if (!await startTilt(tilting)) $("hint").textContent = "Motion access is off for this site. Close this tab, open the page again and choose Allow.";
};
const tilting = () => { tiltState(); hint(); };
if (canTilt() && !mustAsk()) startTilt(tilting);

const dial = $("dial");
const aim = (x, y) => { const l = Math.hypot(x, y); if (l > 4 && !tilt.live) { tilt.down = [x / l, y / l]; needle(); } };
const needle = () => { const [x, y] = tilt.down; $("needle").style.transform = `rotate(${Math.atan2(y, x) * 180 / Math.PI}deg) scaleX(${Math.min(1, Math.hypot(x, y)).toFixed(2)})`; };
dial.addEventListener("pointerdown", (e) => { dial.setPointerCapture(e.pointerId); turn(e); });
dial.addEventListener("pointermove", (e) => { if (dial.hasPointerCapture(e.pointerId)) turn(e); });
function turn(e) { const b = dial.getBoundingClientRect(); aim(e.clientX - b.x - b.width / 2, e.clientY - b.y - b.height / 2); }
dial.addEventListener("keydown", (e) => {
  const way = { ArrowLeft: [-9, 0], ArrowRight: [9, 0], ArrowUp: [0, -9], ArrowDown: [0, 9] }[e.key];
  if (way) { e.preventDefault(); aim(...way); }
});

// ---- touch ----
const where = (e) => { const b = canvas.getBoundingClientRect(); return [(e.clientX - b.x) / b.width, (e.clientY - b.y) / b.height]; };
canvas.addEventListener("pointerdown", (e) => {
  if (!run) return;
  canvas.setPointerCapture(e.pointerId);
  const [x, y] = where(e), p = { id: e.pointerId, x, y, px: x, py: y, vx: 0, vy: 0, draws: drawing };
  fingers.set(e.pointerId, p); $("hint").classList.add("gone");
  if (drawing) { run.wall(x, y, x, y); if (paused) refresh(); } else run.grab?.(p);
});
canvas.addEventListener("pointermove", (e) => {
  const p = fingers.get(e.pointerId);
  if (!p) return;
  const [x, y] = where(e);
  if (p.draws) { if (Math.hypot((x - p.x) * frame.clientWidth, (y - p.y) * frame.clientHeight) > 5) { run.wall(p.x, p.y, x, y); p.x = x; p.y = y; if (paused) refresh(); } return; }
  p.x = x; p.y = y;
});
const lift = (e) => { const p = fingers.get(e.pointerId); if (!p) return; run?.drop?.(p); run?.inkOf?.delete(p.id); fingers.delete(e.pointerId); };
for (const k of ["pointerup", "pointercancel", "lostpointercapture"]) canvas.addEventListener(k, lift);
for (const k of ["touchstart", "touchmove", "gesturestart", "contextmenu"]) frame.addEventListener(k, (e) => { if (e.target === canvas) e.preventDefault(); }, { passive: false });
function refresh() { if (run.f) run.f.setBody(run.shape?.()); run.show(view); }

// ---- buttons ----
function setDraw(on) { drawing = on; $("draw").setAttribute("aria-pressed", on); frame.classList.toggle("drawing", on); }
$("draw").onclick = () => { setDraw(!drawing); if (drawing) { hint(); $("hint").textContent = "Draw a wall with your finger."; } };
$("clear").onclick = () => { scene.now = undefined; const s = scene; open(s.id); };
function setPaused(on) { paused = on; $("pause").textContent = on ? "Play" : "Pause"; last = 0; }
$("pause").onclick = () => setPaused(!paused);
$("about-open").onclick = () => $("about").showModal();
$("about").addEventListener("click", (e) => { if (e.target === $("about")) $("about").close(); });

// ---- the loop ----
// Fewer solver steps when frames come late, and back again if that was not the cause (a phone saving power draws 30 a second).
const pace = { sum: 0, n: 0, before: 0, fixed: false };
function keepUp(dt) {
  if (pace.fixed) return;
  pace.sum += dt; if (++pace.n < 45) return;
  const mean = pace.sum / pace.n; pace.sum = pace.n = 0;
  if (pace.before) {
    if (mean > pace.before * .92) { ctx.quality = Math.min(1, ctx.quality / .7); pace.fixed = true; }
    pace.before = 0; return;
  }
  if (mean > .0235 && ctx.quality > .3) { pace.before = mean; ctx.quality *= .7; }
}

function tick(t) {
  requestAnimationFrame(tick);
  if (!run || paused || document.hidden || g.gl.isContextLost()) { last = 0; return; }
  const raw = last ? (t - last) / 1000 : 1 / 60, dt = Math.min(raw, 1 / 30); last = t;
  if (raw < .2) keepUp(raw);
  const hold = [];
  for (const p of fingers.values()) if (!p.draws) { const k = .5; p.vx += ((p.x - p.px) / dt - p.vx) * k; p.vy += ((p.y - p.py) / dt - p.vy) * k; p.px = p.x; p.py = p.y; hold.push(p); }
  run.frame(dt, hold); run.show(view);
  if (++frames % 12 === 0) readout();
  needle();
}

function fail(e) { console.error(e); run = null; $("sorry").hidden = false; }
function start() { try { g = new GL(canvas); open(location.hash.slice(1)); } catch (e) { fail(e); } }

$("scenes").replaceChildren(...SCENES.map((s) => Object.assign(document.createElement("a"), { href: `#${s.id}`, textContent: s.name })));
addEventListener("hashchange", () => { try { open(location.hash.slice(1)); } catch (e) { fail(e); } });
let later; new ResizeObserver(() => { clearTimeout(later); later = setTimeout(() => { const b = frame.getBoundingClientRect(), k = canvas.width / (b.width || 1); if (run && (Math.abs(canvas.width - b.width * k) > 2 || Math.abs(canvas.height - b.height * k) > 2)) build(); }, 200); }).observe(frame);
canvas.addEventListener("webglcontextlost", (e) => { e.preventDefault(); run = null; });
canvas.addEventListener("webglcontextrestored", start);
setPaused(paused); start(); requestAnimationFrame(tick);
// For the checks in web/test: run a scene by hand, `seconds` at 60 frames each, whether or not the page is being drawn.
window.live = { get run() { return run; }, ctx, pace, tilt, open, async go(seconds, each) {
  const page = new MessageChannel(), turn = () => new Promise((r) => { page.port1.onmessage = r; page.port2.postMessage(0); });      // the GPU's answers only come in between turns
  for (let i = 0; i < seconds * 60; i++) { run.frame(1 / 60, each?.(i) ?? []); for (let n = 0; n < (run.f?.sync ? 400 : 1); n++) { await turn(); if (run.f?.sync && g.gl.getSyncParameter(run.f.sync, g.gl.SYNC_STATUS) === g.gl.SIGNALED) break; } }
  run.show(view); readout();
} };
