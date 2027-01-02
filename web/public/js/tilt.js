// Which way is down. From the phone's motion sensor when it is allowed, otherwise from the dial or the arrow keys.
// down: x to the right of the screen and y to its foot, 1 when the screen stands upright.
export const tilt = { down: [0, 1], live: false };
const G = 9.81;
let started = null, apple = null;                      // iPhones give the pull with the opposite sign to everyone else

// The screen's own axes, whichever way round the page is shown.
export function toScreen(x, y, turn) {
  const t = turn * Math.PI / 180, c = Math.cos(t), s = Math.sin(t);
  return [x * c - y * s, x * s + y * c];
}

function moved(e) {
  const a = e.accelerationIncludingGravity;
  if (!a || a.x === null || a.y === null) return;
  if (!tilt.live) { tilt.live = true; started?.(); }
  apple ??= /iP(hone|ad|od)/.test(navigator.userAgent) || (navigator.platform === "MacIntel" && navigator.maxTouchPoints > 1);
  // Android: a phone stood upright reads +9.8 along y (up the phone). Down on the screen is then the same number, and x turns over.
  const k = (apple ? -1 : 1) / G, p = [-a.x * k, a.y * k];
  let [x, y] = toScreen(p[0], p[1], -(screen.orientation?.angle ?? window.orientation ?? 0));
  const l = Math.hypot(x, y), most = 2.2;
  if (l > most) { x *= most / l; y *= most / l; }
  tilt.down[0] += (x - tilt.down[0]) * .35; tilt.down[1] += (y - tilt.down[1]) * .35;
}

export const canTilt = () => typeof DeviceMotionEvent !== "undefined" && matchMedia("(pointer: coarse)").matches;
export const mustAsk = () => canTilt() && typeof DeviceMotionEvent.requestPermission === "function";

// Tilt is on from the first reading, which calls `then`. On an iPhone, call this from a tap: it only asks then.
export async function startTilt(then) {
  if (mustAsk()) {
    let said = "denied";
    try { said = await DeviceMotionEvent.requestPermission(); } catch { /* not from a tap, or not over https */ }
    if (said !== "granted") return false;
  }
  started = then;
  window.addEventListener("devicemotion", moved);
  return true;
}

export function stopTilt() { window.removeEventListener("devicemotion", moved); tilt.live = false; tilt.down[0] = 0; tilt.down[1] = 1; }
