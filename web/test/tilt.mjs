// Which way is down, for both kinds of phone and a turned screen: node web/test/tilt.mjs
import assert from "node:assert";
const G = 9.81;
async function phone(agent, turn, x, y) {
  let moved;
  class DeviceMotionEvent {}
  if (agent === "iPhone") DeviceMotionEvent.requestPermission = async () => "granted";
  Object.assign(globalThis, { DeviceMotionEvent, matchMedia: () => ({ matches: true }), screen: { orientation: { angle: turn } }, window: { addEventListener: (_, f) => moved = f } });
  Object.defineProperty(globalThis, "navigator", { value: { userAgent: agent, platform: agent, maxTouchPoints: 5 }, configurable: true });
  const { startTilt, tilt } = await import(`../public/js/tilt.js?${Math.random()}`);
  let told = 0; assert(await startTilt(() => told++));
  assert(!tilt.live);                                  // not until a reading comes
  const k = agent === "iPhone" ? -1 : 1;
  for (let i = 0; i < 60; i++) moved({ accelerationIncludingGravity: { x: k * x, y: k * y, z: 0 } });
  assert(tilt.live && told === 1);
  return tilt.down.map((v) => Math.round(v * 100) / 100 + 0);
}
// Readings are Android's: the push that holds the phone up, along x to its right edge and y to its top.
for (const agent of ["Android", "iPhone"]) {
  assert.deepEqual(await phone(agent, 0, 0, G), [0, 1], "upright");
  assert.deepEqual(await phone(agent, 0, -G, 0), [1, 0], "on its right edge, screen not turned");
  assert.deepEqual(await phone(agent, 0, G, 0), [-1, 0], "on its left edge, screen not turned");
  assert.deepEqual(await phone(agent, 90, G, 0), [0, 1], "on its left edge, screen turned to match");
  assert.deepEqual(await phone(agent, 270, -G, 0), [0, 1], "on its right edge, screen turned to match");
  assert.deepEqual(await phone(agent, 0, 0, 0), [0, 0], "flat on a table");
  assert.deepEqual(await phone(agent, 0, 0, 6 * G), [0, 2.2], "shaken: held to 2.2");
}
console.log("tilt: 14 cases pass");
