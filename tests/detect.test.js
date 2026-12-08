// node tests/detect.test.js : checks the tile, decode and merge maths without a browser
const assert = require("assert"); require("../detect.js"); const S = globalThis.SS;
assert.deepStrictEqual(S.tiles(900, 700), [{ x: 0, y: 0, w: 900, h: 700 }]);
const t = S.tiles(1500, 1340); assert.strictEqual(t.length, 4);
for (const k of t) { assert(k.x + k.w <= 1500 && k.y + k.h <= 1340); }
assert.deepStrictEqual([...new Set(t.map((k) => k.x))], [0, 570]);
const big = S.tiles(4000, 3000); assert(big.every((k) => k.w === 930 && k.h === 930)); assert.strictEqual(Math.max(...big.map((k) => k.x + k.w)), 4000);
// decode: one query, class 2 strongest, box centred in a 930 tile offset by (100, 50)
const Q = 2, C = 3, lg = new Float32Array([-5, -5, 3, -9, -9, -9]), bx = new Float32Array([0.5, 0.5, 0.2, 0.1, 0.5, 0.5, 0.1, 0.1]);
const d = S.decode(lg, bx, Q, C, { x: 100, y: 50, w: 930, h: 930 }, 0.3);
assert.strictEqual(d.length, 1); assert.strictEqual(d[0].top[0].c, 2);
assert(Math.abs(d[0].x1 - (100 + 0.4 * 930)) < 1e-3 && Math.abs(d[0].y2 - (50 + 0.55 * 930)) < 1e-3);
// merge keeps the higher-scoring of two overlapping boxes, and keeps separate boxes
const a = { x1: 0, y1: 0, x2: 10, y2: 10, score: 0.9 }, b = { x1: 1, y1: 1, x2: 10, y2: 10, score: 0.5 }, c = { x1: 50, y1: 50, x2: 60, y2: 60, score: 0.4 };
assert.deepStrictEqual(S.merge([b, c, a]), [a, c]);
console.log("detect.js: all checks passed");
