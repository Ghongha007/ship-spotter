// ship-spotter: the maths around the model (tiles, decoding, merging). Classic script, no DOM, so Node tests can load it.
(function (root) {
  "use strict";
  const SIZE = 800;                 // the model's input: images are stretched to 800 x 800 (as in training)
  const TILE = 930, OVERLAP = 150;  // ShipRSImageNet's xView images were cut into 930 px tiles with 150 px overlap

  // Tiles covering a W x H image. Small images are one tile (the whole image).
  function tiles(W, H) {
    if (W <= TILE * 1.2 && H <= TILE * 1.2) return [{ x: 0, y: 0, w: W, h: H }];
    const step = TILE - OVERLAP, xs = [], ys = [];
    for (let x = 0; ; x += step) { if (x + TILE >= W) { xs.push(Math.max(0, W - TILE)); break; } xs.push(x); }
    for (let y = 0; ; y += step) { if (y + TILE >= H) { ys.push(Math.max(0, H - TILE)); break; } ys.push(y); }
    const out = [];
    for (const y of ys) for (const x of xs) out.push({ x, y, w: Math.min(TILE, W), h: Math.min(TILE, H) });
    return out;
  }

  // RGBA pixels of an 800 x 800 canvas -> Float32 NCHW, values 0..1 (rescale 1/255, no normalisation)
  function toTensorData(rgba) {
    const n = SIZE * SIZE, d = new Float32Array(3 * n);
    for (let i = 0; i < n; i++) { d[i] = rgba[i * 4] / 255; d[n + i] = rgba[i * 4 + 1] / 255; d[2 * n + i] = rgba[i * 4 + 2] / 255; }
    return d;
  }

  const sig = (x) => 1 / (1 + Math.exp(-x));
  // logits [Q*C], boxes [Q*4] (cx, cy, w, h as fractions) -> one detection per query above the threshold,
  // with its top three classes, in the original image's pixels (offset by the tile).
  function decode(logits, boxes, Q, C, tile, threshold) {
    const out = [];
    for (let q = 0; q < Q; q++) {
      const s = []; for (let c = 0; c < C; c++) s.push([sig(logits[q * C + c]), c]);
      s.sort((a, b) => b[0] - a[0]);
      if (s[0][0] < threshold) continue;
      const [cx, cy, w, h] = [boxes[q * 4], boxes[q * 4 + 1], boxes[q * 4 + 2], boxes[q * 4 + 3]];
      out.push({ x1: tile.x + (cx - w / 2) * tile.w, y1: tile.y + (cy - h / 2) * tile.h, x2: tile.x + (cx + w / 2) * tile.w, y2: tile.y + (cy + h / 2) * tile.h,
        score: s[0][0], top: s.slice(0, 3).map(([p, c]) => ({ c, p })) });
    }
    return out;
  }

  function iou(a, b) {
    const ix = Math.max(0, Math.min(a.x2, b.x2) - Math.max(a.x1, b.x1)), iy = Math.max(0, Math.min(a.y2, b.y2) - Math.max(a.y1, b.y1));
    const i = ix * iy, u = (a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1) - i;
    return u > 0 ? i / u : 0;
  }
  // Merge duplicates from overlapping tiles (and the model's own near-duplicates): keep the highest score.
  function merge(dets, thr = 0.5) {
    const keep = [];
    for (const d of [...dets].sort((a, b) => b.score - a.score)) if (!keep.some((k) => iou(k, d) > thr)) keep.push(d);
    return keep;
  }

  root.SS = Object.assign(root.SS || {}, { SIZE, TILE, OVERLAP, tiles, toTensorData, decode, iou, merge });
})(typeof window !== "undefined" ? window : globalThis);
