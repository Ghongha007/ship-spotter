// ship-spotter page. Plain script: labels.js, detect.js, ONNX Runtime Web.
(function () {
  "use strict";
  const L = window.SS_LABELS, M = window.SS_MODEL, $ = (id) => document.getElementById(id);
  const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  const pct = (x) => `${Math.round(x * 100)}%`;
  let session = null, img = null, dets = [];

  $("accuracy").textContent = `Measured on the dataset's ${M.test.images} held-back test images: mAP@50 ${M.test.mAP50.toFixed(2)} ` +
    `(roughly, how often a box and its type are right on average across the 50 types, with a loose box match) and COCO mAP ` +
    `${M.test.mAP.toFixed(2)} (strict). Small ships are the weak spot: ${M.test.mAP_small.toFixed(2)}. Your images will ` +
    `often differ from the test set, so expect worse.`;

  function status(t, kind = "") { $("status").textContent = t; $("status").className = "status " + kind; }
  const name = (c) => (L[c].general ? `${L[c].general}, exact type unclear` : L[c].dock ? "dock (not a ship)" : L[c].n);

  // ---- model: download once, keep in the browser's cache where allowed
  async function loadModel() {
    $("loadModel").disabled = true; $("prog").hidden = false;
    try {
      ort.env.wasm.numThreads = 1;   // no cross-origin isolation here, so one thread
      ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/";
      let cache = null, cached = null;
      try { cache = await caches.open("ship-spotter-" + M.revision); cached = await cache.match(M.url); } catch (_) { cache = null; }
      let buf;
      if (cached) { status("Loading the model from this browser's cache…"); buf = new Uint8Array(await cached.arrayBuffer()); }
      else {
        status("Downloading the model…");
        const res = await fetch(M.url); if (!res.ok) throw new Error("download failed: " + res.status);
        const total = +res.headers.get("content-length") || M.bytes, reader = res.body.getReader(), parts = []; let got = 0;
        for (;;) { const { done, value } = await reader.read(); if (done) break; parts.push(value); got += value.length;
          $("prog").value = got / total; status(`Downloading the model: ${Math.round(got / 1e6)} of ${Math.round(total / 1e6)} MB…`); }
        buf = new Uint8Array(got); let p = 0; for (const x of parts) { buf.set(x, p); p += x.length; }
        if (cache) { try { await cache.put(M.url, new Response(buf)); } catch (_) { /* storage not allowed here: fine */ } }
      }
      status("Starting the model…");
      session = await ort.InferenceSession.create(buf, { executionProviders: ["wasm"] });
      $("file").disabled = false; $("prog").hidden = true; $("loadModel").textContent = "Model loaded";
      status("Ready. Choose a satellite image.", "ok");
      if (img) $("go").disabled = false;
    } catch (e) { $("loadModel").disabled = false; $("prog").hidden = true; status("Couldn't load the model: " + e.message + ". Check your connection and try again.", "err"); }
  }

  // ---- image and drawing
  const cv = $("photo"), cx = cv.getContext("2d");
  function draw() {
    if (!img) return;
    const maxW = cv.parentElement.clientWidth || 600, k = Math.min(1, maxW / img.naturalWidth);
    cv.width = Math.round(img.naturalWidth * k); cv.height = Math.round(img.naturalHeight * k);
    cx.drawImage(img, 0, 0, cv.width, cv.height);
    shown().forEach((d, i) => {
      const col = L[d.top[0].c].dock ? "#94a3b8" : "#fbbf24";
      cx.strokeStyle = col; cx.lineWidth = 2; cx.strokeRect(d.x1 * k, d.y1 * k, (d.x2 - d.x1) * k, (d.y2 - d.y1) * k);
      const t = String(i + 1); cx.font = "bold 13px system-ui"; const w = cx.measureText(t).width + 8;
      cx.fillStyle = col; cx.fillRect(d.x1 * k, d.y1 * k - 17, w, 17); cx.fillStyle = "#111"; cx.fillText(t, d.x1 * k + 4, d.y1 * k - 4);
    });
  }
  const shown = () => dets.filter((d) => d.score >= $("thr").value / 100 && ($("showDocks").checked || !L[d.top[0].c].dock));

  function list() {
    const s = shown(), ships = s.filter((d) => !L[d.top[0].c].dock);
    $("out").hidden = false;
    $("summary").textContent = ships.length ? `${ships.length} possible ship${ships.length > 1 ? "s" : ""} above ${$("thr").value}% confidence. ` +
      `Numbers match the boxes on the image. Lower the slider to see weaker candidates, raise it to see only the surest.`
      : `No ships above ${$("thr").value}%. Try lowering the slider, or a sharper or closer image (about 0.3 to 1 m per pixel).`;
    $("list").innerHTML = s.map((d, i) => `<li><span class="num">${i + 1}</span><div><b>${esc(name(d.top[0].c))}</b> <span class="pct">${pct(d.top[0].p)}</span>` +
      `<div class="alts">Also possible: ${d.top.slice(1).map((t) => `${esc(name(t.c))} ${pct(t.p)}`).join(" · ")}</div>` +
      `<div class="meta">Box ${Math.round(d.x2 - d.x1)} × ${Math.round(d.y2 - d.y1)} px</div></div></li>`).join("");
  }

  async function run() {
    if (!session || !img) return;
    $("go").disabled = true;
    const W = img.naturalWidth, H = img.naturalHeight, T = SS.tiles(W, H), c = document.createElement("canvas");
    c.width = SS.SIZE; c.height = SS.SIZE; const g = c.getContext("2d", { willReadFrequently: true });
    g.imageSmoothingEnabled = true; g.imageSmoothingQuality = "high";
    let all = []; const t0 = performance.now();
    try {
      for (let i = 0; i < T.length; i++) {
        const t = T[i];
        status(T.length > 1 ? `Scanning tile ${i + 1} of ${T.length}…` : "Looking for ships…");
        await new Promise((r) => setTimeout(r, 30));   // let the page repaint
        g.drawImage(img, t.x, t.y, t.w, t.h, 0, 0, SS.SIZE, SS.SIZE);
        const data = SS.toTensorData(g.getImageData(0, 0, SS.SIZE, SS.SIZE).data);
        const out = await session.run({ pixel_values: new ort.Tensor("float32", data, [1, 3, SS.SIZE, SS.SIZE]) });
        const [, Q, C] = out.logits.dims;
        all = all.concat(SS.decode(out.logits.data, out.pred_boxes.data, Q, C, t, 0.1));
      }
      dets = SS.merge(all);
      status(`Done in ${((performance.now() - t0) / 1000).toFixed(1)} s${T.length > 1 ? ` (${T.length} tiles)` : ""}.`, "ok");
      draw(); list();
    } catch (e) { status("Something went wrong: " + e.message, "err"); }
    $("go").disabled = false;
  }

  function useFile(f) {
    if (!f || !f.type.startsWith("image/")) return;
    const im = new Image();
    im.onload = () => {
      img = im; dets = []; $("stage").hidden = false; $("out").hidden = true; draw();
      const T = SS.tiles(im.naturalWidth, im.naturalHeight);
      $("info").textContent = `${im.naturalWidth} × ${im.naturalHeight} px${T.length > 1 ? `, scanned in ${T.length} tiles` : ""}.` +
        (T.length > 25 ? " That's a big image: it may take a few minutes. A tighter crop is faster." : "");
      $("go").disabled = !session;
      if (session) run();
    };
    im.onerror = () => status("That file couldn't be read as an image.", "err");
    im.src = URL.createObjectURL(f);
  }

  $("example").addEventListener("click", async () => {
    if (!session) await loadModel();
    if (!session) return;
    const b = await (await fetch("examples/norfolk-2025-naip.jpg")).blob();
    useFile(new File([b], "norfolk-2025-naip.jpg", { type: "image/jpeg" }));
  });
  $("loadModel").addEventListener("click", loadModel);
  $("go").addEventListener("click", run);
  $("file").addEventListener("change", (e) => useFile(e.target.files[0]));
  const drop = $("drop");
  drop.addEventListener("dragover", (e) => { e.preventDefault(); drop.classList.add("over"); });
  drop.addEventListener("dragleave", () => drop.classList.remove("over"));
  drop.addEventListener("drop", (e) => { e.preventDefault(); drop.classList.remove("over"); if (session) useFile(e.dataTransfer.files[0]); });
  $("thr").addEventListener("input", () => { $("thrOut").textContent = $("thr").value; if (dets.length) { draw(); list(); } });
  $("showDocks").addEventListener("change", () => { if (dets.length) { draw(); list(); } });
  window.addEventListener("resize", draw);
  window.SS_APP = { useFile, run, get dets() { return dets; }, get ready() { return !!session; }, loadModel };   // for tests
})();
