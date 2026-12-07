#!/usr/bin/env node
/**
 * Local L1 pure-JS unit tests + HTTP Range/COOP/COEP/CORP server verification
 * + agentskills.io SKILL.md validation (zero Chrome GPU launch on L1).
 */

import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

import {
  analyzeFromPdf21,
  buildGradationCsv,
  buildGradationJson,
  compareArrays,
  computeFehrDmCm,
  computeGsdCmPerPx,
  computeGsdFromReferenceWidthCm,
  computeJsd,
  computeShannonEntropy,
  preprocessRgbaToTile,
} from "../web/gradation_analytics.js";
import { BUNDLED_MODELS, MODEL_FILES, resolveModelUrl } from "../web/model_registry.js";
import {
  buildClippedHeatmapRgba,
  groupPebblesBySieveBin,
  segmentGravelPebbles,
  sizeCmToColorRgb,
} from "../web/pebble_segmenter.js";
import { startGrainLoopWebServer } from "../web/server.js";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const ROOT = path.resolve(__dirname, "..");
const WEB_DIR = path.join(ROOT, "web");

function runAnalyticsTests() {
  const demoMeta = JSON.parse(fs.readFileSync(path.join(WEB_DIR, "sample_tiles", "demo_tiles_metadata.json"), "utf8"));
  assert.equal(demoMeta.tiles.length, 4, "Expected 4 Kleine Emme demo tiles");

  for (const tile of demoMeta.tiles) {
    const m = analyzeFromPdf21({
      modelId: "ground_truth_check",
      modelTitle: tile.tile_name,
      rawPdf21: tile.pdf21,
      gsdScaleFactor: 1.0,
      rawDirectDmCm: tile.gt_dm_cm,
    });
    assert(Math.abs(m.dmFehrCm - tile.dm_fehr_cm) < 1e-3, `Tile ${tile.slot} Fehr mismatch: ${m.dmFehrCm} vs ${tile.dm_fehr_cm}`);
    assert(Math.abs(m.d50Cm - tile.d50_cm) < 1e-3, `Tile ${tile.slot} D50 mismatch: ${m.d50Cm} vs ${tile.d50_cm}`);
    assert(Math.abs(m.d84Cm - tile.d84_cm) < 1e-3, `Tile ${tile.slot} D84 mismatch: ${m.d84Cm} vs ${tile.d84_cm}`);
    assert(Math.abs(m.manningStricklerN - tile.manning_n) < 1e-4, `Tile ${tile.slot} Manning n mismatch`);
    assert.equal(m.uscsCode, tile.uscs, `Tile ${tile.slot} USCS mismatch`);
    assert(m.d10Cm <= m.d16Cm && m.d16Cm <= m.d30Cm && m.d30Cm <= m.d50Cm && m.d50Cm <= m.d60Cm && m.d60Cm <= m.d65Cm && m.d65Cm <= m.d84Cm && m.d84Cm <= m.d90Cm);

    // 2x GSD scaling check
    const scaled = analyzeFromPdf21({
      modelId: "scaled_check",
      modelTitle: tile.tile_name,
      rawPdf21: tile.pdf21,
      gsdScaleFactor: 2.0,
      rawDirectDmCm: tile.gt_dm_cm,
    });
    assert(Math.abs(scaled.dmFehrCm - 2.0 * m.dmFehrCm) < 1e-3);
    assert(Math.abs(scaled.dmDirectCm - 2.0 * m.dmDirectCm) < 1e-3);
    assert(Math.abs(scaled.d65Cm - 2.0 * m.d65Cm) < 1e-3);
  }

  // Shannon entropy & JSD
  const unif = new Float32Array(21).fill(1 / 21);
  const peaked = new Float32Array(21).fill(0.015);
  peaked[5] = 0.70;
  assert(computeShannonEntropy(peaked) < computeShannonEntropy(unif), "Peaked entropy must be lower than uniform");
  assert(computeJsd(peaked, peaked) < 1e-6, "Identical JSD must be ~0");
  assert(computeJsd(unif, peaked) > 0.05, "Distinct JSD must be > 0.05");

  // Optical GSD & Center-Crop preprocessing
  const g1 = computeGsdCmPerPx({ cameraHeightMeters: 1.0, nadirTiltDeg: 0 });
  const g2 = computeGsdCmPerPx({ cameraHeightMeters: 2.0, nadirTiltDeg: 0 });
  assert(Math.abs(g2 - 2 * g1) < 1e-4, "Optical GSD must scale linearly with height");
  assert(Math.abs(computeGsdFromReferenceWidthCm(50.0) - 0.25) < 1e-5);

  const mockRgba = new Uint8ClampedArray(400 * 600 * 4).fill(128);
  const prep = preprocessRgbaToTile(mockRgba, 400, 600);
  assert.equal(prep.floatNhwc.length, 500 * 200 * 3);
  assert.equal(prep.tileRgba.length, 500 * 200 * 4);
  assert(Math.abs(prep.floatNhwc[0] - 128 / 255) < 1e-3);

  // Parity + CSV/JSON builders
  const cmp = compareArrays([1, 2, 3], [1, 2, 3]);
  assert.equal(cmp.all_finite, true);
  assert(Math.abs(cmp.cos_sim - 1.0) < 1e-5);
  const m0 = analyzeFromPdf21({ modelId: "m0", modelTitle: "Test", rawPdf21: demoMeta.tiles[0].pdf21, rawDirectDmCm: 5.18 });
  const csv = buildGradationCsv([m0], { gsdCmPerPx: 0.25, tiltDeg: 0 });
  assert(csv.includes("Model,Accelerator,Direct_dm_cm"));
  const js = JSON.parse(buildGradationJson(m0, [m0], { inputLabel: "Tile #1" }));
  assert.equal(js.inputLabel, "Tile #1");
  console.log("[PASS] Pure-JS GradationAnalytics, Fehr (1987), Optical GSD, and Preprocess tests");
}

function runRegistryAndFileTests() {
  assert.equal(BUNDLED_MODELS.length, 7, "Expected 7 bundled architectures");
  assert.equal(Object.keys(MODEL_FILES).length, 9, "Expected 9 TFLite entries");
  for (const [k, entry] of Object.entries(MODEL_FILES)) {
    const fp = path.join(WEB_DIR, entry.localPath);
    assert(fs.existsSync(fp) && fs.statSync(fp).size > 10000, `Missing or tiny model for ${k}: ${fp}`);
    const url = resolveModelUrl(k, { baseUrl: "http://127.0.0.1:8877/index.html" });
    assert(url.startsWith("http://127.0.0.1:8877/models/litert/"));
  }
  assert(fs.existsSync(path.join(WEB_DIR, "vendor/litertjs/litert_bundle.mjs")), "Missing litert_bundle.mjs");
  assert(fs.existsSync(path.join(WEB_DIR, "vendor/litertjs/wasm/litert_wasm_internal.wasm")), "Missing local litert_wasm_internal.wasm");
  assert(fs.existsSync(path.join(WEB_DIR, "sample_tiles/cpu_reference_predictions.json")), "Missing cpu_reference_predictions.json");
  assert(fs.existsSync(path.join(WEB_DIR, "models/litert/loopvit_coda_dense.bin")), "Missing loopvit_coda_dense.bin");
  assert(fs.existsSync(path.join(WEB_DIR, "models/litert/loopvit_coda_dense.json")), "Missing loopvit_coda_dense.json");
  const denseMeta = JSON.parse(fs.readFileSync(path.join(WEB_DIR, "models/litert/loopvit_coda_dense.json"), "utf8"));
  assert.equal(fs.statSync(path.join(WEB_DIR, "models/litert/loopvit_coda_dense.bin")).size, denseMeta.total_bytes);

  const skillText = fs.readFileSync(path.join(WEB_DIR, "skills/grainloop-edge-webgpu/SKILL.md"), "utf8");
  assert(!skillText.includes("/home/kaiser"), "SKILL.md must not leak local paths");
  assert(skillText.includes('standard: "agentskills.io"'));
  assert(skillText.includes('version: "1.1.0"'));

  const llmsText = fs.readFileSync(path.join(WEB_DIR, "llms.txt"), "utf8");
  assert(!llmsText.includes("/home/kaiser"), "llms.txt must not leak local paths");
  assert(llmsText.includes("https://1kaiser.github.io/grainloop-edge/"), "llms.txt missing live URL");

  const idxHtml = fs.readFileSync(path.join(WEB_DIR, "index.html"), "utf8");
  assert(idxHtml.includes("application/ld+json"), "index.html missing JSON-LD SoftwareApplication");
  assert(idxHtml.includes('href="./llms.txt"'), "index.html missing llms.txt discovery link");
  assert(idxHtml.includes('href="./SKILL.md"'), "index.html missing root SKILL.md discovery link");
  assert.equal((idxHtml.match(/id="downloadSkillBtn"/g) || []).length, 1, "Expected exactly one #downloadSkillBtn");
  const embMatch = idxHtml.match(/<script id="grainloop-agent-skill" type="text\/markdown">([\s\S]*?)<\/script>/);
  assert(embMatch, "index.html missing embedded #grainloop-agent-skill block");
  assert.equal(embMatch[1].trim(), skillText.trim(), "Embedded #grainloop-agent-skill must match SKILL.md verbatim");
  console.log("[PASS] Model registry, bundled TFLite/Dense files, llms.txt, embedded SKILL.md, and vendor WASM checks");
}

function runSegmentationTests() {
  // Synthetic 200x500 pebble field with dark crevices and 30 bright stone ellipses of varied sizes
  const W = 200;
  const H = 500;
  const rgba = new Uint8ClampedArray(W * H * 4);
  for (let i = 0; i < W * H; i++) {
    rgba[i * 4] = 28;
    rgba[i * 4 + 1] = 28;
    rgba[i * 4 + 2] = 30;
    rgba[i * 4 + 3] = 255;
  }
  const drawEllipse = (cx, cy, rx, ry, lum) => {
    const x0 = Math.max(2, Math.floor(cx - rx));
    const x1 = Math.min(W - 3, Math.ceil(cx + rx));
    const y0 = Math.max(2, Math.floor(cy - ry));
    const y1 = Math.min(H - 3, Math.ceil(cy + ry));
    for (let y = y0; y <= y1; y++) {
      for (let x = x0; x <= x1; x++) {
        const d2 = ((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2;
        if (d2 <= 1.0) {
          const j = (y * W + x) * 4;
          const v = Math.round(lum * (1 - 0.14 * d2));
          rgba[j] = v;
          rgba[j + 1] = v;
          rgba[j + 2] = Math.max(0, v - 8);
        }
      }
    }
  };
  let seedIdx = 0;
  for (let gy = 25; gy <= 475; gy += 36) {
    for (let gx = 24; gx <= 176; gx += 38) {
      const rMinor = 5 + (seedIdx % 4) * 3;
      const rMajor = rMinor + 3;
      drawEllipse(gx, gy, rMajor, rMinor, 175 + (seedIdx % 3) * 15);
      seedIdx++;
    }
  }
  const mockSpatial = {
    meshH: 32,
    meshW: 13,
    stepDeltaMaps: [new Array(32 * 13).fill(0.4)],
    stepDenseDmMaps: [new Array(32 * 13).fill(6.2)],
    syncMap: new Array(32 * 13).fill(0.92),
  };
  const seg = segmentGravelPebbles(rgba, W, H, { spatialFeatures: mockSpatial });
  assert(seg.pebbles.length >= 25, `Expected >=25 segmented synthetic pebbles, got ${seg.pebbles.length}`);
  assert(seg.pebbles.every((p) => p.nominalDmCm > 0.5 && p.nominalDmCm < 25 && p.neuralDmCm > 5.0));

  const bins = groupPebblesBySieveBin(seg.pebbles, 1.0);
  assert(bins.filter((b) => b.length > 0).length >= 2, "Expected pebbles grouped across >=2 size bins");

  const cRgb = sizeCmToColorRgb(4.5);
  assert.equal(cRgb.length, 3);
  const heatSize = buildClippedHeatmapRgba(seg, rgba, { mode: "size" });
  const heatCtm = buildClippedHeatmapRgba(seg, rgba, { mode: "ctm", ctmSubMode: "wave", spatialFeatures: mockSpatial });
  // Crevice corner pixel (0,0) must remain strictly untouched dark background!
  assert.equal(seg.labels[0], 0);
  assert.equal(heatSize[0], rgba[0]);
  assert.equal(heatCtm[0], rgba[0]);
  // Interior pebble pixel must be tinted
  const firstPeb = seg.pebbles[0];
  const pIdx = Math.round(firstPeb.cy) * W + Math.round(firstPeb.cx);
  assert(seg.labels[pIdx] > 0);
  assert(heatSize[pIdx * 4] !== rgba[pIdx * 4] || heatSize[pIdx * 4 + 1] !== rgba[pIdx * 4 + 1]);
  console.log(`[PASS] Watershed pebble segmentation (${seg.pebbles.length} pebbles), bin grouping, and clipped heatmaps`);
}

async function runHttpServerTests() {
  const srv = await startGrainLoopWebServer({ webDir: WEB_DIR, port: 0 });
  try {
    const idx = await fetch(`${srv.url}/index.html`);
    assert.equal(idx.status, 200);
    assert.equal(idx.headers.get("cross-origin-opener-policy"), "same-origin");
    assert.equal(idx.headers.get("cross-origin-embedder-policy"), "credentialless");

    const skill = await fetch(`${srv.url}/SKILL.md?download=1`);
    assert.equal(skill.status, 200);
    assert((await skill.text()).includes("GrainLoop Edge Web"));

    const llms = await fetch(`${srv.url}/llms.txt`);
    assert.equal(llms.status, 200);
    assert((await llms.text()).includes("GRAINLOOP_AGENT_API"));

    const rangeResp = await fetch(`${srv.url}/models/litert/grainet_loopvit_static_t4_dynamic_int8.tflite`, {
      headers: { Range: "bytes=0-15" },
    });
    assert.equal(rangeResp.status, 206);
    const buf = new Uint8Array(await rangeResp.arrayBuffer());
    assert.equal(buf.length, 16);
    const magic = new TextDecoder().decode(buf.subarray(4, 8));
    assert.equal(magic, "TFL3", `Unexpected TFLite FlatBuffer magic: ${magic}`);

    const sd = await fetch(`${srv.url}/api/shutdown`, { method: "POST" });
    assert.equal(sd.status, 200);
    console.log(`[PASS] HTTP 200/206 Range + COOP/COEP + TFL3 magic + /api/shutdown verified at ${srv.url}`);
  } finally {
    await srv.close();
  }
}

async function main() {
  runAnalyticsTests();
  runRegistryAndFileTests();
  runSegmentationTests();
  await runHttpServerTests();
  console.log("[ALL LOCAL CHECKS PASSED]");
}

main().catch((err) => {
  console.error("[LOCAL TEST FAILED]", err);
  process.exit(1);
});
