---
name: grainloop-edge-webgpu
description: >-
  Run client-side fluvial gravel-bed grain-size distribution (21-bin PDF, D10..D90, Fehr d_m,
  USCS, and Manning's n), Sakana CTM temporal/spatial neural heatmaps (Dense-Coda 32x13), watershed
  pebble segmentation, and multi-image batch inference in a browser or Python runtime using
  GrainLoop Edge (LoopGrainViT-Adaptive 346.1 KiB + 6 benchmark models via @litertjs/core@2.6.0 WebGPU/WASM).
license: MIT
compatibility: >-
  Requires Chromium/Chrome/Edge (WebGPU when navigator.gpu is available, automatic XNNPACK WASM
  fallback on any WebAssembly browser over HTTPS or localhost), or Python 3.10+ with ai_edge_litert
  for direct headless .tflite inference.
metadata:
  standard: "agentskills.io"
  version: "1.1.0"
  author: "1kaiser"
  runtimes: "@litertjs/core@2.6.0, ai-edge-litert"
  models: "loopvit_adaptive, loopvit_static_t4, mesh_graphormer, graphgps_vig, mobilenetv3_aspp, convnext_nano, fcn_resnet"
---

# GrainLoop Edge Web (`@litertjs/core@2.6.0` WebGPU + WASM)

- **Live Hosted App (GitHub Pages):** `https://1kaiser.github.io/grainloop-edge/`
- **Root Skill Endpoint:** `https://1kaiser.github.io/grainloop-edge/SKILL.md`
- **Canonical Agent Skill (`agentskills.io`):** `https://1kaiser.github.io/grainloop-edge/skills/grainloop-edge-webgpu/SKILL.md`
- **LLM Directory (`llms.txt`):** `https://1kaiser.github.io/grainloop-edge/llms.txt`
- **In-Page Embedded Skill Tag:** `<script id="grainloop-agent-skill" type="text/markdown">` or `await window.GRAINLOOP_AGENT_API.getSkillMarkdown()`

Client-side fluvial gravelometry and sieve-curve analysis powered by Pure-JAX models exported to compact `dynamic_int8` `.tflite` FlatBuffers (`346.1 KiB` default split `LoopGrainViT-Adaptive`, `475.7 KiB` with `loopvit_coda_dense`, `~5.9 MB` across all `7` bundled architectures) running inside an ES-module Web Worker with automatic WebGPU-to-WASM fallback.

## 1. Bundled Architectures & Weight Endpoints

All paths resolve relative to `https://1kaiser.github.io/grainloop-edge/` (e.g. `models/litert/<file>`):

| Model ID | Description | File(s) | Total Size |
| :--- | :--- | :--- | :---: |
| `loop_grain_vit_adaptive` *(default)* | Weight-Tied LoopGrainViT (`Prelude` + `Step` x `1..6` + `Coda`) + JSD early exit | `grainet_loopvit_{prelude,step,coda}_dynamic_int8.tflite` | `346.1 KiB` |
| `loopvit_coda_dense` *(optional CTM companion)* | Float32 Dense Coda head weights for `32x13` per-token spatial size/wave/sync maps | `loopvit_coda_dense.bin` + `loopvit_coda_dense.json` | `129.6 KiB` |
| `loop_grain_vit_static` | Unrolled `T=4` single-file LoopGrainViT FlatBuffer | `grainet_loopvit_static_t4_dynamic_int8.tflite` | `374.8 KiB` |
| `mesh_graphormer` | Multi-hop MPNN + `32x13` geodesic Graph Transformer | `grainet_mesh_graphormer_dynamic_int8.tflite` | `797.3 KiB` |
| `graphgps_vig` | Max-Relative Graph Conv + global feature affinity | `grainet_graphgps_vig_dynamic_int8.tflite` | `471.8 KiB` |
| `mobilenetv3_aspp` | Inverted SE backbone + 4-branch ASPP | `grainet_mobilenetv3_aspp_dynamic_int8.tflite` | `969.4 KiB` |
| `convnext_nano` | 4-stage `7x7` depthwise separable ConvNeXt | `grainet_convnext_nano_dynamic_int8.tflite` | `1.33 MiB` |
| `fcn_resnet` | ResNet-FCN baseline (Lang et al., 2021) + Direct `d_m` head (`wasm` preferred) | `grainet_fcn_resnet_dynamic_int8.tflite` | `1.65 MiB` |

Bundled Kleine Emme UAV sample tiles (`500x200` at `0.25 cm/px`) & reference files under `sample_tiles/`:
- `sample_tile_0.png` .. `sample_tile_3.png`, `demo_tiles_metadata.json`, `cpu_reference_predictions.json`

## 2. Scene Visualizations & Physical Scale Calibration

- **Scene Overlay Bar (`#sceneModeBar`):**
  - `size` (`Size Map`, default): Watershed pebble segmentation (`pebble_segmenter.js`) colored by b-axis / CTM neural size clipped cleanly to stone masks.
  - `ctm` (`CTM Map`): Sakana CTM-inspired multi-tick spatial dynamics with sub-modes `dense_dm` (`Dense Size`), `wave` (`Wave Delta-h`), and `sync` (`Sync S`) across ticks `t1..t6`.
  - `photo` (`Photo`) and `mesh` (`Mesh`, `32x13` token patch lattice).
- **Interactive Plot:** `Pebble BG` (`#togglePebbleBgBtn`) renders segmented pebble cutouts behind the semi-log cumulative gradation curve (`1..200 cm`), with bidirectional hover between stones and sieve bins.
- **Scale Calibration Modes (`#calModeSelect`):** `"nominal"` (`0.25 cm/px`, `1.00x`), `"height_tilt"` (`cameraHeightMeters`, `nadirTiltDeg`), and `"ref_width"` (`referenceWidthCm` across the `200 px` strip).

## 3. URL Query Automation Parameters

Append query params to `https://1kaiser.github.io/grainloop-edge/`:
- `autorun=1|0`: Auto-run inference on load (defaults to `1`; pass `autorun=0` for UI inspection only).
- `compareAll=1`: Run all 7 architectures sequentially on the active tile and populate the benchmark table.
- `accelerator=auto|webgpu|wasm`: Execution provider (`auto` prefers WebGPU and falls back cleanly to XNNPACK WASM parity-checked).
- `model=<model_id>`: Select initial architecture (default `loop_grain_vit_adaptive`).
- `tile=0|1|2|3`: Load Kleine Emme sample tile `#0..#3`.
- `budget=FAST_T1|BALANCED_T2|AUTO_EARLY_EXIT|MAX_T6`: Early-exit tick budget for `LoopGrainViT-Adaptive`.
- `theme=light|dark`: Switch light editorial (`light`) or obsidian dark (`dark`) styling.

## 4. Programmatic Agent API (`window.GRAINLOOP_AGENT_API` v1.1.0)

```javascript
window.GRAINLOOP_AGENT_API.version;   // "1.1.0"
window.GRAINLOOP_AGENT_API.skillUrl;  // "./skills/grainloop-edge-webgpu/SKILL.md"
window.GRAINLOOP_AGENT_API.llmsUrl;   // "./llms.txt"

const md = await window.GRAINLOOP_AGENT_API.getSkillMarkdown();
const report = window.GRAINLOOP_AGENT_API.getState();
const seg = window.GRAINLOOP_AGENT_API.getSegmentationSummary();

// Switch tiles/models/calibration or analyze a CORS-accessible / same-origin image URL
await window.GRAINLOOP_AGENT_API.selectTile(1);
window.GRAINLOOP_AGENT_API.setGsdCalibration({ mode: "height_tilt", cameraHeightMeters: 1.5, nadirTiltDeg: 0 });
window.GRAINLOOP_AGENT_API.setSceneMode("ctm", "wave");
const res = await window.GRAINLOOP_AGENT_API.analyzeImageUrl("./sample_tiles/sample_tile_2.png", { label: "Custom Tile" });

// Run benchmark & export machine-readable gradation tables
await window.GRAINLOOP_AGENT_API.compareAll();
const csvText = window.GRAINLOOP_AGENT_API.exportCsv();
const jsonText = window.GRAINLOOP_AGENT_API.exportJson();
```

## 5. Browser (Playwright / MCP) & Headless Python Usage

### Browser Agent Pattern
```javascript
await page.goto("https://1kaiser.github.io/grainloop-edge/?autorun=1", { waitUntil: "load" });
await page.waitForFunction(
  () => window.__grainloopDone === true || Boolean(window.__grainloopError),
  undefined,
  { timeout: 120000 }
);
const err = await page.evaluate(() => window.__grainloopError);
if (err) throw new Error(err);

// Analyze local user photos or fetch in-page reports
await page.setInputFiles("#fileInput", ["gravel_photo.jpg"]);
const state = await page.evaluate(() => window.GRAINLOOP_AGENT_API.getState());
```

### Direct Python LiteRT Usage (Zero Browser)
Input tensor shape for single-pass models (`loopvit_static_t4`, `mesh_graphormer`, `graphgps_vig`, `mobilenetv3_aspp`, `convnext_nano`, `fcn_resnet`):
- Center-crop / resize photo (portrait `200x500` or transposed landscape -> `[1, 500, 200, 3]` `float32` normalized to `[0, 1]`).
- Download `models/litert/grainet_loopvit_static_t4_dynamic_int8.tflite` from `https://1kaiser.github.io/grainloop-edge/models/litert/grainet_loopvit_static_t4_dynamic_int8.tflite` and run via `ai_edge_litert.interpreter.Interpreter` to obtain the `21`-bin probability mass function and direct mean diameter `d_m` (cm).

## 6. Verification Gates

Validate automated browser runs against:
- `report.primary_metrics.dmDirectCm > 0` and finite `dmFehrCm`, `d50Cm`, `d84Cm`, `uscsCode`, `manningStricklerN`.
- On demo tiles `#0..#3`: `report.parity_by_model[id].pdf_parity.cos_sim >= 0.99` and `dm_abs_err_cm < 0.1` vs `sample_tiles/cpu_reference_predictions.json`.
- Zero uncaught `pageerror` or `404` responses across `/grainloop-edge/`, `SKILL.md`, `llms.txt`, and `pebble_segmenter.js`.
