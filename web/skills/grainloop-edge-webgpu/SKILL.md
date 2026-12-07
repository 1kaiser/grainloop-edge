---
name: grainloop-edge-webgpu
description: >-
  Run client-side fluvial gravel-bed grain-size distribution (21-bin PDF, D10..D90, Fehr d_m,
  USCS, and Manning's n) and LoopGrainViT predictive-crystallization early-exit inference in a
  browser using LiteRT.js (@litertjs/core@2.6.0 WebGPU with automatic XNNPACK WASM fallback).
license: MIT
compatibility: >-
  Requires a modern Chromium-based or WASM-capable browser over HTTPS (or http://localhost). WebGPU
  accelerates execution automatically when navigator.gpu is available, with automatic parity-checked
  WASM fallback.
metadata:
  standard: "agentskills.io"
  version: "1.0.0"
  author: "1kaiser"
  runtimes: "@litertjs/core@2.6.0"
  models: "loopvit_adaptive, loopvit_static_t4, mesh_graphormer, graphgps_vig, mobilenetv3_aspp, convnext_nano, fcn_resnet"
---

# GrainLoop Edge Web (`@litertjs/core@2.6.0` WebGPU + WASM)

- **Live Hosted App (GitHub Pages):** `https://1kaiser.github.io/grainloop-edge/`

Client-side fluvial gravelometry and sieve-curve analysis powered by Pure-JAX models exported to compact `dynamic_int8` `.tflite` FlatBuffers (`5.9 MB` total across all 9 files) running in a dedicated ES-module Web Worker.

## Bundled Architectures

| Model ID | Description | Size |
| :--- | :--- | :---: |
| `loop_grain_vit_adaptive` | Weight-Tied LoopGrainViT split (`Prelude` + `Step` x 1..6 + `Coda`) with JSD early exit | 0.35 MB |
| `loop_grain_vit_static` | Unrolled T=4 single-file LoopGrainViT FlatBuffer | 0.38 MB |
| `mesh_graphormer` | Multi-hop MPNN + 32x13 geodesic Graph Transformer | 0.80 MB |
| `graphgps_vig` | Max-Relative Graph Conv + global feature affinity | 0.47 MB |
| `mobilenetv3_aspp` | Inverted SE backbone + 4-branch ASPP | 0.97 MB |
| `convnext_nano` | 4-stage 7x7 depthwise separable ConvNeXt | 1.40 MB |
| `fcn_resnet` | ResNet-FCN baseline (Lang et al., 2021) + Direct d_m head | 1.73 MB |

## URL Query Automation Parameters

- `autorun=1`: Runs the selected model automatically on page load.
- `compareAll=1`: Runs all 7 bundled architectures on the active tile and populates the benchmark table.
- `accelerator=auto|webgpu|wasm`: Selects execution mode (default `auto` uses WebGPU when supported and falls back to XNNPACK WASM cleanly).
- `model=<model_id>`: Preselects any model ID from the table above.
- `tile=0|1|2|3`: Selects one of the 4 Kleine Emme UAV sample tiles (`500x200` @ `0.25 cm/px`).
- `budget=FAST_T1|BALANCED_T2|AUTO_EARLY_EXIT|MAX_T6`: Configures `LoopGrainViT-Adaptive` step budget.
- `theme=dark|light`: Switches between Dark Slate (`dark`) and Daylight Field (`light`).

## Programmatic Agent API (`window.GRAINLOOP_AGENT_API`)

- `getState()` -> Returns capabilities, active metrics, and live CPU-reference parity (`cos_sim`, `dm_abs_err_cm`).
- `selectTile(slotIdx)`, `selectModel(modelId)`, `setTheme("dark"|"light")`
- `runModel(modelId)`, `compareAll()`
