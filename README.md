# GrainLoop-Edge (`1kaiser/grainloop-edge`)

> **Think Longer in Fewer Bytes: Looped Vision Transformers and a 10-Fold Edge Benchmark for Smartphone River-Bed Granulometry**
>
> Companion code, 10-fold Pure-JAX (`Flax NNX` + `Optax`) benchmark, trained LiteRT (`.tflite`) model suite, and offline Android field scanner APK (**GrainLoop Edge**) for the *Lang et al. (2021, HESS)* Kleine Emme UAV gravel-bar dataset.

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![JAX + Flax NNX](https://img.shields.io/badge/JAX-Flax%20NNX-7C3AED.svg)](code/models/loop_grain_vit.py)
[![LiteRT TFLITE_BUILTINS](https://img.shields.io/badge/LiteRT-100%25%20Builtins-059669.svg)](code/export/litert_exporter.py)
[![Android APK v1.0.0](https://img.shields.io/badge/Android-GrainLoop%20Edge%20v1.0.0-2563EB.svg)](android_app/)

---

## Key Contributions

1. **`LoopGrainViT` (281,606 params, 0.384 MB Dynamic-INT8, 8.63 ms 3-thread CPU)**: Weight-tied *Prelude -> Recurrent Hybrid Core (`RMSNorm`, Huginn gated input injection, LoopViT multi-dilation `r={1,2,4}` clast edge differences + 4-head Mesh Self-Attention over `32x13` `1.25 m x 0.50 m` coordinates, LoopSight gated memory) -> Shared Coda*, achieving the **highest 10-fold CV 21-bin Histogram IoU (`0.737 +/- 0.023`)** and **lowest EMD (`0.417 +/- 0.055`)** while being **4.5x smaller** and **15.9x faster** than Lang et al.'s `FCN-ResNet` (`1.65M` params, `1.729 MB`, `136.97 ms`).
2. **Coarse-to-Fine Predictive Crystallization & On-Device Early Exit**: Progressive target prior annealing with strict monotonic entropy regularization yields monotonic certainty growth across loop ticks `t = 1..6` (`2.3115 -> 1.9273` nats over `212` pooled out-of-fold tiles). Exploits two LiteRT deployment modes with **zero custom/Flex ops**:
   - **Mode A (Static-Unrolled `T=4`)**: Single `.tflite` (`383,784` bytes Dynamic-INT8) adding only `0.0346 MB` over `T=1` (`349,232` bytes) via FlatBuffer weight deduplication.
   - **Mode B (Split 3-Stage Adaptive `T=1..6`)**: `prelude` (`0.128 MB`) + recurrent `step` (`0.177 MB`) + `coda` (`0.043 MB`) matches Static `T=4` to `0.000000` max PDF diff (`dynamic_int8`) and achieves **`23.7%` latency savings** (`10.50 ms`, `avg T = 4.00`, Fold-0 `IoU = 0.7569`) under JSD convergence (`JSD < 0.002`).
3. **Dual-Head Stabilization of Fehr (1987) Granulometry**: Predicting both the `21-bin` volumetric sieve PDF (with inference sieve-floor denoising `tau = 0.0045`) and direct scalar mean grain diameter `D_m` (`softplus`) cuts 10-fold CV `D_m` MAE from `1.42–1.52 cm` (derived Fehr) down to **`1.11–1.17 cm`** across all top 6 modern architectures while eliminating mode collapse (`cross_tile_bin_std = 0.0147–0.0159`).
4. **Offline Android Field Instrument (`GrainLoop Edge`)**: Targets budget MediaTek/Mali smartphones (validated for **Redmi 13C 5G**, `23124RN87I`) with gyro-less `TYPE_GEOMAGNETIC_ROTATION_VECTOR` -> `TYPE_GRAVITY` -> `TYPE_ACCELEROMETER` nadir tilt fusion, Camera2 optical GSD calibration, GPU-delegate / XNNPACK 4-thread fallback, live all-7-model switcher, and CSV/JSON/PNG field export.

---

## 10-Fold Cross-Validation & Edge Latency Benchmark (Kleine Emme, N = 212 Tiles)

![10-Fold Cross-Validation Comparison](output/figures/fig1_10fold_cv_architecture_comparison.png)

| Architecture | Params | Direct $D_m$ MAE (cm) | Fehr (1987) $D_m$ MAE (cm) | 21-Bin IoU | 1D EMD | Fold-0 Dyn-INT8 Size / 3T CPU Latency |
|---|---:|---:|---:|---:|---:|---:|
| **`LoopGrainViT` (Ours)** | `281,606` | `1.14 ± 0.37` | `1.47 ± 0.47` | **`0.737 ± 0.023`** | **`0.417 ± 0.055`** | **`0.384 MB` / `8.63 ms`** |
| `FCN-ResNet` (HESS'21) | `1,646,486` | `1.15 ± 0.40` | `1.51 ± 0.50` | `0.733 ± 0.021` | `0.444 ± 0.050` | `1.729 MB` / `136.97 ms` |
| `MobileNetV3-ASPP` | `894,974` | **`1.11 ± 0.38`** | **`1.42 ± 0.42`** | `0.732 ± 0.023` | `0.431 ± 0.051` | `0.993 MB` / `13.50 ms` |
| `MeshGraphormer` | `708,470` | `1.17 ± 0.43` | `1.48 ± 0.49` | `0.732 ± 0.021` | `0.435 ± 0.049` | `0.816 MB` / `9.80 ms` |
| `GraphGPS-ViG` | `417,206` | `1.14 ± 0.36` | `1.52 ± 0.47` | `0.730 ± 0.024` | `0.429 ± 0.060` | `0.483 MB` / **`8.05 ms`** |
| `ConvNeXt-Nano` | `1,307,782` | `1.12 ± 0.40` | `1.44 ± 0.49` | `0.727 ± 0.023` | `0.455 ± 0.068` | `1.395 MB` / `43.68 ms` |
| `ViT-Tiny Cayley` | `1,971,286` | `1.46 ± 0.32` | `1.59 ± 0.39` | `0.701 ± 0.019` | `0.572 ± 0.066` | `2.216 MB` / `10.95 ms` |

![Edge Inference Efficiency Pareto Frontier](output/figures/fig2_mobile_pareto_latency_size_accuracy.png)

---

## `LoopGrainViT` Recurrence, Early-Exit & Quantization Parity

![LoopGrainViT Latent Recurrence and Early Exit](output/figures/fig3_loopvit_crystallization_early_exit.png)

### Per-Tick Predictive Crystallization (`212` Pooled Out-of-Fold Tiles)

| Loop Tick | Pooled OOF IoU | Pooled OOF EMD | Direct $D_m$ MAE (cm) | Mean Shannon Entropy (nats) |
|---:|---:|---:|---:|---:|
| `t = 1` | `0.677` | `1.105` | `1.22` | `2.3115` |
| `t = 2` | `0.726` | `0.520` | `1.19` | `2.0784` |
| `t = 3` | **`0.738`** | `0.414` | `1.16` | `1.9662` |
| `t = 4` | **`0.738`** | **`0.413`** | `1.15` | `1.9423` |
| `t = 5` | `0.737` | `0.417` | `1.15` | `1.9292` |
| `t = 6` | `0.737` | `0.417` | **`1.14`** | **`1.9273`** |

### Adaptive 3-Stage LiteRT (`Dynamic-INT8`) Early-Exit Sweep (Fold-0 Test Tiles, 3T CPU)
Stage footprint: `0.354 MB` total (`prelude = 3.98 ms`, `step = 1.47 ms/tick`, `coda = 0.16 ms/tick`; `0.000000` max PDF diff vs Static `T = 4`):

| JSD Threshold (`epsilon`) | Avg Loop Steps | Est. Latency (ms) | Latency Savings | Fold-0 IoU | Fold-0 Direct $D_m$ MAE (cm) |
|---:|---:|---:|---:|---:|---:|
| `0.005` | `3.68` | `9.98` | `27.4%` | `0.7551` | `1.000` |
| `0.002` | `4.00` | `10.50` | `23.7%` | `0.7569` | `0.986` |
| `0.001` | `4.05` | `10.57` | `23.1%` | `0.7572` | **`0.983`** |
| `0.0005` | `4.55` | `11.39` | `17.2%` | **`0.7586`** | `1.002` |

![Quantization Tiers STE-QAT and Diversity](output/figures/fig4_quantization_ste_qat_and_diversity.png)

- **Op Audit & Numerical Parity (`ai_edge_litert 2.3.0`)**: Zero `Flex`/`XlaCallModule`/`CUSTOM` ops across all exported `.tflite` files; Fold-0 `FP32` parity vs IEEE-754 JAX `<= 1.13e-6`; `Dynamic-INT8` parity vs FP32 `<= 0.00449`; `LoopGrainViT` `STE-QAT` `Dynamic-INT8` improves Fold-0 IoU from `0.7569` to `0.7585` (`8.57 ms`).

---

## Repository Layout

```text
grainloop-edge/
├── code/
│   ├── models/            # LoopGrainViT + 6 modern JAX/Flax NNX baselines + RMSNorm + mesh coords
│   ├── training/          # GSD-preserving CutMix, Fehr get_dm_batch_jax, coarse-to-fine loss, STE-QAT, 10-fold trainer
│   ├── export/            # Pure-JAX in-place BN folding, TFLite builtin lowering, FlatBuffer dedup & parity audit
│   ├── eval/              # Local ai_edge_litert benchmarking & 4 publication figure generators
│   └── colab_pipeline/    # Paired Colab notebook (.py/.ipynb) + detached GPU supervisor
├── scripts/
│   └── download_dataset.py # Fetches Kleine Emme dataset (data_KLEmme_1bank.npz) from GRAINet release
├── output/
│   ├── metrics/           # 10-fold CV JSON/JSONL, model_manifest.json, STE-QAT, & LiteRT benchmark JSONs
│   └── figures/           # 4 publication PNGs inspected for zero overlap
├── android_app/           # GrainLoop Edge Android Compose app (9 Dynamic-INT8 .tflite assets bundled)
├── references/            # Lang et al. (2021) HESS 2021 extracted design specification notes
├── CITATION.cff
└── LICENSE
```

---

## Quickstart & Reproduction

### 1. Android Field App (`GrainLoop Edge`)
- **Prebuilt APK**: Download `grainloop-edge-v1.0.0.apk` from the **GitHub Release (`v1.0.0`)** (verifiable with `SHA256SUMS.txt`). All 9 `dynamic_int8` `.tflite` models (`6.7 MB` assets total) are packaged uncompressed (`Stored`) for direct `mmap` loading.
- **Build from Source**:
  ```bash
  cd android_app
  ANDROID_HOME=/path/to/Android/Sdk ./gradlew testDebugUnitTest assembleDebug
  ```

### 2. Reproducing Dataset, LiteRT Benchmark & Figures
```bash
# 1. Fetch Kleine Emme gravel-bar dataset (212 tiles, 500x200x3 @ 0.25 cm/px GSD)
python scripts/download_dataset.py

# 2. Download full multi-tier LiteRT + Flax NNX checkpoint bundle from GitHub Release v1.0.0
#    (grainet_10fold_bundle.tar.gz) and extract into output/

# 3. Verify local ai_edge_litert 3-thread latency, parity, and early-exit sweep
python code/eval/benchmark_litert_local.py

# 4. Regenerate the 4 publication figures
python code/eval/generate_publication_figures.py
```

### 3. Training Full 10-Fold CV on Google Colab GPU
Run `code/colab_pipeline/grainet_10fold_loop_litert_colab.ipynb` on Colab GPU or launch headlessly via `colab-cli`:
```bash
python code/colab_pipeline/launch_and_monitor_colab.py --epochs 85 --qat-epochs 18 --folds 10 --batch-size 16
```

---

## Citation

If you use **GrainLoop-Edge** or **`LoopGrainViT`** in your work, please cite both this codebase and the foundational *GRAINet* work by Lang et al. (2021):

```bibtex
@software{kaiser2026grainloop,
  author  = {1kaiser},
  title   = {Think Longer in Fewer Bytes: Looped Vision Transformers and a 10-Fold Edge Benchmark for Smartphone River-Bed Granulometry},
  year    = {2026},
  version = {1.0.0},
  url     = {https://github.com/1kaiser/grainloop-edge}
}

@article{lang2021grainet,
  author  = {Lang, Nico and Irniger, Andrea and Rozniak, Aleksander and Hunziker, Ruedi and Wegner, Jan Dirk and Schindler, Konrad},
  title   = {GRAINet: mapping grain size distributions in river beds from UAV images with convolutional neural networks},
  journal = {Hydrology and Earth System Sciences},
  volume  = {25},
  number  = {5},
  pages   = {2567--2597},
  year    = {2021},
  doi     = {10.5194/hess-25-2567-2021}
}
```
