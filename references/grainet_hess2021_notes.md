# Lang et al. (2021) HESS Reference Notes: GRAINet

- **Citation**: Lang, N., Irniger, A., Rozniak, A., Hunziker, R., Wegner, J. D., & Schindler, K. (2021). *GRAINet: mapping grain size distributions in river beds from UAV images with convolutional neural networks*. **Hydrology and Earth System Sciences (HESS)**, 25(5), 2567–2597. DOI: `10.5194/hess-25-2567-2021`.
- **Open-Access Paper**: https://doi.org/10.5194/hess-25-2567-2021 (local PDF ignored via `.gitignore`).

---

## 1. Input Data & Preprocessing Specifications (Sections 3 & 4.1)
- **Physical Tile Footprint**: `1.25 m × 0.50 m` orthorectified gravel-bar patches.
- **Unified Ground Sampling Distance (GSD)**: `0.25 cm/px` (`0.0025 m/px`).
- **Expected Raster Tensor Size**: `500 × 200 × 3` RGB (horizontal tiles rotated/flipped to vertical `(500, 200, 3)`).
- **Intensity Normalization**: RGB channels normalized to zero mean and unit standard deviation (`z-score`) using statistics computed **solely from each fold's training set** and applied identically to validation/test sets.
- **Data Augmentation (Section 4.2.2)**: Random horizontal and vertical flips (orthophoto directional/sun-angle invariance).
- **Public Demo Subset (`GRAINet_demo_data.zip` -> `data_KLEmme_1bank.npz`)**: 212 digitally line-sampled tiles from the Kleine Emme gravel bar (out of 1,491 samples across 25 Swiss gravel bars in the full study).

## 2. Output Targets & Fehr (1987) Hydraulic Conversion (Sections 3.3 & 4.2.1)
GRAINet supports predicting three targets from the exact same backbone + Global Average Pooling (`GAP`) formulation:
1. **Relative frequency distribution** (`frequency`, 21 sieve bins with softmax normalization).
2. **Relative volume distribution** (`volume`, 21 sieve bins weighted by $w_b = d_{mb}^2$, assuming no surface armoring $\alpha = 2$).
3. **Direct characteristic mean diameter** (`dm` in cm, scalar regression via `B = 1`).

### 22 Sieve Bin Edges (meters, `helper.py::get_dm`)
```text
[0.00, 0.01, 0.02, 0.03, 0.04, 0.06, 0.08, 0.10, 0.12, 0.15,
 0.20, 0.25, 0.30, 0.35, 0.40, 0.50, 0.60, 0.80, 1.00, 1.20, 1.50, 2.00]
```
- **Fehr (1987) Grading Curve**: Converts relative frequency $\Delta q_i$ to quasi-sieve volume throughput using $w_b = d_{mb}^2$, applies the 25% unmeasured-fines shift $p_{ic} = 0.25 + 0.75 p_i$, blends the lower tail (`rel_ind` clamped to `[2, 7]`) with an empirical Fuller curve $\pi_{\text{FU}}(d) \propto \sqrt{d}$, and integrates $d_m = 100 \sum \Delta p_{i,\text{rel}} d_{mi}$ (cm).
- **Important Empirical Findings in Lang et al. (2021)**:
  - Deriving $d_m$ from predicted 21-bin frequency/volume distributions suffers from tail amplification (small overestimates in coarse bins inflate $d_m$, preventing predictions below `2.9 cm` / `2.3 cm`), whereas **direct end-to-end $d_m$ regression** covers the full range (`1.3` to `24+ cm`) with **MAE `1.05 cm` (`MSE` loss, near-zero ME `0.02 cm`)** and **`0.99 cm` (`MAE` loss, ME `-0.11 cm`)**.
  - Human inter-annotator standard deviation $\sigma$ across 5 operators is `0.5 cm`.

## 3. Original CNN Architecture & Paper Benchmarks (Sections 4.2, 4.3, 5.2, 5.3)
- **Original GRAINet ResNet-FCN (`resnet_architecture.py`)**:
  - Entry `3×3` Conv (`64` ch) + BN + ReLU
  - 3 residual stages (ConvBlock stride 2 + IdentityBlock): `[64,64,256]`, `[128,128,512]`, `[128,128,512]` (~`1.6M` parameters)
  - `1×1` Conv (`B` channels) + Global Average Pooling (`GAP`) + Softmax (for PDFs) or Linear (for `dm`).
- **Paper 10-Fold Random CV Benchmarks (Full 1,491-Tile Swiss Dataset)**:
  - **Table 1a (Frequency Distribution)**:
    - `EMD` loss: EMD `0.43 ± 0.03`, KLD `0.15 ± 0.02`, IoU `0.72 ± 0.01`
    - `KLD` loss: EMD `0.44 ± 0.05`, KLD `0.13 ± 0.01`, IoU `0.72 ± 0.01`
    - `IoU` loss: EMD `0.42 ± 0.04`, KLD `0.16 ± 0.03`, IoU `0.73 ± 0.01`
  - **Table 2 (Direct $d_m$ Regression)**:
    - `MSE` loss: MSE `3.05 ± 1.03 cm²`, MAE `1.05 ± 0.13 cm`, ME `0.02 ± 0.18 cm`
    - `MAE` loss: MSE `3.04 ± 1.03 cm²`, MAE `0.99 ± 0.12 cm`, ME `-0.11 ± 0.25 cm`
  - **Resolution Study (Section 5.5)**: Texture-based $d_m$ regression degrades gracefully down to `4.0 cm` GSD (`MAE 1.4 cm`) and `10.0 cm` GSD (`MAE 1.9 cm`).
