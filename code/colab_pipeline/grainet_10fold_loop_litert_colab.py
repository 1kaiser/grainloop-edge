# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.16.0
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Modern GRAINet + `LoopGrainViT` (Looped Vision Transformer): 10-Fold CV & LiteRT Suite
# > Compares 7 Pure-JAX (`Flax NNX`) architectures on the Kleine Emme UAV gravel-bar dataset (*Lang et al., 2021, HESS*), centered on weight-tied **`LoopGrainViT`** with deep per-step supervision and predictive-crystallization early exit, exported to 100% native `TFLITE_BUILTINS` LiteRT binaries (`FP32`, `FP16`, `Dynamic-INT8`, `Full-INT8`, and `STE-QAT`).

# %% tags=["parameters"]
EPOCHS = 85  # @param {type:"integer"}
QAT_EPOCHS = 18  # @param {type:"integer"}
FOLDS = 10  # @param {type:"integer"}
BATCH_SIZE = 16  # @param {type:"integer"}
LEARNING_RATE = 1.1e-3  # @param {type:"number"}
SEED = 21  # @param {type:"integer"}

import json
import os
import subprocess
import sys
from pathlib import Path

def _find_proj_root() -> Path:
    if "__file__" in globals():
        return Path(__file__).resolve().parents[2]
    for candidate in [Path.cwd(), *Path.cwd().parents]:
        if (candidate / "code" / "models").is_dir() or (candidate / "output" / "metrics").is_dir():
            return candidate
    return Path.cwd()


IN_COLAB = "google.colab" in sys.modules or Path("/content").exists()
PROJ_ROOT = _find_proj_root()
CODE_DIR = Path("/content/code") if IN_COLAB else PROJ_ROOT / "code"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

print("Runtime:", "Google Colab" if IN_COLAB else "Local", "| Code dir:", CODE_DIR.name if not IN_COLAB else CODE_DIR)

# %% [markdown]
# ## Section 1: Run Full 10-Fold CV + Fold-0 STE-QAT + Multi-Tier LiteRT Export
# > Executes `run_10fold_cv_colab.py` (supports atomic checkpoint resumption via `cv_results.jsonl`).

# %%
if IN_COLAB and not Path("/content/grainet_out/metrics/tenfold_cv_summary.json").exists():
    cmd = [
        sys.executable,
        "-u",
        str(CODE_DIR / "colab_pipeline" / "run_10fold_cv_colab.py"),
        "--epochs", str(EPOCHS),
        "--qat-epochs", str(QAT_EPOCHS),
        "--folds", str(FOLDS),
        "--batch-size", str(BATCH_SIZE),
        "--lr", str(LEARNING_RATE),
        "--seed", str(SEED),
    ]
    subprocess.check_call(cmd)

# %% [markdown]
# ## Section 2: 10-Fold Cross-Validation & LiteRT Verification Summary

# %%
OUT_DIR = Path("/content/grainet_out") if IN_COLAB else PROJ_ROOT / "output"
cv_summary = json.loads((OUT_DIR / "metrics" / "tenfold_cv_summary.json").read_text())
manifest = json.loads((OUT_DIR / "metrics" / "model_manifest.json").read_text())

print(f"{'Architecture':<22} {'Params':>9} {'Direct Dm MAE':>16} {'Fehr Dm MAE':>15} {'IoU':>14} {'EMD':>14}")
print("-" * 96)
for arch, s in cv_summary.items():
    m = s["cv_mean_std"]
    print(
        f"{arch:<22} {s['params']:>9,} "
        f"{m['dm_direct_mae_cm']['mean']:6.2f} ± {m['dm_direct_mae_cm']['std']:4.2f} cm  "
        f"{m['dm_fehr_mae_cm']['mean']:5.2f} ± {m['dm_fehr_mae_cm']['std']:4.2f} cm  "
        f"{m['iou']['mean']:5.3f} ± {m['iou']['std']:5.3f}  "
        f"{m['emd']['mean']:5.3f} ± {m['emd']['std']:5.3f}"
    )

if "loop_grain_vit" in cv_summary and "loop_step_summary" in cv_summary["loop_grain_vit"]:
    print("\nLoopGrainViT Per-Loop Crystallization Progression (212 Pooled OOF Tiles):")
    for row in cv_summary["loop_grain_vit"]["loop_step_summary"]["per_step"]:
        print(
            f"  Step t={row['step']}: IoU={row['iou']:.3f} | EMD={row['emd']:.3f} | "
            f"Direct dm MAE={row['dm_direct_mae_cm']:.2f} cm | Entropy={row['entropy_mean']:.4f}"
        )
