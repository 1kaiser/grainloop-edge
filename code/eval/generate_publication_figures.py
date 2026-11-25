"""Publication-grade comparison, Pareto frontier, LoopGrainViT crystallization, and gradation plots."""

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

CODE_ROOT = Path(__file__).resolve().parents[1]
PROJ_ROOT = CODE_ROOT.parent
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from training.data_and_metrics import EDGES_CM, get_dm, load_fold_split

ARCH_LABELS = {
    "loop_grain_vit": "LoopGrainViT (Ours)",
    "mesh_graphormer": "MeshGraphormer",
    "graphgps_vig": "GraphGPS-ViG",
    "convnext_nano": "ConvNeXt-Nano",
    "mobilenetv3_aspp": "MobileNetV3-ASPP",
    "fcn_resnet": "FCN-ResNet (HESS'21)",
    "vit_cayley": "ViT-Tiny Cayley",
}

ARCH_COLORS = {
    "loop_grain_vit": "#7C3AED",
    "mesh_graphormer": "#2563EB",
    "graphgps_vig": "#DB2777",
    "convnext_nano": "#0891B2",
    "mobilenetv3_aspp": "#059669",
    "fcn_resnet": "#D97706",
    "vit_cayley": "#64748B",
}


def plot_10fold_cv(cv_summary: dict, out_path: Path) -> None:
    keys = [k for k in ARCH_LABELS if k in cv_summary]
    labels = [ARCH_LABELS[k] for k in keys]
    colors = [ARCH_COLORS[k] for k in keys]
    x = np.arange(len(keys))

    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5), dpi=200)
    panels = [
        ("dm_direct_mae_cm", "Direct $D_m$ MAE (cm, ↓)", "Direct Mean Diameter MAE"),
        ("dm_fehr_mae_cm", "Fehr (1987) $D_m$ MAE (cm, ↓)", "Fehr Derived $D_m$ MAE"),
        ("iou", "Histogram IoU (↑)", "21-Bin Distribution Overlap (IoU)"),
        ("emd", "Earth Mover's Distance (↓)", "1D Wasserstein / EMD"),
    ]

    for ax, (metric, ylabel, title) in zip(axes.flat, panels):
        means = [cv_summary[k]["cv_mean_std"][metric]["mean"] for k in keys]
        stds = [cv_summary[k]["cv_mean_std"][metric]["std"] for k in keys]
        bars = ax.bar(x, means, yerr=stds, capsize=4, color=colors, edgecolor="#0F172A", linewidth=0.7, alpha=0.92)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=22, ha="right", fontsize=8.5)
        ax.set_ylabel(ylabel, fontsize=9.5, fontweight="bold")
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.grid(axis="y", alpha=0.25)
        ymax = max(m + s for m, s in zip(means, stds))
        ax.set_ylim(0.0, ymax * 1.16)
        for b, m, s in zip(bars, means, stds):
            ax.text(b.get_x() + b.get_width() / 2.0, m + s + 0.03 * ymax, f"{m:.2f}", ha="center", va="bottom", fontsize=7.5)

    fig.suptitle("10-Fold Cross-Validation Across 7 Architectures (Kleine Emme, N=212 Tiles)", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_mobile_pareto(litert_summary: dict, out_path: Path) -> None:
    single = litert_summary.get("single_models", {})
    keys = [k for k in ARCH_LABELS if k in single and "dynamic_int8" in single[k]]

    ax1_offsets = {
        "loop_grain_vit": (8, 4),
        "mobilenetv3_aspp": (8, -10),
        "mesh_graphormer": (8, 5),
        "graphgps_vig": (8, -10),
        "convnext_nano": (8, 4),
        "fcn_resnet": (-64, -14),
        "vit_cayley": (8, 4),
    }
    ax2_offsets = {
        "loop_grain_vit": (8, 4),
        "graphgps_vig": (8, 4),
        "mesh_graphormer": (8, 4),
        "mobilenetv3_aspp": (8, 4),
        "convnext_nano": (8, 4),
        "fcn_resnet": (-60, 8),
        "vit_cayley": (-55, -14),
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.4), dpi=200)
    for k in keys:
        row = single[k]["dynamic_int8"]
        col = ARCH_COLORS[k]
        lbl = ARCH_LABELS[k]
        sz = row["size_mb"]
        ms = row["mean_latency_ms"]
        iou = row["iou"]
        dm_mae = row["dm_direct_mae_cm"]
        marker = "*" if k == "loop_grain_vit" else "o"
        msize = 260 if k == "loop_grain_vit" else 110
        short_lbl = lbl.split(" (")[0]

        ax1.scatter(ms, iou, s=msize, c=col, marker=marker, edgecolors="#0F172A", linewidths=1.0, label=f"{lbl} ({sz:.2f} MB)", zorder=4)
        ax1.annotate(short_lbl, (ms, iou), textcoords="offset points", xytext=ax1_offsets.get(k, (6, 4)), fontsize=8)

        ax2.scatter(sz, dm_mae, s=msize, c=col, marker=marker, edgecolors="#0F172A", linewidths=1.0, label=f"{lbl} ({ms:.1f} ms)", zorder=4)
        ax2.annotate(short_lbl, (sz, dm_mae), textcoords="offset points", xytext=ax2_offsets.get(k, (6, 4)), fontsize=8)

    ax1.set_xlabel("Local 3-Thread LiteRT INT8 Latency (ms, ↓)", fontweight="bold")
    ax1.set_ylabel("Fold-0 Histogram IoU (↑)", fontweight="bold")
    ax1.set_title("Speed–Accuracy Pareto Frontier", fontweight="bold")
    ax1.margins(x=0.12, y=0.10)
    ax1.grid(True, alpha=0.25)
    ax1.legend(fontsize=7.5, loc="lower right")

    ax2.set_xlabel("Dynamic-INT8 .tflite Size (MB, ↓)", fontweight="bold")
    ax2.set_ylabel("Direct $D_m$ MAE (cm, ↓)", fontweight="bold")
    ax2.set_title("Memory Footprint vs. Mean Diameter Accuracy", fontweight="bold")
    ax2.margins(x=0.10, y=0.10)
    ax2.grid(True, alpha=0.25)
    ax2.legend(fontsize=7.5, loc="upper left")

    fig.suptitle("Edge Inference Efficiency: Dynamic-INT8 LiteRT Models", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_loop_crystallization(cv_summary: dict, litert_summary: dict, out_path: Path) -> None:
    loop_cv = cv_summary.get("loop_grain_vit", {}).get("loop_step_summary", {})
    per_step = loop_cv.get("per_step", [])
    ee_rows = litert_summary.get("loop_adaptive", {}).get("dynamic_int8", {}).get("early_exit_pareto", [])
    if not per_step:
        return

    steps = [r["step"] for r in per_step]
    ious = [r["iou"] for r in per_step]
    ents = [r["entropy_mean"] for r in per_step]
    dm_maes = [r["dm_direct_mae_cm"] for r in per_step]

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4), dpi=200)

    ax = axes[0]
    l1 = ax.plot(steps, ious, "o-", color="#7C3AED", lw=2.3, ms=6, label="IoU (↑)")
    ax.set_xlabel("Recurrent Loop Tick $t$", fontweight="bold")
    ax.set_ylabel("21-Bin IoU", color="#7C3AED", fontweight="bold")
    ax2 = ax.twinx()
    l2 = ax2.plot(steps, dm_maes, "s--", color="#059669", lw=2.0, ms=5, label="Direct $D_m$ MAE (↓)")
    ax2.set_ylabel("Direct $D_m$ MAE (cm)", color="#059669", fontweight="bold")
    ax.set_title("Per-Tick Accuracy Refinement", fontweight="bold")
    ax.set_xticks(steps)
    ax.grid(True, alpha=0.25)
    lines = l1 + l2
    ax.legend(lines, [ln.get_label() for ln in lines], loc="center right", fontsize=8)

    axes[1].plot(steps, ents, "D-", color="#DB2777", lw=2.3, ms=6)
    axes[1].set_xlabel("Recurrent Loop Tick $t$", fontweight="bold")
    axes[1].set_ylabel("Mean Shannon Entropy $H(p^{(t)})$ (nats, ↓)", fontweight="bold")
    axes[1].set_title("Predictive Crystallization (Rising Certainty)", fontweight="bold")
    axes[1].set_xticks(steps)
    axes[1].grid(True, alpha=0.25)

    if ee_rows:
        ee_offsets = {
            0.005: (8, -4),
            0.002: (-66, -16),
            0.001: (8, 4),
            0.0005: (-74, -14),
        }
        lats = [r["est_latency_ms"] for r in ee_rows]
        ee_ious = [r["iou"] for r in ee_rows]
        axes[2].plot(lats, ee_ious, "o-", color="#2563EB", lw=2.2, ms=7)
        for r in ee_rows:
            eps_val = float(r["jsd_threshold"])
            axes[2].annotate(
                f"ε={r['jsd_threshold']}\n(avg T={r['avg_steps']:.2f})",
                (r["est_latency_ms"], r["iou"]),
                textcoords="offset points",
                xytext=ee_offsets.get(eps_val, (6, 4)),
                fontsize=7.5,
            )
        axes[2].set_xlabel("Adaptive LiteRT INT8 Latency (ms)", fontweight="bold")
        axes[2].set_ylabel("Fold-0 IoU", fontweight="bold")
        axes[2].set_title("JSD Early-Exit Latency Savings", fontweight="bold")
        axes[2].margins(x=0.18, y=0.16)
        axes[2].grid(True, alpha=0.25)

    fig.suptitle("LoopGrainViT Latent Recurrence & Adaptive Early-Exit Behavior", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_gradation_and_qat(ste_qat_report: dict, litert_summary: dict, out_path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.0), dpi=200)

    # Left: PTQ vs STE-QAT quantization parity across LoopGrainViT & MeshGraphormer (unified ai_edge_litert)
    sm_all = litert_summary.get("single_models", {})
    models = [m for m in ["loop_grain_vit", "mesh_graphormer"] if m in sm_all]
    tiers_lbl = ["FP32", "FP16", "Dyn-INT8", "Dyn-INT8 (STE-QAT)", "Full-INT8 (PTQ)", "Full-INT8 (STE-QAT)"]
    x = np.arange(len(tiers_lbl))
    width = 0.35
    for idx, mkey in enumerate(models):
        sm = sm_all.get(mkey, {})
        sm_qat = sm_all.get(f"{mkey}_ste_qat", {})
        q_tiers = ste_qat_report.get(mkey, {}).get("tiers", {})
        vals = [
            sm.get("fp32", {}).get("iou", np.nan),
            sm.get("fp16", {}).get("iou", np.nan),
            sm.get("dynamic_int8", {}).get("iou", np.nan),
            sm_qat.get("dynamic_int8", {}).get("iou", q_tiers.get("dynamic_int8", {}).get("metrics", {}).get("iou", np.nan)),
            sm.get("full_int8", {}).get("iou", np.nan),
            sm_qat.get("full_int8", {}).get("iou", q_tiers.get("full_int8", {}).get("metrics", {}).get("iou", np.nan)),
        ]
        ax1.bar(x + (idx - 0.5) * width, vals, width, label=ARCH_LABELS[mkey], color=ARCH_COLORS[mkey], alpha=0.9)
    ax1.set_xticks(x)
    ax1.set_xticklabels(tiers_lbl, rotation=18, ha="right", fontsize=8.5)
    ax1.set_ylabel("Fold-0 IoU (↑)", fontweight="bold")
    ax1.set_title("Quantization Tiers & STE-QAT Parity", fontweight="bold")
    ax1.set_ylim(0.65, 0.80)
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend()

    # Right: Anti-collapse cross-tile bin std across all models (Dynamic INT8)
    sm_all = litert_summary.get("single_models", {})
    ok_keys = [k for k in ARCH_LABELS if k in sm_all and "dynamic_int8" in sm_all[k]]
    bstds = [sm_all[k]["dynamic_int8"]["cross_tile_bin_std"] for k in ok_keys]
    cols = [ARCH_COLORS[k] for k in ok_keys]
    ax2.barh(np.arange(len(ok_keys)), bstds, color=cols, alpha=0.9, edgecolor="#0F172A", linewidth=0.7)
    ax2.axvline(0.012, color="#DC2626", ls="--", lw=1.6, label="Non-collapse floor (0.012)")
    ax2.set_yticks(np.arange(len(ok_keys)))
    ax2.set_yticklabels([ARCH_LABELS[k] for k in ok_keys], fontsize=8.5)
    ax2.set_xlabel("Cross-Tile Bin Std (Diversity / Anti-Collapse)", fontweight="bold")
    ax2.set_title("Dynamic-INT8 Prediction Diversity Across 22 Test Tiles", fontweight="bold")
    ax2.grid(axis="x", alpha=0.25)
    ax2.legend(fontsize=8.5)

    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def main() -> None:
    metrics_dir = PROJ_ROOT / "output" / "metrics"
    figs_dir = PROJ_ROOT / "output" / "figures"
    figs_dir.mkdir(parents=True, exist_ok=True)

    cv_summary = json.loads((metrics_dir / "tenfold_cv_summary.json").read_text())
    litert_summary = json.loads((metrics_dir / "litert_benchmark_summary.json").read_text())
    qat_path = metrics_dir / "fold0_ste_qat_comparison.json"
    ste_qat_report = json.loads(qat_path.read_text()) if qat_path.exists() else {}

    plot_10fold_cv(cv_summary, figs_dir / "fig1_10fold_cv_architecture_comparison.png")
    plot_mobile_pareto(litert_summary, figs_dir / "fig2_mobile_pareto_latency_size_accuracy.png")
    plot_loop_crystallization(cv_summary, litert_summary, figs_dir / "fig3_loopvit_crystallization_early_exit.png")
    plot_gradation_and_qat(ste_qat_report, litert_summary, figs_dir / "fig4_quantization_ste_qat_and_diversity.png")
    print("Generated 4 publication figures in", figs_dir)


if __name__ == "__main__":
    main()
