"""Local ai_edge_litert 2.3.0 validation, latency/RSS profiling, and LoopGrainViT early-exit benchmark."""

import json
import os
import resource
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "3")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "3")
os.environ.setdefault("MKL_NUM_THREADS", "3")
os.environ.setdefault("TORCH_NUM_THREADS", "3")

import numpy as np
from ai_edge_litert.interpreter import Interpreter

CODE_ROOT = Path(__file__).resolve().parents[1]
PROJ_ROOT = CODE_ROOT.parent
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from training.data_and_metrics import evaluate_predictions, jsd_np, load_fold_split, shannon_entropy_np


def _match_pdf_dm(raw_outputs: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    pdf, dm = None, None
    for arr in raw_outputs:
        if arr.ndim == 2 and arr.shape[-1] == 21:
            pdf = arr[0]
        elif arr.ndim == 2 and arr.shape[-1] == 1:
            dm = arr[0]
    if pdf is None or dm is None:
        raise RuntimeError(f"Unexpected LiteRT output shapes: {[a.shape for a in raw_outputs]}")
    return pdf, dm


def run_single_tflite_benchmark(tflite_path: Path, x_test: np.ndarray, gt_pdfs: np.ndarray, gt_dms: np.ndarray) -> tuple[dict, np.ndarray, np.ndarray]:
    rss_before_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    interp = Interpreter(model_path=str(tflite_path), num_threads=3)
    interp.allocate_tensors()
    in_det = interp.get_input_details()[0]
    out_dets = interp.get_output_details()

    # 2 warmup passes
    for w in range(min(2, len(x_test))):
        interp.set_tensor(in_det["index"], x_test[w : w + 1])
        interp.invoke()

    pdfs, dms, lats = [], [], []
    for i in range(len(x_test)):
        t0 = time.perf_counter()
        interp.set_tensor(in_det["index"], x_test[i : i + 1])
        interp.invoke()
        outs = [interp.get_tensor(od["index"]).copy() for od in out_dets]
        lats.append((time.perf_counter() - t0) * 1000.0)
        p, d = _match_pdf_dm(outs)
        pdfs.append(p)
        dms.append(d)

    rss_after_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    pdfs_arr = np.stack(pdfs)
    dms_arr = np.stack(dms)
    metrics = evaluate_predictions(gt_pdfs, gt_dms, pdfs_arr, dms_arr)
    metrics.update({
        "file": tflite_path.name,
        "size_mb": round(tflite_path.stat().st_size / 1e6, 3),
        "mean_latency_ms": round(float(np.mean(lats)), 2),
        "p95_latency_ms": round(float(np.percentile(lats, 95)), 2),
        "peak_rss_delta_mb": round(max(0.0, rss_after_mb - rss_before_mb), 2),
    })
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in metrics.items()}, pdfs_arr, dms_arr


def benchmark_loop_adaptive(models_dir: Path, tier: str, x_test: np.ndarray, gt_pdfs: np.ndarray, gt_dms: np.ndarray, static_t4_pdfs: np.ndarray) -> dict:
    p_path = models_dir / f"grainet_loopvit_prelude_{tier}.tflite"
    s_path = models_dir / f"grainet_loopvit_step_{tier}.tflite"
    c_path = models_dir / f"grainet_loopvit_coda_{tier}.tflite"

    ip = Interpreter(model_path=str(p_path), num_threads=3); ip.allocate_tensors()
    is_ = Interpreter(model_path=str(s_path), num_threads=3); is_.allocate_tensors()
    ic = Interpreter(model_path=str(c_path), num_threads=3); ic.allocate_tensors()

    p_in, p_outs = ip.get_input_details()[0], ip.get_output_details()
    s_ins, s_out = is_.get_input_details(), is_.get_output_details()[0]
    c_ins, c_outs = ic.get_input_details(), ic.get_output_details()

    max_steps = 6
    all_step_pdfs = np.zeros((len(x_test), max_steps, 21), dtype=np.float32)
    all_step_dms = np.zeros((len(x_test), max_steps, 1), dtype=np.float32)
    prelude_lats, step_lats, coda_lats = [], [], []

    for i in range(len(x_test)):
        xb = x_test[i : i + 1]
        t0 = time.perf_counter()
        ip.set_tensor(p_in["index"], xb); ip.invoke()
        outs_p = [ip.get_tensor(d["index"]).copy() for d in p_outs]
        prelude_lats.append((time.perf_counter() - t0) * 1000.0)
        e_p = next(a for a in outs_p if a.shape[-1] == 96)
        f_p = next(a for a in outs_p if a.shape[-1] == 64)

        h = e_p.copy()
        for t in range(max_steps):
            oh = np.eye(max_steps, dtype=np.float32)[t : t + 1]
            t1 = time.perf_counter()
            for d in s_ins:
                if d["shape"][-1] == max_steps:
                    is_.set_tensor(d["index"], oh)
                elif "e_prelude" in d["name"]:
                    is_.set_tensor(d["index"], e_p)
                else:
                    is_.set_tensor(d["index"], h)
            is_.invoke()
            h = is_.get_tensor(s_out["index"]).copy()
            step_lats.append((time.perf_counter() - t1) * 1000.0)

            t2 = time.perf_counter()
            for d in c_ins:
                if d["shape"][-1] == 64:
                    ic.set_tensor(d["index"], f_p)
                else:
                    ic.set_tensor(d["index"], h)
            ic.invoke()
            p_t, dm_t = _match_pdf_dm([ic.get_tensor(d["index"]).copy() for d in c_outs])
            coda_lats.append((time.perf_counter() - t2) * 1000.0)
            all_step_pdfs[i, t] = p_t
            all_step_dms[i, t] = dm_t

    split_vs_static_diff = float(np.max(np.abs(all_step_pdfs[:, 3, :] - static_t4_pdfs)))

    per_step = []
    for t in range(max_steps):
        m = evaluate_predictions(gt_pdfs, gt_dms, all_step_pdfs[:, t], all_step_dms[:, t])
        m["step"] = t + 1
        if t > 0:
            m["mean_jsd_prev"] = float(np.mean(jsd_np(all_step_pdfs[:, t], all_step_pdfs[:, t - 1])))
        per_step.append({k: round(v, 4) if isinstance(v, float) else v for k, v in m.items()})

    # Measure early exit Pareto
    p_ms = float(np.mean(prelude_lats[1:]))
    s_ms = float(np.mean(step_lats[2:]))
    c_ms = float(np.mean(coda_lats[2:]))
    ee_rows = []
    for eps in [0.005, 0.002, 0.001, 0.0005]:
        cp, cd, exs = [], [], []
        for i in range(len(x_test)):
            ex = max_steps
            for t in range(1, max_steps):
                if float(jsd_np(all_step_pdfs[i, t], all_step_pdfs[i, t - 1])) < eps:
                    ex = t + 1
                    break
            cp.append(all_step_pdfs[i, ex - 1])
            cd.append(all_step_dms[i, ex - 1])
            exs.append(ex)
        em = evaluate_predictions(gt_pdfs, gt_dms, np.stack(cp), np.stack(cd))
        avg_t = float(np.mean(exs))
        est_ms = p_ms + avg_t * (s_ms + c_ms)
        full_ms = p_ms + max_steps * (s_ms + c_ms)
        ee_rows.append({
            "jsd_threshold": eps,
            "avg_steps": round(avg_t, 2),
            "est_latency_ms": round(est_ms, 2),
            "latency_savings_pct": round((1.0 - est_ms / full_ms) * 100.0, 1),
            "iou": round(em["iou"], 4),
            "emd": round(em["emd"], 4),
            "dm_direct_mae_cm": round(em["dm_direct_mae_cm"], 3),
            "dm_fehr_mae_cm": round(em["dm_fehr_mae_cm"], 3),
        })

    return {
        "tier": tier,
        "split_sizes_mb": {
            "prelude": round(p_path.stat().st_size / 1e6, 3),
            "step": round(s_path.stat().st_size / 1e6, 3),
            "coda": round(c_path.stat().st_size / 1e6, 3),
            "total": round((p_path.stat().st_size + s_path.stat().st_size + c_path.stat().st_size) / 1e6, 3),
        },
        "stage_latency_ms": {"prelude": round(p_ms, 2), "step": round(s_ms, 2), "coda": round(c_ms, 2)},
        "max_pdf_diff_split_t4_vs_static_t4": round(split_vs_static_diff, 6),
        "per_step": per_step,
        "early_exit_pareto": ee_rows,
    }


def main() -> None:
    models_dir = PROJ_ROOT / "output" / "models"
    metrics_dir = PROJ_ROOT / "output" / "metrics"
    npz_path = PROJ_ROOT / "data" / "processed" / "data_KLEmme_1bank.npz"
    split0 = load_fold_split(npz_path, test_fold_index=0, seed=21, num_folds=10)
    x_test, gt_pdfs, gt_dms = split0["X_test"], split0["Y_test"], split0["D_test"]

    manifest_path = metrics_dir / "model_manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}

    single_models = [
        ("loop_grain_vit", "grainet_loopvit_static_t4"),
        ("loop_grain_vit_ste_qat", "grainet_loopvit_static_t4_ste_qat"),
        ("mesh_graphormer", "grainet_mesh_graphormer"),
        ("mesh_graphormer_ste_qat", "grainet_mesh_graphormer_ste_qat"),
        ("graphgps_vig", "grainet_graphgps_vig"),
        ("convnext_nano", "grainet_convnext_nano"),
        ("mobilenetv3_aspp", "grainet_mobilenetv3_aspp"),
        ("fcn_resnet", "grainet_fcn_resnet"),
        ("vit_cayley", "grainet_vit_cayley"),
    ]

    results = {"threads": 3, "single_models": {}, "loop_adaptive": {}}
    saved_fp32_preds = {}
    static_t4_preds_by_tier = {}

    for key, stem in single_models:
        results["single_models"][key] = {}
        for tier in ["fp32", "fp16", "dynamic_int8", "full_int8"]:
            tfl_path = models_dir / f"{stem}_{tier}.tflite"
            if not tfl_path.exists():
                continue
            row, pdfs, dms = run_single_tflite_benchmark(tfl_path, x_test, gt_pdfs, gt_dms)
            if tier == "fp32":
                saved_fp32_preds[key] = (pdfs, dms)
            base_key = key.replace("_ste_qat", "")
            if base_key in saved_fp32_preds:
                fp_pdfs, fp_dms = saved_fp32_preds[base_key]
                row["max_pdf_diff_vs_fp32"] = round(float(np.max(np.abs(pdfs - fp_pdfs))), 5)
                row["max_dm_diff_vs_fp32"] = round(float(np.max(np.abs(dms.reshape(-1) - fp_dms.reshape(-1)))), 4)
            # Attach Colab-verified JAX parity if present
            jax_m = manifest.get("models", {}).get(key, {}).get("tiers", {}).get(tier, {}).get("metrics", {})
            if "max_pdf_diff_vs_jax" in jax_m:
                row["max_pdf_diff_vs_jax"] = jax_m["max_pdf_diff_vs_jax"]
            if key == "loop_grain_vit":
                static_t4_preds_by_tier[tier] = pdfs
            results["single_models"][key][tier] = row
            print(
                f"  [{key:<24} {tier:<12}] {row['size_mb']:5.2f} MB | {row['mean_latency_ms']:6.2f} ms | "
                f"IoU={row['iou']:.3f} | Direct dm MAE={row['dm_direct_mae_cm']:.2f} cm | "
                f"Fehr dm MAE={row['dm_fehr_mae_cm']:.2f} cm | BinStd={row['cross_tile_bin_std']:.4f}",
                flush=True,
            )

    for tier in ["fp32", "fp16", "dynamic_int8"]:
        if (models_dir / f"grainet_loopvit_prelude_{tier}.tflite").exists() and tier in static_t4_preds_by_tier:
            rep = benchmark_loop_adaptive(models_dir, tier, x_test, gt_pdfs, gt_dms, static_t4_preds_by_tier[tier])
            results["loop_adaptive"][tier] = rep
            print(f"\n  [LoopGrainViT-Adaptive {tier}] split_total={rep['split_sizes_mb']['total']:.3f} MB | "
                  f"stage_ms={rep['stage_latency_ms']} | split_vs_static_diff={rep['max_pdf_diff_split_t4_vs_static_t4']:.6f}")
            for sr in rep["per_step"]:
                print(f"    t={sr['step']}: IoU={sr['iou']:.3f} | Direct dm MAE={sr['dm_direct_mae_cm']:.2f} cm | Entropy={sr['entropy_mean']:.4f}")

    out_file = metrics_dir / "litert_benchmark_summary.json"
    out_file.write_text(json.dumps(results, indent=2))
    print(f"\nSaved local LiteRT benchmark summary -> {out_file}")


if __name__ == "__main__":
    main()
