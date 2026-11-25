"""Detached Colab GPU runner: 7 architectures x 10 folds + STE-QAT + Multi-Tier LiteRT export."""

import argparse
import json
import os
import subprocess
import sys
import tarfile
import time
import urllib.request
import zipfile
from pathlib import Path

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.85")

CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

DATA_ZIP_URL = "https://github.com/1kaiser/GRAINet/releases/download/1/GRAINet_demo_data.zip"

ARCH_ORDER = [
    "loop_grain_vit",
    "mesh_graphormer",
    "graphgps_vig",
    "convnext_nano",
    "mobilenetv3_aspp",
    "fcn_resnet",
    "vit_cayley",
]


def ensure_colab_deps() -> None:
    try:
        import flax.nnx  # noqa: F401
        import optax  # noqa: F401
        import msgpack  # noqa: F401
    except ImportError:
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", "-q", "-U", "flax", "optax", "msgpack"]
        )
        for mod_name in list(sys.modules.keys()):
            if mod_name == "flax" or mod_name.startswith("flax."):
                del sys.modules[mod_name]


def ensure_dataset(work_dir: Path) -> Path:
    npz_path = work_dir / "data_GRAINet_demo" / "data_KLEmme_1bank.npz"
    if npz_path.exists():
        return npz_path
    zip_path = work_dir / "GRAINet_demo_data.zip"
    if not zip_path.exists():
        print(f"Downloading {DATA_ZIP_URL} -> {zip_path} ...", flush=True)
        urllib.request.urlretrieve(DATA_ZIP_URL, zip_path)
    print("Extracting GRAINet_demo_data.zip ...", flush=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.namelist():
            if member.endswith("data_KLEmme_1bank.npz"):
                zf.extract(member, work_dir)
    return npz_path


def write_status(status_path: Path, payload: dict) -> None:
    tmp = status_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2))
    tmp.replace(status_path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-dir", default="/content/grainet_work")
    parser.add_argument("--out-dir", default="/content/grainet_out")
    parser.add_argument("--epochs", type=int, default=85)
    parser.add_argument("--qat-epochs", type=int, default=18)
    parser.add_argument("--folds", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1.1e-3)
    parser.add_argument("--seed", type=int, default=21)
    parser.add_argument("--arches", nargs="*", default=ARCH_ORDER)
    args = parser.parse_args()

    work_dir = Path(args.work_dir)
    out_dir = Path(args.out_dir)
    models_dir = out_dir / "models"
    metrics_dir = out_dir / "metrics"
    for d in [work_dir, out_dir, models_dir, metrics_dir]:
        d.mkdir(parents=True, exist_ok=True)

    status_path = Path("/content/grainet_status.json")
    write_status(status_path, {"state": "bootstrapping", "started_at": time.time()})
    ensure_colab_deps()

    import gc
    import jax
    jax.config.update("jax_use_shardy_partitioner", False)
    import numpy as np
    from PIL import Image

    from export.litert_exporter import export_all_tiers_for_model
    from training.data_and_metrics import compute_gradation_stats, load_fold_split
    from training.trainer_10fold import (
        finetune_ste_qat_fold0,
        load_unfolded_model_from_msgpack,
        train_model_10fold,
    )

    print("JAX:", jax.__version__, "| Devices:", jax.devices(), flush=True)
    npz_path = ensure_dataset(work_dir)

    resume_jsonl = metrics_dir / "cv_results.jsonl"
    summaries = {}
    fold0_models = {}
    fold0_split = load_fold_split(npz_path, test_fold_index=0, seed=args.seed, num_folds=args.folds)

    t_global = time.perf_counter()
    for idx_arch, arch in enumerate(args.arches):
        write_status(
            status_path,
            {
                "state": "training",
                "current_arch": arch,
                "arch_index": idx_arch,
                "total_arches": len(args.arches),
                "elapsed_min": round((time.perf_counter() - t_global) / 60.0, 2),
            },
        )
        summary, f0_model, _ = train_model_10fold(
            model_key=arch,
            npz_path=npz_path,
            out_dir=models_dir,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            seed=args.seed,
            num_folds=args.folds,
            resume_jsonl=resume_jsonl,
        )
        summaries[arch] = summary
        fold0_models[arch] = f0_model
        (metrics_dir / "tenfold_cv_summary.json").write_text(json.dumps(summaries, indent=2))
        gc.collect()
        jax.clear_caches()

    # Export Multi-Tier LiteRT (.tflite) for all Fold-0 models
    write_status(
        status_path,
        {"state": "exporting_litert", "elapsed_min": round((time.perf_counter() - t_global) / 60.0, 2)},
    )
    calib_imgs = fold0_split["X_train"][:100]
    manifest = {"fold0_zscore": {"mean_rgb": fold0_split["mean_rgb"].tolist(), "std_rgb": fold0_split["std_rgb"].tolist()}, "models": {}}

    for arch, f0_model in fold0_models.items():
        print(f"\n--- Exporting Multi-Tier LiteRT for {arch} ---", flush=True)
        rep = export_all_tiers_for_model(
            model_key=arch,
            model=f0_model,
            x_test=fold0_split["X_test"],
            gt_pdfs=fold0_split["Y_test"],
            gt_dms=fold0_split["D_test"],
            calib_images=calib_imgs,
            out_dir=models_dir,
            tiers=("fp32", "fp16", "dynamic_int8", "full_int8"),
        )
        manifest["models"][arch] = rep

    # Fold-0 STE-QAT Ablation on LoopGrainViT & MeshGraphormer
    write_status(
        status_path,
        {"state": "ste_qat", "elapsed_min": round((time.perf_counter() - t_global) / 60.0, 2)},
    )
    ste_qat_report = {}
    for qat_arch in ["loop_grain_vit", "mesh_graphormer"]:
        mp_f0 = models_dir / f"grainet_{qat_arch}_fold0.msgpack"
        if qat_arch not in fold0_models or not mp_f0.exists():
            continue
        # Reload fresh unfolded Fold-0 weights so BatchNorm remains active during STE-QAT
        fresh_f0_model = load_unfolded_model_from_msgpack(
            qat_arch, mp_f0, fold0_split["mean_rgb"], fold0_split["std_rgb"], seed=args.seed
        )
        qat_model = finetune_ste_qat_fold0(
            model_key=qat_arch,
            fold0_model=fresh_f0_model,
            npz_path=npz_path,
            out_dir=models_dir,
            qat_epochs=args.qat_epochs,
            batch_size=args.batch_size,
            seed=args.seed,
        )
        stem_qat = f"grainet_{qat_arch}_ste_qat" if qat_arch != "loop_grain_vit" else "grainet_loopvit_static_t4_ste_qat"
        qat_rep = export_all_tiers_for_model(
            model_key=qat_arch,
            model=qat_model,
            x_test=fold0_split["X_test"],
            gt_pdfs=fold0_split["Y_test"],
            gt_dms=fold0_split["D_test"],
            calib_images=calib_imgs,
            out_dir=models_dir,
            tiers=("dynamic_int8", "full_int8"),
            stem_override=stem_qat,
        )
        ste_qat_report[qat_arch] = qat_rep

    (metrics_dir / "model_manifest.json").write_text(json.dumps(manifest, indent=2))
    (metrics_dir / "fold0_ste_qat_comparison.json").write_text(json.dumps(ste_qat_report, indent=2))

    # Export 4 representative real Fold-0 Kleine Emme demo tiles + metadata
    sorted_idx = np.argsort(fold0_split["D_test"])
    picks = [
        int(sorted_idx[1]),
        int(sorted_idx[len(sorted_idx) // 3]),
        int(sorted_idx[(2 * len(sorted_idx)) // 3]),
        int(sorted_idx[-2]),
    ]
    demo_meta = []
    for slot, tidx in enumerate(picks):
        fname = f"sample_tile_{slot}.png"
        Image.fromarray(fold0_split["X_test_uint8"][tidx]).save(out_dir / fname)
        st = compute_gradation_stats(fold0_split["Y_test"][tidx], float(fold0_split["D_test"][tidx]))
        st["slot"] = slot
        st["file_name"] = fname
        st["tile_name"] = fold0_split["N_test"][tidx]
        st["gt_dm_cm"] = float(fold0_split["D_test"][tidx])
        demo_meta.append(st)

    (out_dir / "demo_tiles_metadata.json").write_text(json.dumps({"tiles": demo_meta}, indent=2))

    # Package clean tarball (exclude intermediate 10-fold oof npz except keeping all metrics, models, tiles)
    tar_path = Path("/content/grainet_10fold_bundle.tar.gz")
    with tarfile.open(tar_path, "w:gz") as tar:
        tar.add(out_dir, arcname=".")
    print(f"\nPACKAGED BUNDLE: {tar_path} ({tar_path.stat().st_size / 1e6:.2f} MB)", flush=True)
    write_status(
        status_path,
        {
            "state": "completed",
            "elapsed_min": round((time.perf_counter() - t_global) / 60.0, 2),
            "bundle_path": str(tar_path),
            "bundle_mb": round(tar_path.stat().st_size / 1e6, 2),
        },
    )


if __name__ == "__main__":
    main()
