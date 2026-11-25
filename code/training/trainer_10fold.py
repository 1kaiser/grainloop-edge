"""Pure-JAX 10-fold CV trainer with GPU-native augmentation, zero cross-fold JIT recompile, EMA, and STE-QAT."""

import json
import time
from pathlib import Path

import flax.nnx as nnx
from flax import serialization
import jax
import jax.numpy as jnp
import numpy as np
import optax

from models import build_model, count_params
from training.augmentations import augment_batch_jax
from training.data_and_metrics import evaluate_predictions, jsd_np, load_fold_split, shannon_entropy_np
from training.losses import fake_quantize_params_tree, loop_deep_supervision_loss, step_dual_loss


def _make_jit_fns(graphdef, tx, is_loop: bool, use_qat: bool = False):
    @jax.jit
    def train_step(params, stats, opt_state, x_raw, y_raw, dm_raw, rng_key):
        x_b, y_b, dm_b = augment_batch_jax(x_raw, y_raw, dm_raw, rng_key)

        def loss_fn(p, st):
            p_eff = fake_quantize_params_tree(p) if use_qat else p
            m = nnx.merge(graphdef, p_eff, st, copy=True)
            if is_loop:
                _, _, step_pdfs, step_dms = m(x_b, train=True, num_steps=6, return_all_steps=True)
                loss = loop_deep_supervision_loss(y_b, dm_b, step_pdfs, step_dms)
            else:
                pred_pdf, pred_dm = m(x_b, train=True)
                loss = step_dual_loss(y_b, dm_b, pred_pdf, pred_dm)
            _, _, new_stats = nnx.split(m, nnx.Param, ...)
            return loss, new_stats

        (loss, new_stats), grads = jax.value_and_grad(loss_fn, argnums=0, has_aux=True)(params, stats)
        updates, new_opt_state = tx.update(grads, opt_state, params)
        new_params = optax.apply_updates(params, updates)
        return new_params, new_stats, new_opt_state, loss

    @jax.jit
    def eval_step(params, stats, x_b):
        m = nnx.merge(graphdef, params, stats, copy=True)
        if is_loop:
            return m(x_b, train=False, num_steps=6, return_all_steps=True)
        return m(x_b, train=False)

    return train_step, eval_step


def _ema_update(ema_params, params, decay: float = 0.985):
    return jax.tree_util.tree_map(lambda e, p: decay * e + (1.0 - decay) * p, ema_params, params)


def _save_model_msgpack(path: Path, params, stats, model_key: str, fold: int) -> None:
    payload = {
        "model_key": model_key,
        "fold": int(fold),
        "params": nnx.to_pure_dict(params),
        "batch_stats": nnx.to_pure_dict(stats),
    }
    path.write_bytes(serialization.msgpack_serialize(payload))


def load_unfolded_model_from_msgpack(model_key: str, mp_path: Path, mean_rgb, std_rgb, seed: int = 21) -> nnx.Module:
    model = build_model(model_key, mean_rgb=mean_rgb, std_rgb=std_rgb, seed=seed)
    gd, ps, st = nnx.split(model, nnx.Param, ...)
    restored = serialization.msgpack_restore(mp_path.read_bytes())
    ps.replace_by_pure_dict(restored["params"])
    st.replace_by_pure_dict(restored["batch_stats"])
    return nnx.merge(gd, ps, st)


def train_model_10fold(
    model_key: str,
    npz_path: str | Path,
    out_dir: str | Path,
    epochs: int = 85,
    batch_size: int = 16,
    lr: float = 1.1e-3,
    seed: int = 21,
    num_folds: int = 10,
    resume_jsonl: Path | None = None,
) -> tuple[dict, nnx.Module, dict]:
    """Train and evaluate one architecture across all 10 random folds with single JIT compile."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    is_loop = model_key == "loop_grain_vit"

    completed_folds: dict[int, dict] = {}
    if resume_jsonl and resume_jsonl.exists():
        for line in resume_jsonl.read_text().splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec.get("model_key") == model_key and "fold" in rec:
                completed_folds[int(rec["fold"])] = rec

    proto = build_model(model_key, seed=seed)
    n_params = count_params(proto)
    graphdef, _, _ = nnx.split(proto, nnx.Param, ...)
    steps_per_epoch = max(1, 190 // batch_size)
    total_steps = epochs * steps_per_epoch
    warmup_steps = min(5 * steps_per_epoch, max(1, total_steps // 10))
    lr_sched = optax.warmup_cosine_decay_schedule(
        init_value=lr * 0.1,
        peak_value=lr,
        warmup_steps=warmup_steps,
        decay_steps=total_steps,
        end_value=lr * 0.04,
    )
    tx = optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(learning_rate=lr_sched, weight_decay=1e-4))
    train_step, eval_step = _make_jit_fns(graphdef, tx, is_loop=is_loop, use_qat=False)

    print(f"\n{'='*78}\n[{model_key}] Params={n_params:,} | {num_folds}-Fold CV x {epochs} epochs\n{'='*78}")
    fold_records = []
    oof_preds_pdf, oof_preds_dm_direct = [], []
    oof_gt_pdf, oof_gt_dm = [], []
    fold0_model = None
    fold0_split = None
    loop_step_traces = []

    for fold in range(num_folds):
        split = load_fold_split(npz_path, test_fold_index=fold, seed=seed, num_folds=num_folds)
        if fold == 0:
            fold0_split = split

        npz_cache_path = out_dir / f"oof_{model_key}_fold{fold}.npz"
        mp_path = out_dir / f"grainet_{model_key}_fold{fold}.msgpack"
        if fold in completed_folds and npz_cache_path.exists() and (fold > 0 or mp_path.exists()):
            print(f"  [Fold {fold}/{num_folds-1}] Resuming cached result...")
            fold_records.append(completed_folds[fold])
            cached = np.load(npz_cache_path)
            oof_preds_pdf.append(cached["pred_pdf"])
            oof_preds_dm_direct.append(cached["pred_dm"])
            oof_gt_pdf.append(split["Y_test"])
            oof_gt_dm.append(split["D_test"])
            if "step_pdfs" in cached:
                loop_step_traces.append((cached["step_pdfs"], cached["step_dms"], split["Y_test"], split["D_test"]))
            if fold == 0:
                fold0_model = load_unfolded_model_from_msgpack(model_key, mp_path, split["mean_rgb"], split["std_rgb"], seed=seed)
            continue

        t0 = time.perf_counter()
        model = build_model(model_key, mean_rgb=split["mean_rgb"], std_rgb=split["std_rgb"], seed=seed + fold)
        _, params, stats = nnx.split(model, nnx.Param, ...)
        ema_params = jax.tree_util.tree_map(lambda x: x.copy(), params)
        opt_state = tx.init(params)

        x_tr_gpu = jnp.asarray(split["X_train"])
        y_tr_gpu = jnp.asarray(split["Y_train"])
        dm_tr_gpu = jnp.asarray(split["D_train"])
        n_train = len(split["X_train"])
        rng_np = np.random.RandomState(seed * 100 + fold)
        jax_key = jax.random.PRNGKey(seed * 1000 + fold)

        last_loss = 0.0
        for _ep in range(1, epochs + 1):
            perm = rng_np.permutation(n_train)
            ep_losses = []
            for start in range(0, n_train - batch_size + 1, batch_size):
                idx = perm[start : start + batch_size]
                jax_key, step_key = jax.random.split(jax_key)
                params, stats, opt_state, loss_val = train_step(
                    params, stats, opt_state, x_tr_gpu[idx], y_tr_gpu[idx], dm_tr_gpu[idx], step_key
                )
                ema_params = _ema_update(ema_params, params, decay=0.985)
                ep_losses.append(float(loss_val))
            last_loss = float(np.mean(ep_losses))

        x_te = split["X_test"]
        if is_loop:
            pdfs_l, dms_l, spdfs_l, sdms_l = [], [], [], []
            for j in range(0, len(x_te), 4):
                p4, d4, sp4, sd4 = eval_step(ema_params, stats, jnp.asarray(x_te[j : j + 4]))
                pdfs_l.append(np.asarray(p4))
                dms_l.append(np.asarray(d4))
                spdfs_l.append(np.asarray(sp4))
                sdms_l.append(np.asarray(sd4))
            pred_pdf = np.concatenate(pdfs_l, axis=0)
            pred_dm = np.concatenate(dms_l, axis=0)
            step_pdfs = np.concatenate(spdfs_l, axis=0)
            step_dms = np.concatenate(sdms_l, axis=0)
            m_t6 = evaluate_predictions(split["Y_test"], split["D_test"], pred_pdf, pred_dm)
            m_t4 = evaluate_predictions(split["Y_test"], split["D_test"], step_pdfs[:, 3, :], step_dms[:, 3, :])
            loop_step_traces.append((step_pdfs, step_dms, split["Y_test"], split["D_test"]))
            fold_metrics = m_t6
            fold_metrics["t4_dm_direct_mae_cm"] = m_t4["dm_direct_mae_cm"]
            fold_metrics["t4_iou"] = m_t4["iou"]
            fold_metrics["step_entropy_progression"] = [
                float(np.mean(shannon_entropy_np(step_pdfs[:, s, :]))) for s in range(step_pdfs.shape[1])
            ]
        else:
            pdfs_l, dms_l = [], []
            for j in range(0, len(x_te), 4):
                p4, d4 = eval_step(ema_params, stats, jnp.asarray(x_te[j : j + 4]))
                pdfs_l.append(np.asarray(p4))
                dms_l.append(np.asarray(d4))
            pred_pdf = np.concatenate(pdfs_l, axis=0)
            pred_dm = np.concatenate(dms_l, axis=0)
            fold_metrics = evaluate_predictions(split["Y_test"], split["D_test"], pred_pdf, pred_dm)

        train_sec = time.perf_counter() - t0
        rec = {
            "model_key": model_key,
            "fold": fold,
            "params": n_params,
            "train_sec": round(train_sec, 2),
            "final_train_loss": round(last_loss, 5),
            **{k: (round(v, 5) if isinstance(v, float) else v) for k, v in fold_metrics.items()},
        }
        fold_records.append(rec)
        if resume_jsonl:
            with open(resume_jsonl, "a") as fj:
                fj.write(json.dumps(rec) + "\n")

        save_kwargs = {"pred_pdf": pred_pdf, "pred_dm": pred_dm}
        if is_loop:
            save_kwargs["step_pdfs"] = step_pdfs
            save_kwargs["step_dms"] = step_dms
        np.savez_compressed(npz_cache_path, **save_kwargs)

        if fold == 0:
            _save_model_msgpack(mp_path, ema_params, stats, model_key, fold)
            fold0_model = nnx.merge(graphdef, ema_params, stats)

        oof_preds_pdf.append(pred_pdf)
        oof_preds_dm_direct.append(pred_dm)
        oof_gt_pdf.append(split["Y_test"])
        oof_gt_dm.append(split["D_test"])

        print(
            f"  Fold {fold}/{num_folds-1} ({train_sec:5.1f}s) | IoU={rec['iou']:.3f} | EMD={rec['emd']:.3f} | "
            f"Direct dm MAE={rec['dm_direct_mae_cm']:.2f} cm | Fehr dm MAE={rec['dm_fehr_mae_cm']:.2f} cm | "
            f"D50 MAE={rec['d50_mae_cm']:.2f} cm | BinStd={rec['cross_tile_bin_std']:.4f}",
            flush=True,
        )

    all_pred_pdf = np.concatenate(oof_preds_pdf, axis=0)
    all_pred_dm = np.concatenate(oof_preds_dm_direct, axis=0)
    all_gt_pdf = np.concatenate(oof_gt_pdf, axis=0)
    all_gt_dm = np.concatenate(oof_gt_dm, axis=0)
    pooled_metrics = evaluate_predictions(all_gt_pdf, all_gt_dm, all_pred_pdf, all_pred_dm)

    scalar_keys = [
        "iou", "emd", "kld",
        "dm_direct_mae_cm", "dm_direct_rmse_cm", "dm_direct_me_cm",
        "dm_fehr_mae_cm", "dm_fehr_rmse_cm", "dm_fehr_me_cm",
        "dm_simple_mae_cm", "d50_mae_cm", "d65_mae_cm", "d84_mae_cm",
        "cross_tile_bin_std", "train_sec",
    ]
    cv_mean_std = {}
    for sk in scalar_keys:
        vals = [r[sk] for r in fold_records if sk in r]
        if vals:
            cv_mean_std[sk] = {"mean": round(float(np.mean(vals)), 4), "std": round(float(np.std(vals)), 4)}

    summary = {
        "model_key": model_key,
        "params": n_params,
        "num_folds": num_folds,
        "cv_mean_std": cv_mean_std,
        "pooled_oof_212": {k: round(v, 4) for k, v in pooled_metrics.items()},
        "folds": fold_records,
    }
    if is_loop and loop_step_traces:
        summary["loop_step_summary"] = _summarize_loop_steps(loop_step_traces)

    return summary, fold0_model, fold0_split


def _summarize_loop_steps(loop_step_traces: list) -> dict:
    all_sp = np.concatenate([x[0] for x in loop_step_traces], axis=0)
    all_sd = np.concatenate([x[1] for x in loop_step_traces], axis=0)
    all_yp = np.concatenate([x[2] for x in loop_step_traces], axis=0)
    all_yd = np.concatenate([x[3] for x in loop_step_traces], axis=0)

    per_step = []
    for t in range(all_sp.shape[1]):
        m = evaluate_predictions(all_yp, all_yd, all_sp[:, t, :], all_sd[:, t, :])
        m["step"] = t + 1
        if t > 0:
            m["mean_jsd_from_prev"] = float(np.mean(jsd_np(all_sp[:, t, :], all_sp[:, t - 1, :])))
        per_step.append({k: round(v, 4) if isinstance(v, float) else v for k, v in m.items()})

    early_exit_sweep = []
    for eps in [0.005, 0.002, 0.001, 0.0005]:
        chosen_p, chosen_d, exit_steps = [], [], []
        for i in range(len(all_sp)):
            ex = all_sp.shape[1]
            for t in range(1, all_sp.shape[1]):
                if float(jsd_np(all_sp[i, t], all_sp[i, t - 1])) < eps:
                    ex = t + 1
                    break
            chosen_p.append(all_sp[i, ex - 1])
            chosen_d.append(all_sd[i, ex - 1])
            exit_steps.append(ex)
        em = evaluate_predictions(all_yp, all_yd, np.stack(chosen_p), np.stack(chosen_d))
        early_exit_sweep.append({
            "jsd_threshold": eps,
            "avg_steps": round(float(np.mean(exit_steps)), 3),
            "step_savings_pct": round((1.0 - float(np.mean(exit_steps)) / float(all_sp.shape[1])) * 100.0, 2),
            "iou": round(em["iou"], 4),
            "emd": round(em["emd"], 4),
            "dm_direct_mae_cm": round(em["dm_direct_mae_cm"], 4),
            "dm_fehr_mae_cm": round(em["dm_fehr_mae_cm"], 4),
            "exit_histogram": {str(s): int(exit_steps.count(s)) for s in range(1, all_sp.shape[1] + 1)},
        })

    return {"per_step": per_step, "early_exit_pareto": early_exit_sweep}


def finetune_ste_qat_fold0(
    model_key: str,
    fold0_model: nnx.Module,
    npz_path: str | Path,
    out_dir: Path,
    qat_epochs: int = 18,
    batch_size: int = 16,
    lr: float = 2.5e-4,
    seed: int = 21,
):
    """Fine-tune fresh unfolded Fold-0 model with Straight-Through Estimator INT8 fake quantization."""
    split = load_fold_split(npz_path, test_fold_index=0, seed=seed, num_folds=10)
    is_loop = model_key == "loop_grain_vit"
    graphdef, params, stats = nnx.split(fold0_model, nnx.Param, ...)
    ema_params = jax.tree_util.tree_map(lambda x: x.copy(), params)
    steps_per_epoch = max(1, len(split["X_train"]) // batch_size)
    tx = optax.chain(
        optax.clip_by_global_norm(1.0),
        optax.adamw(optax.cosine_decay_schedule(lr, qat_epochs * steps_per_epoch, 0.1), weight_decay=1e-4),
    )
    opt_state = tx.init(params)
    train_step_qat, _ = _make_jit_fns(graphdef, tx, is_loop=is_loop, use_qat=True)

    x_tr_gpu = jnp.asarray(split["X_train"])
    y_tr_gpu = jnp.asarray(split["Y_train"])
    dm_tr_gpu = jnp.asarray(split["D_train"])
    rng_np = np.random.RandomState(seed + 777)
    jax_key = jax.random.PRNGKey(seed + 7777)
    t0 = time.perf_counter()

    for _ep in range(1, qat_epochs + 1):
        perm = rng_np.permutation(len(split["X_train"]))
        for start in range(0, len(split["X_train"]) - batch_size + 1, batch_size):
            idx = perm[start : start + batch_size]
            jax_key, step_key = jax.random.split(jax_key)
            params, stats, opt_state, _ = train_step_qat(
                params, stats, opt_state, x_tr_gpu[idx], y_tr_gpu[idx], dm_tr_gpu[idx], step_key
            )
            ema_params = _ema_update(ema_params, params, decay=0.98)

    qat_model = nnx.merge(graphdef, ema_params, stats)
    _save_model_msgpack(out_dir / f"grainet_{model_key}_fold0_ste_qat.msgpack", ema_params, stats, model_key, 0)
    print(f"  [STE-QAT {model_key}] Completed {qat_epochs} epochs in {time.perf_counter() - t0:.1f}s", flush=True)
    return qat_model
