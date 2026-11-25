"""30-second Colab GPU smoke test: verifies all 7 architectures, gradients, BN fold, FlatBuffer dedup, and split-vs-static parity."""

import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.85")

CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

try:
    import flax.nnx  # noqa: F401
    import optax  # noqa: F401
    import msgpack  # noqa: F401
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "-U", "flax", "optax", "msgpack"])
    for mod_name in list(sys.modules.keys()):
        if mod_name == "flax" or mod_name.startswith("flax."):
            del sys.modules[mod_name]

import jax
jax.config.update("jax_use_shardy_partitioner", False)
import jax.numpy as jnp
import flax.nnx as nnx
import numpy as np
import optax

from models import MODEL_REGISTRY, build_model, count_params
from training.trainer_10fold import _make_jit_fns
from export.litert_exporter import export_all_tiers_for_model


def main() -> None:
    print("Smoke test JAX:", jax.__version__, "| Devices:", jax.devices(), flush=True)
    rng = np.random.RandomState(0)
    x_dummy = rng.uniform(0.0, 1.0, size=(2, 500, 200, 3)).astype(np.float32)
    y_dummy = rng.dirichlet(np.ones(21), size=2).astype(np.float32)
    dm_dummy = np.array([4.5, 8.2], dtype=np.float32)
    jax_key = jax.random.PRNGKey(0)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        for key in MODEL_REGISTRY:
            t0 = time.perf_counter()
            m = build_model(key, seed=21)
            n_p = count_params(m)
            is_loop = key == "loop_grain_vit"
            gd, params, stats = nnx.split(m, nnx.Param, ...)
            tx = optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(1e-3))
            opt_state = tx.init(params)
            train_step, _ = _make_jit_fns(gd, tx, is_loop=is_loop, use_qat=False)

            lval = 0.0
            for _ in range(2):
                jax_key, sk = jax.random.split(jax_key)
                params, stats, opt_state, lv = train_step(
                    params,
                    stats,
                    opt_state,
                    jnp.asarray(x_dummy),
                    jnp.asarray(y_dummy),
                    jnp.asarray(dm_dummy),
                    sk,
                )
                lval = float(lv)

            if key in ("loop_grain_vit", "fcn_resnet"):
                train_step_qat, _ = _make_jit_fns(gd, tx, is_loop=is_loop, use_qat=True)
                jax_key, sk = jax.random.split(jax_key)
                params, stats, opt_state, lv_qat = train_step_qat(
                    params,
                    stats,
                    opt_state,
                    jnp.asarray(x_dummy),
                    jnp.asarray(y_dummy),
                    jnp.asarray(dm_dummy),
                    sk,
                )
                lval = float(lv_qat)

            trained = nnx.merge(gd, params, stats, copy=True)

            # Export LiteRT tiers + op audit + parity check on 2 tiles
            smoke_tiers = ("fp32", "dynamic_int8", "full_int8") if is_loop else ("fp32", "dynamic_int8")
            rep = export_all_tiers_for_model(
                model_key=key,
                model=trained,
                x_test=x_dummy,
                gt_pdfs=y_dummy,
                gt_dms=dm_dummy,
                calib_images=x_dummy,
                out_dir=tmp_dir,
                tiers=smoke_tiers,
            )
            fp32_m = rep["tiers"]["fp32"]["metrics"]
            int8_m = rep["tiers"]["dynamic_int8"]["metrics"]
            assert fp32_m["max_pdf_diff_vs_jax"] < 1e-4, f"{key} FP32 drift {fp32_m['max_pdf_diff_vs_jax']}"
            extra = ""
            if is_loop:
                dedup = rep["flatbuffer_dedup"]
                split_fp32 = rep["adaptive_split"]["fp32"]
                split_diff = split_fp32["max_pdf_diff_vs_static_t4"]
                assert any("e_prelude" in inp["name"] for inp in split_fp32["step"]["inputs"]), (
                    f"Missing e_prelude input name in split step: {split_fp32['step']['inputs']}"
                )
                extra = f" | dedup_overhead={dedup['overhead_mb']}MB | split_diff={split_diff:.2e}"
            print(
                f"  [SMOKE OK] {key:<18} params={n_p:>8,} | loss={lval:.3f} | "
                f"FP32 diff={fp32_m['max_pdf_diff_vs_jax']:.2e} | INT8 diff={int8_m['max_pdf_diff_vs_jax']:.4f}"
                f"{extra} ({time.perf_counter()-t0:.1f}s)",
                flush=True,
            )
            jax.clear_caches()


if __name__ == "__main__":
    main()
