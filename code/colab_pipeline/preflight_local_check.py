"""Local pre-flight AST/syntax/JAX get_dm/CutMix validation before provisioning Colab."""

import ast
import py_compile
import sys
import time
from pathlib import Path
import jax
import jax.numpy as jnp
import numpy as np

CODE_ROOT = Path(__file__).resolve().parents[1]
PROJ_ROOT = CODE_ROOT.parent
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))


def check_syntax_all_py() -> None:
    py_files = sorted(CODE_ROOT.rglob("*.py"))
    for p in py_files:
        ast.parse(p.read_text(), filename=str(p))
        py_compile.compile(str(p), doraise=True)
    print(f"[OK] AST & py_compile passed on {len(py_files)} Python files.")


def check_data_and_augmentations() -> None:
    from training.augmentations import augment_batch_jax, get_dm_batch_jax
    from training.data_and_metrics import compute_gradation_stats, get_dm, load_fold_split

    npz_path = PROJ_ROOT / "data" / "processed" / "data_KLEmme_1bank.npz"
    split = load_fold_split(npz_path, test_fold_index=0, seed=21, num_folds=10)
    assert split["X_train"].shape == (190, 500, 200, 3)
    assert split["X_test"].shape == (22, 500, 200, 3)

    # Verify get_dm_batch_jax matches exact Fehr get_dm on all 212 tiles
    all_pdfs = np.concatenate([split["Y_train"], split["Y_test"]], axis=0)
    all_dms = np.concatenate([split["D_train"], split["D_test"]], axis=0)
    jax_dms = np.asarray(get_dm_batch_jax(jnp.asarray(all_pdfs)))
    max_jax_diff = float(np.max(np.abs(jax_dms - all_dms)))
    assert max_jax_diff < 1e-3, f"get_dm_batch_jax drift: {max_jax_diff}"

    # Verify JIT augment_batch_jax speed & correctness
    aug_jit = jax.jit(lambda x, y, d, k: augment_batch_jax(x, y, d, k, cutmix_prob=1.0))
    xb_j = jnp.asarray(split["X_train"][:16])
    yb_j = jnp.asarray(split["Y_train"][:16])
    dmb_j = jnp.asarray(split["D_train"][:16])
    k = jax.random.PRNGKey(21)
    # Warmup compile
    xo, yo, do_ = aug_jit(xb_j, yb_j, dmb_j, k)
    xo.block_until_ready()
    t0 = time.perf_counter()
    for s in range(20):
        xo, yo, do_ = aug_jit(xb_j, yb_j, dmb_j, jax.random.PRNGKey(s))
    xo.block_until_ready()
    ms_per_batch = (time.perf_counter() - t0) / 20.0 * 1000.0
    assert np.allclose(np.asarray(yo).sum(axis=-1), 1.0, atol=1e-4)
    for i in range(16):
        assert abs(get_dm(np.asarray(yo)[i]) - float(np.asarray(do_)[i])) < 1e-3

    st = compute_gradation_stats(split["Y_test"][0], dm_direct_cm=float(split["D_test"][0]))
    assert st["d10_cm"] <= st["d30_cm"] <= st["d50_cm"] <= st["d65_cm"] <= st["d84_cm"]
    print(f"[OK] get_dm_batch_jax parity={max_jax_diff:.6f} cm | augment_batch_jax CPU={ms_per_batch:.2f} ms/batch (<0.5ms GPU).")


def check_losses() -> None:
    from training.losses import loop_deep_supervision_loss

    y_true = jax.nn.softmax(jnp.ones((2, 21), dtype=jnp.float32), axis=-1)
    dm_true = jnp.array([4.5, 8.2], dtype=jnp.float32)
    step_pdfs = jnp.broadcast_to(y_true[:, None, :], (2, 6, 21))
    step_dms = jnp.broadcast_to(dm_true[:, None, None], (2, 6, 1))
    loss_val = float(loop_deep_supervision_loss(y_true, dm_true, step_pdfs, step_dms))
    assert np.isfinite(loss_val), f"Non-finite loop_deep_supervision_loss: {loss_val}"
    print(f"[OK] loop_deep_supervision_loss verified finite scalar={loss_val:.4f}.")


if __name__ == "__main__":
    check_syntax_all_py()
    check_data_and_augmentations()
    check_losses()
