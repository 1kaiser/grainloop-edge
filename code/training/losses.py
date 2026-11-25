"""Composite physical + distributional losses, deep loop supervision, and STE-QAT helpers."""

import jax
import jax.numpy as jnp
import numpy as np

from .data_and_metrics import BIN_CENTERS_M, EPS

_DMI2 = np.power(BIN_CENTERS_M, 2)
_WEIGHTS_MAEW = jnp.asarray(_DMI2 / _DMI2.sum(), dtype=jnp.float32)


def emd_loss(y_true: jnp.ndarray, y_pred: jnp.ndarray) -> jnp.ndarray:
    cdf_true = jnp.cumsum(y_true, axis=-1)
    cdf_pred = jnp.cumsum(y_pred, axis=-1)
    return jnp.mean(jnp.sum(jnp.abs(cdf_true - cdf_pred), axis=-1))


def kl_loss(y_true: jnp.ndarray, y_pred: jnp.ndarray) -> jnp.ndarray:
    yt = jnp.clip(y_true, EPS, 1.0)
    yp = jnp.clip(y_pred, EPS, 1.0)
    return jnp.mean(jnp.sum(yt * jnp.log(yt / yp), axis=-1))


def mae_weighted_loss(y_true: jnp.ndarray, y_pred: jnp.ndarray) -> jnp.ndarray:
    return jnp.mean(jnp.abs(_WEIGHTS_MAEW * (y_pred - y_true))) * 35.0


def huber_loss(y_true: jnp.ndarray, y_pred: jnp.ndarray, delta: float = 1.0) -> jnp.ndarray:
    err = jnp.abs(y_pred.reshape(-1) - y_true.reshape(-1))
    quad = jnp.minimum(err, delta)
    lin = err - quad
    return jnp.mean(0.5 * quad ** 2 + delta * lin)


def step_dual_loss(
    y_true_pdf: jnp.ndarray,
    dm_true: jnp.ndarray,
    pred_pdf: jnp.ndarray,
    pred_dm: jnp.ndarray,
    dm_weight: float = 0.08,
) -> jnp.ndarray:
    """Composite EMD + KLD + volume-weighted MAE + direct-dm Huber loss."""
    pdf_loss = (
        0.45 * emd_loss(y_true_pdf, pred_pdf)
        + 0.30 * kl_loss(y_true_pdf, pred_pdf)
        + 0.25 * mae_weighted_loss(y_true_pdf, pred_pdf)
    )
    return pdf_loss + dm_weight * huber_loss(dm_true, pred_dm, delta=1.0)


_COARSE_ALPHAS = (0.22, 0.12, 0.05, 0.015, 0.0, 0.0)


def loop_deep_supervision_loss(
    y_true_pdf: jnp.ndarray,
    dm_true: jnp.ndarray,
    step_pdfs: jnp.ndarray,
    step_dms: jnp.ndarray,
    dm_weight: float = 0.08,
    mono_entropy_weight: float = 0.08,
) -> jnp.ndarray:
    """Linearly weighted coarse-to-fine multi-step supervision + strict entropy crystallization."""
    num_steps = step_pdfs.shape[1]
    num_bins = y_true_pdf.shape[-1]
    raw_weights = jnp.arange(1, num_steps + 1, dtype=jnp.float32)
    weights = raw_weights / jnp.sum(raw_weights)
    uniform_prior = 1.0 / float(num_bins)

    total = jnp.asarray(0.0, dtype=jnp.float32)
    entropies = []
    for t in range(num_steps):
        alpha_t = _COARSE_ALPHAS[t] if t < len(_COARSE_ALPHAS) else 0.0
        y_target_t = (1.0 - alpha_t) * y_true_pdf + alpha_t * uniform_prior if alpha_t > 0.0 else y_true_pdf
        p_t = step_pdfs[:, t, :]
        dm_t = step_dms[:, t, :]
        total = total + weights[t] * step_dual_loss(
            y_target_t, dm_true, p_t, dm_t, dm_weight=dm_weight
        )
        p_safe = jnp.clip(p_t, EPS, 1.0)
        ent_t = -jnp.sum(p_safe * jnp.log(p_safe), axis=-1)
        entropies.append(ent_t)

    # Enforce strictly decreasing predictive entropy across loop iterations (predictive crystallization)
    mono_penalty = jnp.asarray(0.0, dtype=jnp.float32)
    for t in range(1, num_steps):
        margin = 0.005 if t < num_steps - 1 else 0.0
        mono_penalty = mono_penalty + jnp.mean(jnp.maximum(0.0, entropies[t] - entropies[t - 1] + margin))
    return total + mono_entropy_weight * mono_penalty


def fake_quantize_params_tree(param_state):
    """STE symmetric signed INT8 fake-quantization for >=2D weight tensors (Conv/Linear)."""
    def _fq(arr):
        if hasattr(arr, "ndim") and arr.ndim >= 2 and getattr(arr, "dtype", None) == jnp.float32:
            scale = jnp.maximum(jnp.max(jnp.abs(arr)) / 127.0, 1e-8)
            q = jnp.clip(jnp.round(arr / scale), -128.0, 127.0)
            return arr + jax.lax.stop_gradient(q * scale - arr)
        return arr

    return jax.tree_util.tree_map(_fq, param_state)
