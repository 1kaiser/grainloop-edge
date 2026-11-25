"""GSD-preserving augmentations (pure-JAX GPU + NumPy CPU) for 500x200x3 tiles."""

import jax
import jax.numpy as jnp
import numpy as np

from .data_and_metrics import EDGES_M, get_dm

_EDGES_JNP = jnp.asarray(EDGES_M, dtype=jnp.float32)
_DMI_JNP = jnp.asarray(
    [EDGES_M[0] / 2.0] + [0.5 * (EDGES_M[d] + EDGES_M[d - 1]) for d in range(1, len(EDGES_M))],
    dtype=jnp.float32,
)


def get_dm_batch_jax(pdf21: jnp.ndarray) -> jnp.ndarray:
    """Vectorized pure-JAX Fehr (1987) mean diameter (cm) matching helper.py::get_dm."""
    bsz = pdf21.shape[0]
    delta_qi = jnp.concatenate([jnp.zeros((bsz, 1), dtype=jnp.float32), jnp.maximum(pdf21, 0.0)], axis=-1)
    delta_qi_dmi2 = delta_qi * (_DMI_JNP[None, :] ** 2)
    delta_pi = delta_qi_dmi2 / jnp.maximum(jnp.sum(delta_qi_dmi2, axis=-1, keepdims=True), 1e-12)

    pi = jnp.cumsum(delta_pi, axis=-1)
    pi_c = jnp.concatenate([jnp.zeros((bsz, 1), dtype=jnp.float32), 0.25 + 0.75 * pi[:, 1:]], axis=-1)

    pi_c_mid = pi_c[:, 1:21]
    denom = _EDGES_JNP[1:21][None, :] / jnp.maximum(pi_c_mid ** 2, 1e-12)
    p_fu_1 = jnp.sqrt(_EDGES_JNP[2:22][None, :] / jnp.maximum(denom, 1e-12))
    diff_p = jnp.abs(pi_c_mid - p_fu_1)

    valid = (pi_c_mid > 0.0) & (pi_c_mid < 0.999999)
    masked_diff = jnp.where(valid, diff_p, 1e6)
    raw_idx = jnp.argmin(masked_diff, axis=-1) + 1
    rel_ind = jnp.where(jnp.any(valid, axis=-1), raw_idx, 0)
    rel_ind = jnp.clip(rel_ind, 2, 7)

    pi_c_rel = jnp.take_along_axis(pi_c, (rel_ind - 1)[:, None], axis=-1)
    d_rel = _EDGES_JNP[rel_ind - 1][:, None]
    denom_rel = d_rel / jnp.maximum(pi_c_rel ** 2, 1e-12)
    pi_fu = jnp.sqrt(_EDGES_JNP[None, :] / jnp.maximum(denom_rel, 1e-12))

    idx_grid = jnp.arange(22)[None, :]
    pi_rel = jnp.where(idx_grid < rel_ind[:, None], pi_fu, pi_c)

    delta_pi_rel = jnp.concatenate(
        [pi_rel[:, 0:1], pi_rel[:, 1:21] - pi_rel[:, 0:20], jnp.zeros((bsz, 1), dtype=jnp.float32)],
        axis=-1,
    )
    return jnp.sum(delta_pi_rel * _DMI_JNP[None, :], axis=-1) * 100.0


def augment_batch_jax(
    x_b: jnp.ndarray,
    y_b: jnp.ndarray,
    dm_b: jnp.ndarray,
    rng_key: jnp.ndarray,
    cutmix_prob: float = 0.5,
    jitter_prob: float = 0.7,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """GPU-native flips, GSD-preserving vertical CutMix, and photometric field jitter."""
    bsz, hh, _ww, _cc = x_b.shape
    k_h, k_v, k_cm, k_perm, k_row, k_jit, k_c, k_b, k_g = jax.random.split(rng_key, 9)

    xb = jax.lax.cond(
        jax.random.uniform(k_h) < 0.5,
        lambda a: a[:, :, ::-1, :],
        lambda a: a,
        x_b,
    )
    xb = jax.lax.cond(
        jax.random.uniform(k_v) < 0.5,
        lambda a: a[:, ::-1, :, :],
        lambda a: a,
        xb,
    )

    # Vertical CutMix in PDF space
    do_cm = (bsz >= 2) & (jax.random.uniform(k_cm) < cutmix_prob)
    perm = jax.random.permutation(k_perm, bsz)
    cut_row = jax.random.randint(k_row, (), hh // 4, (3 * hh) // 4)
    row_mask = (jnp.arange(hh) >= cut_row)[None, :, None, None]
    xb_cm = jnp.where(row_mask, xb[perm], xb)
    lam = cut_row.astype(jnp.float32) / float(hh)
    yb_cm = lam * y_b + (1.0 - lam) * y_b[perm]
    yb_cm = jnp.maximum(yb_cm, 0.0)
    yb_cm = yb_cm / jnp.maximum(jnp.sum(yb_cm, axis=-1, keepdims=True), 1e-8)
    dmb_cm = get_dm_batch_jax(yb_cm)

    xb = jnp.where(do_cm, xb_cm, xb)
    yb = jnp.where(do_cm, yb_cm, y_b)
    dmb = jnp.where(do_cm, dmb_cm, dm_b)

    # Photometric field jitter
    do_jit = jax.random.uniform(k_jit) < jitter_prob
    contrast = jax.random.uniform(k_c, (bsz, 1, 1, 1), minval=0.90, maxval=1.10)
    brightness = jax.random.uniform(k_b, (bsz, 1, 1, 1), minval=-0.08, maxval=0.08)
    rgb_gain = jax.random.uniform(k_g, (bsz, 1, 1, 3), minval=0.95, maxval=1.05)
    mean_img = jnp.mean(xb, axis=(1, 2), keepdims=True)
    xb_jit = jnp.clip(((xb - mean_img) * contrast + mean_img + brightness) * rgb_gain, 0.0, 1.0)
    xb = jnp.where(do_jit, xb_jit, xb)
    return xb, yb, dmb


def augment_batch_gsd_preserving(
    x_batch: np.ndarray,
    y_pdf_batch: np.ndarray,
    dm_batch: np.ndarray,
    rng: np.random.RandomState,
    cutmix_prob: float = 0.5,
    jitter_prob: float = 0.7,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """NumPy reference implementation of GSD-preserving flips, vertical CutMix, and jitter."""
    xb = x_batch.copy()
    yb = y_pdf_batch.copy()
    dmb = dm_batch.copy()
    bsz, h, _w, _c = xb.shape

    if rng.rand() < 0.5:
        xb = xb[:, :, ::-1, :].copy()
    if rng.rand() < 0.5:
        xb = xb[:, ::-1, :, :].copy()

    if bsz >= 2 and rng.rand() < cutmix_prob:
        perm = rng.permutation(bsz)
        xb_orig = xb.copy()
        yb_orig = yb.copy()
        cut_row = int(rng.randint(h // 4, (3 * h) // 4))
        lam = float(cut_row) / float(h)
        for i in range(bsz):
            j = int(perm[i])
            if j == i:
                continue
            xb[i, cut_row:, :, :] = xb_orig[j, cut_row:, :, :]
            ymix = lam * yb_orig[i] + (1.0 - lam) * yb_orig[j]
            ymix = np.clip(ymix, 0.0, None)
            ymix /= max(float(ymix.sum()), 1e-8)
            yb[i] = ymix.astype(np.float32)
            dmb[i] = np.float32(get_dm(ymix))

    if rng.rand() < jitter_prob:
        contrast = rng.uniform(0.90, 1.10, size=(bsz, 1, 1, 1)).astype(np.float32)
        brightness = rng.uniform(-0.08, 0.08, size=(bsz, 1, 1, 1)).astype(np.float32)
        rgb_gain = rng.uniform(0.95, 1.05, size=(bsz, 1, 1, 3)).astype(np.float32)
        mean_per_img = xb.mean(axis=(1, 2), keepdims=True)
        xb = (xb - mean_per_img) * contrast + mean_per_img + brightness
        xb = np.clip(xb * rgb_gain, 0.0, 1.0)

    return xb.astype(np.float32), yb.astype(np.float32), dmb.astype(np.float32)
