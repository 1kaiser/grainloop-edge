"""Common primitives and HESS 2021 physical geometry constants."""

import jax
import jax.numpy as jnp
import flax.nnx as nnx
import numpy as np


PHYSICAL_HEIGHT_M = 1.25
PHYSICAL_WIDTH_M = 0.50
GSD_CM_PER_PX = 0.25

MESH_H = 32
MESH_W = 13
NUM_MESH_NODES = MESH_H * MESH_W  # 416 surface mesh vertices

_yy, _xx = np.meshgrid(
    np.linspace(0.0, PHYSICAL_HEIGHT_M, MESH_H, dtype=np.float32),
    np.linspace(0.0, PHYSICAL_WIDTH_M, MESH_W, dtype=np.float32),
    indexing="ij",
)
# Exact 1.25 m x 0.50 m surface mesh coordinates (416, 2)
MESH_COORDS_125X050 = jnp.asarray(np.stack([_yy.reshape(-1), _xx.reshape(-1)], axis=-1))


class RMSNorm(nnx.Module):
    """Loop-invariant RMSNorm using pure TFLite-builtin-compatible primitives."""

    def __init__(self, dim: int, eps: float = 1e-6, rngs: nnx.Rngs | None = None):
        self.dim = dim
        self.eps = eps
        self.scale = nnx.Param(jnp.ones((dim,), dtype=jnp.float32))

    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        ms = jnp.mean(jnp.square(x), axis=-1, keepdims=True)
        return x * jax.lax.rsqrt(ms + self.eps) * self.scale[...]


def zscore_normalize(
    x: jnp.ndarray,
    mean_rgb: jnp.ndarray | None,
    std_rgb: jnp.ndarray | None,
) -> jnp.ndarray:
    """Apply per-channel training-fold z-score normalization (Lang et al., 2021)."""
    if mean_rgb is None or std_rgb is None:
        return x
    mean_4d = jnp.asarray(mean_rgb, dtype=jnp.float32).reshape(1, 1, 1, 3)
    std_4d = jnp.maximum(jnp.asarray(std_rgb, dtype=jnp.float32).reshape(1, 1, 1, 3), 1e-4)
    return (x - mean_4d) / std_4d


def jax_sieve_softmax(logits: jnp.ndarray, train: bool = False) -> jnp.ndarray:
    """21-bin Softmax with inference-time sieve-floor denoising (tau=0.0045)."""
    probs = nnx.softmax(logits, axis=-1)
    if not train:
        cleaned = jnp.maximum(probs - 0.0045, 0.0)
        probs = cleaned / jnp.maximum(jnp.sum(cleaned, axis=-1, keepdims=True), 1e-7)
    return probs
