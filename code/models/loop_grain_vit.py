"""LoopGrainViT: Weight-tied Prelude -> Recurrent Hybrid Core -> Coda Vision Transformer."""

import jax
import jax.numpy as jnp
import flax.nnx as nnx
import numpy as np

from .baselines import ConvStemBlock
from .common import MESH_COORDS_125X050, RMSNorm, jax_sieve_softmax, zscore_normalize


class RecurrentHybridCore(nnx.Module):
    """Shared weight-tied LoopViT + Huginn input-injection + LoopSight memory core (BatchNorm-free)."""

    def __init__(self, dim: int = 96, num_heads: int = 4, max_steps: int = 6, rngs: nnx.Rngs | None = None):
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.max_steps = max_steps

        # Learned step-dependent embedding from one-hot step indicator (zero integer GATHER ops)
        self.step_proj = nnx.Conv(max_steps, dim, (1, 1), padding="VALID", rngs=rngs)

        # Huginn-style gated input injection preventing latent state drift across loops
        self.gate_in_conv = nnx.Conv(dim * 2, dim, (1, 1), padding="VALID", rngs=rngs)
        self.norm_in = RMSNorm(dim, rngs=rngs)

        # LoopViT local multi-dilation clast edge differences (dilations 1, 2, 4)
        self.dw_r1 = nnx.Conv(dim, dim, (3, 3), padding="SAME", kernel_dilation=(1, 1), feature_group_count=dim, rngs=rngs)
        self.dw_r2 = nnx.Conv(dim, dim, (3, 3), padding="SAME", kernel_dilation=(2, 2), feature_group_count=dim, rngs=rngs)
        self.dw_r4 = nnx.Conv(dim, dim, (3, 3), padding="SAME", kernel_dilation=(4, 4), feature_group_count=dim, rngs=rngs)
        self.local_proj = nnx.Conv(dim * 3, dim, (1, 1), padding="VALID", rngs=rngs)

        # Global multi-head self-attention across the 416 (32x13) surface mesh tokens
        self.q_proj = nnx.Conv(dim, dim, (1, 1), padding="VALID", rngs=rngs)
        self.k_proj = nnx.Conv(dim, dim, (1, 1), padding="VALID", rngs=rngs)
        self.v_proj = nnx.Conv(dim, dim, (1, 1), padding="VALID", rngs=rngs)
        self.out_proj = nnx.Conv(dim, dim, (1, 1), padding="VALID", rngs=rngs)

        # LoopSight-style gated prediction memory + FFN
        self.norm_ffn = RMSNorm(dim, rngs=rngs)
        self.ffn1 = nnx.Conv(dim, dim * 2, (1, 1), padding="VALID", rngs=rngs)
        self.ffn2 = nnx.Conv(dim * 2, dim, (1, 1), padding="VALID", rngs=rngs)
        self.mem_gate_conv = nnx.Conv(dim * 2, dim, (1, 1), padding="VALID", rngs=rngs)

    def __call__(self, h_prev: jnp.ndarray, e_prelude: jnp.ndarray, step_onehot: jnp.ndarray) -> jnp.ndarray:
        bsz, hh, ww, cc = h_prev.shape
        n_nodes = hh * ww

        step_4d = step_onehot.reshape(bsz, 1, 1, self.max_steps)
        step_emb = self.step_proj(step_4d)

        gate_in = nnx.sigmoid(self.gate_in_conv(jnp.concatenate([h_prev, e_prelude], axis=-1)))
        u = self.norm_in(h_prev + gate_in * e_prelude + step_emb)

        # Local clast edge differences
        d1 = self.dw_r1(u) - u
        d2 = self.dw_r2(u) - u
        d4 = self.dw_r4(u) - u
        h_local = nnx.gelu(self.local_proj(jnp.concatenate([d1, d2, d4], axis=-1)))

        # Global self-attention
        q = jnp.transpose(self.q_proj(u).reshape(bsz, n_nodes, self.num_heads, self.head_dim), (0, 2, 1, 3))
        k = jnp.transpose(self.k_proj(u).reshape(bsz, n_nodes, self.num_heads, self.head_dim), (0, 2, 1, 3))
        v = jnp.transpose(self.v_proj(u).reshape(bsz, n_nodes, self.num_heads, self.head_dim), (0, 2, 1, 3))
        scale = jnp.asarray(1.0 / np.sqrt(float(self.head_dim)), dtype=jnp.float32)
        attn = nnx.softmax(jnp.matmul(q * scale, jnp.swapaxes(k, -1, -2)), axis=-1)
        attn_out = jnp.transpose(jnp.matmul(attn, v), (0, 2, 1, 3)).reshape(bsz, hh, ww, cc)
        h_global = self.out_proj(attn_out)

        z = u + h_local + h_global
        ffn = self.ffn2(nnx.gelu(self.ffn1(self.norm_ffn(z))))
        mem_gate = nnx.sigmoid(self.mem_gate_conv(jnp.concatenate([h_prev, z], axis=-1)))
        return h_prev + mem_gate * (z + ffn - h_prev)


class LoopGrainViT(nnx.Module):
    """Weight-tied Prelude -> Recurrent Hybrid Core -> Coda dual-output Looped Vision Transformer."""

    def __init__(
        self,
        num_bins: int = 21,
        mean_rgb=None,
        std_rgb=None,
        dim: int = 96,
        num_heads: int = 4,
        max_steps: int = 6,
        rngs: nnx.Rngs | None = None,
    ):
        self.num_bins = num_bins
        self.dim = dim
        self.max_steps = max_steps
        self.mean_rgb = nnx.BatchStat(jnp.asarray(mean_rgb if mean_rgb is not None else [0.5, 0.5, 0.5], dtype=jnp.float32))
        self.std_rgb = nnx.BatchStat(jnp.asarray(std_rgb if std_rgb is not None else [0.25, 0.25, 0.25], dtype=jnp.float32))

        # Prelude: Multi-scale conv stem + fine skip + physical 1.25m x 0.50m coordinates
        self.s1 = ConvStemBlock(3, 32, stride=2, rngs=rngs)
        self.s2 = ConvStemBlock(32, 48, stride=2, rngs=rngs)
        self.s3 = ConvStemBlock(48, 64, stride=2, rngs=rngs)
        self.s4 = ConvStemBlock(64, dim, stride=2, rngs=rngs)
        self.fine_head = nnx.Conv(64, 64, (1, 1), padding="VALID", rngs=rngs)
        self.fine_bn = nnx.BatchNorm(64, rngs=rngs)
        self.coord_proj = nnx.Conv(2, dim, (1, 1), padding="VALID", rngs=rngs)

        # Shared Recurrent Hybrid Core
        self.core = RecurrentHybridCore(dim=dim, num_heads=num_heads, max_steps=max_steps, rngs=rngs)

        # Shared Coda (BatchNorm-free RMSNorm + dual heads)
        self.coda_norm = RMSNorm(dim, rngs=rngs)
        self.coda_conv = nnx.Conv(dim, dim, (1, 1), padding="VALID", rngs=rngs)
        self.fuse_conv = nnx.Conv(64 + dim, 128, (1, 1), padding="VALID", rngs=rngs)
        self.pdf_head = nnx.Conv(128, num_bins, (1, 1), padding="VALID", rngs=rngs)
        self.dm_head = nnx.Conv(128, 1, (1, 1), padding="VALID", rngs=rngs)
        self.folded = False

    def forward_prelude(self, x: jnp.ndarray, train: bool = False) -> tuple[jnp.ndarray, jnp.ndarray]:
        h = zscore_normalize(x, self.mean_rgb[...], self.std_rgb[...])
        h = self.s2(self.s1(h, train), train)
        h_fine = self.s3(h, train)
        h_mesh = self.s4(h_fine, train)

        f_fine = self.fine_head(h_fine)
        if not self.folded:
            f_fine = self.fine_bn(f_fine, use_running_average=not train)
        f_fine = nnx.gelu(f_fine)
        fine_pool = jnp.mean(f_fine, axis=(1, 2), keepdims=True)  # (B, 1, 1, 64)

        coords_4d = MESH_COORDS_125X050.reshape(1, h_mesh.shape[1], h_mesh.shape[2], 2)
        e_prelude = h_mesh + self.coord_proj(coords_4d)
        return e_prelude, fine_pool

    def forward_step(self, h_prev: jnp.ndarray, e_prelude: jnp.ndarray, step_onehot: jnp.ndarray) -> jnp.ndarray:
        return self.core(h_prev, e_prelude, step_onehot)

    def forward_coda(
        self, h_curr: jnp.ndarray, fine_pool: jnp.ndarray, train: bool = False
    ) -> tuple[jnp.ndarray, jnp.ndarray]:
        c = nnx.gelu(self.coda_conv(self.coda_norm(h_curr)))
        coarse_pool = jnp.mean(c, axis=(1, 2), keepdims=True)
        fused = nnx.gelu(self.fuse_conv(jnp.concatenate([fine_pool, coarse_pool], axis=-1)))
        pdf_logits = jnp.mean(self.pdf_head(fused), axis=(1, 2))
        dm_logit = jnp.mean(self.dm_head(fused), axis=(1, 2))
        return jax_sieve_softmax(pdf_logits, train=train), nnx.softplus(dm_logit)

    def __call__(
        self,
        x: jnp.ndarray,
        train: bool = False,
        num_steps: int | None = None,
        return_all_steps: bool = False,
    ):
        steps = self.max_steps if num_steps is None else num_steps
        e_prelude, fine_pool = self.forward_prelude(x, train=train)
        h = e_prelude
        bsz = x.shape[0]
        step_pdfs = []
        step_dms = []
        for t in range(steps):
            oh = jax.nn.one_hot(jnp.full((bsz,), t, dtype=jnp.int32), self.max_steps, dtype=jnp.float32)
            h = self.core(h, e_prelude, oh)
            if return_all_steps or t == steps - 1:
                p_t, dm_t = self.forward_coda(h, fine_pool, train=train)
                step_pdfs.append(p_t)
                step_dms.append(dm_t)
        if return_all_steps:
            return step_pdfs[-1], step_dms[-1], jnp.stack(step_pdfs, axis=1), jnp.stack(step_dms, axis=1)
        return step_pdfs[-1], step_dms[-1]
