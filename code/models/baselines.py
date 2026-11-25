"""Modern pure-JAX Flax NNX baseline architectures with z-score norm and dual (PDF + direct dm) heads."""

import jax
import jax.numpy as jnp
import flax.nnx as nnx
import numpy as np

from .common import (
    MESH_COORDS_125X050,
    jax_sieve_softmax,
    zscore_normalize,
)


def _dual_outputs(pdf_logits: jnp.ndarray, dm_logit: jnp.ndarray, train: bool) -> tuple[jnp.ndarray, jnp.ndarray]:
    pdf = jax_sieve_softmax(pdf_logits, train=train)
    dm_direct = nnx.softplus(dm_logit)
    return pdf, dm_direct


# ---------------------------------------------------------------------------
# 1. FCN_GRAINet (Lang et al., 2021, HESS ResNet-FCN + dual head)
# ---------------------------------------------------------------------------
class ResConvBlock(nnx.Module):
    def __init__(self, in_c: int, kernel_size: int, filters: list[int], strides: int, rngs: nnx.Rngs):
        f1, f2, f3 = filters
        self.conv2a = nnx.Conv(in_c, f1, (1, 1), strides=(strides, strides), rngs=rngs)
        self.bn2a = nnx.BatchNorm(f1, rngs=rngs)
        self.conv2b = nnx.Conv(f1, f2, (kernel_size, kernel_size), strides=(1, 1), padding="SAME", rngs=rngs)
        self.bn2b = nnx.BatchNorm(f2, rngs=rngs)
        self.conv2c = nnx.Conv(f2, f3, (1, 1), strides=(1, 1), padding="VALID", rngs=rngs)
        self.bn2c = nnx.BatchNorm(f3, rngs=rngs)
        self.conv_shortcut = nnx.Conv(in_c, f3, (1, 1), strides=(strides, strides), padding="VALID", rngs=rngs)
        self.bn_shortcut = nnx.BatchNorm(f3, rngs=rngs)
        self.folded = False

    def __call__(self, x: jnp.ndarray, train: bool = False) -> jnp.ndarray:
        h = self.conv2a(x)
        if not self.folded:
            h = self.bn2a(h, use_running_average=not train)
        h = nnx.relu(h)

        h = self.conv2b(h)
        if not self.folded:
            h = self.bn2b(h, use_running_average=not train)
        h = nnx.relu(h)

        h = self.conv2c(h)
        if not self.folded:
            h = self.bn2c(h, use_running_average=not train)

        sc = self.conv_shortcut(x)
        if not self.folded:
            sc = self.bn_shortcut(sc, use_running_average=not train)
        return nnx.relu(h + sc)


class ResIdentityBlock(nnx.Module):
    def __init__(self, in_c: int, kernel_size: int, filters: list[int], rngs: nnx.Rngs):
        f1, f2, f3 = filters
        self.conv2a = nnx.Conv(in_c, f1, (1, 1), strides=(1, 1), rngs=rngs)
        self.bn2a = nnx.BatchNorm(f1, rngs=rngs)
        self.conv2b = nnx.Conv(f1, f2, (kernel_size, kernel_size), strides=(1, 1), padding="SAME", rngs=rngs)
        self.bn2b = nnx.BatchNorm(f2, rngs=rngs)
        self.conv2c = nnx.Conv(f2, f3, (1, 1), strides=(1, 1), padding="VALID", rngs=rngs)
        self.bn2c = nnx.BatchNorm(f3, rngs=rngs)
        self.folded = False

    def __call__(self, x: jnp.ndarray, train: bool = False) -> jnp.ndarray:
        h = self.conv2a(x)
        if not self.folded:
            h = self.bn2a(h, use_running_average=not train)
        h = nnx.relu(h)

        h = self.conv2b(h)
        if not self.folded:
            h = self.bn2b(h, use_running_average=not train)
        h = nnx.relu(h)

        h = self.conv2c(h)
        if not self.folded:
            h = self.bn2c(h, use_running_average=not train)
        return nnx.relu(h + x)


class FCN_GRAINet(nnx.Module):
    def __init__(self, num_bins: int = 21, mean_rgb=None, std_rgb=None, rngs: nnx.Rngs | None = None):
        self.mean_rgb = nnx.BatchStat(jnp.asarray(mean_rgb if mean_rgb is not None else [0.5, 0.5, 0.5], dtype=jnp.float32))
        self.std_rgb = nnx.BatchStat(jnp.asarray(std_rgb if std_rgb is not None else [0.25, 0.25, 0.25], dtype=jnp.float32))
        self.conv1 = nnx.Conv(3, 64, (3, 3), strides=(1, 1), padding="SAME", rngs=rngs)
        self.bn1 = nnx.BatchNorm(64, rngs=rngs)
        self.stage2_conv = ResConvBlock(64, 3, [64, 64, 256], strides=2, rngs=rngs)
        self.stage2_id = ResIdentityBlock(256, 3, [64, 64, 256], rngs=rngs)
        self.stage3_conv = ResConvBlock(256, 3, [128, 128, 512], strides=2, rngs=rngs)
        self.stage3_id = ResIdentityBlock(512, 3, [128, 128, 512], rngs=rngs)
        self.stage4_conv = ResConvBlock(512, 3, [128, 128, 512], strides=2, rngs=rngs)
        self.stage4_id = ResIdentityBlock(512, 3, [128, 128, 512], rngs=rngs)
        self.conv_out = nnx.Conv(512, num_bins, (1, 1), strides=(1, 1), padding="SAME", rngs=rngs)
        self.conv_dm = nnx.Conv(512, 1, (1, 1), strides=(1, 1), padding="SAME", rngs=rngs)
        self.folded = False

    def __call__(self, x: jnp.ndarray, train: bool = False) -> tuple[jnp.ndarray, jnp.ndarray]:
        h = zscore_normalize(x, self.mean_rgb[...], self.std_rgb[...])
        h = self.conv1(h)
        if not self.folded:
            h = self.bn1(h, use_running_average=not train)
        h = nnx.relu(h)
        h = self.stage2_id(self.stage2_conv(h, train), train)
        h = self.stage3_id(self.stage3_conv(h, train), train)
        h = self.stage4_id(self.stage4_conv(h, train), train)
        pdf_logits = jnp.mean(self.conv_out(h), axis=(1, 2))
        dm_logit = jnp.mean(self.conv_dm(h), axis=(1, 2))
        return _dual_outputs(pdf_logits, dm_logit, train=train)


# ---------------------------------------------------------------------------
# 2. ConvNeXt_Nano_Grain (Liu et al., 2022, CVPR)
# ---------------------------------------------------------------------------
class ConvNeXtBlock(nnx.Module):
    def __init__(self, dim: int, rngs: nnx.Rngs):
        self.dwconv = nnx.Conv(dim, dim, (7, 7), strides=(1, 1), padding="SAME", feature_group_count=dim, rngs=rngs)
        self.bn = nnx.BatchNorm(dim, rngs=rngs)
        self.pwconv1 = nnx.Conv(dim, dim * 3, (1, 1), padding="VALID", rngs=rngs)
        self.pwconv2 = nnx.Conv(dim * 3, dim, (1, 1), padding="VALID", rngs=rngs)
        self.folded = False

    def __call__(self, x: jnp.ndarray, train: bool = False) -> jnp.ndarray:
        h = self.dwconv(x)
        if not self.folded:
            h = self.bn(h, use_running_average=not train)
        h = nnx.gelu(self.pwconv1(h))
        h = self.pwconv2(h)
        return x + h


class ConvNeXt_Nano_Grain(nnx.Module):
    def __init__(self, num_bins: int = 21, mean_rgb=None, std_rgb=None, rngs: nnx.Rngs | None = None):
        dims = [48, 96, 192, 256]
        self.mean_rgb = nnx.BatchStat(jnp.asarray(mean_rgb if mean_rgb is not None else [0.5, 0.5, 0.5], dtype=jnp.float32))
        self.std_rgb = nnx.BatchStat(jnp.asarray(std_rgb if std_rgb is not None else [0.25, 0.25, 0.25], dtype=jnp.float32))
        self.stem_conv = nnx.Conv(3, dims[0], (4, 4), strides=(2, 2), padding="SAME", rngs=rngs)
        self.stem_bn = nnx.BatchNorm(dims[0], rngs=rngs)
        self.b1 = ConvNeXtBlock(dims[0], rngs=rngs)

        self.ds1_conv = nnx.Conv(dims[0], dims[1], (2, 2), strides=(2, 2), padding="SAME", rngs=rngs)
        self.ds1_bn = nnx.BatchNorm(dims[1], rngs=rngs)
        self.b2a = ConvNeXtBlock(dims[1], rngs=rngs)
        self.b2b = ConvNeXtBlock(dims[1], rngs=rngs)

        self.ds2_conv = nnx.Conv(dims[1], dims[2], (2, 2), strides=(2, 2), padding="SAME", rngs=rngs)
        self.ds2_bn = nnx.BatchNorm(dims[2], rngs=rngs)
        self.b3a = ConvNeXtBlock(dims[2], rngs=rngs)
        self.b3b = ConvNeXtBlock(dims[2], rngs=rngs)

        self.ds3_conv = nnx.Conv(dims[2], dims[3], (2, 2), strides=(2, 2), padding="SAME", rngs=rngs)
        self.ds3_bn = nnx.BatchNorm(dims[3], rngs=rngs)
        self.b4 = ConvNeXtBlock(dims[3], rngs=rngs)

        self.head_conv = nnx.Conv(dims[3], num_bins, (1, 1), padding="VALID", rngs=rngs)
        self.dm_conv = nnx.Conv(dims[3], 1, (1, 1), padding="VALID", rngs=rngs)
        self.folded = False

    def __call__(self, x: jnp.ndarray, train: bool = False) -> tuple[jnp.ndarray, jnp.ndarray]:
        h = zscore_normalize(x, self.mean_rgb[...], self.std_rgb[...])
        h = self.stem_conv(h)
        if not self.folded:
            h = self.stem_bn(h, use_running_average=not train)
        h = nnx.gelu(h)
        h = self.b1(h, train)

        h = self.ds1_conv(h)
        if not self.folded:
            h = self.ds1_bn(h, use_running_average=not train)
        h = self.b2b(self.b2a(h, train), train)

        h = self.ds2_conv(h)
        if not self.folded:
            h = self.ds2_bn(h, use_running_average=not train)
        h = self.b3b(self.b3a(h, train), train)

        h = self.ds3_conv(h)
        if not self.folded:
            h = self.ds3_bn(h, use_running_average=not train)
        h = self.b4(h, train)

        pdf_logits = jnp.mean(self.head_conv(h), axis=(1, 2))
        dm_logit = jnp.mean(self.dm_conv(h), axis=(1, 2))
        return _dual_outputs(pdf_logits, dm_logit, train=train)


# ---------------------------------------------------------------------------
# 3. MobileNetV3_ASPP_Grain (Howard et al. 2019 + Chen et al. 2017 ASPP)
# ---------------------------------------------------------------------------
class InvertedResidualSEBlock(nnx.Module):
    def __init__(self, in_c: int, out_c: int, expand_c: int, stride: int, rngs: nnx.Rngs):
        self.use_res = (stride == 1 and in_c == out_c)
        self.expand = nnx.Conv(in_c, expand_c, (1, 1), padding="VALID", rngs=rngs)
        self.bn1 = nnx.BatchNorm(expand_c, rngs=rngs)
        self.dw = nnx.Conv(expand_c, expand_c, (3, 3), strides=(stride, stride), padding="SAME", feature_group_count=expand_c, rngs=rngs)
        self.bn2 = nnx.BatchNorm(expand_c, rngs=rngs)
        se_c = max(expand_c // 4, 8)
        self.se_fc1 = nnx.Conv(expand_c, se_c, (1, 1), padding="VALID", rngs=rngs)
        self.se_fc2 = nnx.Conv(se_c, expand_c, (1, 1), padding="VALID", rngs=rngs)
        self.project = nnx.Conv(expand_c, out_c, (1, 1), padding="VALID", rngs=rngs)
        self.bn3 = nnx.BatchNorm(out_c, rngs=rngs)
        self.folded = False

    def __call__(self, x: jnp.ndarray, train: bool = False) -> jnp.ndarray:
        h = self.expand(x)
        if not self.folded:
            h = self.bn1(h, use_running_average=not train)
        h = nnx.relu6(h)

        h = self.dw(h)
        if not self.folded:
            h = self.bn2(h, use_running_average=not train)
        h = nnx.relu6(h)

        se = jnp.mean(h, axis=(1, 2), keepdims=True)
        se = nnx.sigmoid(self.se_fc2(nnx.relu(self.se_fc1(se))))
        h = h * se

        h = self.project(h)
        if not self.folded:
            h = self.bn3(h, use_running_average=not train)
        return (x + h) if self.use_res else h


class MobileNetV3_ASPP_Grain(nnx.Module):
    def __init__(self, num_bins: int = 21, mean_rgb=None, std_rgb=None, rngs: nnx.Rngs | None = None):
        self.mean_rgb = nnx.BatchStat(jnp.asarray(mean_rgb if mean_rgb is not None else [0.5, 0.5, 0.5], dtype=jnp.float32))
        self.std_rgb = nnx.BatchStat(jnp.asarray(std_rgb if std_rgb is not None else [0.25, 0.25, 0.25], dtype=jnp.float32))
        self.stem = nnx.Conv(3, 32, (3, 3), strides=(2, 2), padding="SAME", rngs=rngs)
        self.stem_bn = nnx.BatchNorm(32, rngs=rngs)

        self.b1 = InvertedResidualSEBlock(32, 48, 96, stride=2, rngs=rngs)
        self.b2 = InvertedResidualSEBlock(48, 48, 128, stride=1, rngs=rngs)
        self.b3 = InvertedResidualSEBlock(48, 96, 192, stride=2, rngs=rngs)
        self.b4 = InvertedResidualSEBlock(96, 96, 256, stride=1, rngs=rngs)
        self.b5 = InvertedResidualSEBlock(96, 160, 320, stride=2, rngs=rngs)
        self.b6 = InvertedResidualSEBlock(160, 160, 320, stride=1, rngs=rngs)

        branch_c = 64
        self.aspp_r1 = nnx.Conv(160, branch_c, (3, 3), padding="SAME", kernel_dilation=(1, 1), rngs=rngs)
        self.aspp_r2 = nnx.Conv(160, branch_c, (3, 3), padding="SAME", kernel_dilation=(2, 2), rngs=rngs)
        self.aspp_r4 = nnx.Conv(160, branch_c, (3, 3), padding="SAME", kernel_dilation=(4, 4), rngs=rngs)
        self.aspp_r8 = nnx.Conv(160, branch_c, (3, 3), padding="SAME", kernel_dilation=(8, 8), rngs=rngs)
        self.aspp_bn = nnx.BatchNorm(branch_c * 4, rngs=rngs)
        self.fuse_conv = nnx.Conv(branch_c * 4, 192, (1, 1), padding="VALID", rngs=rngs)
        self.fuse_bn = nnx.BatchNorm(192, rngs=rngs)
        self.head = nnx.Conv(192, num_bins, (1, 1), padding="VALID", rngs=rngs)
        self.dm_head = nnx.Conv(192, 1, (1, 1), padding="VALID", rngs=rngs)
        self.folded = False

    def __call__(self, x: jnp.ndarray, train: bool = False) -> tuple[jnp.ndarray, jnp.ndarray]:
        h = zscore_normalize(x, self.mean_rgb[...], self.std_rgb[...])
        h = self.stem(h)
        if not self.folded:
            h = self.stem_bn(h, use_running_average=not train)
        h = nnx.relu6(h)
        h = self.b2(self.b1(h, train), train)
        h = self.b4(self.b3(h, train), train)
        h = self.b6(self.b5(h, train), train)

        pyr = jnp.concatenate([self.aspp_r1(h), self.aspp_r2(h), self.aspp_r4(h), self.aspp_r8(h)], axis=-1)
        if not self.folded:
            pyr = self.aspp_bn(pyr, use_running_average=not train)
        pyr = nnx.relu6(pyr)

        pyr = self.fuse_conv(pyr)
        if not self.folded:
            pyr = self.fuse_bn(pyr, use_running_average=not train)
        pyr = nnx.relu6(pyr)

        pdf_logits = jnp.mean(self.head(pyr), axis=(1, 2))
        dm_logit = jnp.mean(self.dm_head(pyr), axis=(1, 2))
        return _dual_outputs(pdf_logits, dm_logit, train=train)


# ---------------------------------------------------------------------------
# 4 & 5. MeshGraphormer_Grain (1.25 m x 0.50 m physical grid) & GraphGPS_ViG_Grain
# ---------------------------------------------------------------------------
class ConvStemBlock(nnx.Module):
    def __init__(self, in_c: int, out_c: int, stride: int, rngs: nnx.Rngs):
        self.conv = nnx.Conv(in_c, out_c, (3, 3), strides=(stride, stride), padding="SAME", rngs=rngs)
        self.bn = nnx.BatchNorm(out_c, rngs=rngs)
        self.dw = nnx.Conv(out_c, out_c, (3, 3), strides=(1, 1), padding="SAME", feature_group_count=out_c, rngs=rngs)
        self.dw_bn = nnx.BatchNorm(out_c, rngs=rngs)
        self.folded = False

    def __call__(self, x: jnp.ndarray, train: bool = False) -> jnp.ndarray:
        h = self.conv(x)
        if not self.folded:
            h = self.bn(h, use_running_average=not train)
        h = nnx.gelu(h)

        h2 = self.dw(h)
        if not self.folded:
            h2 = self.dw_bn(h2, use_running_average=not train)
        return h + nnx.gelu(h2)


class MultiHopMeshMPNN(nnx.Module):
    def __init__(self, dim: int, rngs: nnx.Rngs):
        self.hop1_dw = nnx.Conv(dim, dim, (3, 3), padding="SAME", kernel_dilation=(1, 1), feature_group_count=dim, rngs=rngs)
        self.hop2_dw = nnx.Conv(dim, dim, (3, 3), padding="SAME", kernel_dilation=(2, 2), feature_group_count=dim, rngs=rngs)
        self.hop4_dw = nnx.Conv(dim, dim, (3, 3), padding="SAME", kernel_dilation=(4, 4), feature_group_count=dim, rngs=rngs)
        self.edge_proj = nnx.Conv(dim * 3, dim, (1, 1), padding="VALID", rngs=rngs)
        self.edge_bn = nnx.BatchNorm(dim, rngs=rngs)
        self.edge_mlp = nnx.Conv(dim * 2, dim, (1, 1), padding="VALID", rngs=rngs)
        self.out_bn = nnx.BatchNorm(dim, rngs=rngs)
        self.folded = False

    def __call__(self, x: jnp.ndarray, train: bool = False) -> jnp.ndarray:
        e1 = self.hop1_dw(x) - x
        e2 = self.hop2_dw(x) - x
        e4 = self.hop4_dw(x) - x
        edges = self.edge_proj(jnp.concatenate([e1, e2, e4], axis=-1))
        if not self.folded:
            edges = self.edge_bn(edges, use_running_average=not train)
        edges = nnx.gelu(edges)

        msg = self.edge_mlp(jnp.concatenate([x, edges], axis=-1))
        if not self.folded:
            msg = self.out_bn(msg, use_running_average=not train)
        return x + nnx.gelu(msg)


class GeodesicGraphTransformerBlock(nnx.Module):
    def __init__(self, dim: int, num_heads: int, rngs: nnx.Rngs):
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        self.mpnn = MultiHopMeshMPNN(dim, rngs=rngs)
        self.q_proj = nnx.Conv(dim, dim, (1, 1), padding="VALID", rngs=rngs)
        self.k_proj = nnx.Conv(dim, dim, (1, 1), padding="VALID", rngs=rngs)
        self.v_proj = nnx.Conv(dim, dim, (1, 1), padding="VALID", rngs=rngs)
        self.q_bn = nnx.BatchNorm(dim, rngs=rngs)
        self.k_bn = nnx.BatchNorm(dim, rngs=rngs)
        self.coord_q = nnx.Conv(2, dim, (1, 1), padding="VALID", rngs=rngs)
        self.coord_k = nnx.Conv(2, dim, (1, 1), padding="VALID", rngs=rngs)
        self.out_proj = nnx.Conv(dim, dim, (1, 1), padding="VALID", rngs=rngs)
        self.attn_bn = nnx.BatchNorm(dim, rngs=rngs)

        self.ffn1 = nnx.Conv(dim, dim * 2, (1, 1), padding="VALID", rngs=rngs)
        self.ffn_bn1 = nnx.BatchNorm(dim * 2, rngs=rngs)
        self.ffn2 = nnx.Conv(dim * 2, dim, (1, 1), padding="VALID", rngs=rngs)
        self.ffn_bn2 = nnx.BatchNorm(dim, rngs=rngs)
        self.folded = False

    def __call__(self, x: jnp.ndarray, train: bool = False) -> jnp.ndarray:
        bsz, hh, ww, cc = x.shape
        n_nodes = hh * ww
        h_local = self.mpnn(x, train=train)

        q = self.q_proj(x)
        k = self.k_proj(x)
        if not self.folded:
            q = self.q_bn(q, use_running_average=not train)
            k = self.k_bn(k, use_running_average=not train)
        v = self.v_proj(x)

        coords_4d = MESH_COORDS_125X050.reshape(1, hh, ww, 2)
        q = q + self.coord_q(coords_4d)
        k = k + self.coord_k(coords_4d)

        q = jnp.transpose(q.reshape(bsz, n_nodes, self.num_heads, self.head_dim), (0, 2, 1, 3))
        k = jnp.transpose(k.reshape(bsz, n_nodes, self.num_heads, self.head_dim), (0, 2, 1, 3))
        v = jnp.transpose(v.reshape(bsz, n_nodes, self.num_heads, self.head_dim), (0, 2, 1, 3))

        scale = jnp.asarray(1.0 / np.sqrt(float(self.head_dim)), dtype=jnp.float32)
        attn_weights = nnx.softmax(jnp.matmul(q * scale, jnp.swapaxes(k, -1, -2)), axis=-1)
        attn_out = jnp.transpose(jnp.matmul(attn_weights, v), (0, 2, 1, 3)).reshape(bsz, hh, ww, cc)
        h_global = self.out_proj(attn_out)
        if not self.folded:
            h_global = self.attn_bn(h_global, use_running_average=not train)

        h = h_local + h_global
        f = self.ffn1(h)
        if not self.folded:
            f = self.ffn_bn1(f, use_running_average=not train)
        f = self.ffn2(nnx.gelu(f))
        if not self.folded:
            f = self.ffn_bn2(f, use_running_average=not train)
        return h + f


class MeshGraphormer_Grain(nnx.Module):
    def __init__(self, num_bins: int = 21, mean_rgb=None, std_rgb=None, rngs: nnx.Rngs | None = None):
        self.mean_rgb = nnx.BatchStat(jnp.asarray(mean_rgb if mean_rgb is not None else [0.5, 0.5, 0.5], dtype=jnp.float32))
        self.std_rgb = nnx.BatchStat(jnp.asarray(std_rgb if std_rgb is not None else [0.25, 0.25, 0.25], dtype=jnp.float32))
        self.s1 = ConvStemBlock(3, 32, stride=2, rngs=rngs)
        self.s2 = ConvStemBlock(32, 64, stride=2, rngs=rngs)
        self.s3 = ConvStemBlock(64, 96, stride=2, rngs=rngs)
        self.s3_mpnn = MultiHopMeshMPNN(96, rngs=rngs)
        self.s4 = ConvStemBlock(96, 128, stride=2, rngs=rngs)

        self.gt1 = GeodesicGraphTransformerBlock(128, num_heads=4, rngs=rngs)
        self.gt2 = GeodesicGraphTransformerBlock(128, num_heads=4, rngs=rngs)

        self.fine_head = nnx.Conv(96, 64, (1, 1), padding="VALID", rngs=rngs)
        self.fine_bn = nnx.BatchNorm(64, rngs=rngs)
        self.coarse_head = nnx.Conv(128, 128, (1, 1), padding="VALID", rngs=rngs)
        self.coarse_bn = nnx.BatchNorm(128, rngs=rngs)
        self.classifier = nnx.Conv(192, num_bins, (1, 1), padding="VALID", rngs=rngs)
        self.dm_head = nnx.Conv(192, 1, (1, 1), padding="VALID", rngs=rngs)
        self.folded = False

    def __call__(self, x: jnp.ndarray, train: bool = False) -> tuple[jnp.ndarray, jnp.ndarray]:
        h = zscore_normalize(x, self.mean_rgb[...], self.std_rgb[...])
        h = self.s2(self.s1(h, train), train)
        h_fine = self.s3_mpnn(self.s3(h, train), train)
        h_mesh = self.gt2(self.gt1(self.s4(h_fine, train), train), train)

        f_fine = self.fine_head(h_fine)
        f_coarse = self.coarse_head(h_mesh)
        if not self.folded:
            f_fine = self.fine_bn(f_fine, use_running_average=not train)
            f_coarse = self.coarse_bn(f_coarse, use_running_average=not train)
        f_fine = nnx.gelu(f_fine)
        f_coarse = nnx.gelu(f_coarse)

        graph_emb = jnp.concatenate(
            [jnp.mean(f_fine, axis=(1, 2), keepdims=True), jnp.mean(f_coarse, axis=(1, 2), keepdims=True)],
            axis=-1,
        )
        pdf_logits = jnp.mean(self.classifier(graph_emb), axis=(1, 2))
        dm_logit = jnp.mean(self.dm_head(graph_emb), axis=(1, 2))
        return _dual_outputs(pdf_logits, dm_logit, train=train)


class MRConvGraphBlock(nnx.Module):
    def __init__(self, dim: int, num_heads: int, rngs: nnx.Rngs):
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        self.dw_r1 = nnx.Conv(dim, dim, (3, 3), padding="SAME", kernel_dilation=(1, 1), feature_group_count=dim, rngs=rngs)
        self.dw_r3 = nnx.Conv(dim, dim, (3, 3), padding="SAME", kernel_dilation=(3, 3), feature_group_count=dim, rngs=rngs)
        self.dw_r6 = nnx.Conv(dim, dim, (3, 3), padding="SAME", kernel_dilation=(6, 6), feature_group_count=dim, rngs=rngs)
        self.mr_proj = nnx.Conv(dim * 2, dim, (1, 1), padding="VALID", rngs=rngs)
        self.mr_bn = nnx.BatchNorm(dim, rngs=rngs)

        self.q_proj = nnx.Conv(dim, dim, (1, 1), padding="VALID", rngs=rngs)
        self.k_proj = nnx.Conv(dim, dim, (1, 1), padding="VALID", rngs=rngs)
        self.v_proj = nnx.Conv(dim, dim, (1, 1), padding="VALID", rngs=rngs)
        self.q_bn = nnx.BatchNorm(dim, rngs=rngs)
        self.k_bn = nnx.BatchNorm(dim, rngs=rngs)
        self.out_proj = nnx.Conv(dim, dim, (1, 1), padding="VALID", rngs=rngs)
        self.out_bn = nnx.BatchNorm(dim, rngs=rngs)
        self.folded = False

    def __call__(self, x: jnp.ndarray, train: bool = False) -> jnp.ndarray:
        bsz, hh, ww, cc = x.shape
        n_nodes = hh * ww
        d1 = self.dw_r1(x) - x
        d3 = self.dw_r3(x) - x
        d6 = self.dw_r6(x) - x
        max_rel = jnp.maximum(jnp.maximum(d1, d3), d6)
        mr = self.mr_proj(jnp.concatenate([x, max_rel], axis=-1))
        if not self.folded:
            mr = self.mr_bn(mr, use_running_average=not train)
        h_mr = x + nnx.gelu(mr)

        q = self.q_proj(h_mr)
        k = self.k_proj(h_mr)
        if not self.folded:
            q = self.q_bn(q, use_running_average=not train)
            k = self.k_bn(k, use_running_average=not train)
        v = self.v_proj(h_mr)

        q = jnp.transpose(q.reshape(bsz, n_nodes, self.num_heads, self.head_dim), (0, 2, 1, 3))
        k = jnp.transpose(k.reshape(bsz, n_nodes, self.num_heads, self.head_dim), (0, 2, 1, 3))
        v = jnp.transpose(v.reshape(bsz, n_nodes, self.num_heads, self.head_dim), (0, 2, 1, 3))

        scale = jnp.asarray(1.0 / np.sqrt(float(self.head_dim)), dtype=jnp.float32)
        attn = nnx.softmax(jnp.matmul(q * scale, jnp.swapaxes(k, -1, -2)), axis=-1)
        out = jnp.transpose(jnp.matmul(attn, v), (0, 2, 1, 3)).reshape(bsz, hh, ww, cc)
        out = self.out_proj(out)
        if not self.folded:
            out = self.out_bn(out, use_running_average=not train)
        return h_mr + nnx.gelu(out)


class GraphGPS_ViG_Grain(nnx.Module):
    def __init__(self, num_bins: int = 21, mean_rgb=None, std_rgb=None, rngs: nnx.Rngs | None = None):
        self.mean_rgb = nnx.BatchStat(jnp.asarray(mean_rgb if mean_rgb is not None else [0.5, 0.5, 0.5], dtype=jnp.float32))
        self.std_rgb = nnx.BatchStat(jnp.asarray(std_rgb if std_rgb is not None else [0.25, 0.25, 0.25], dtype=jnp.float32))
        self.s1 = ConvStemBlock(3, 32, stride=2, rngs=rngs)
        self.s2 = ConvStemBlock(32, 64, stride=2, rngs=rngs)
        self.s3 = ConvStemBlock(64, 96, stride=2, rngs=rngs)
        self.s4 = ConvStemBlock(96, 128, stride=2, rngs=rngs)
        self.vig1 = MRConvGraphBlock(128, num_heads=4, rngs=rngs)
        self.vig2 = MRConvGraphBlock(128, num_heads=4, rngs=rngs)
        self.head_conv = nnx.Conv(128, 128, (1, 1), padding="VALID", rngs=rngs)
        self.head_bn = nnx.BatchNorm(128, rngs=rngs)
        self.classifier = nnx.Conv(128, num_bins, (1, 1), padding="VALID", rngs=rngs)
        self.dm_head = nnx.Conv(128, 1, (1, 1), padding="VALID", rngs=rngs)
        self.folded = False

    def __call__(self, x: jnp.ndarray, train: bool = False) -> tuple[jnp.ndarray, jnp.ndarray]:
        h = zscore_normalize(x, self.mean_rgb[...], self.std_rgb[...])
        h = self.s4(self.s3(self.s2(self.s1(h, train), train), train), train)
        h = self.vig2(self.vig1(h, train), train)
        h = self.head_conv(h)
        if not self.folded:
            h = self.head_bn(h, use_running_average=not train)
        h = nnx.gelu(h)
        pdf_logits = jnp.mean(self.classifier(h), axis=(1, 2))
        dm_logit = jnp.mean(self.dm_head(h), axis=(1, 2))
        return _dual_outputs(pdf_logits, dm_logit, train=train)


# ---------------------------------------------------------------------------
# 6. ViTTiny_STRING2D_Cayley (1kaiser/GRAINet baseline ViT upgraded to dual head)
# ---------------------------------------------------------------------------
def center_crop_224(images: jnp.ndarray, target_size: int = 224) -> jnp.ndarray:
    bsz, hh, ww, cc = images.shape
    if hh == target_size and ww == target_size:
        return images
    if hh < target_size or ww < target_size:
        scale_factor = float(target_size) / float(min(hh, ww))
        new_h = int(round(hh * scale_factor))
        new_w = int(round(ww * scale_factor))
        images = jax.image.resize(images, (bsz, new_h, new_w, cc), method="bilinear", antialias=False)
        hh, ww = new_h, new_w
    start_h = (hh - target_size) // 2
    start_w = (ww - target_size) // 2
    return images[:, start_h : start_h + target_size, start_w : start_w + target_size, :]


class STRING2DPositionalEncoding(nnx.Module):
    def __init__(self, h_patches: int, w_patches: int, embed_dim: int, rngs: nnx.Rngs):
        self.h_patches = h_patches
        self.w_patches = w_patches
        self.embed_dim = embed_dim
        self.S_param = nnx.Param(nnx.initializers.normal()(rngs.params(), (embed_dim, embed_dim)))
        self.x_encoding = nnx.Param(nnx.initializers.normal()(rngs.params(), (w_patches, embed_dim // 2)))
        self.y_encoding = nnx.Param(nnx.initializers.normal()(rngs.params(), (h_patches, embed_dim // 2)))

    def precompute_encoding(self) -> jnp.ndarray:
        h_coords, w_coords = jnp.meshgrid(jnp.arange(self.h_patches), jnp.arange(self.w_patches), indexing="ij")
        h_flat = h_coords.reshape(-1)
        w_flat = w_coords.reshape(-1)
        combined = jnp.concatenate([self.x_encoding[...][w_flat], self.y_encoding[...][h_flat]], axis=-1)
        s_anti = self.S_param[...] - self.S_param[...].T
        eye = jnp.eye(self.embed_dim, dtype=jnp.float32)
        p_mat = jnp.linalg.solve(eye + s_anti, eye - s_anti)
        return combined @ p_mat

    def __call__(self, inputs: jnp.ndarray) -> jnp.ndarray:
        return inputs + self.precompute_encoding()[None, :, :]


class ViTTransformerBlock(nnx.Module):
    def __init__(self, embed_dim: int, num_heads: int, mlp_dim: int, rngs: nnx.Rngs):
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.norm1 = nnx.LayerNorm(embed_dim, rngs=rngs)
        self.qkv = nnx.Linear(embed_dim, 3 * embed_dim, rngs=rngs)
        self.proj = nnx.Linear(embed_dim, embed_dim, rngs=rngs)
        self.norm2 = nnx.LayerNorm(embed_dim, rngs=rngs)
        self.mlp1 = nnx.Linear(embed_dim, mlp_dim, rngs=rngs)
        self.mlp2 = nnx.Linear(mlp_dim, embed_dim, rngs=rngs)

    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        bsz, seq_len, dim = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).reshape(bsz, seq_len, 3, self.num_heads, self.head_dim)
        q = jnp.transpose(qkv[:, :, 0], (0, 2, 1, 3))
        k = jnp.transpose(qkv[:, :, 1], (0, 2, 1, 3))
        v = jnp.transpose(qkv[:, :, 2], (0, 2, 1, 3))
        scale = jnp.asarray(1.0 / np.sqrt(float(self.head_dim)), dtype=jnp.float32)
        attn = nnx.softmax(jnp.matmul(q * scale, jnp.swapaxes(k, -1, -2)), axis=-1)
        out = jnp.transpose(jnp.matmul(attn, v), (0, 2, 1, 3)).reshape(bsz, seq_len, dim)
        x = x + self.proj(out)
        return x + self.mlp2(nnx.gelu(self.mlp1(self.norm2(x))))


class ViTTiny_STRING2D_Cayley(nnx.Module):
    """Port of 1kaiser/GRAINet ViTTiny_STRING2D_Cayley_Flax upgraded to dual (pdf + dm) head."""

    def __init__(
        self,
        num_bins: int = 21,
        mean_rgb=None,
        std_rgb=None,
        image_size: int = 224,
        patch_size: int = 16,
        embed_dim: int = 192,
        num_heads: int = 3,
        num_layers: int = 4,
        mlp_dim: int = 768,
        rngs: nnx.Rngs | None = None,
    ):
        self.mean_rgb = nnx.BatchStat(jnp.asarray(mean_rgb if mean_rgb is not None else [0.5, 0.5, 0.5], dtype=jnp.float32))
        self.std_rgb = nnx.BatchStat(jnp.asarray(std_rgb if std_rgb is not None else [0.25, 0.25, 0.25], dtype=jnp.float32))
        self.image_size = image_size
        self.patch_size = patch_size
        self.h_patches = image_size // patch_size
        self.w_patches = image_size // patch_size
        self.embed_dim = embed_dim

        self.patch_conv = nnx.Conv(3, embed_dim, (patch_size, patch_size), strides=(patch_size, patch_size), padding="VALID", rngs=rngs)
        self.pos_encoding = STRING2DPositionalEncoding(self.h_patches, self.w_patches, embed_dim, rngs=rngs)
        self.blocks = nnx.List([ViTTransformerBlock(embed_dim, num_heads, mlp_dim, rngs=rngs) for _ in range(num_layers)])
        self.final_norm = nnx.LayerNorm(embed_dim, rngs=rngs)
        self.pdf_head = nnx.Linear(embed_dim, num_bins, rngs=rngs)
        self.dm_head = nnx.Linear(embed_dim, 1, rngs=rngs)
        self.folded = False

    def __call__(self, x: jnp.ndarray, train: bool = False) -> tuple[jnp.ndarray, jnp.ndarray]:
        h = zscore_normalize(x, self.mean_rgb[...], self.std_rgb[...])
        h = center_crop_224(h, self.image_size)
        h = self.patch_conv(h).reshape(x.shape[0], self.h_patches * self.w_patches, self.embed_dim)
        h = self.pos_encoding(h)
        for blk in self.blocks:
            h = blk(h)
        h = jnp.mean(self.final_norm(h), axis=1)
        return _dual_outputs(self.pdf_head(h), self.dm_head(h), train=train)


def count_params(model: nnx.Module) -> int:
    return int(sum(p.size for p in jax.tree_util.tree_leaves(nnx.state(model, nnx.Param))))


def build_model(model_key: str, num_bins: int = 21, mean_rgb=None, std_rgb=None, seed: int = 21) -> nnx.Module:
    from .loop_grain_vit import LoopGrainViT

    cls_map = {
        "loop_grain_vit": LoopGrainViT,
        "mesh_graphormer": MeshGraphormer_Grain,
        "graphgps_vig": GraphGPS_ViG_Grain,
        "convnext_nano": ConvNeXt_Nano_Grain,
        "mobilenetv3_aspp": MobileNetV3_ASPP_Grain,
        "fcn_resnet": FCN_GRAINet,
        "vit_cayley": ViTTiny_STRING2D_Cayley,
    }
    if model_key not in cls_map:
        raise ValueError(f"Unknown model_key={model_key}")
    return cls_map[model_key](num_bins=num_bins, mean_rgb=mean_rgb, std_rgb=std_rgb, rngs=nnx.Rngs(seed))
