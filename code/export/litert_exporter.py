"""Pure-JAX in-place BatchNorm folding, 100% TFLite-Builtin TF lowering, and LiteRT exporter."""

import json
import time
from pathlib import Path
import numpy as np
import jax
import jax.numpy as jnp
import flax.nnx as nnx
import tensorflow as tf

try:
    tf.config.set_visible_devices([], "GPU")
except Exception:
    pass

from models.common import MESH_COORDS_125X050, MESH_H, MESH_W
from models.baselines import (
    ConvNeXt_Nano_Grain,
    FCN_GRAINet,
    GraphGPS_ViG_Grain,
    MeshGraphormer_Grain,
    MobileNetV3_ASPP_Grain,
    ViTTiny_STRING2D_Cayley,
)
from models.loop_grain_vit import LoopGrainViT
from training.data_and_metrics import evaluate_predictions


def fold_bn_into_flax_conv_in_jax(
    conv_mod: nnx.Conv,
    bn_mod: nnx.BatchNorm,
    channel_slice: tuple[int, int] | None = None,
) -> None:
    """Fold Flax NNX BatchNorm running stats directly into Conv kernel and bias in-place."""
    kernel = conv_mod.kernel[...]
    bias = (
        conv_mod.bias[...]
        if getattr(conv_mod, "bias", None) is not None and conv_mod.bias[...] is not None
        else jnp.zeros((kernel.shape[-1],), dtype=jnp.float32)
    )
    if channel_slice is None:
        mean = bn_mod.mean[...]
        var = bn_mod.var[...]
        scale = bn_mod.scale[...]
        offset = bn_mod.bias[...]
    else:
        s0, s1 = channel_slice
        mean = bn_mod.mean[...][s0:s1]
        var = bn_mod.var[...][s0:s1]
        scale = bn_mod.scale[...][s0:s1]
        offset = bn_mod.bias[...][s0:s1]

    eps = float(getattr(bn_mod, "epsilon", 1e-5))
    factor = scale / jnp.sqrt(var + eps)
    conv_mod.kernel[...] = kernel * factor.reshape(1, 1, 1, -1)
    conv_mod.bias[...] = (bias - mean) * factor + offset


def _fold_conv_stem(sb) -> None:
    fold_bn_into_flax_conv_in_jax(sb.conv, sb.bn)
    fold_bn_into_flax_conv_in_jax(sb.dw, sb.dw_bn)
    sb.folded = True


def fold_model_batchnorms_in_place(model: nnx.Module) -> None:
    """Fold every BatchNorm layer into its preceding Conv in pure JAX."""
    if getattr(model, "folded", False):
        return

    if isinstance(model, FCN_GRAINet):
        fold_bn_into_flax_conv_in_jax(model.conv1, model.bn1)
        for cb in [model.stage2_conv, model.stage3_conv, model.stage4_conv]:
            fold_bn_into_flax_conv_in_jax(cb.conv2a, cb.bn2a)
            fold_bn_into_flax_conv_in_jax(cb.conv2b, cb.bn2b)
            fold_bn_into_flax_conv_in_jax(cb.conv2c, cb.bn2c)
            fold_bn_into_flax_conv_in_jax(cb.conv_shortcut, cb.bn_shortcut)
            cb.folded = True
        for ib in [model.stage2_id, model.stage3_id, model.stage4_id]:
            fold_bn_into_flax_conv_in_jax(ib.conv2a, ib.bn2a)
            fold_bn_into_flax_conv_in_jax(ib.conv2b, ib.bn2b)
            fold_bn_into_flax_conv_in_jax(ib.conv2c, ib.bn2c)
            ib.folded = True
        model.folded = True

    elif isinstance(model, ConvNeXt_Nano_Grain):
        fold_bn_into_flax_conv_in_jax(model.stem_conv, model.stem_bn)
        for ds_c, ds_b in [
            (model.ds1_conv, model.ds1_bn),
            (model.ds2_conv, model.ds2_bn),
            (model.ds3_conv, model.ds3_bn),
        ]:
            fold_bn_into_flax_conv_in_jax(ds_c, ds_b)
        for blk in [model.b1, model.b2a, model.b2b, model.b3a, model.b3b, model.b4]:
            fold_bn_into_flax_conv_in_jax(blk.dwconv, blk.bn)
            blk.folded = True
        model.folded = True

    elif isinstance(model, MobileNetV3_ASPP_Grain):
        fold_bn_into_flax_conv_in_jax(model.stem, model.stem_bn)
        for blk in [model.b1, model.b2, model.b3, model.b4, model.b5, model.b6]:
            fold_bn_into_flax_conv_in_jax(blk.expand, blk.bn1)
            fold_bn_into_flax_conv_in_jax(blk.dw, blk.bn2)
            fold_bn_into_flax_conv_in_jax(blk.project, blk.bn3)
            blk.folded = True
        fold_bn_into_flax_conv_in_jax(model.aspp_r1, model.aspp_bn, (0, 64))
        fold_bn_into_flax_conv_in_jax(model.aspp_r2, model.aspp_bn, (64, 128))
        fold_bn_into_flax_conv_in_jax(model.aspp_r4, model.aspp_bn, (128, 192))
        fold_bn_into_flax_conv_in_jax(model.aspp_r8, model.aspp_bn, (192, 256))
        fold_bn_into_flax_conv_in_jax(model.fuse_conv, model.fuse_bn)
        model.folded = True

    elif isinstance(model, MeshGraphormer_Grain):
        for sb in [model.s1, model.s2, model.s3, model.s4]:
            _fold_conv_stem(sb)
        for mp in [model.s3_mpnn, model.gt1.mpnn, model.gt2.mpnn]:
            fold_bn_into_flax_conv_in_jax(mp.edge_proj, mp.edge_bn)
            fold_bn_into_flax_conv_in_jax(mp.edge_mlp, mp.out_bn)
            mp.folded = True
        for gtb in [model.gt1, model.gt2]:
            fold_bn_into_flax_conv_in_jax(gtb.q_proj, gtb.q_bn)
            fold_bn_into_flax_conv_in_jax(gtb.k_proj, gtb.k_bn)
            fold_bn_into_flax_conv_in_jax(gtb.out_proj, gtb.attn_bn)
            fold_bn_into_flax_conv_in_jax(gtb.ffn1, gtb.ffn_bn1)
            fold_bn_into_flax_conv_in_jax(gtb.ffn2, gtb.ffn_bn2)
            gtb.folded = True
        fold_bn_into_flax_conv_in_jax(model.fine_head, model.fine_bn)
        fold_bn_into_flax_conv_in_jax(model.coarse_head, model.coarse_bn)
        model.folded = True

    elif isinstance(model, GraphGPS_ViG_Grain):
        for sb in [model.s1, model.s2, model.s3, model.s4]:
            _fold_conv_stem(sb)
        for blk in [model.vig1, model.vig2]:
            fold_bn_into_flax_conv_in_jax(blk.mr_proj, blk.mr_bn)
            fold_bn_into_flax_conv_in_jax(blk.q_proj, blk.q_bn)
            fold_bn_into_flax_conv_in_jax(blk.k_proj, blk.k_bn)
            fold_bn_into_flax_conv_in_jax(blk.out_proj, blk.out_bn)
            blk.folded = True
        fold_bn_into_flax_conv_in_jax(model.head_conv, model.head_bn)
        model.folded = True

    elif isinstance(model, LoopGrainViT):
        for sb in [model.s1, model.s2, model.s3, model.s4]:
            _fold_conv_stem(sb)
        fold_bn_into_flax_conv_in_jax(model.fine_head, model.fine_bn)
        model.folded = True

    elif isinstance(model, ViTTiny_STRING2D_Cayley):
        model.folded = True


# ---------------------------------------------------------------------------
# Pure TensorFlow TFLite-Builtin Primitives
# ---------------------------------------------------------------------------
def _conv_consts(c_mod: nnx.Conv, is_dw: bool = False) -> tuple[tf.Tensor, tf.Tensor]:
    w = np.asarray(c_mod.kernel[...], dtype=np.float32)
    b = (
        np.asarray(c_mod.bias[...], dtype=np.float32)
        if getattr(c_mod, "bias", None) is not None and c_mod.bias[...] is not None
        else np.zeros((w.shape[-1],), dtype=np.float32)
    )
    if is_dw:
        w = np.transpose(w, (0, 1, 3, 2))
    return tf.constant(w, dtype=tf.float32), tf.constant(b, dtype=tf.float32)


def _linear_consts(lin_mod: nnx.Linear) -> tuple[tf.Tensor, tf.Tensor]:
    w = np.asarray(lin_mod.kernel[...], dtype=np.float32)
    b = (
        np.asarray(lin_mod.bias[...], dtype=np.float32)
        if getattr(lin_mod, "bias", None) is not None and lin_mod.bias[...] is not None
        else np.zeros((w.shape[-1],), dtype=np.float32)
    )
    return tf.constant(w, dtype=tf.float32), tf.constant(b, dtype=tf.float32)


def _tf_conv(x, wb, stride=1, dil=1, pad="SAME", is_dw=False):
    w, b = wb
    if is_dw:
        return tf.nn.depthwise_conv2d(x, w, strides=[1, stride, stride, 1], dilations=[dil, dil], padding=pad) + b
    return tf.nn.conv2d(x, w, strides=[1, stride, stride, 1], dilations=[1, dil, dil, 1], padding=pad) + b


def _tf_sieve_softmax(logits):
    probs = tf.nn.softmax(logits, axis=-1)
    cleaned = tf.maximum(probs - 0.0045, 0.0)
    return cleaned / tf.maximum(tf.reduce_sum(cleaned, axis=-1, keepdims=True), 1e-7)


def _tf_softplus(x):
    return tf.nn.relu(x) + tf.math.log(1.0 + tf.exp(-tf.abs(x)))


def _tf_zscore(x, mean_c, std_c):
    return (x - mean_c) / std_c


def _extract_zscore_consts(model) -> tuple[tf.Tensor, tf.Tensor]:
    mean_arr = np.asarray(model.mean_rgb[...], dtype=np.float32).reshape(1, 1, 1, 3)
    std_arr = np.maximum(np.asarray(model.std_rgb[...], dtype=np.float32).reshape(1, 1, 1, 3), 1e-4)
    return tf.constant(mean_arr, dtype=tf.float32), tf.constant(std_arr, dtype=tf.float32)


def _tf_rmsnorm_consts(rms_mod) -> tuple[tf.Tensor, float]:
    return tf.constant(np.asarray(rms_mod.scale[...], dtype=np.float32)), float(rms_mod.eps)


def _tf_apply_rmsnorm(x, sc_eps):
    sc, eps = sc_eps
    ms = tf.reduce_mean(tf.square(x), axis=-1, keepdims=True)
    return x * tf.math.rsqrt(ms + eps) * sc


def _tf_apply_layernorm(x, sc_bias_eps):
    sc, b, eps = sc_bias_eps
    mean = tf.reduce_mean(x, axis=-1, keepdims=True)
    diff = x - mean
    var = tf.reduce_mean(tf.square(diff), axis=-1, keepdims=True)
    return diff * tf.math.rsqrt(var + eps) * sc + b


def _tf_conv_stem(x, sb_consts, stride=2):
    w_c, w_dw = sb_consts
    h = tf.nn.gelu(_tf_conv(x, w_c, stride=stride, pad="SAME"), approximate=True)
    return h + tf.nn.gelu(_tf_conv(h, w_dw, stride=1, pad="SAME", is_dw=True), approximate=True)


# ---------------------------------------------------------------------------
# Pure-TF Model Lowerers (100% TFLITE_BUILTINS)
# ---------------------------------------------------------------------------
def build_tf_inference_fn(model: nnx.Module, loop_steps: int = 4, loop_return_all: bool = False):
    fold_model_batchnorms_in_place(model)
    mean_c, std_c = _extract_zscore_consts(model)

    if isinstance(model, FCN_GRAINet):
        c1 = _conv_consts(model.conv1)
        stages = []
        for cb, ib in [
            (model.stage2_conv, model.stage2_id),
            (model.stage3_conv, model.stage3_id),
            (model.stage4_conv, model.stage4_id),
        ]:
            stages.append((
                (_conv_consts(cb.conv2a), _conv_consts(cb.conv2b), _conv_consts(cb.conv2c), _conv_consts(cb.conv_shortcut)),
                (_conv_consts(ib.conv2a), _conv_consts(ib.conv2b), _conv_consts(ib.conv2c)),
            ))
        cout = _conv_consts(model.conv_out)
        cdm = _conv_consts(model.conv_dm)

        def f(x):
            h = tf.nn.relu(_tf_conv(_tf_zscore(x, mean_c, std_c), c1, stride=1, pad="SAME"))
            for (c2a, c2b, c2c, csc), (i2a, i2b, i2c) in stages:
                m = tf.nn.relu(_tf_conv(h, c2a, stride=2, pad="SAME"))
                m = tf.nn.relu(_tf_conv(m, c2b, stride=1, pad="SAME"))
                m = _tf_conv(m, c2c, stride=1, pad="VALID")
                sc = _tf_conv(h, csc, stride=2, pad="VALID")
                h = tf.nn.relu(m + sc)
                m2 = tf.nn.relu(_tf_conv(h, i2a, stride=1, pad="SAME"))
                m2 = tf.nn.relu(_tf_conv(m2, i2b, stride=1, pad="SAME"))
                m2 = _tf_conv(m2, i2c, stride=1, pad="VALID")
                h = tf.nn.relu(h + m2)
            pdf = _tf_sieve_softmax(tf.reduce_mean(_tf_conv(h, cout, pad="SAME"), axis=[1, 2]))
            dm = _tf_softplus(tf.reduce_mean(_tf_conv(h, cdm, pad="SAME"), axis=[1, 2]))
            return pdf, dm

        return f

    if isinstance(model, ConvNeXt_Nano_Grain):
        stem = _conv_consts(model.stem_conv)
        ds1, ds2, ds3 = _conv_consts(model.ds1_conv), _conv_consts(model.ds2_conv), _conv_consts(model.ds3_conv)
        blks = [
            (_conv_consts(b.dwconv, is_dw=True), _conv_consts(b.pwconv1), _conv_consts(b.pwconv2))
            for b in [model.b1, model.b2a, model.b2b, model.b3a, model.b3b, model.b4]
        ]
        hc, dmc = _conv_consts(model.head_conv), _conv_consts(model.dm_conv)

        def _cn(x, bc):
            dw, pw1, pw2 = bc
            h = _tf_conv(x, dw, pad="SAME", is_dw=True)
            h = tf.nn.gelu(_tf_conv(h, pw1, pad="VALID"), approximate=True)
            return x + _tf_conv(h, pw2, pad="VALID")

        def f(x):
            h = tf.nn.gelu(_tf_conv(_tf_zscore(x, mean_c, std_c), stem, stride=2, pad="SAME"), approximate=True)
            h = _cn(h, blks[0])
            h = _cn(_cn(_tf_conv(h, ds1, stride=2, pad="SAME"), blks[1]), blks[2])
            h = _cn(_cn(_tf_conv(h, ds2, stride=2, pad="SAME"), blks[3]), blks[4])
            h = _cn(_tf_conv(h, ds3, stride=2, pad="SAME"), blks[5])
            pdf = _tf_sieve_softmax(tf.reduce_mean(_tf_conv(h, hc, pad="VALID"), axis=[1, 2]))
            dm = _tf_softplus(tf.reduce_mean(_tf_conv(h, dmc, pad="VALID"), axis=[1, 2]))
            return pdf, dm

        return f

    if isinstance(model, MobileNetV3_ASPP_Grain):
        stem = _conv_consts(model.stem)
        irses = [
            (b.use_res, s, _conv_consts(b.expand), _conv_consts(b.dw, is_dw=True), _conv_consts(b.se_fc1), _conv_consts(b.se_fc2), _conv_consts(b.project))
            for b, s in [(model.b1, 2), (model.b2, 1), (model.b3, 2), (model.b4, 1), (model.b5, 2), (model.b6, 1)]
        ]
        r1, r2, r4, r8 = _conv_consts(model.aspp_r1), _conv_consts(model.aspp_r2), _conv_consts(model.aspp_r4), _conv_consts(model.aspp_r8)
        fuse_c = _conv_consts(model.fuse_conv)
        head_c, dmc = _conv_consts(model.head), _conv_consts(model.dm_head)

        def _irse(x, cfg):
            use_res, st, exp_c, dw_c, se1, se2, proj_c = cfg
            h = tf.nn.relu6(_tf_conv(x, exp_c, pad="VALID"))
            h = tf.nn.relu6(_tf_conv(h, dw_c, stride=st, pad="SAME", is_dw=True))
            se = tf.reduce_mean(h, axis=[1, 2], keepdims=True)
            se = tf.nn.sigmoid(_tf_conv(tf.nn.relu(_tf_conv(se, se1, pad="VALID")), se2, pad="VALID"))
            h = _tf_conv(h * se, proj_c, pad="VALID")
            return (x + h) if use_res else h

        def f(x):
            h = tf.nn.relu6(_tf_conv(_tf_zscore(x, mean_c, std_c), stem, stride=2, pad="SAME"))
            for cfg in irses:
                h = _irse(h, cfg)
            pyr = tf.nn.relu6(tf.concat([
                _tf_conv(h, r1, dil=1, pad="SAME"),
                _tf_conv(h, r2, dil=2, pad="SAME"),
                _tf_conv(h, r4, dil=4, pad="SAME"),
                _tf_conv(h, r8, dil=8, pad="SAME"),
            ], axis=-1))
            pyr = tf.nn.relu6(_tf_conv(pyr, fuse_c, pad="VALID"))
            pdf = _tf_sieve_softmax(tf.reduce_mean(_tf_conv(pyr, head_c, pad="VALID"), axis=[1, 2]))
            dm = _tf_softplus(tf.reduce_mean(_tf_conv(pyr, dmc, pad="VALID"), axis=[1, 2]))
            return pdf, dm

        return f

    if isinstance(model, MeshGraphormer_Grain):
        stems = [(_conv_consts(sb.conv), _conv_consts(sb.dw, is_dw=True)) for sb in [model.s1, model.s2, model.s3, model.s4]]
        def _mp_consts(mp):
            return (
                _conv_consts(mp.hop1_dw, is_dw=True),
                _conv_consts(mp.hop2_dw, is_dw=True),
                _conv_consts(mp.hop4_dw, is_dw=True),
                _conv_consts(mp.edge_proj),
                _conv_consts(mp.edge_mlp),
            )
        s3_mp = _mp_consts(model.s3_mpnn)
        gts = [
            (
                gtb.dim, gtb.num_heads, gtb.head_dim,
                _mp_consts(gtb.mpnn),
                _conv_consts(gtb.q_proj), _conv_consts(gtb.k_proj), _conv_consts(gtb.v_proj),
                _conv_consts(gtb.coord_q), _conv_consts(gtb.coord_k),
                _conv_consts(gtb.out_proj), _conv_consts(gtb.ffn1), _conv_consts(gtb.ffn2),
            )
            for gtb in [model.gt1, model.gt2]
        ]
        coords_tf = tf.constant(np.asarray(MESH_COORDS_125X050).reshape(1, MESH_H, MESH_W, 2), dtype=tf.float32)
        fine_c, coarse_c = _conv_consts(model.fine_head), _conv_consts(model.coarse_head)
        cls_c, dm_c = _conv_consts(model.classifier), _conv_consts(model.dm_head)

        def _mp(x, mc):
            h1, h2, h4, ep, em = mc
            edges = tf.nn.gelu(_tf_conv(tf.concat([
                _tf_conv(x, h1, dil=1, pad="SAME", is_dw=True) - x,
                _tf_conv(x, h2, dil=2, pad="SAME", is_dw=True) - x,
                _tf_conv(x, h4, dil=4, pad="SAME", is_dw=True) - x,
            ], axis=-1), ep, pad="VALID"), approximate=True)
            msg = tf.nn.gelu(_tf_conv(tf.concat([x, edges], axis=-1), em, pad="VALID"), approximate=True)
            return x + msg

        def _gt(x, gc):
            cc, heads, hdim, mpc, qp, kp, vp, cq, ck, op, f1, f2 = gc
            n_nodes = MESH_H * MESH_W
            h_loc = _mp(x, mpc)
            q = _tf_conv(x, qp, pad="VALID") + _tf_conv(coords_tf, cq, pad="VALID")
            k = _tf_conv(x, kp, pad="VALID") + _tf_conv(coords_tf, ck, pad="VALID")
            v = _tf_conv(x, vp, pad="VALID")
            q = tf.transpose(tf.reshape(q, [1, n_nodes, heads, hdim]), [0, 2, 1, 3])
            k = tf.transpose(tf.reshape(k, [1, n_nodes, heads, hdim]), [0, 2, 1, 3])
            v = tf.transpose(tf.reshape(v, [1, n_nodes, heads, hdim]), [0, 2, 1, 3])
            attn = tf.nn.softmax(tf.matmul(q * float(1.0 / np.sqrt(float(hdim))), k, transpose_b=True), axis=-1)
            out = tf.reshape(tf.transpose(tf.matmul(attn, v), [0, 2, 1, 3]), [1, MESH_H, MESH_W, cc])
            h = h_loc + _tf_conv(out, op, pad="VALID")
            f = tf.nn.gelu(_tf_conv(h, f1, pad="VALID"), approximate=True)
            return h + _tf_conv(f, f2, pad="VALID")

        def f(x):
            h = _tf_conv_stem(_tf_conv_stem(_tf_zscore(x, mean_c, std_c), stems[0]), stems[1])
            h_fine = _mp(_tf_conv_stem(h, stems[2]), s3_mp)
            h_mesh = _gt(_gt(_tf_conv_stem(h_fine, stems[3]), gts[0]), gts[1])
            ff = tf.nn.gelu(_tf_conv(h_fine, fine_c, pad="VALID"), approximate=True)
            fc = tf.nn.gelu(_tf_conv(h_mesh, coarse_c, pad="VALID"), approximate=True)
            ge = tf.concat([tf.reduce_mean(ff, axis=[1, 2], keepdims=True), tf.reduce_mean(fc, axis=[1, 2], keepdims=True)], axis=-1)
            pdf = _tf_sieve_softmax(tf.reduce_mean(_tf_conv(ge, cls_c, pad="VALID"), axis=[1, 2]))
            dm = _tf_softplus(tf.reduce_mean(_tf_conv(ge, dm_c, pad="VALID"), axis=[1, 2]))
            return pdf, dm

        return f

    if isinstance(model, GraphGPS_ViG_Grain):
        stems = [(_conv_consts(sb.conv), _conv_consts(sb.dw, is_dw=True)) for sb in [model.s1, model.s2, model.s3, model.s4]]
        vigs = [
            (
                blk.dim, blk.num_heads, blk.head_dim,
                _conv_consts(blk.dw_r1, is_dw=True), _conv_consts(blk.dw_r3, is_dw=True), _conv_consts(blk.dw_r6, is_dw=True),
                _conv_consts(blk.mr_proj), _conv_consts(blk.q_proj), _conv_consts(blk.k_proj), _conv_consts(blk.v_proj), _conv_consts(blk.out_proj),
            )
            for blk in [model.vig1, model.vig2]
        ]
        hc, cls_c, dm_c = _conv_consts(model.head_conv), _conv_consts(model.classifier), _conv_consts(model.dm_head)

        def _vig(x, vc):
            cc, heads, hdim, d1c, d3c, d6c, mrp, qp, kp, vp, op = vc
            n_nodes = MESH_H * MESH_W
            d1 = _tf_conv(x, d1c, dil=1, pad="SAME", is_dw=True) - x
            d3 = _tf_conv(x, d3c, dil=3, pad="SAME", is_dw=True) - x
            d6 = _tf_conv(x, d6c, dil=6, pad="SAME", is_dw=True) - x
            h_mr = x + tf.nn.gelu(_tf_conv(tf.concat([x, tf.maximum(tf.maximum(d1, d3), d6)], axis=-1), mrp, pad="VALID"), approximate=True)
            q = tf.transpose(tf.reshape(_tf_conv(h_mr, qp, pad="VALID"), [1, n_nodes, heads, hdim]), [0, 2, 1, 3])
            k = tf.transpose(tf.reshape(_tf_conv(h_mr, kp, pad="VALID"), [1, n_nodes, heads, hdim]), [0, 2, 1, 3])
            v = tf.transpose(tf.reshape(_tf_conv(h_mr, vp, pad="VALID"), [1, n_nodes, heads, hdim]), [0, 2, 1, 3])
            attn = tf.nn.softmax(tf.matmul(q * float(1.0 / np.sqrt(float(hdim))), k, transpose_b=True), axis=-1)
            out = tf.reshape(tf.transpose(tf.matmul(attn, v), [0, 2, 1, 3]), [1, MESH_H, MESH_W, cc])
            return h_mr + tf.nn.gelu(_tf_conv(out, op, pad="VALID"), approximate=True)

        def f(x):
            h = _tf_zscore(x, mean_c, std_c)
            for sc in stems:
                h = _tf_conv_stem(h, sc)
            h = _vig(_vig(h, vigs[0]), vigs[1])
            h = tf.nn.gelu(_tf_conv(h, hc, pad="VALID"), approximate=True)
            pdf = _tf_sieve_softmax(tf.reduce_mean(_tf_conv(h, cls_c, pad="VALID"), axis=[1, 2]))
            dm = _tf_softplus(tf.reduce_mean(_tf_conv(h, dm_c, pad="VALID"), axis=[1, 2]))
            return pdf, dm

        return f

    if isinstance(model, ViTTiny_STRING2D_Cayley):
        patch_c = _conv_consts(model.patch_conv)
        pos_const = tf.constant(np.asarray(model.pos_encoding.precompute_encoding(), dtype=np.float32)[None, :, :])
        blocks_c = []
        for blk in model.blocks:
            ln1 = (tf.constant(np.asarray(blk.norm1.scale[...], dtype=np.float32)), tf.constant(np.asarray(blk.norm1.bias[...], dtype=np.float32)), float(blk.norm1.epsilon))
            ln2 = (tf.constant(np.asarray(blk.norm2.scale[...], dtype=np.float32)), tf.constant(np.asarray(blk.norm2.bias[...], dtype=np.float32)), float(blk.norm2.epsilon))
            blocks_c.append((blk.embed_dim, blk.num_heads, blk.head_dim, ln1, _linear_consts(blk.qkv), _linear_consts(blk.proj), ln2, _linear_consts(blk.mlp1), _linear_consts(blk.mlp2)))
        fnorm = (tf.constant(np.asarray(model.final_norm.scale[...], dtype=np.float32)), tf.constant(np.asarray(model.final_norm.bias[...], dtype=np.float32)), float(model.final_norm.epsilon))
        pdf_l = _linear_consts(model.pdf_head)
        dm_l = _linear_consts(model.dm_head)
        seq_len = model.h_patches * model.w_patches

        def _lin(x, wb):
            return tf.matmul(x, wb[0]) + wb[1]

        def f(x):
            h = _tf_zscore(x, mean_c, std_c)
            h = tf.image.resize(h, [560, 224], method="bilinear")
            h = h[:, 168:392, 0:224, :]
            h = tf.reshape(tf.nn.conv2d(h, patch_c[0], strides=[1, model.patch_size, model.patch_size, 1], padding="VALID") + patch_c[1], [1, seq_len, model.embed_dim])
            h = h + pos_const
            for dim, heads, hdim, ln1, qkv_w, proj_w, ln2, m1_w, m2_w in blocks_c:
                hn = _tf_apply_layernorm(h, ln1)
                qkv = tf.reshape(_lin(hn, qkv_w), [1, seq_len, 3, heads, hdim])
                q = tf.transpose(qkv[:, :, 0], [0, 2, 1, 3])
                k = tf.transpose(qkv[:, :, 1], [0, 2, 1, 3])
                v = tf.transpose(qkv[:, :, 2], [0, 2, 1, 3])
                attn = tf.nn.softmax(tf.matmul(q * float(1.0 / np.sqrt(float(hdim))), k, transpose_b=True), axis=-1)
                out = tf.reshape(tf.transpose(tf.matmul(attn, v), [0, 2, 1, 3]), [1, seq_len, dim])
                h = h + _lin(out, proj_w)
                h = h + _lin(tf.nn.gelu(_lin(_tf_apply_layernorm(h, ln2), m1_w), approximate=True), m2_w)
            h = tf.reduce_mean(_tf_apply_layernorm(h, fnorm), axis=1)
            return _tf_sieve_softmax(_lin(h, pdf_l)), _tf_softplus(_lin(h, dm_l))

        return f

    if isinstance(model, LoopGrainViT):
        prelude_fn, step_fn, coda_fn = build_loopvit_split_tf_fns(model)
        step_oh_consts = [
            tf.constant(np.eye(model.max_steps, dtype=np.float32)[t : t + 1], dtype=tf.float32)
            for t in range(loop_steps)
        ]

        def f(x):
            e_prelude, fine_pool = prelude_fn(x)
            h = e_prelude
            pdfs, dms = [], []
            for t in range(loop_steps):
                h = step_fn(h, e_prelude, step_oh_consts[t])
                if loop_return_all or t == loop_steps - 1:
                    p_t, dm_t = coda_fn(h, fine_pool)
                    pdfs.append(p_t)
                    dms.append(dm_t)
            if loop_return_all:
                return pdfs[-1], dms[-1], tf.stack(pdfs, axis=1), tf.stack(dms, axis=1)
            return pdfs[-1], dms[-1]

        return f

    raise ValueError(f"Unsupported model class: {type(model)}")


def build_loopvit_split_tf_fns(model: LoopGrainViT):
    """Build (prelude_fn, step_fn, coda_fn) sharing one tf.constant set for LoopGrainViT."""
    fold_model_batchnorms_in_place(model)
    mean_c, std_c = _extract_zscore_consts(model)
    stems = [(_conv_consts(sb.conv), _conv_consts(sb.dw, is_dw=True)) for sb in [model.s1, model.s2, model.s3, model.s4]]
    fine_c = _conv_consts(model.fine_head)
    coord_c = _conv_consts(model.coord_proj)
    coords_tf = tf.constant(np.asarray(MESH_COORDS_125X050).reshape(1, MESH_H, MESH_W, 2), dtype=tf.float32)

    # Extract core constants ONCE so static-unrolled TFLite deduplicates FlatBuffer buffers!
    core = model.core
    core_consts = {
        "dim": core.dim,
        "heads": core.num_heads,
        "hdim": core.head_dim,
        "max_steps": core.max_steps,
        "step_proj": _conv_consts(core.step_proj),
        "gate_in": _conv_consts(core.gate_in_conv),
        "norm_in": _tf_rmsnorm_consts(core.norm_in),
        "dw_r1": _conv_consts(core.dw_r1, is_dw=True),
        "dw_r2": _conv_consts(core.dw_r2, is_dw=True),
        "dw_r4": _conv_consts(core.dw_r4, is_dw=True),
        "local_proj": _conv_consts(core.local_proj),
        "q_proj": _conv_consts(core.q_proj),
        "k_proj": _conv_consts(core.k_proj),
        "v_proj": _conv_consts(core.v_proj),
        "out_proj": _conv_consts(core.out_proj),
        "norm_ffn": _tf_rmsnorm_consts(core.norm_ffn),
        "ffn1": _conv_consts(core.ffn1),
        "ffn2": _conv_consts(core.ffn2),
        "mem_gate": _conv_consts(core.mem_gate_conv),
    }

    coda_norm_c = _tf_rmsnorm_consts(model.coda_norm)
    coda_c = _conv_consts(model.coda_conv)
    fuse_c = _conv_consts(model.fuse_conv)
    pdf_c = _conv_consts(model.pdf_head)
    dm_c = _conv_consts(model.dm_head)

    def prelude_fn(x):
        h = _tf_conv_stem(_tf_conv_stem(_tf_zscore(x, mean_c, std_c), stems[0]), stems[1])
        h_fine = _tf_conv_stem(h, stems[2])
        h_mesh = _tf_conv_stem(h_fine, stems[3])
        f_fine = tf.nn.gelu(_tf_conv(h_fine, fine_c, pad="VALID"), approximate=True)
        fine_pool = tf.reduce_mean(f_fine, axis=[1, 2], keepdims=True)
        e_prelude = h_mesh + _tf_conv(coords_tf, coord_c, pad="VALID")
        return e_prelude, fine_pool

    def step_fn(h_prev, e_prelude, step_onehot):
        cc = core_consts["dim"]
        heads = core_consts["heads"]
        hdim = core_consts["hdim"]
        n_nodes = MESH_H * MESH_W

        step_4d = tf.reshape(step_onehot, [1, 1, 1, core_consts["max_steps"]])
        step_emb = _tf_conv(step_4d, core_consts["step_proj"], pad="VALID")
        gate_in = tf.nn.sigmoid(_tf_conv(tf.concat([h_prev, e_prelude], axis=-1), core_consts["gate_in"], pad="VALID"))
        u = _tf_apply_rmsnorm(h_prev + gate_in * e_prelude + step_emb, core_consts["norm_in"])

        d1 = _tf_conv(u, core_consts["dw_r1"], dil=1, pad="SAME", is_dw=True) - u
        d2 = _tf_conv(u, core_consts["dw_r2"], dil=2, pad="SAME", is_dw=True) - u
        d4 = _tf_conv(u, core_consts["dw_r4"], dil=4, pad="SAME", is_dw=True) - u
        h_local = tf.nn.gelu(_tf_conv(tf.concat([d1, d2, d4], axis=-1), core_consts["local_proj"], pad="VALID"), approximate=True)

        q = tf.transpose(tf.reshape(_tf_conv(u, core_consts["q_proj"], pad="VALID"), [1, n_nodes, heads, hdim]), [0, 2, 1, 3])
        k = tf.transpose(tf.reshape(_tf_conv(u, core_consts["k_proj"], pad="VALID"), [1, n_nodes, heads, hdim]), [0, 2, 1, 3])
        v = tf.transpose(tf.reshape(_tf_conv(u, core_consts["v_proj"], pad="VALID"), [1, n_nodes, heads, hdim]), [0, 2, 1, 3])
        attn = tf.nn.softmax(tf.matmul(q * float(1.0 / np.sqrt(float(hdim))), k, transpose_b=True), axis=-1)
        attn_out = tf.reshape(tf.transpose(tf.matmul(attn, v), [0, 2, 1, 3]), [1, MESH_H, MESH_W, cc])
        h_global = _tf_conv(attn_out, core_consts["out_proj"], pad="VALID")

        z = u + h_local + h_global
        ffn = _tf_conv(tf.nn.gelu(_tf_conv(_tf_apply_rmsnorm(z, core_consts["norm_ffn"]), core_consts["ffn1"], pad="VALID"), approximate=True), core_consts["ffn2"], pad="VALID")
        mem_gate = tf.nn.sigmoid(_tf_conv(tf.concat([h_prev, z], axis=-1), core_consts["mem_gate"], pad="VALID"))
        return h_prev + mem_gate * (z + ffn - h_prev)

    def coda_fn(h_curr, fine_pool):
        c = tf.nn.gelu(_tf_conv(_tf_apply_rmsnorm(h_curr, coda_norm_c), coda_c, pad="VALID"), approximate=True)
        coarse_pool = tf.reduce_mean(c, axis=[1, 2], keepdims=True)
        fused = tf.nn.gelu(_tf_conv(tf.concat([fine_pool, coarse_pool], axis=-1), fuse_c, pad="VALID"), approximate=True)
        pdf = _tf_sieve_softmax(tf.reduce_mean(_tf_conv(fused, pdf_c, pad="VALID"), axis=[1, 2]))
        dm = _tf_softplus(tf.reduce_mean(_tf_conv(fused, dm_c, pad="VALID"), axis=[1, 2]))
        return pdf, dm

    return prelude_fn, step_fn, coda_fn


# ---------------------------------------------------------------------------
# TFLite Conversion, Op Audit & Numerical Parity Verification
# ---------------------------------------------------------------------------
def _convert_concrete_to_tiers(
    concrete_fn,
    tf_mod: tf.Module,
    out_dir: Path,
    stem: str,
    calib_images: np.ndarray | None = None,
    tiers: tuple[str, ...] = ("fp32", "fp16", "dynamic_int8", "full_int8"),
) -> dict[str, Path]:
    paths: dict[str, Path] = {}
    for tier in tiers:
        if tier == "full_int8" and calib_images is None:
            continue
        conv = tf.lite.TFLiteConverter.from_concrete_functions([concrete_fn], tf_mod)
        if tier == "fp16":
            conv.optimizations = [tf.lite.Optimize.DEFAULT]
            conv.target_spec.supported_types = [tf.float16]
        elif tier == "dynamic_int8":
            conv.optimizations = [tf.lite.Optimize.DEFAULT]
        elif tier == "full_int8":
            def rep_ds():
                for i in range(len(calib_images)):
                    yield [calib_images[i : i + 1]]
            conv.optimizations = [tf.lite.Optimize.DEFAULT]
            conv.representative_dataset = rep_ds
            conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8, tf.lite.OpsSet.TFLITE_BUILTINS]

        tfl_bytes = conv.convert()
        out_path = out_dir / f"{stem}_{tier}.tflite"
        out_path.write_bytes(tfl_bytes)
        paths[tier] = out_path
    return paths


def inspect_tflite_ops_and_io(tflite_path: Path) -> dict:
    interp = tf.lite.Interpreter(model_path=str(tflite_path), num_threads=2)
    interp.allocate_tensors()
    ops = []
    if hasattr(interp, "_get_ops_details"):
        ops = sorted({d.get("op_name", "UNKNOWN") for d in interp._get_ops_details()})
    custom_ops = [op for op in ops if op.startswith("Flex") or "Xla" in op or "CUSTOM" in op]
    return {
        "file": tflite_path.name,
        "bytes": tflite_path.stat().st_size,
        "mb": round(tflite_path.stat().st_size / 1e6, 3),
        "inputs": [{"index": int(d["index"]), "name": str(d["name"]), "shape": [int(x) for x in d["shape"]], "dtype": str(d["dtype"])} for d in interp.get_input_details()],
        "outputs": [{"index": int(d["index"]), "name": str(d["name"]), "shape": [int(x) for x in d["shape"]], "dtype": str(d["dtype"])} for d in interp.get_output_details()],
        "unique_ops": ops,
        "custom_ops": custom_ops,
    }


def _match_pdf_dm_outputs(raw_outputs: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    pdf, dm = None, None
    for arr in raw_outputs:
        if arr.ndim == 2 and arr.shape[-1] == 21:
            pdf = arr[0]
        elif arr.ndim == 2 and arr.shape[-1] == 1:
            dm = arr[0]
    if pdf is None or dm is None:
        raise RuntimeError(f"Unexpected output shapes: {[a.shape for a in raw_outputs]}")
    return pdf, dm


def verify_model_litert_parity(
    tflite_path: Path,
    jax_preds_pdf: np.ndarray,
    jax_preds_dm: np.ndarray,
    x_test: np.ndarray,
    gt_pdfs: np.ndarray,
    gt_dms: np.ndarray,
    num_threads: int = 4,
) -> dict:
    interp = tf.lite.Interpreter(model_path=str(tflite_path), num_threads=num_threads)
    interp.allocate_tensors()
    in_det = interp.get_input_details()[0]
    out_dets = interp.get_output_details()

    tfl_pdfs, tfl_dms, lat_ms = [], [], []
    for i in range(len(x_test)):
        t0 = time.perf_counter()
        interp.set_tensor(in_det["index"], x_test[i : i + 1])
        interp.invoke()
        raw_outs = [interp.get_tensor(od["index"]).copy() for od in out_dets]
        lat_ms.append((time.perf_counter() - t0) * 1000.0)
        p, dm = _match_pdf_dm_outputs(raw_outs)
        tfl_pdfs.append(p)
        tfl_dms.append(dm)

    tfl_pdfs = np.stack(tfl_pdfs)
    tfl_dms = np.stack(tfl_dms)
    metrics = evaluate_predictions(gt_pdfs, gt_dms, tfl_pdfs, tfl_dms)
    metrics["max_pdf_diff_vs_jax"] = float(np.max(np.abs(jax_preds_pdf - tfl_pdfs)))
    metrics["max_dm_diff_vs_jax"] = float(np.max(np.abs(jax_preds_dm.reshape(-1) - tfl_dms.reshape(-1))))
    metrics["mean_latency_ms"] = float(np.mean(lat_ms[1:])) if len(lat_ms) > 1 else float(lat_ms[0])
    return metrics


def export_all_tiers_for_model(
    model_key: str,
    model: nnx.Module,
    x_test: np.ndarray,
    gt_pdfs: np.ndarray,
    gt_dms: np.ndarray,
    calib_images: np.ndarray,
    out_dir: Path,
    tiers: tuple[str, ...] = ("fp32", "fp16", "dynamic_int8", "full_int8"),
    stem_override: str | None = None,
) -> dict:
    """Fold BN, verify JAX fold parity, convert to TFLite tiers, and verify parity."""
    with jax.default_matmul_precision("highest"):
        pre_pdf, pre_dm = [], []
        for i in range(len(x_test)):
            p, d = model(jnp.asarray(x_test[i : i + 1]), train=False, **({"num_steps": 4} if isinstance(model, LoopGrainViT) else {}))
            pre_pdf.append(np.asarray(p)[0])
            pre_dm.append(np.asarray(d)[0])
        pre_pdf = np.stack(pre_pdf)
        pre_dm = np.stack(pre_dm)

        fold_model_batchnorms_in_place(model)

        post_pdf, post_dm = [], []
        for i in range(len(x_test)):
            p, d = model(jnp.asarray(x_test[i : i + 1]), train=False, **({"num_steps": 4} if isinstance(model, LoopGrainViT) else {}))
            post_pdf.append(np.asarray(p)[0])
            post_dm.append(np.asarray(d)[0])
        post_pdf = np.stack(post_pdf)
        post_dm = np.stack(post_dm)

    fold_pdf_diff = float(np.max(np.abs(pre_pdf - post_pdf)))
    fold_dm_diff = float(np.max(np.abs(pre_dm - post_dm)))
    assert fold_pdf_diff < 1e-3, f"{model_key} BN fold PDF drift {fold_pdf_diff}"
    assert fold_dm_diff < 1e-2, f"{model_key} BN fold dm drift {fold_dm_diff}"

    stem = stem_override or (f"grainet_{model_key}" if not isinstance(model, LoopGrainViT) else "grainet_loopvit_static_t4")
    is_loop = isinstance(model, LoopGrainViT)
    tf_fn = build_tf_inference_fn(model, loop_steps=4, loop_return_all=is_loop)
    tf_mod = tf.Module()
    tf_mod.f = tf.function(
        tf_fn,
        input_signature=[tf.TensorSpec((1, 500, 200, 3), tf.float32, name="image")],
        autograph=False,
    )
    concrete = tf_mod.f.get_concrete_function()
    tier_paths = _convert_concrete_to_tiers(concrete, tf_mod, out_dir, stem, calib_images=calib_images, tiers=tiers)

    report = {
        "fold_max_pdf_diff": fold_pdf_diff,
        "fold_max_dm_diff": fold_dm_diff,
        "tiers": {},
    }
    for tier, path in tier_paths.items():
        op_info = inspect_tflite_ops_and_io(path)
        assert not op_info["custom_ops"], f"{path.name} emitted custom/flex ops: {op_info['custom_ops']}"
        parity = verify_model_litert_parity(path, post_pdf, post_dm, x_test, gt_pdfs, gt_dms)
        report["tiers"][tier] = {**op_info, "metrics": parity}

    # For LoopGrainViT-Static, also verify FlatBuffer weight deduplication vs T=1 and export 3-stage split!
    if is_loop and stem_override is None:
        tf_fn_t1 = build_tf_inference_fn(model, loop_steps=1, loop_return_all=False)
        mod_t1 = tf.Module()
        mod_t1.f = tf.function(tf_fn_t1, input_signature=[tf.TensorSpec((1, 500, 200, 3), tf.float32, name="image")], autograph=False)
        t1_paths = _convert_concrete_to_tiers(mod_t1.f.get_concrete_function(), mod_t1, out_dir, "grainet_loopvit_diag_t1", tiers=("dynamic_int8",))
        t1_size = t1_paths["dynamic_int8"].stat().st_size
        t4_size = tier_paths["dynamic_int8"].stat().st_size
        report["flatbuffer_dedup"] = {
            "t1_dynamic_int8_bytes": int(t1_size),
            "t4_dynamic_int8_bytes": int(t4_size),
            "overhead_mb": round((t4_size - t1_size) / 1e6, 4),
            "dedup_passed": (t4_size - t1_size) < 150_000,
        }
        assert report["flatbuffer_dedup"]["dedup_passed"], f"FlatBuffer weight dedup failed: T1={t1_size}, T4={t4_size}"

        # Export 3-stage Adaptive Split (prelude, step, coda)
        prelude_fn, step_fn, coda_fn = build_loopvit_split_tf_fns(model)
        mod_p, mod_s, mod_c = tf.Module(), tf.Module(), tf.Module()
        mod_p.f = tf.function(prelude_fn, input_signature=[tf.TensorSpec((1, 500, 200, 3), tf.float32, name="image")], autograph=False)
        mod_s.f = tf.function(
            step_fn,
            input_signature=[
                tf.TensorSpec((1, MESH_H, MESH_W, model.dim), tf.float32, name="h_prev"),
                tf.TensorSpec((1, MESH_H, MESH_W, model.dim), tf.float32, name="e_prelude"),
                tf.TensorSpec((1, model.max_steps), tf.float32, name="step_onehot"),
            ],
            autograph=False,
        )
        mod_c.f = tf.function(
            coda_fn,
            input_signature=[
                tf.TensorSpec((1, MESH_H, MESH_W, model.dim), tf.float32, name="h_curr"),
                tf.TensorSpec((1, 1, 1, 64), tf.float32, name="fine_pool"),
            ],
            autograph=False,
        )

        split_tiers = tuple(t for t in ("fp32", "fp16", "dynamic_int8") if t in tier_paths)
        p_paths = _convert_concrete_to_tiers(mod_p.f.get_concrete_function(), mod_p, out_dir, "grainet_loopvit_prelude", tiers=split_tiers)
        s_paths = _convert_concrete_to_tiers(mod_s.f.get_concrete_function(), mod_s, out_dir, "grainet_loopvit_step", tiers=split_tiers)
        c_paths = _convert_concrete_to_tiers(mod_c.f.get_concrete_function(), mod_c, out_dir, "grainet_loopvit_coda", tiers=split_tiers)

        split_report = {}
        for tier in split_tiers:
            for stage_p in (p_paths[tier], s_paths[tier], c_paths[tier]):
                oi = inspect_tflite_ops_and_io(stage_p)
                assert not oi["custom_ops"], f"{stage_p.name} emitted custom ops: {oi['custom_ops']}"
            max_diff_vs_static = _verify_split_vs_static_parity(
                p_paths[tier], s_paths[tier], c_paths[tier], tier_paths[tier], x_test, model.max_steps
            )
            if tier == "fp32":
                assert max_diff_vs_static < 1e-3, f"Split vs Static T=4 FP32 mismatch: {max_diff_vs_static}"
            split_report[tier] = {
                "prelude": inspect_tflite_ops_and_io(p_paths[tier]),
                "step": inspect_tflite_ops_and_io(s_paths[tier]),
                "coda": inspect_tflite_ops_and_io(c_paths[tier]),
                "max_pdf_diff_vs_static_t4": max_diff_vs_static,
            }
        report["adaptive_split"] = split_report

    return report


def _verify_split_vs_static_parity(
    prelude_path: Path,
    step_path: Path,
    coda_path: Path,
    static_t4_path: Path,
    x_test: np.ndarray,
    max_steps: int,
) -> float:
    ip = tf.lite.Interpreter(model_path=str(prelude_path), num_threads=2); ip.allocate_tensors()
    is_ = tf.lite.Interpreter(model_path=str(step_path), num_threads=2); is_.allocate_tensors()
    ic = tf.lite.Interpreter(model_path=str(coda_path), num_threads=2); ic.allocate_tensors()
    istat = tf.lite.Interpreter(model_path=str(static_t4_path), num_threads=2); istat.allocate_tensors()

    p_in, p_outs = ip.get_input_details()[0], ip.get_output_details()
    s_ins, s_out = is_.get_input_details(), is_.get_output_details()[0]
    c_ins, c_outs = ic.get_input_details(), ic.get_output_details()
    st_in, st_outs = istat.get_input_details()[0], istat.get_output_details()

    def _match_prelude_outs(outs):
        e_p, f_p = None, None
        for a in outs:
            if a.shape[-1] == 96:
                e_p = a
            elif a.shape[-1] == 64:
                f_p = a
        return e_p, f_p

    max_diff = 0.0
    for i in range(len(x_test)):
        xb = x_test[i : i + 1]
        ip.set_tensor(p_in["index"], xb); ip.invoke()
        e_p, f_p = _match_prelude_outs([ip.get_tensor(d["index"]).copy() for d in p_outs])
        h = e_p.copy()
        for t in range(4):
            oh = np.eye(max_steps, dtype=np.float32)[t : t + 1]
            for d in s_ins:
                if d["shape"][-1] == max_steps:
                    is_.set_tensor(d["index"], oh)
                elif "e_prelude" in d["name"]:
                    is_.set_tensor(d["index"], e_p)
                else:
                    is_.set_tensor(d["index"], h)
            is_.invoke()
            h = is_.get_tensor(s_out["index"]).copy()

        for d in c_ins:
            if d["shape"][-1] == 64:
                ic.set_tensor(d["index"], f_p)
            else:
                ic.set_tensor(d["index"], h)
        ic.invoke()
        p_split, _ = _match_pdf_dm_outputs([ic.get_tensor(d["index"]).copy() for d in c_outs])

        istat.set_tensor(st_in["index"], xb); istat.invoke()
        p_stat, _ = _match_pdf_dm_outputs([istat.get_tensor(d["index"]).copy() for d in st_outs])
        max_diff = max(max_diff, float(np.max(np.abs(p_split - p_stat))))
    return max_diff
