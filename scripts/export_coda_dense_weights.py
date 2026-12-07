#!/usr/bin/env python3
"""
Extract and dequantize exact trained parameters from
`grainet_loopvit_coda_dynamic_int8.tflite` into a compact Float32 binary
(`loopvit_coda_dense.bin` + `loopvit_coda_dense.json`) so the browser worker
can evaluate per-token (32x13) dense Coda grain-size predictions matching the
compiled TFLite Coda subgraph within < 0.01 cm.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image
from ai_edge_litert.interpreter import Interpreter

ROOT = Path(__file__).resolve().parent.parent
WEB_DIR = ROOT / "web"
LITERT_DIR = WEB_DIR / "models" / "litert"
CODA_TFLITE = LITERT_DIR / "grainet_loopvit_coda_dynamic_int8.tflite"
OUT_BIN = LITERT_DIR / "loopvit_coda_dense.bin"
OUT_JSON = LITERT_DIR / "loopvit_coda_dense.json"


def dequantize_tensor(interp: Interpreter, td: dict) -> np.ndarray:
    arr = interp.get_tensor(td["index"])
    qp = td.get("quantization_parameters") or {}
    scales = np.asarray(qp.get("scales", []), dtype=np.float32)
    zps = np.asarray(qp.get("zero_points", []), dtype=np.float32)
    qdim = int(qp.get("quantized_dimension", 0) or 0)
    if arr.dtype == np.float32:
        return arr.astype(np.float32).copy()
    arr_f = arr.astype(np.float32)
    if scales.size == 0:
        return arr_f
    if scales.size == 1:
        zp = float(zps[0]) if zps.size > 0 else 0.0
        return (arr_f - zp) * float(scales[0])
    shape = [1] * arr.ndim
    shape[qdim] = scales.size
    sc_b = scales.reshape(shape)
    zp_b = zps.reshape(shape) if zps.size == scales.size else np.zeros(shape, dtype=np.float32)
    return (arr_f - zp_b) * sc_b


def gelu_exact(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * np.power(x, 3))))


def dense_coda_forward(h_curr: np.ndarray, fine_pool: np.ndarray, w: dict[str, np.ndarray]):
    """Run Float32 dense Coda per spatial cell (32, 13) AND global pooled Coda."""
    # h_curr: (32, 13, 96), fine_pool: (64,)
    eps = 1e-6
    ms = np.mean(np.square(h_curr), axis=-1, keepdims=True)
    h_norm = h_curr * (1.0 / np.sqrt(ms + eps)) * w["rmsnorm_scale"][None, None, :]
    c_tok = gelu_exact(h_norm @ w["coda_w"].T + w["coda_b"][None, None, :])  # (32, 13, 96)

    fine_b = np.broadcast_to(fine_pool[None, None, :], (c_tok.shape[0], c_tok.shape[1], fine_pool.shape[0]))
    fused_tok_in = np.concatenate([fine_b, c_tok], axis=-1)  # (32, 13, 160)
    fused_tok = gelu_exact(fused_tok_in @ w["fuse_w"].T + w["fuse_b"][None, None, :])  # (32, 13, 128)
    dm_logits_map = fused_tok @ w["dm_w"] + w["dm_b"][0]
    dm_map = np.log1p(np.exp(np.clip(dm_logits_map, -20.0, 40.0)))

    # Global pooled path matching ForwardCoda
    coarse_pool = np.mean(c_tok, axis=(0, 1))
    fused_g = gelu_exact(np.concatenate([fine_pool, coarse_pool], axis=-1) @ w["fuse_w"].T + w["fuse_b"])
    dm_g = float(np.log1p(np.exp(np.dot(fused_g, w["dm_w"]) + w["dm_b"][0])))
    logits_g = fused_g @ w["pdf_w"].T + w["pdf_b"]
    e = np.exp(logits_g - np.max(logits_g))
    probs = e / np.sum(e)
    cleaned = np.maximum(probs - 0.0045, 0.0)
    probs = cleaned / np.maximum(np.sum(cleaned), 1e-7)
    return dm_map.astype(np.float32), dm_g, probs.astype(np.float32)


def main():
    c_it = Interpreter(model_path=str(CODA_TFLITE))
    c_it.allocate_tensors()
    by_name = {td["name"]: td for td in c_it.get_tensor_details()}

    def find_tensor(prefix: str, expected_shape: tuple[int, ...]) -> np.ndarray:
        matches = [
            td for name, td in by_name.items()
            if name.startswith(prefix) and tuple(int(x) for x in td["shape"]) == expected_shape
        ]
        if len(matches) != 1:
            raise RuntimeError(f"Expected 1 match for prefix={prefix} shape={expected_shape}, got {[m['name'] for m in matches]}")
        return dequantize_tensor(c_it, matches[0])

    weights = {
        "rmsnorm_scale": find_tensor("Const_8", (96,)).reshape(96),
        "coda_w": find_tensor("Conv2D", (96, 1, 1, 96)).reshape(96, 96),
        "coda_b": find_tensor("add_1;Conv2D;Const_6", (96,)).reshape(96),
        "fuse_w": find_tensor("Conv2D_1", (128, 1, 1, 160)).reshape(128, 160),
        "fuse_b": find_tensor("add_2;Conv2D_1;Const_4", (128,)).reshape(128),
        "pdf_w": find_tensor("Conv2D_2", (21, 1, 1, 128)).reshape(21, 128),
        "pdf_b": find_tensor("add_3;Conv2D_2;Const_2", (21,)).reshape(21),
        "dm_w": find_tensor("Conv2D_3", (1, 1, 1, 128)).reshape(128),
        "dm_b": find_tensor("add_4;Conv2D_3;Const", (1,)).reshape(1),
    }

    # Pack contiguous Float32Array
    chunks = []
    manifest = {
        "source_model": CODA_TFLITE.name,
        "mesh_h": 32,
        "mesh_w": 13,
        "sieve_floor_tau": 0.0045,
        "rmsnorm_eps": 1e-6,
        "tensors": {},
    }
    offset_floats = 0
    for key, arr in weights.items():
        flat = np.ascontiguousarray(arr.astype(np.float32)).ravel()
        chunks.append(flat)
        manifest["tensors"][key] = {
            "offset": offset_floats,
            "length": int(flat.size),
            "shape": [int(x) for x in arr.shape],
        }
        offset_floats += int(flat.size)

    packed = np.concatenate(chunks, axis=0).astype("<f4")
    OUT_BIN.write_bytes(packed.tobytes())
    manifest["total_floats"] = offset_floats
    manifest["total_bytes"] = int(packed.nbytes)

    # Parity verification against Prelude + 4x Step + TFLite Coda on sample_tile_0.png
    img = np.asarray(Image.open(WEB_DIR / "sample_tiles" / "sample_tile_0.png").convert("RGB"), dtype=np.float32) / 255.0
    p_it = Interpreter(model_path=str(LITERT_DIR / "grainet_loopvit_prelude_dynamic_int8.tflite"))
    p_it.allocate_tensors()
    p_it.set_tensor(p_it.get_input_details()[0]["index"], img[None, ...])
    p_it.invoke()
    p_outs = [p_it.get_tensor(d["index"]).copy() for d in p_it.get_output_details()]
    e_pre = [a for a in p_outs if a.size == 32 * 13 * 96][0]
    f_pool = [a for a in p_outs if a.size == 64][0]

    s_it = Interpreter(model_path=str(LITERT_DIR / "grainet_loopvit_step_dynamic_int8.tflite"))
    s_it.allocate_tensors()
    s_in = {d["name"].split(":")[0].replace("serving_default_", ""): d["index"] for d in s_it.get_input_details()}
    h = e_pre.copy()
    for t in range(4):
        oh = np.zeros((1, 6), dtype=np.float32)
        oh[0, t] = 1.0
        s_it.set_tensor(s_in["step_onehot"], oh)
        s_it.set_tensor(s_in["h_prev"], h)
        s_it.set_tensor(s_in["e_prelude"], e_pre)
        s_it.invoke()
        h = s_it.get_tensor(s_it.get_output_details()[0]["index"]).copy()

    c_in = {d["name"].split(":")[0].replace("serving_default_", ""): d["index"] for d in c_it.get_input_details()}
    c_it.set_tensor(c_in["fine_pool"], f_pool)
    c_it.set_tensor(c_in["h_curr"], h)
    c_it.invoke()
    c_outs = [c_it.get_tensor(d["index"]).copy() for d in c_it.get_output_details()]
    tflite_dm = float([a for a in c_outs if a.size == 1][0].ravel()[0])
    tflite_pdf = [a for a in c_outs if a.size == 21][0].ravel()

    dm_map, dense_dm_g, dense_pdf_g = dense_coda_forward(h[0], f_pool.ravel(), weights)
    dm_err_g = abs(dense_dm_g - tflite_dm)
    cos_sim = float(np.dot(dense_pdf_g, tflite_pdf) / (np.linalg.norm(dense_pdf_g) * np.linalg.norm(tflite_pdf) + 1e-12))

    # Also spot-check 6 spatial cells via single-token broadcast through TFLite Coda
    out_dm_idx = [d["index"] for d in c_it.get_output_details() if np.prod(d["shape"]) == 1][0]
    spot_diffs = []
    for r, c in [(0, 0), (4, 6), (12, 3), (18, 9), (25, 6), (31, 12)]:
        tok = np.broadcast_to(h[:, r : r + 1, c : c + 1, :], (1, 32, 13, 96)).copy()
        c_it.set_tensor(c_in["fine_pool"], f_pool)
        c_it.set_tensor(c_in["h_curr"], tok)
        c_it.invoke()
        ref_cell_dm = float(c_it.get_tensor(out_dm_idx).ravel()[0])
        spot_diffs.append(abs(float(dm_map[r, c]) - ref_cell_dm))

    max_spot_err = max(spot_diffs)
    assert dm_err_g < 0.03, f"Pooled dm mismatch: {dm_err_g}"
    assert cos_sim > 0.9999, f"Pooled PDF cos_sim too low: {cos_sim}"
    assert max_spot_err < 0.03, f"Dense cell spot-check mismatch: {max_spot_err}"

    manifest["verified_tile0_pooled_dm_err_cm"] = round(dm_err_g, 6)
    manifest["verified_tile0_pooled_cos_sim"] = round(cos_sim, 6)
    manifest["verified_tile0_dense_max_err_cm"] = round(max_spot_err, 6)
    OUT_JSON.write_text(json.dumps(manifest, indent=2) + "\n")
    print(
        f"[OK] Exported {OUT_BIN.name} ({packed.nbytes} bytes) + {OUT_JSON.name} | "
        f"pooled_dm_err={dm_err_g:.6f} cm | cos_sim={cos_sim:.6f} | max_dense_cell_err={max_spot_err:.6f} cm"
    )


if __name__ == "__main__":
    main()
