"""Data loading, 10-fold CV split, Fehr (1987) hydraulics, and evaluation metrics."""

from pathlib import Path
import numpy as np

EDGES_M = np.array(
    [
        0.00, 0.01, 0.02, 0.03, 0.04, 0.06, 0.08, 0.10, 0.12, 0.15,
        0.20, 0.25, 0.30, 0.35, 0.40, 0.50, 0.60, 0.80, 1.00, 1.20, 1.50, 2.00,
    ],
    dtype=np.float64,
)
EDGES_CM = EDGES_M * 100.0
BIN_CENTERS_M = 0.5 * (EDGES_M[:-1] + EDGES_M[1:])
BIN_CENTERS_CM = BIN_CENTERS_M * 100.0
EPS = 1e-7


def cdf2pdf(cdf: np.ndarray) -> np.ndarray:
    """Convert 22-point cumulative passing fraction to 21-bin PDF."""
    return np.diff(cdf).astype(np.float32)


def load_fold_split(
    npz_path: str | Path,
    test_fold_index: int = 0,
    seed: int = 21,
    num_folds: int = 10,
) -> dict:
    """Load canonical 10-fold random split matching langnico/GRAINet with train-only z-score stats."""
    data = np.load(str(npz_path), allow_pickle=True)
    n = data["images"].shape[0]
    rng_indices = np.arange(n)
    np.random.seed(seed)
    np.random.shuffle(rng_indices)
    folds = np.array_split(rng_indices, num_folds)
    test_indices = folds[test_fold_index]
    train_indices = np.concatenate([f for i, f in enumerate(folds) if i != test_fold_index])

    pdfs = np.stack([cdf2pdf(h) for h in data["histograms"]])  # (N, 21)
    x_train = data["images"][train_indices].astype(np.float32) / 255.0
    x_test = data["images"][test_indices].astype(np.float32) / 255.0

    # Strictly train-split channel statistics (zero test leakage)
    mean_rgb = x_train.mean(axis=(0, 1, 2)).astype(np.float32)
    std_rgb = np.maximum(x_train.std(axis=(0, 1, 2)), 1e-4).astype(np.float32)

    return {
        "X_train": x_train,
        "X_test": x_test,
        "X_test_uint8": data["images"][test_indices].astype(np.uint8),
        "Y_train": pdfs[train_indices],
        "Y_test": pdfs[test_indices],
        "CDF_test": data["histograms"][test_indices].astype(np.float32),
        "D_train": data["dm"][train_indices].astype(np.float32),
        "D_test": data["dm"][test_indices].astype(np.float32),
        "N_train": [str(x) for x in data["tile_names"][train_indices]],
        "N_test": [str(x) for x in data["tile_names"][test_indices]],
        "train_indices": train_indices,
        "test_indices": test_indices,
        "mean_rgb": mean_rgb,
        "std_rgb": std_rgb,
    }


def get_dm(delta_qi: np.ndarray, volume_weighted: bool = False) -> float:
    """Exact port of langnico/GRAINet helper.py::get_dm (Fehr 1987 mean diameter in cm)."""
    delta_qi = np.asarray(delta_qi, dtype=np.float64)
    if len(delta_qi) == 21:
        delta_qi = np.concatenate(([0.0], delta_qi))
    delta_qi = np.expand_dims(delta_qi, axis=1)

    d_grenz = EDGES_M.astype(np.float64)
    anz_intervall = len(d_grenz)
    dmi = np.zeros([anz_intervall, 1])
    for d in range(anz_intervall):
        dmi[d] = d_grenz[d] / 2 if d == 0 else (d_grenz[d] + d_grenz[d - 1]) / 2

    if not volume_weighted:
        delta_qi_dmi2 = delta_qi * np.power(dmi, 2)
        delta_pi = delta_qi_dmi2 / max(float(np.sum(delta_qi_dmi2)), 1e-12)
    else:
        delta_pi = delta_qi
    delta_pi = delta_pi.reshape(-1)

    pi = np.zeros([anz_intervall])
    for d in range(anz_intervall):
        pi[d] = 0 if d == 0 else pi[d - 1] + delta_pi[d]

    pi_c = np.zeros([anz_intervall, 1])
    for d in range(anz_intervall):
        pi_c[d] = 0 if d == 0 else 0.25 + 0.75 * pi[d]

    p_fu_1 = np.zeros([anz_intervall - 1, 1])
    diff_p = np.zeros([anz_intervall - 1, 1])
    diff_vg = 100.0
    rel_ind = 0

    for d in range(1, anz_intervall - 1):
        denom = float(d_grenz[d]) / max(float(np.power(pi_c[d, 0], 2)), 1e-12)
        p_fu_1[d, 0] = np.sqrt(float(d_grenz[d + 1]) / max(denom, 1e-12))
        diff_p[d, 0] = np.abs(pi_c[d, 0] - p_fu_1[d, 0])
        if 0 < pi_c[d, 0] < 0.99999999999999 and diff_p[d, 0] < diff_vg:
            rel_ind = d
            diff_vg = float(diff_p[d, 0])
    rel_ind = max(2, min(7, rel_ind))

    pi_fu = np.zeros([anz_intervall, 1])
    denom_rel = float(d_grenz[rel_ind - 1]) / max(float(np.power(pi_c[rel_ind - 1, 0], 2)), 1e-12)
    for d in range(anz_intervall):
        pi_fu[d, 0] = np.sqrt(float(d_grenz[d]) / max(denom_rel, 1e-12))

    pi_rel = np.zeros([anz_intervall, 1])
    pi_rel[0:rel_ind] = pi_fu[0:rel_ind]
    pi_rel[rel_ind:] = pi_c[rel_ind:]

    delta_pi_rel = np.zeros([anz_intervall, 1])
    for d in range(anz_intervall - 1):
        delta_pi_rel[d, 0] = pi_rel[d, 0] if d == 0 else pi_rel[d, 0] - pi_rel[d - 1, 0]

    return float(np.sum(np.multiply(delta_pi_rel, dmi)) * 100.0)


def get_dm_simple(pdf: np.ndarray) -> float:
    """Volume-weighted mean diameter in cm without Fuller lower-tail blend."""
    pdf = np.asarray(pdf, dtype=np.float64)
    if len(pdf) == 21:
        pdf = np.concatenate(([0.0], pdf))
    d_grenz = EDGES_M.astype(np.float64)
    dmi = np.array([d_grenz[d] / 2 if d == 0 else (d_grenz[d] + d_grenz[d - 1]) / 2 for d in range(len(d_grenz))])
    weighted = pdf * (dmi ** 2)
    delta_pi = weighted / max(float(weighted.sum()), 1e-12)
    return float(np.sum(delta_pi * dmi) * 100.0)


def compute_gradation_stats(pdf21: np.ndarray, dm_direct_cm: float | None = None) -> dict:
    """Compute 22-pt CDF, percentiles (D10..D90), Cu, Cc, sorting sigma_g, Manning n, and USCS."""
    pdf21 = np.asarray(pdf21, dtype=np.float64)
    pdf21 = np.clip(pdf21, 0.0, None)
    pdf21 = pdf21 / max(float(pdf21.sum()), 1e-12)
    cdf22 = np.concatenate(([0.0], np.cumsum(pdf21)))
    cdf22[-1] = 1.0

    def interp_d(p: float) -> float:
        idx = int(np.searchsorted(cdf22, p, side="right") - 1)
        idx = int(np.clip(idx, 0, len(EDGES_CM) - 2))
        c0, c1 = cdf22[idx], cdf22[idx + 1]
        e0, e1 = EDGES_CM[idx], EDGES_CM[idx + 1]
        if c1 - c0 < 1e-9:
            return float(e0)
        t = (p - c0) / (c1 - c0)
        if e0 > 0.0:
            return float(np.exp(np.log(e0) + t * (np.log(e1) - np.log(e0))))
        return float(e0 + t * (e1 - e0))

    d10 = max(interp_d(0.10), 0.05)
    d16 = max(d10, interp_d(0.16))
    d30 = max(d16, interp_d(0.30))
    d50 = max(d30, interp_d(0.50))
    d60 = max(d50, interp_d(0.60))
    d65 = max(d60, interp_d(0.65))
    d84 = max(d65, interp_d(0.84))
    d90 = max(d84, interp_d(0.90))

    cu = float(d60 / max(d10, 1e-6))
    cc = float((d30 ** 2) / max(d10 * d60, 1e-6))
    sigma_g = float(np.sqrt(d84 / max(d16, 1e-6)))
    manning_n = float(0.0417 * (max(d50 / 100.0, 0.0005) ** (1.0 / 6.0)))

    if d50 >= 25.6:
        uscs = "CB"
    elif d50 >= 6.4:
        uscs = "GW-CB" if (cu >= 4.0 and 1.0 <= cc <= 3.0) else "GP-CB"
    elif d50 >= 0.475:
        uscs = "GW" if (cu >= 4.0 and 1.0 <= cc <= 3.0) else "GP"
    else:
        uscs = "SW" if (cu >= 6.0 and 1.0 <= cc <= 3.0) else "SP"

    return {
        "cdf22": cdf22.astype(np.float32).tolist(),
        "pdf21": pdf21.astype(np.float32).tolist(),
        "dm_fehr_cm": float(get_dm(pdf21)),
        "dm_simple_cm": float(get_dm_simple(pdf21)),
        "dm_direct_cm": float(dm_direct_cm) if dm_direct_cm is not None else None,
        "d10_cm": float(d10),
        "d16_cm": float(d16),
        "d30_cm": float(d30),
        "d50_cm": float(d50),
        "d60_cm": float(d60),
        "d65_cm": float(d65),
        "d84_cm": float(d84),
        "d90_cm": float(d90),
        "cu": cu,
        "cc": cc,
        "sigma_g": sigma_g,
        "manning_n": manning_n,
        "uscs": uscs,
    }


def calculate_iou_np(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    inter = np.minimum(y_true, y_pred).sum()
    union = np.maximum(y_true, y_pred).sum()
    return float(inter / max(float(union), 1e-12))


def shannon_entropy_np(pdf: np.ndarray) -> np.ndarray:
    p = np.clip(pdf, EPS, 1.0)
    p = p / np.sum(p, axis=-1, keepdims=True)
    return -np.sum(p * np.log(p), axis=-1)


def jsd_np(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    p = np.clip(p, EPS, 1.0)
    q = np.clip(q, EPS, 1.0)
    p = p / np.sum(p, axis=-1, keepdims=True)
    q = q / np.sum(q, axis=-1, keepdims=True)
    m = 0.5 * (p + q)
    return 0.5 * np.sum(p * np.log(p / m), axis=-1) + 0.5 * np.sum(q * np.log(q / m), axis=-1)


def evaluate_predictions(
    gt_pdfs: np.ndarray,
    gt_dms: np.ndarray,
    pred_pdfs: np.ndarray,
    pred_dms_direct: np.ndarray | None = None,
) -> dict:
    """Compute full HESS 2021 distribution + percentile + direct dm error metrics."""
    n = len(gt_pdfs)
    ious, emds, klds = [], [], []
    dm_fehr_preds, dm_simple_preds = [], []
    d50_gt_list, d65_gt_list, d84_gt_list = [], [], []
    d50_pr_list, d65_pr_list, d84_pr_list = [], [], []

    for i in range(n):
        gt_p = gt_pdfs[i]
        pr_p = np.clip(pred_pdfs[i], 0.0, None)
        pr_p = pr_p / max(float(pr_p.sum()), 1e-12)
        ious.append(calculate_iou_np(gt_p, pr_p))
        emds.append(float(np.sum(np.abs(np.cumsum(gt_p) - np.cumsum(pr_p)))))
        klds.append(float(np.sum(np.clip(gt_p, EPS, 1.0) * np.log(np.clip(gt_p, EPS, 1.0) / np.clip(pr_p, EPS, 1.0)))))

        st_gt = compute_gradation_stats(gt_p)
        st_pr = compute_gradation_stats(pr_p)
        dm_fehr_preds.append(st_pr["dm_fehr_cm"])
        dm_simple_preds.append(st_pr["dm_simple_cm"])
        d50_gt_list.append(st_gt["d50_cm"])
        d65_gt_list.append(st_gt["d65_cm"])
        d84_gt_list.append(st_gt["d84_cm"])
        d50_pr_list.append(st_pr["d50_cm"])
        d65_pr_list.append(st_pr["d65_cm"])
        d84_pr_list.append(st_pr["d84_cm"])

    dm_fehr_arr = np.asarray(dm_fehr_preds, dtype=np.float64)
    dm_simple_arr = np.asarray(dm_simple_preds, dtype=np.float64)
    gt_dm_arr = np.asarray(gt_dms, dtype=np.float64)

    out = {
        "iou": float(np.mean(ious)),
        "emd": float(np.mean(emds)),
        "kld": float(np.mean(klds)),
        "dm_fehr_mae_cm": float(np.mean(np.abs(dm_fehr_arr - gt_dm_arr))),
        "dm_fehr_rmse_cm": float(np.sqrt(np.mean((dm_fehr_arr - gt_dm_arr) ** 2))),
        "dm_fehr_me_cm": float(np.mean(dm_fehr_arr - gt_dm_arr)),
        "dm_simple_mae_cm": float(np.mean(np.abs(dm_simple_arr - gt_dm_arr))),
        "d50_mae_cm": float(np.mean(np.abs(np.asarray(d50_pr_list) - np.asarray(d50_gt_list)))),
        "d65_mae_cm": float(np.mean(np.abs(np.asarray(d65_pr_list) - np.asarray(d65_gt_list)))),
        "d84_mae_cm": float(np.mean(np.abs(np.asarray(d84_pr_list) - np.asarray(d84_gt_list)))),
        "cross_tile_bin_std": float(np.mean(np.std(pred_pdfs, axis=0))),
        "entropy_mean": float(np.mean(shannon_entropy_np(pred_pdfs))),
    }

    if pred_dms_direct is not None:
        dm_dir_arr = np.asarray(pred_dms_direct, dtype=np.float64).reshape(-1)
        out["dm_direct_mae_cm"] = float(np.mean(np.abs(dm_dir_arr - gt_dm_arr)))
        out["dm_direct_rmse_cm"] = float(np.sqrt(np.mean((dm_dir_arr - gt_dm_arr) ** 2)))
        out["dm_direct_me_cm"] = float(np.mean(dm_dir_arr - gt_dm_arr))
        out["dm_direct_std_cm"] = float(np.std(dm_dir_arr))
    return out
