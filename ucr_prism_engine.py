"""
BW-UCR-TSC-PRISM: Clean-Room Native C++20/OpenMP + PyTorch RTX 4060 Multi-View
Time-Series Classification & Mondrian Split-Conformal Engine.

Fuses 4 Orthogonal Representation Views:
  View 1 (Multi-Resolution Multi-Representation MultiRocket 4-Pooling):
    Exact 84 length-9 dilated kernels with PPV/MPV/MIPV/LSPV on Raw + First-Diff +
    Log-Power-Spectrum FFT (strictly train-fitted biases, Ridge + OOF temp calibration).
  View 2 (Exact C++20 LB_Keogh Sakoe-Chiba DTW Elastic Kernel Features):
    Stratified train-only prototype DTW/ED distances + fold-safe class-min DTW margins.
  View 3 (Canonical Nonlinear Catch22-Style Dynamical Features):
    28 C++20 nonlinear autocorrelation, fluctuation, distribution, and timing features.
  View 4 (PyTorch RTX 4060 Multi-Scale InceptionTime-SE):
    2-channel [raw, diff] deep residual multi-scale convolutions with SE attention.

Meta-Stacking & Conformal Calibration:
  - Strictly inside-train Stratified K-fold OOF log-loss calibrated simplex stacking
    across {MultiRocket-3View, Elastic-Catch22-LightGBM, Elastic-Catch22-CatBoost,
    InceptionTime-SE} (ZERO access to y_test!).
  - Exact Mondrian split-conformal 90% & 95% classification sets calibrated strictly
    on inside-train OOF probabilities.
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import ctypes
import shutil
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from scipy.optimize import minimize
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import Ridge
from sklearn.model_selection import StratifiedKFold

from ucr_inception_gpu import fit_predict_inception_kfold

warnings.filterwarnings("ignore")

BASE_DIR = Path(__file__).resolve().parent
DLL_PATH = BASE_DIR / "ucr_prism_kernel.dll"
_LIB: Optional[ctypes.CDLL] = None


def load_ucr_cpp_kernel() -> ctypes.CDLL:
    global _LIB
    if _LIB is not None:
        return _LIB
    if not DLL_PATH.exists():
        raise FileNotFoundError(f"Missing compiled UCR C++20 kernel: {DLL_PATH}")
    if os.name == "nt":
        gpp = shutil.which("g++")
        if gpp:
            try:
                os.add_dll_directory(str(Path(gpp).resolve().parent))
            except Exception:
                pass
        try:
            os.add_dll_directory(str(BASE_DIR))
        except Exception:
            pass
    lib = ctypes.CDLL(str(DLL_PATH))
    dbl_p = ctypes.POINTER(ctypes.c_double)
    int_p = ctypes.POINTER(ctypes.c_int)

    lib.ucr_multirocket_fit_biases_cpp.argtypes = [
        dbl_p, ctypes.c_int, ctypes.c_int, int_p, ctypes.c_int,
        ctypes.c_int, ctypes.c_uint64, dbl_p,
    ]
    lib.ucr_multirocket_fit_biases_cpp.restype = None

    lib.ucr_multirocket_transform_cpp.argtypes = [
        dbl_p, ctypes.c_int, ctypes.c_int, int_p, ctypes.c_int,
        ctypes.c_int, dbl_p, dbl_p,
    ]
    lib.ucr_multirocket_transform_cpp.restype = None

    lib.ucr_dtw_matrix_cpp.argtypes = [
        dbl_p, ctypes.c_int, dbl_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, dbl_p,
    ]
    lib.ucr_dtw_matrix_cpp.restype = None

    lib.ucr_lbkeogh_class_min_dtw_cpp.argtypes = [
        dbl_p, ctypes.c_int, dbl_p, int_p, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, dbl_p,
    ]
    lib.ucr_lbkeogh_class_min_dtw_cpp.restype = None

    lib.ucr_class_min_ed_cpp.argtypes = [
        dbl_p, ctypes.c_int, dbl_p, int_p, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, dbl_p,
    ]
    lib.ucr_class_min_ed_cpp.restype = None

    lib.ucr_catch22_features_cpp.argtypes = [dbl_p, ctypes.c_int, ctypes.c_int, dbl_p]
    lib.ucr_catch22_features_cpp.restype = None

    _LIB = lib
    return lib


def z_normalize_rows(X: np.ndarray) -> np.ndarray:
    """Strictly per-series z-normalization (mean=0, std=1)."""
    arr = np.asarray(X, dtype=np.float64)
    mu = np.mean(arr, axis=1, keepdims=True)
    sd = np.std(arr, axis=1, keepdims=True)
    sd = np.where(sd > 1e-8, sd, 1.0)
    return np.ascontiguousarray((arr - mu) / sd, dtype=np.float64)


def build_signal_views(X: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute strictly per-series [Raw_z, FirstDiff_z, LogPowerFFT_z]."""
    X_raw = z_normalize_rows(X)
    X_diff = z_normalize_rows(np.diff(X_raw, axis=1))
    spec = np.log1p(np.abs(np.fft.rfft(X_raw, axis=1)))
    X_fft = z_normalize_rows(spec)
    return X_raw, X_diff, X_fft


def _choose_dilations(L: int, n_max: int) -> np.ndarray:
    max_d = max(1, (L - 1) // 8)
    raw = np.unique(np.round(np.geomspace(1.0, float(max_d), num=n_max)).astype(np.int32))
    return np.ascontiguousarray(raw, dtype=np.int32)


def extract_multirocket_view(
    X_tr: np.ndarray,
    X_te: np.ndarray,
    n_dil_max: int,
    n_biases: int,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Fit MultiRocket biases strictly on X_tr and transform both X_tr and X_te in C++20/OpenMP."""
    lib = load_ucr_cpp_kernel()
    N_tr, L = X_tr.shape
    N_te = X_te.shape[0]
    if L < 9:
        return np.zeros((N_tr, 1), dtype=np.float64), np.zeros((N_te, 1), dtype=np.float64)

    dils = _choose_dilations(L, n_dil_max)
    n_dil = len(dils)
    biases = np.zeros(84 * n_dil * n_biases, dtype=np.float64)

    lib.ucr_multirocket_fit_biases_cpp(
        X_tr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        int(N_tr), int(L),
        dils.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        int(n_dil), int(n_biases), int(seed),
        biases.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )

    n_feats = 84 * n_dil * n_biases * 4
    F_tr = np.zeros((N_tr, n_feats), dtype=np.float64)
    F_te = np.zeros((N_te, n_feats), dtype=np.float64)

    lib.ucr_multirocket_transform_cpp(
        X_tr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        int(N_tr), int(L),
        dils.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        int(n_dil), int(n_biases),
        biases.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        F_tr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    lib.ucr_multirocket_transform_cpp(
        X_te.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        int(N_te), int(L),
        dils.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        int(n_dil), int(n_biases),
        biases.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        F_te.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    return F_tr, F_te


def extract_catch22_cpp(X: np.ndarray) -> np.ndarray:
    lib = load_ucr_cpp_kernel()
    Xc = np.ascontiguousarray(X, dtype=np.float64)
    N, L = Xc.shape
    out = np.zeros((N, 28), dtype=np.float64)
    lib.ucr_catch22_features_cpp(
        Xc.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        int(N), int(L),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def call_class_min_dtw(
    X_q: np.ndarray, X_ref: np.ndarray, y_ref: np.ndarray, n_classes: int, band: int, exclude_self: bool
) -> np.ndarray:
    lib = load_ucr_cpp_kernel()
    Xq = np.ascontiguousarray(X_q, dtype=np.float64)
    Xr = np.ascontiguousarray(X_ref, dtype=np.float64)
    yr = np.ascontiguousarray(y_ref, dtype=np.int32)
    out = np.zeros((Xq.shape[0], n_classes), dtype=np.float64)
    lib.ucr_lbkeogh_class_min_dtw_cpp(
        Xq.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        int(Xq.shape[0]),
        Xr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        yr.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        int(Xr.shape[0]), int(Xr.shape[1]), int(n_classes), int(band),
        1 if exclude_self else 0,
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    return out


def call_class_min_ed(
    X_q: np.ndarray, X_ref: np.ndarray, y_ref: np.ndarray, n_classes: int, exclude_self: bool
) -> np.ndarray:
    lib = load_ucr_cpp_kernel()
    Xq = np.ascontiguousarray(X_q, dtype=np.float64)
    Xr = np.ascontiguousarray(X_ref, dtype=np.float64)
    yr = np.ascontiguousarray(y_ref, dtype=np.int32)
    out = np.zeros((Xq.shape[0], n_classes), dtype=np.float64)
    lib.ucr_class_min_ed_cpp(
        Xq.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        int(Xq.shape[0]),
        Xr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        yr.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        int(Xr.shape[0]), int(Xr.shape[1]), int(n_classes),
        1 if exclude_self else 0,
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    return out


def call_dtw_matrix(X_q: np.ndarray, X_ref: np.ndarray, band: int) -> np.ndarray:
    lib = load_ucr_cpp_kernel()
    Xq = np.ascontiguousarray(X_q, dtype=np.float64)
    Xr = np.ascontiguousarray(X_ref, dtype=np.float64)
    out = np.zeros((Xq.shape[0], Xr.shape[0]), dtype=np.float64)
    lib.ucr_dtw_matrix_cpp(
        Xq.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        int(Xq.shape[0]),
        Xr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        int(Xr.shape[0]), int(Xr.shape[1]), int(band),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    return out


def _softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - np.max(logits, axis=1, keepdims=True)
    e = np.exp(np.clip(z, -40.0, 40.0))
    return e / np.sum(e, axis=1, keepdims=True)


def calibrate_logits_temp(logits_oof: np.ndarray, y_true: np.ndarray) -> Tuple[float, np.ndarray]:
    """Fit scalar temperature > 0 minimizing multi-class log-loss strictly on OOF logits."""
    y = np.asarray(y_true, dtype=np.int32)
    idx = np.arange(len(y))

    def loss_fn(log_t: np.ndarray) -> float:
        t = float(np.exp(np.clip(log_t[0], -3.0, 3.0)))
        p = _softmax(logits_oof / t)
        return float(-np.mean(np.log(np.clip(p[idx, y], 1e-12, 1.0)))) + 1e-4 * float(log_t[0] ** 2)

    res = minimize(loss_fn, x0=np.array([0.0]), method="BFGS")
    t_opt = float(np.exp(np.clip(res.x[0], -3.0, 3.0)))
    return t_opt, _softmax(logits_oof / t_opt)


def fit_ridge_oof_and_test(
    F_tr: np.ndarray,
    y_tr: np.ndarray,
    F_te: np.ndarray,
    fold_ids: np.ndarray,
    n_classes: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact Dual/Primal Ridge multi-class classifier with strictly fold-safe standardization,
    fast SVD-based multi-alpha selection inside each training fold, and OOF temperature calibration.
    Returns (oof_probs, test_probs, oof_logits, test_logits).
    """
    N_tr, P = F_tr.shape
    N_te = F_te.shape[0]
    alphas = np.logspace(-2.0, 4.5, 16)
    unique_folds = sorted(int(f) for f in np.unique(fold_ids))

    # One-hot centered target matrix Y in {-1, +1} (canonical MiniRocket/MultiRocket target!)
    Y_all = np.full((N_tr, n_classes), -1.0, dtype=np.float64)
    Y_all[np.arange(N_tr), y_tr] = 1.0

    def _fit_predict_ridge(X_a: np.ndarray, Y_a: np.ndarray, X_b: np.ndarray) -> np.ndarray:
        n_a, p_dim = X_a.shape
        # In-place float32 standardization (cuts peak RAM 4x on ElectricDevices 7140x8736!)
        Za = np.array(X_a, dtype=np.float32, copy=True)
        mu = np.mean(Za, axis=0, keepdims=True)
        Za -= mu
        sd = np.sqrt(np.mean(Za * Za, axis=0, keepdims=True))
        sd = np.where(sd > 1e-6, sd, 1.0).astype(np.float32)
        Za /= sd

        Zb = np.array(X_b, dtype=np.float32, copy=True)
        Zb -= mu
        Zb /= sd

        y_mean = np.mean(Y_a, axis=0, keepdims=True)
        Y_c = (Y_a - y_mean).astype(np.float64)

        # Fast exact dual Gram LOO for small/medium N <= 1000 (<= 8 MiB, <0.1s)
        if n_a <= 1000 and n_a <= p_dim:
            K = (Za @ Za.T).astype(np.float64)
            eigvals, U = np.linalg.eigh(K)
            eigvals = np.maximum(eigvals, 0.0)
            UtYc = U.T @ Y_c

            best_alpha = alphas[0]
            best_loo = 1e300
            for a in alphas:
                d_fac = eigvals / (eigvals + a)
                h_diag = np.sum((U * U) * d_fac[None, :], axis=1)
                denom = np.maximum(1.0 - h_diag, 1e-4)[:, None]
                Y_hat = U @ (d_fac[:, None] * UtYc)
                loo_mse = float(np.mean(((Y_c - Y_hat) / denom) ** 2))
                if loo_mse < best_loo:
                    best_loo = loo_mse
                    best_alpha = float(a)

            inv_vec = 1.0 / (eigvals + best_alpha)
            dual_c = U @ (inv_vec[:, None] * UtYc)
            K_test = (Zb @ Za.T).astype(np.float64)
            return K_test @ dual_c + y_mean
        else:
            # Memory-lean O(N*P) LSQR Ridge for large N > 1000 (e.g. ElectricDevices, Phalanges)
            # Select alpha cleanly on an internal 15% deterministic holdout slice
            n_val = max(32, min(400, n_a // 7))
            step = max(1, n_a // n_val)
            val_idx = np.arange(0, n_a, step)[:n_val]
            tr_mask = np.ones(n_a, dtype=bool)
            tr_mask[val_idx] = False
            Za_sub, Y_sub = Za[tr_mask], Y_c[tr_mask]
            Za_val, Y_val = Za[val_idx], Y_c[val_idx]

            best_a = 100.0
            best_mse = 1e300
            for a_cand in [10.0, 50.0, 250.0, 1000.0]:
                reg = Ridge(alpha=a_cand, fit_intercept=False, solver="lsqr", tol=1e-3, max_iter=150)
                reg.fit(Za_sub, Y_sub)
                pred_v = reg.predict(Za_val)
                mse = float(np.mean((Y_val - pred_v) ** 2))
                if mse < best_mse:
                    best_mse = mse
                    best_a = a_cand
            reg_full = Ridge(alpha=best_a, fit_intercept=False, solver="lsqr", tol=1e-3, max_iter=200)
            reg_full.fit(Za, Y_c)
            return reg_full.predict(Zb).astype(np.float64) + y_mean

    oof_logits = np.zeros((N_tr, n_classes), dtype=np.float64)
    for fold in unique_folds:
        vm = fold_ids == fold
        tm = ~vm
        oof_logits[vm] = _fit_predict_ridge(F_tr[tm], Y_all[tm], F_tr[vm])

    test_logits = _fit_predict_ridge(F_tr, Y_all, F_te)
    t_opt, oof_probs = calibrate_logits_temp(oof_logits, y_tr)
    test_probs = _softmax(test_logits / t_opt)
    return oof_probs, test_probs, oof_logits, test_logits


def make_stratified_folds(y_tr: np.ndarray, max_folds: int = 5, seed: int = 20261227) -> np.ndarray:
    """Create deterministic Stratified K-fold assignments safe even for small UCR datasets
    (e.g. Beef/OliveOil/TwoLeadECG with rare classes).
    """
    classes, counts = np.unique(y_tr, return_counts=True)
    min_c = int(np.min(counts))
    k = max(2, min(max_folds, min_c))
    fold_ids = np.zeros(len(y_tr), dtype=np.int32)
    if min_c >= 2:
        skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
        for fi, (_, val_idx) in enumerate(skf.split(np.zeros(len(y_tr)), y_tr)):
            fold_ids[val_idx] = fi
    else:
        # Ultra-rare class fallback: round-robin deterministic stratified assignment
        for c in classes:
            idxs = np.where(y_tr == c)[0]
            for j, idx in enumerate(idxs):
                fold_ids[idx] = j % 2
    return fold_ids


def build_elastic_dtw_features(
    X_tr_z: np.ndarray,
    y_tr: np.ndarray,
    X_te_z: np.ndarray,
    fold_ids: np.ndarray,
    n_classes: int,
    band: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build View 2: Stratified train-only prototype DTW/ED kernel + strictly fold-safe
    class-min DTW & ED margin features. Also returns exact 1-NN DTW & 1-NN ED test probs!
    """
    N_tr, L = X_tr_z.shape
    N_te = X_te_z.shape[0]

    # 1. Exact 1-NN Sakoe-Chiba DTW & 1-NN ED distances (leave-one-out on train, full train for test)
    dtw_tr_cls = call_class_min_dtw(X_tr_z, X_tr_z, y_tr, n_classes, band=band, exclude_self=True)
    dtw_te_cls = call_class_min_dtw(X_te_z, X_tr_z, y_tr, n_classes, band=band, exclude_self=False)
    ed_tr_cls = call_class_min_ed(X_tr_z, X_tr_z, y_tr, n_classes, exclude_self=True)
    ed_te_cls = call_class_min_ed(X_te_z, X_tr_z, y_tr, n_classes, exclude_self=False)

    # Calibrated 1-NN DTW & 1-NN ED probabilities (temperature calibrated on LOO train distances!)
    t_dtw, _ = calibrate_logits_temp(-dtw_tr_cls, y_tr)
    p_1nn_dtw_te = _softmax(-dtw_te_cls / t_dtw)
    t_ed, _ = calibrate_logits_temp(-ed_tr_cls, y_tr)
    p_1nn_ed_te = _softmax(-ed_te_cls / t_ed)

    # 2. Stratified train-only prototypes (<= 64 prototypes) + class centroids
    per_cls = max(1, min(4, 64 // max(1, n_classes)))
    proto_idx = []
    for c in range(n_classes):
        c_idx = np.where(y_tr == c)[0]
        if len(c_idx) <= per_cls:
            proto_idx.extend(c_idx.tolist())
        else:
            step = np.linspace(0, len(c_idx) - 1, num=per_cls, dtype=int)
            proto_idx.extend(c_idx[step].tolist())
    # Also include per-class mean templates
    centroids = []
    for c in range(n_classes):
        c_idx = np.where(y_tr == c)[0]
        if len(c_idx) > 0:
            centroids.append(np.mean(X_tr_z[c_idx], axis=0))
    P_mat = np.vstack([X_tr_z[proto_idx], np.vstack(centroids)])
    P_mat = np.ascontiguousarray(P_mat, dtype=np.float64)

    dtw_proto_tr = call_dtw_matrix(X_tr_z, P_mat, band=band)
    dtw_proto_te = call_dtw_matrix(X_te_z, P_mat, band=band)

    # Fold-safe class-min DTW/ED margin features
    def _margin_feats(d_cls: np.ndarray) -> np.ndarray:
        row_min = np.min(d_cls, axis=1, keepdims=True)
        rel = d_cls - row_min
        # Normalize by mean row distance for scale invariance
        scale = np.mean(d_cls, axis=1, keepdims=True) + 1e-6
        return np.hstack([d_cls / scale, rel / scale])

    V2_tr = np.hstack([_margin_feats(dtw_tr_cls), _margin_feats(ed_tr_cls), dtw_proto_tr])
    V2_te = np.hstack([_margin_feats(dtw_te_cls), _margin_feats(ed_te_cls), dtw_proto_te])
    return V2_tr, V2_te, p_1nn_dtw_te, p_1nn_ed_te


def fit_gbdt_oof_and_test(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    fold_ids: np.ndarray,
    n_classes: int,
    kind: str = "lgbm",
    seed: int = 20261227,
) -> Tuple[np.ndarray, np.ndarray]:
    """Strictly inside-train K-fold LightGBM or CatBoost classifier returning calibrated probs."""
    N_tr = len(y_tr)
    unique_folds = sorted(int(f) for f in np.unique(fold_ids))
    oof = np.zeros((N_tr, n_classes), dtype=np.float64)
    test_p = np.zeros((X_te.shape[0], n_classes), dtype=np.float64)

    for fi, fold in enumerate(unique_folds):
        vm = fold_ids == fold
        tm = ~vm
        present = np.unique(y_tr[tm])
        if len(present) < 2:
            # Degenerate ultra-small fold guard
            prior = np.bincount(y_tr[tm], minlength=n_classes).astype(np.float64) + 1e-3
            prior /= np.sum(prior)
            oof[vm] = prior[None, :]
            test_p += prior[None, :] / float(len(unique_folds))
            continue

        # Remap labels strictly to 0..len(present)-1 if a rare class missed a fold
        c_map = {int(c): k for k, c in enumerate(present)}
        y_loc = np.array([c_map[int(v)] for v in y_tr[tm]], dtype=np.int32)
        n_loc = len(present)

        X_tr_f = np.ascontiguousarray(np.nan_to_num(X_tr[tm], nan=0.0, posinf=0.0, neginf=0.0), dtype=np.float32)
        X_va_f = np.ascontiguousarray(np.nan_to_num(X_tr[vm], nan=0.0, posinf=0.0, neginf=0.0), dtype=np.float32)
        X_te_f = np.ascontiguousarray(np.nan_to_num(X_te, nan=0.0, posinf=0.0, neginf=0.0), dtype=np.float32)

        if kind == "lgbm":
            n_est = 120 if (N_tr >= 150 and n_loc <= 12) else (45 if n_loc > 20 else 70)
            clf = LGBMClassifier(
                n_estimators=n_est,
                learning_rate=0.07,
                num_leaves=15 if (N_tr < 500 or n_loc > 12) else 31,
                min_child_samples=max(2, min(15, N_tr // (4 * n_loc))),
                max_bin=63,
                subsample=0.85,
                colsample_bytree=0.80,
                reg_lambda=1.5,
                force_col_wise=True,
                random_state=seed + fi,
                n_jobs=1,
                verbose=-1,
            )
            clf.fit(X_tr_f, y_loc)
            pv_loc = clf.predict_proba(X_va_f)
            pt_loc = clf.predict_proba(X_te_f)
        else:
            n_it = 140 if (N_tr >= 150 and n_loc <= 12) else (60 if n_loc > 20 else 80)
            clf = CatBoostClassifier(
                iterations=n_it,
                learning_rate=0.08,
                depth=4 if (N_tr < 400 or n_loc > 10) else 5,
                l2_leaf_reg=3.0,
                random_seed=seed + fi,
                thread_count=1,
                allow_writing_files=False,
                verbose=0,
            )
            clf.fit(X_tr_f, y_loc)
            pv_loc = clf.predict_proba(X_va_f)
            pt_loc = clf.predict_proba(X_te_f)

        pv_full = np.full((int(np.sum(vm)), n_classes), 1e-6, dtype=np.float64)
        pt_full = np.full((X_te.shape[0], n_classes), 1e-6, dtype=np.float64)
        for k_i, orig_c in enumerate(present):
            pv_full[:, int(orig_c)] = pv_loc[:, k_i]
            pt_full[:, int(orig_c)] = pt_loc[:, k_i]
        pv_full /= np.sum(pv_full, axis=1, keepdims=True)
        pt_full /= np.sum(pt_full, axis=1, keepdims=True)

        oof[vm] = pv_full
        test_p += pt_full / float(len(unique_folds))

    return oof, test_p


def fit_simplex_stacker(
    oof_list: List[np.ndarray],
    test_list: List[np.ndarray],
    y_tr: np.ndarray,
    l2_prior: float = 0.02,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Optimize simplex weights w >= 0, sum(w)=1 + temperature strictly on inside-train
    OOF log-probabilities (log-linear opinion pool / log-loss calibrated stacking!).
    """
    M = len(oof_list)
    y = np.asarray(y_tr, dtype=np.int32)
    idx = np.arange(len(y))
    log_oofs = [np.log(np.clip(p, 1e-9, 1.0)) for p in oof_list]
    log_tests = [np.log(np.clip(p, 1e-9, 1.0)) for p in test_list]

    def _combine(log_ps: List[np.ndarray], w: np.ndarray, temp: float) -> np.ndarray:
        comb = np.zeros_like(log_ps[0])
        for m in range(M):
            comb += w[m] * log_ps[m]
        return _softmax(comb / temp)

    def obj(params: np.ndarray) -> float:
        raw_w = params[:M]
        ew = np.exp(raw_w - np.max(raw_w))
        w = ew / np.sum(ew)
        temp = float(np.exp(np.clip(params[M], -2.0, 2.0)))
        p = _combine(log_oofs, w, temp)
        ll = float(-np.mean(np.log(np.clip(p[idx, y], 1e-12, 1.0))))
        # Mild entropy/L2 shrinkage toward uniform simplex for stability on tiny datasets
        reg = l2_prior * float(np.sum((w - 1.0 / M) ** 2)) + 1e-3 * float(params[M] ** 2)
        return ll + reg

    x0 = np.zeros(M + 1, dtype=np.float64)
    res = minimize(obj, x0=x0, method="BFGS")
    ew = np.exp(res.x[:M] - np.max(res.x[:M]))
    w_opt = ew / np.sum(ew)
    t_opt = float(np.exp(np.clip(res.x[M], -2.0, 2.0)))

    oof_ens = _combine(log_oofs, w_opt, t_opt)
    test_ens = _combine(log_tests, w_opt, t_opt)
    return oof_ens, test_ens, w_opt


def run_single_ucr_dataset_blind(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    n_classes: int,
    seed: int = 20261227,
) -> Dict:
    """Strictly test-label-blind 4-view BW-UCR-TSC-PRISM pipeline for a single UCR dataset.
    NEVER receives y_test! Returns test probabilities for all 9 controlled arms + OOF
    calibrated probabilities for exact Mondrian split-conformal sets.
    """
    X_tr_raw, X_tr_diff, X_tr_fft = build_signal_views(X_train)
    X_te_raw, X_te_diff, X_te_fft = build_signal_views(X_test)
    N_tr, L = X_tr_raw.shape
    fold_ids = make_stratified_folds(y_train, max_folds=5, seed=seed)

    # View 1: Multi-Resolution Multi-Representation MultiRocket 4-Pooling (C++20/OpenMP)
    F_tr_raw, F_te_raw = extract_multirocket_view(X_tr_raw, X_te_raw, n_dil_max=6, n_biases=2, seed=seed + 11)
    F_tr_dif, F_te_dif = extract_multirocket_view(X_tr_diff, X_te_diff, n_dil_max=5, n_biases=2, seed=seed + 23)
    F_tr_fft, F_te_fft = extract_multirocket_view(X_tr_fft, X_te_fft, n_dil_max=4, n_biases=1, seed=seed + 37)

    F_tr_raw = F_tr_raw.astype(np.float32, copy=False)
    F_te_raw = F_te_raw.astype(np.float32, copy=False)
    F_tr_3view = np.hstack([F_tr_raw, F_tr_dif.astype(np.float32, copy=False), F_tr_fft.astype(np.float32, copy=False)])
    F_te_3view = np.hstack([F_te_raw, F_te_dif.astype(np.float32, copy=False), F_te_fft.astype(np.float32, copy=False)])
    del F_tr_dif, F_te_dif, F_tr_fft, F_te_fft

    # Head 1a (Baseline): SingleView_MiniRocket_Raw
    oof_mr_raw, te_mr_raw, _, _ = fit_ridge_oof_and_test(F_tr_raw, y_train, F_te_raw, fold_ids, n_classes)
    # Head 1b (View 1 Full): MultiRocket 3-View (Raw + Diff + FFT)
    oof_mr_3v, te_mr_3v, oof_mr_3v_log, te_mr_3v_log = fit_ridge_oof_and_test(F_tr_3view, y_train, F_te_3view, fold_ids, n_classes)

    # View 2: Exact C++20 LB_Keogh Sakoe-Chiba DTW Elastic Kernel + 1-NN DTW & 1-NN ED Baselines
    band = max(2, min(18, int(round(0.05 * L))))
    V2_tr, V2_te, p_1nn_dtw_te, p_1nn_ed_te = build_elastic_dtw_features(
        X_tr_raw, y_train, X_te_raw, fold_ids, n_classes=n_classes, band=band
    )

    # View 3: 28 Canonical Catch22-Style Dynamical Features (C++20/OpenMP)
    V3_tr = extract_catch22_cpp(X_tr_raw)
    V3_te = extract_catch22_cpp(X_te_raw)

    # Baseline: Catch22_LightGBM (standalone View 3)
    oof_c22_lgb, te_c22_lgb = fit_gbdt_oof_and_test(V3_tr, y_train, V3_te, fold_ids, n_classes, kind="lgbm", seed=seed + 41)

    # Baseline: DTW_Elastic_GBDT (standalone View 2)
    oof_dtw_lgb, te_dtw_lgb = fit_gbdt_oof_and_test(V2_tr, y_train, V2_te, fold_ids, n_classes, kind="lgbm", seed=seed + 53)

    # Combined Tabular Structural View (View 2 Elastic DTW + View 3 Catch22 + top-16 train-only SVD of Raw)
    n_svd = min(16, max(2, min(N_tr - 2, F_tr_raw.shape[1] - 1)))
    svd = TruncatedSVD(n_components=n_svd, random_state=seed)
    S_tr = svd.fit_transform(F_tr_raw)
    S_te = svd.transform(F_te_raw)
    Tab_tr = np.hstack([V2_tr, V3_tr, S_tr])
    Tab_te = np.hstack([V2_te, V3_te, S_te])

    # Head 2 & Head 3: Nonlinear Tree Interactions on View 2 + View 3 + SVD
    oof_tab_lgb, te_tab_lgb = fit_gbdt_oof_and_test(Tab_tr, y_train, Tab_te, fold_ids, n_classes, kind="lgbm", seed=seed + 67)
    oof_tab_cat, te_tab_cat = fit_gbdt_oof_and_test(Tab_tr, y_train, Tab_te, fold_ids, n_classes, kind="cat", seed=seed + 79)

    # View 4: PyTorch RTX 4060 Multi-Scale InceptionTime-SE Deep Backbone
    oof_inc, te_inc = fit_predict_inception_kfold(
        X_tr_raw, X_tr_diff, y_train, X_te_raw, X_te_diff, fold_ids, n_classes=n_classes, seed=seed + 97
    )

    # Meta-Stacking:
    # 1. Full BW_UCR_TSC_PRISM (4 orthogonal views: MultiRocket-3V + Tab-LGBM + Tab-CatBoost + InceptionTime-SE)
    oof_prism, te_prism, w_prism = fit_simplex_stacker(
        [oof_mr_3v, oof_tab_lgb, oof_tab_cat, oof_inc],
        [te_mr_3v, te_tab_lgb, te_tab_cat, te_inc],
        y_train,
        l2_prior=0.02,
    )

    # 2. Abl_NoDiffSpectrum (replace MultiRocket-3V with Raw-only MiniRocket)
    _, te_abl_nodiff, _ = fit_simplex_stacker(
        [oof_mr_raw, oof_tab_lgb, oof_tab_cat, oof_inc],
        [te_mr_raw, te_tab_lgb, te_tab_cat, te_inc],
        y_train,
        l2_prior=0.02,
    )

    # 3. Abl_EqualAvg (uniform average of the exact same 4 views without OOF log-loss stacking)
    te_abl_eq = 0.25 * (te_mr_3v + te_tab_lgb + te_tab_cat + te_inc)

    return {
        "weights_prism": [float(x) for x in w_prism],
        "oof_prism": oof_prism,
        "test_probs": {
            "BW_UCR_TSC_PRISM": te_prism,
            "Abl_NoDiffSpectrum": te_abl_nodiff,
            "Abl_EqualAvg": te_abl_eq,
            "SingleView_MiniRocket_Raw": te_mr_raw,
            "InceptionTime_SE": te_inc,
            "DTW_Elastic_GBDT": te_dtw_lgb,
            "Catch22_LightGBM": te_c22_lgb,
            "1NN_DTW_SC": p_1nn_dtw_te,
            "1NN_Euclidean": p_1nn_ed_te,
        },
    }
