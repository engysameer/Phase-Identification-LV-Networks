# ============================================================
# PHASE IDENTIFICATION + METHOD COMPARISON
# BATCH VERSION FOR PV_Scenarios_Variability2: AMI time-shift seeds + mean ± SD Excel tables
# USING ONE SIMULATED PV SCENARIO FOLDER
#
# KEPT METHODS ONLY:
#   P_only:
#       - pearson_full_day
#       - pearson_window_vote
#       - knowledge_reasoning_full_day
#       - knowledge_reasoning_window_vote
#       - global_lasso
#       - global_elasticnet
#       - global_bayesian
#       - paper_elasticnet_phase_liao2024
#       - wavelet_haar_dwt_pcc_iterative
#
#   P_plus_Q:
#       - pearson_PQ_full_day
#       - pearson_PQ_window_vote
#       - knowledge_reasoning_PQ_full_day
#       - knowledge_reasoning_PQ_window_vote
#       - global_lasso_PQ
#       - global_elasticnet_PQ
#       - global_bayesian_PQ
#       - paper_elasticnet_PQ_extension
#       - wavelet_haar_dwt_PQ_iterative
#
# Removed:
#   - local bayesian
#   - local lasso
#   - local elasticnet
#   - SR methods
#   - anything else not listed above
# ============================================================

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import re
import time
from itertools import permutations
# Optional sklearn-based methods
SKLEARN_AVAILABLE = True
try:
    from sklearn.linear_model import Lasso, ElasticNet
except Exception:
    SKLEARN_AVAILABLE = False
    warnings.warn("scikit-learn not available. Global Lasso/ElasticNet methods will be disabled.")

# =========================
# PATHS: EDIT THESE
# =========================
# Paths copied from your original IEEE scripts (not the OpenDSS dataset).
# The script checks for all three PV scenario folders before choosing a root.
IEEE_DATASET_CANDIDATES = [
    r"C:\Users\Engy\Documents\Engy\PhD\PhD\IEEE\PV_Scenarios_Variability3",
   
]
REQUIRED_PV_LEVELS = (10, 50, 100)
REQUIRED_INPUT_FILES = (
    "loads_with_pv_assignment.csv", "net_profiles_W.csv",
    "q_demand_profiles_var.csv", "transformer_phase_power_and_q.csv",
)

def select_ieee_dataset_root():
    valid = []
    for root in IEEE_DATASET_CANDIDATES:
        missing = []
        for pv in REQUIRED_PV_LEVELS:
            folder = os.path.join(root, f"summer_pvPen_{pv:03d}_maint_000")
            for filename in REQUIRED_INPUT_FILES:
                if not os.path.isfile(os.path.join(folder, filename)):
                    missing.append(os.path.join(folder, filename))
        if not missing:
            valid.append(root)
    if len(valid) == 1:
        print("Using IEEE dataset root:", valid[0])
        return valid[0]
    if len(valid) > 1:
        raise RuntimeError(
            "Both IEEE dataset copies contain the required files. "
            "To avoid using the wrong copy, set SCENARIO_ROOT manually to one of:\n"
            + "\n".join(valid)
        )
    raise FileNotFoundError(
        "Could not find all required IEEE PV scenario CSVs in either path "
        "from your original scripts. Check where the dataset is stored, then "
        "edit IEEE_DATASET_CANDIDATES at the top of this script.\nChecked:\n"
        + "\n".join(IEEE_DATASET_CANDIDATES)
    )

# Resolve only when running experiments, not when importing model functions.
SCENARIO_ROOT = IEEE_DATASET_CANDIDATES[0]

# choose one scenario folder
SCENARIO_DIR = os.path.join(SCENARIO_ROOT, "summer_pvPen_000_maint_000")

LOADS_ASSIGN_CSV = os.path.join(SCENARIO_DIR, "loads_with_pv_assignment.csv")
P_LOADS_CSV      = os.path.join(SCENARIO_DIR, "net_profiles_W.csv")
Q_LOADS_CSV      = os.path.join(SCENARIO_DIR, "q_demand_profiles_var.csv")
TR_CSV           = os.path.join(SCENARIO_DIR, "transformer_phase_power_and_q.csv")

NPTS = 1440
RESAMPLE_MINUTES = 15  # 1 or 15
NPTS_RESAMPLED = NPTS // RESAMPLE_MINUTES

# For your new OpenDSS-generated data, start with False
INVERT_TRANSFORMER_SIGN = False



# =========================
# Controls
# =========================
WIN_LEN = 4  # 4 x 15 minutes = 60-minute window
WIN_STEP = 1  # 1 x 15 minutes = 15-minute step
TOP_K_PLOTS = 5
TOP_K_WINDOW_DEBUG = 3

# P+Q weights
ALPHA_P = 0.5
ALPHA_Q = 0.5
# =========================
# Kept methods controls
# =========================
USE_KNOWLEDGE_REASONING = True
KR_WEIGHT_CORR = 0.45
KR_WEIGHT_SHAPE = 0.35
KR_WEIGHT_SCALE = 0.20

USE_GLOBAL_LASSO = True
USE_GLOBAL_ELASTICNET = True
USE_GLOBAL_BAYESIAN = True

GLOBAL_LASSO_ALPHA = 1e-2
GLOBAL_ENET_ALPHA = 1e-2
GLOBAL_ENET_L1_RATIO = 0.7

# =========================
# Paper-style Elastic-Net controls (Liao et al., 2024)
# Their phase-identification stage uses Elastic-Net on active power only:
#   transformer phase active power = linear combination of user active powers
# with lambda = 0.0015 and rho = 0.5 in their case study.
# They also use branch-terminal active power for branch identification; this
# script can only reproduce the phase stage unless you provide branch terminal data.
# =========================
USE_PAPER_ELASTICNET = True
PAPER_ENET_LAMBDA = 0.0015
PAPER_ENET_RHO = 0.5
PAPER_ENET_POSITIVE = False       # paper does not state non-negative constraints
PAPER_ENET_AGGREGATE_MINUTES = None  # set to 5 or 15 to match paper sampling intervals
PAPER_ENET_COEF_THRESHOLD = None  # optional; if None, phase = max coefficient

GLOBAL_BAYES_LAMBDA_PRIOR = 0.01
GLOBAL_BAYES_NOISE_VAR = None

USE_GLOBAL_PQ_METHODS = True
GLOBAL_PQ_ALPHA_P = 0.5
GLOBAL_PQ_ALPHA_Q = 0.5

# =========================
# Wavelet method controls
# Same core setting as García et al. (2025): Haar DWT, 2 decomposition levels,
# Pearson correlation on DWT detail coefficients, iterative removal of identified customers.
# =========================
USE_WAVELET_HAAR = True
WAVELET_LEVELS = 2
WAVELET_AGGREGATE_MINUTES = None  # set to 60 to convert 1-minute data into hourly profiles before DWT

# =========================
# Optional plot saving
# =========================
SAVE_PLOTS = False
PLOTS_DIR = os.path.join(SCENARIO_DIR, "phase_identification_plots")
if SAVE_PLOTS:
    os.makedirs(PLOTS_DIR, exist_ok=True)

# ============================================================
# Scenario readers
# ============================================================
def load_scenario_loads_csv(path):
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]

    if "load_name" not in df.columns:
        raise ValueError("loads_with_pv_assignment.csv must contain 'load_name'")
    if "true_phase" not in df.columns:
        raise ValueError("loads_with_pv_assignment.csv must contain 'true_phase'")

    df["load_name"] = df["load_name"].astype(str).str.strip()
    df["true_phase"] = pd.to_numeric(df["true_phase"], errors="coerce")

    if df["true_phase"].isna().any():
        raise ValueError("Invalid true_phase values in loads_with_pv_assignment.csv")

    return df.reset_index(drop=True)

def load_wide_profiles_csv(path, loads_df, npts=1440):
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]

    if "minute_idx" not in df.columns:
        raise ValueError(f"{os.path.basename(path)} must contain 'minute_idx' column")

    if len(df) < npts:
        raise ValueError(f"{os.path.basename(path)} has too few rows: {len(df)} < {npts}")
    if len(df) > npts:
        df = df.iloc[:npts].copy()

    load_names = loads_df["load_name"].tolist()

    missing_cols = [name for name in load_names if name not in df.columns]
    if missing_cols:
        raise ValueError(
            f"{os.path.basename(path)} is missing load columns. Examples: {missing_cols[:10]}"
        )

    arr = df[load_names].to_numpy(dtype=float).T
    return arr

def load_transformer_csv(tr_csv_path, npts=1440):
    df = pd.read_csv(tr_csv_path)
    df.columns = [c.strip() for c in df.columns]

    req = ["TrP_A_W", "TrP_B_W", "TrP_C_W", "TrQ_A_var", "TrQ_B_var", "TrQ_C_var"]
    missing = [c for c in req if c not in df.columns]
    if missing:
        raise ValueError(f"transformer_phase_power_and_q.csv missing columns: {missing}")

    if len(df) < npts:
        raise ValueError(f"Transformer file too short: {len(df)} < {npts}")
    if len(df) > npts:
        df = df.iloc[:npts].copy()

    Pfz_W = df[["TrP_A_W", "TrP_B_W", "TrP_C_W"]].to_numpy(dtype=float)
    Qfz_var = df[["TrQ_A_var", "TrQ_B_var", "TrQ_C_var"]].to_numpy(dtype=float)

    return Pfz_W, Qfz_var

# ============================================================
# 15-minute aggregation helpers
# ============================================================
def aggregate_load_profiles(arr, factor=15):
    """Average consecutive samples for load arrays shaped (n_loads, T)."""
    x = np.asarray(arr, dtype=float)
    if x.ndim != 2:
        raise ValueError(f"Load array must be 2D, got shape {x.shape}")

    n_loads, T = x.shape
    n_blocks = T // factor
    if n_blocks < 1:
        raise ValueError(f"Not enough samples ({T}) for aggregation factor {factor}")

    trimmed = x[:, :n_blocks * factor]
    return np.nanmean(trimmed.reshape(n_loads, n_blocks, factor), axis=2)


def aggregate_transformer_profiles(arr, factor=15):
    """Average consecutive samples for transformer arrays shaped (T, n_phases)."""
    x = np.asarray(arr, dtype=float)
    if x.ndim != 2:
        raise ValueError(f"Transformer array must be 2D, got shape {x.shape}")

    T, n_phases = x.shape
    n_blocks = T // factor
    if n_blocks < 1:
        raise ValueError(f"Not enough samples ({T}) for aggregation factor {factor}")

    trimmed = x[:n_blocks * factor, :]
    return np.nanmean(trimmed.reshape(n_blocks, factor, n_phases), axis=1)

# ============================================================
# Correlation helpers
# ============================================================
def safe_corr(x, y):
    x = np.asarray(x, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()

    mask = np.isfinite(x) & np.isfinite(y)
    x = x[mask]
    y = y[mask]

    if len(x) < 3:
        return 0.0
    if np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return 0.0

    return float(np.corrcoef(x, y)[0, 1])

def normalize_shape(x):
    x = np.asarray(x, dtype=float)
    m = np.mean(x)
    s = np.std(x)
    if s < 1e-12:
        return np.zeros_like(x)
    return (x - m) / s

def zscore_curve(x):
    x = np.asarray(x, dtype=float)
    m = np.nanmean(x)
    s = np.nanstd(x)
    if not np.isfinite(s) or s < 1e-12:
        return np.zeros_like(x)
    return (x - m) / s

def build_starts(T, win_len, step):
    return list(range(0, T - win_len + 1, step))

def combined_corr_score(
    p_load, p_phase,
    q_load=None, q_phase=None,
    alpha_p=0.5, alpha_q=0.5,
    use_normalized_shape=False
):
    if use_normalized_shape:
        p1 = normalize_shape(p_load)
        p2 = normalize_shape(p_phase)
    else:
        p1 = p_load
        p2 = p_phase

    corr_p = safe_corr(p1, p2)

    if q_load is None or q_phase is None:
        return corr_p, corr_p, np.nan

    if use_normalized_shape:
        q1 = normalize_shape(q_load)
        q2 = normalize_shape(q_phase)
    else:
        q1 = q_load
        q2 = q_phase

    corr_q = safe_corr(q1, q2)
    score = alpha_p * corr_p + alpha_q * corr_q
    return score, corr_p, corr_q

# ============================================================
# Knowledge reasoning helpers
# ============================================================
def nrmse_similarity(x, y):
    x = np.asarray(x, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()
    mask = np.isfinite(x) & np.isfinite(y)
    x = x[mask]
    y = y[mask]
    if len(x) < 3:
        return 0.0
    rmse = float(np.sqrt(np.mean((x - y) ** 2)))
    denom = float(np.std(y))
    if denom < 1e-12:
        denom = max(float(np.mean(np.abs(y))), 1.0)
    sim = 1.0 / (1.0 + rmse / denom)
    return float(sim)

def scale_fit_similarity(load_curve, phase_curve):
    x = np.asarray(load_curve, dtype=float).ravel()
    y = np.asarray(phase_curve, dtype=float).ravel()
    mask = np.isfinite(x) & np.isfinite(y)
    x = x[mask]
    y = y[mask]
    if len(x) < 3:
        return 0.0, 0.0

    denom = float(np.dot(x, x))
    if denom < 1e-12:
        beta = 0.0
    else:
        beta = float(np.dot(x, y) / denom)
        beta = max(0.0, beta)

    pred = beta * x
    rmse = float(np.sqrt(np.mean((y - pred) ** 2)))
    denom2 = float(np.std(y))
    if denom2 < 1e-12:
        denom2 = max(float(np.mean(np.abs(y))), 1.0)
    sim = 1.0 / (1.0 + rmse / denom2)
    return float(sim), float(beta)

def knowledge_reasoning_score(
    load_curve,
    phase_residual_curve,
    use_normalized_shape=False,
    w_corr=0.45,
    w_shape=0.35,
    w_scale=0.20
):
    p = np.asarray(load_curve, dtype=float).ravel()
    r = np.asarray(phase_residual_curve, dtype=float).ravel()

    if use_normalized_shape:
        p_for_corr = normalize_shape(p)
        r_for_corr = normalize_shape(r)
        p_for_shape = normalize_shape(p)
        r_for_shape = normalize_shape(r)
    else:
        p_for_corr = p
        r_for_corr = r
        p_for_shape = p
        r_for_shape = r

    corr = safe_corr(p_for_corr, r_for_corr)
    corr01 = 0.5 * (corr + 1.0)
    shape_sim = nrmse_similarity(p_for_shape, r_for_shape)
    scale_sim, beta = scale_fit_similarity(p_for_shape, r_for_shape)

    score = w_corr * corr01 + w_shape * shape_sim + w_scale * scale_sim
    return float(score), float(corr), float(shape_sim), float(scale_sim), float(beta)

# ============================================================
# Original methods kept
# ============================================================
def iterative_phase_assignment(P_loads, Pfz_W, load_names=None, true_phase=None,
                               use_normalized_shape=False):
    P_loads = np.asarray(P_loads, dtype=float)
    Pfz_W = np.asarray(Pfz_W, dtype=float)

    n_loads, T = P_loads.shape
    if Pfz_W.shape != (T, 3):
        raise ValueError(f"Pfz_W must have shape ({T},3), got {Pfz_W.shape}")

    load_size = np.nanmean(P_loads, axis=1)
    sort_order = np.argsort(-load_size)

    residuals = Pfz_W.copy()
    rows = []

    for rank, i in enumerate(sort_order, start=1):
        p = P_loads[i].copy()

        if use_normalized_shape:
            p_for_corr = normalize_shape(p)
            res_for_corr = np.column_stack([normalize_shape(residuals[:, k]) for k in range(3)])
        else:
            p_for_corr = p
            res_for_corr = residuals

        corr1 = safe_corr(p_for_corr, res_for_corr[:, 0])
        corr2 = safe_corr(p_for_corr, res_for_corr[:, 1])
        corr3 = safe_corr(p_for_corr, res_for_corr[:, 2])

        corrs = np.array([corr1, corr2, corr3], dtype=float)
        pred_phase = int(np.argmax(corrs)) + 1
        residuals[:, pred_phase - 1] = residuals[:, pred_phase - 1] - p

        row = {
            "rank_by_size": rank,
            "load_index": int(i),
            "load_name": load_names[i] if load_names is not None else f"load_{i}",
            "load_mean_W": float(np.nanmean(p)),
            "load_max_W": float(np.nanmax(p)),
            "corr_phase1": corr1,
            "corr_phase2": corr2,
            "corr_phase3": corr3,
            "pred_phase": pred_phase,
        }
        if true_phase is not None:
            row["true_phase"] = int(true_phase[i])
            row["correct"] = bool(pred_phase == int(true_phase[i]))
        rows.append(row)

    return pd.DataFrame(rows), residuals, sort_order

def iterative_phase_assignment_window_vote(
    P_loads, Pfz_W, load_names=None, true_phase=None,
    use_normalized_shape=False, win_len=60, step=15
):
    P_loads = np.asarray(P_loads, dtype=float)
    Pfz_W = np.asarray(Pfz_W, dtype=float)

    n_loads, T = P_loads.shape
    if Pfz_W.shape != (T, 3):
        raise ValueError(f"Pfz_W must have shape ({T},3), got {Pfz_W.shape}")

    load_size = np.nanmean(P_loads, axis=1)
    sort_order = np.argsort(-load_size)

    starts = build_starts(T, win_len, step)
    residuals = Pfz_W.copy()
    rows = []

    for rank, i in enumerate(sort_order, start=1):
        p = P_loads[i].copy()
        win_wins = np.zeros(3, dtype=int)
        win_corr_sum = np.zeros(3, dtype=float)

        for s in starts:
            e = s + win_len
            p_win = p[s:e]

            if use_normalized_shape:
                p_for_corr = normalize_shape(p_win)
                res_for_corr = np.column_stack([
                    normalize_shape(residuals[s:e, 0]),
                    normalize_shape(residuals[s:e, 1]),
                    normalize_shape(residuals[s:e, 2]),
                ])
            else:
                p_for_corr = p_win
                res_for_corr = residuals[s:e, :]

            corr1 = safe_corr(p_for_corr, res_for_corr[:, 0])
            corr2 = safe_corr(p_for_corr, res_for_corr[:, 1])
            corr3 = safe_corr(p_for_corr, res_for_corr[:, 2])

            corrs = np.array([corr1, corr2, corr3], dtype=float)
            best_phase_idx = int(np.argmax(corrs))
            win_wins[best_phase_idx] += 1
            win_corr_sum += corrs

        pred_phase = int(np.argmax(win_wins)) + 1
        tied = np.where(win_wins == np.max(win_wins))[0]
        if len(tied) > 1:
            pred_phase = int(tied[np.argmax(win_corr_sum[tied])]) + 1

        residuals[:, pred_phase - 1] = residuals[:, pred_phase - 1] - p

        row = {
            "rank_by_size": rank,
            "load_index": int(i),
            "load_name": load_names[i] if load_names is not None else f"load_{i}",
            "load_mean_W": float(np.nanmean(p)),
            "load_max_W": float(np.nanmax(p)),
            "wins_phase1": int(win_wins[0]),
            "wins_phase2": int(win_wins[1]),
            "wins_phase3": int(win_wins[2]),
            "sumcorr_phase1": float(win_corr_sum[0]),
            "sumcorr_phase2": float(win_corr_sum[1]),
            "sumcorr_phase3": float(win_corr_sum[2]),
            "pred_phase": pred_phase,
        }
        if true_phase is not None:
            row["true_phase"] = int(true_phase[i])
            row["correct"] = bool(pred_phase == int(true_phase[i]))
        rows.append(row)

    return pd.DataFrame(rows), residuals, sort_order

def iterative_phase_assignment_PQ(
    P_loads, Q_loads, Pfz_W, Qfz_var,
    load_names=None, true_phase=None,
    use_normalized_shape=False,
    alpha_p=0.5, alpha_q=0.5
):
    P_loads = np.asarray(P_loads, dtype=float)
    Q_loads = np.asarray(Q_loads, dtype=float)
    Pfz_W = np.asarray(Pfz_W, dtype=float)
    Qfz_var = np.asarray(Qfz_var, dtype=float)

    n_loads, T = P_loads.shape
    if Pfz_W.shape != (T, 3):
        raise ValueError(f"Pfz_W must have shape ({T},3), got {Pfz_W.shape}")
    if Qfz_var.shape != (T, 3):
        raise ValueError(f"Qfz_var must have shape ({T},3), got {Qfz_var.shape}")

    load_size = np.nanmean(P_loads, axis=1)
    sort_order = np.argsort(-load_size)

    residuals_P = Pfz_W.copy()
    residuals_Q = Qfz_var.copy()
    rows = []

    for rank, i in enumerate(sort_order, start=1):
        p = P_loads[i].copy()
        q = Q_loads[i].copy()

        score1, corr_p1, corr_q1 = combined_corr_score(
            p, residuals_P[:, 0], q, residuals_Q[:, 0],
            alpha_p=alpha_p, alpha_q=alpha_q,
            use_normalized_shape=use_normalized_shape
        )
        score2, corr_p2, corr_q2 = combined_corr_score(
            p, residuals_P[:, 1], q, residuals_Q[:, 1],
            alpha_p=alpha_p, alpha_q=alpha_q,
            use_normalized_shape=use_normalized_shape
        )
        score3, corr_p3, corr_q3 = combined_corr_score(
            p, residuals_P[:, 2], q, residuals_Q[:, 2],
            alpha_p=alpha_p, alpha_q=alpha_q,
            use_normalized_shape=use_normalized_shape
        )

        scores = np.array([score1, score2, score3], dtype=float)
        pred_phase = int(np.argmax(scores)) + 1

        residuals_P[:, pred_phase - 1] = residuals_P[:, pred_phase - 1] - p
        residuals_Q[:, pred_phase - 1] = residuals_Q[:, pred_phase - 1] - q

        row = {
            "rank_by_size": rank,
            "load_index": int(i),
            "load_name": load_names[i] if load_names is not None else f"load_{i}",
            "load_mean_P_W": float(np.nanmean(p)),
            "load_mean_Q_var": float(np.nanmean(q)),
            "score_phase1": score1,
            "score_phase2": score2,
            "score_phase3": score3,
            "corrP_phase1": corr_p1,
            "corrP_phase2": corr_p2,
            "corrP_phase3": corr_p3,
            "corrQ_phase1": corr_q1,
            "corrQ_phase2": corr_q2,
            "corrQ_phase3": corr_q3,
            "pred_phase": pred_phase,
        }
        if true_phase is not None:
            row["true_phase"] = int(true_phase[i])
            row["correct"] = bool(pred_phase == int(true_phase[i]))
        rows.append(row)

    return pd.DataFrame(rows), residuals_P, residuals_Q, sort_order

def iterative_phase_assignment_window_vote_PQ(
    P_loads, Q_loads, Pfz_W, Qfz_var,
    load_names=None, true_phase=None,
    use_normalized_shape=False, win_len=60, step=15,
    alpha_p=0.5, alpha_q=0.5
):
    P_loads = np.asarray(P_loads, dtype=float)
    Q_loads = np.asarray(Q_loads, dtype=float)
    Pfz_W = np.asarray(Pfz_W, dtype=float)
    Qfz_var = np.asarray(Qfz_var, dtype=float)

    n_loads, T = P_loads.shape
    if Pfz_W.shape != (T, 3):
        raise ValueError(f"Pfz_W must have shape ({T},3), got {Pfz_W.shape}")
    if Qfz_var.shape != (T, 3):
        raise ValueError(f"Qfz_var must have shape ({T},3), got {Qfz_var.shape}")

    load_size = np.nanmean(P_loads, axis=1)
    sort_order = np.argsort(-load_size)

    starts = build_starts(T, win_len, step)
    residuals_P = Pfz_W.copy()
    residuals_Q = Qfz_var.copy()
    rows = []

    for rank, i in enumerate(sort_order, start=1):
        p = P_loads[i].copy()
        q = Q_loads[i].copy()

        win_wins = np.zeros(3, dtype=int)
        win_score_sum = np.zeros(3, dtype=float)

        for s in starts:
            e = s + win_len

            score1, _, _ = combined_corr_score(
                p[s:e], residuals_P[s:e, 0], q[s:e], residuals_Q[s:e, 0],
                alpha_p=alpha_p, alpha_q=alpha_q,
                use_normalized_shape=use_normalized_shape
            )
            score2, _, _ = combined_corr_score(
                p[s:e], residuals_P[s:e, 1], q[s:e], residuals_Q[s:e, 1],
                alpha_p=alpha_p, alpha_q=alpha_q,
                use_normalized_shape=use_normalized_shape
            )
            score3, _, _ = combined_corr_score(
                p[s:e], residuals_P[s:e, 2], q[s:e], residuals_Q[s:e, 2],
                alpha_p=alpha_p, alpha_q=alpha_q,
                use_normalized_shape=use_normalized_shape
            )

            scores = np.array([score1, score2, score3], dtype=float)
            best_phase_idx = int(np.argmax(scores))
            win_wins[best_phase_idx] += 1
            win_score_sum += scores

        pred_phase = int(np.argmax(win_wins)) + 1
        tied = np.where(win_wins == np.max(win_wins))[0]
        if len(tied) > 1:
            pred_phase = int(tied[np.argmax(win_score_sum[tied])]) + 1

        residuals_P[:, pred_phase - 1] = residuals_P[:, pred_phase - 1] - p
        residuals_Q[:, pred_phase - 1] = residuals_Q[:, pred_phase - 1] - q

        row = {
            "rank_by_size": rank,
            "load_index": int(i),
            "load_name": load_names[i] if load_names is not None else f"load_{i}",
            "load_mean_P_W": float(np.nanmean(p)),
            "load_mean_Q_var": float(np.nanmean(q)),
            "wins_phase1": int(win_wins[0]),
            "wins_phase2": int(win_wins[1]),
            "wins_phase3": int(win_wins[2]),
            "score_sum_phase1": float(win_score_sum[0]),
            "score_sum_phase2": float(win_score_sum[1]),
            "score_sum_phase3": float(win_score_sum[2]),
            "pred_phase": pred_phase,
        }
        if true_phase is not None:
            row["true_phase"] = int(true_phase[i])
            row["correct"] = bool(pred_phase == int(true_phase[i]))
        rows.append(row)

    return pd.DataFrame(rows), residuals_P, residuals_Q, sort_order

# ============================================================
# Knowledge reasoning methods kept
# ============================================================
def iterative_phase_assignment_knowledge_reasoning(
    P_loads, Pfz_W, load_names=None, true_phase=None,
    use_normalized_shape=False, w_corr=0.45, w_shape=0.35, w_scale=0.20
):
    P_loads = np.asarray(P_loads, dtype=float)
    Pfz_W = np.asarray(Pfz_W, dtype=float)

    sort_order = np.argsort(-np.nanmean(P_loads, axis=1))
    residuals = Pfz_W.copy()
    rows = []

    for rank, i in enumerate(sort_order, start=1):
        p = P_loads[i].copy()
        s1, c1, sh1, sc1, b1 = knowledge_reasoning_score(
            p, residuals[:, 0], use_normalized_shape=use_normalized_shape,
            w_corr=w_corr, w_shape=w_shape, w_scale=w_scale
        )
        s2, c2, sh2, sc2, b2 = knowledge_reasoning_score(
            p, residuals[:, 1], use_normalized_shape=use_normalized_shape,
            w_corr=w_corr, w_shape=w_shape, w_scale=w_scale
        )
        s3, c3, sh3, sc3, b3 = knowledge_reasoning_score(
            p, residuals[:, 2], use_normalized_shape=use_normalized_shape,
            w_corr=w_corr, w_shape=w_shape, w_scale=w_scale
        )

        pred_phase = int(np.argmax([s1, s2, s3])) + 1
        residuals[:, pred_phase - 1] = residuals[:, pred_phase - 1] - p

        row = {
            "rank_by_size": rank,
            "load_index": int(i),
            "load_name": load_names[i] if load_names is not None else f"load_{i}",
            "score_phase1": s1,
            "score_phase2": s2,
            "score_phase3": s3,
            "corr_phase1": c1,
            "corr_phase2": c2,
            "corr_phase3": c3,
            "shape_phase1": sh1,
            "shape_phase2": sh2,
            "shape_phase3": sh3,
            "scale_phase1": sc1,
            "scale_phase2": sc2,
            "scale_phase3": sc3,
            "beta_phase1": b1,
            "beta_phase2": b2,
            "beta_phase3": b3,
            "pred_phase": pred_phase,
        }
        if true_phase is not None:
            row["true_phase"] = int(true_phase[i])
            row["correct"] = bool(pred_phase == int(true_phase[i]))
        rows.append(row)

    return pd.DataFrame(rows), residuals, sort_order

def iterative_phase_assignment_window_vote_knowledge_reasoning(
    P_loads, Pfz_W, load_names=None, true_phase=None,
    use_normalized_shape=False, win_len=60, step=15,
    w_corr=0.45, w_shape=0.35, w_scale=0.20
):
    P_loads = np.asarray(P_loads, dtype=float)
    Pfz_W = np.asarray(Pfz_W, dtype=float)

    sort_order = np.argsort(-np.nanmean(P_loads, axis=1))
    starts = build_starts(P_loads.shape[1], win_len, step)
    residuals = Pfz_W.copy()
    rows = []

    for rank, i in enumerate(sort_order, start=1):
        p = P_loads[i].copy()
        win_wins = np.zeros(3, dtype=int)
        win_score_sum = np.zeros(3, dtype=float)

        for s in starts:
            e = s + win_len
            s1, _, _, _, _ = knowledge_reasoning_score(
                p[s:e], residuals[s:e, 0],
                use_normalized_shape=use_normalized_shape,
                w_corr=w_corr, w_shape=w_shape, w_scale=w_scale
            )
            s2, _, _, _, _ = knowledge_reasoning_score(
                p[s:e], residuals[s:e, 1],
                use_normalized_shape=use_normalized_shape,
                w_corr=w_corr, w_shape=w_shape, w_scale=w_scale
            )
            s3, _, _, _, _ = knowledge_reasoning_score(
                p[s:e], residuals[s:e, 2],
                use_normalized_shape=use_normalized_shape,
                w_corr=w_corr, w_shape=w_shape, w_scale=w_scale
            )

            scores = np.array([s1, s2, s3], dtype=float)
            best_phase_idx = int(np.argmax(scores))
            win_wins[best_phase_idx] += 1
            win_score_sum += scores

        pred_phase = int(np.argmax(win_wins)) + 1
        tied = np.where(win_wins == np.max(win_wins))[0]
        if len(tied) > 1:
            pred_phase = int(tied[np.argmax(win_score_sum[tied])]) + 1

        residuals[:, pred_phase - 1] = residuals[:, pred_phase - 1] - p

        row = {
            "rank_by_size": rank,
            "load_index": int(i),
            "load_name": load_names[i] if load_names is not None else f"load_{i}",
            "wins_phase1": int(win_wins[0]),
            "wins_phase2": int(win_wins[1]),
            "wins_phase3": int(win_wins[2]),
            "score_sum_phase1": float(win_score_sum[0]),
            "score_sum_phase2": float(win_score_sum[1]),
            "score_sum_phase3": float(win_score_sum[2]),
            "pred_phase": pred_phase,
        }
        if true_phase is not None:
            row["true_phase"] = int(true_phase[i])
            row["correct"] = bool(pred_phase == int(true_phase[i]))
        rows.append(row)

    return pd.DataFrame(rows), residuals, sort_order


# ============================================================
# Knowledge reasoning P+Q extensions
# ============================================================
def knowledge_reasoning_score_PQ(
    p_load, p_phase,
    q_load, q_phase,
    alpha_p=0.5, alpha_q=0.5,
    use_normalized_shape=False,
    w_corr=0.45, w_shape=0.35, w_scale=0.20
):
    """
    Apply the same knowledge-reasoning score independently to P and Q,
    then combine the two scores with alpha_p / alpha_q.

    This is a P+Q extension of the original knowledge-reasoning method.
    """
    sp, cp, shp, scp, bp = knowledge_reasoning_score(
        p_load, p_phase,
        use_normalized_shape=use_normalized_shape,
        w_corr=w_corr, w_shape=w_shape, w_scale=w_scale
    )
    sq, cq, shq, scq, bq = knowledge_reasoning_score(
        q_load, q_phase,
        use_normalized_shape=use_normalized_shape,
        w_corr=w_corr, w_shape=w_shape, w_scale=w_scale
    )

    score = alpha_p * sp + alpha_q * sq
    return (
        float(score),
        float(sp), float(sq),
        float(cp), float(cq),
        float(shp), float(shq),
        float(scp), float(scq),
        float(bp), float(bq)
    )


def iterative_phase_assignment_knowledge_reasoning_PQ(
    P_loads, Q_loads, Pfz_W, Qfz_var,
    load_names=None, true_phase=None,
    use_normalized_shape=False,
    alpha_p=0.5, alpha_q=0.5,
    w_corr=0.45, w_shape=0.35, w_scale=0.20
):
    P_loads = np.asarray(P_loads, dtype=float)
    Q_loads = np.asarray(Q_loads, dtype=float)
    Pfz_W = np.asarray(Pfz_W, dtype=float)
    Qfz_var = np.asarray(Qfz_var, dtype=float)

    n_loads, T = P_loads.shape
    if Q_loads.shape != (n_loads, T):
        raise ValueError("Q_loads must have the same shape as P_loads")
    if Pfz_W.shape != (T, 3) or Qfz_var.shape != (T, 3):
        raise ValueError("Transformer P/Q arrays must have shape (T, 3)")

    sort_order = np.argsort(-np.nanmean(P_loads, axis=1))
    residuals_P = Pfz_W.copy()
    residuals_Q = Qfz_var.copy()
    rows = []

    for rank, i in enumerate(sort_order, start=1):
        p = P_loads[i].copy()
        q = Q_loads[i].copy()

        details = []
        for ph in range(3):
            details.append(
                knowledge_reasoning_score_PQ(
                    p, residuals_P[:, ph],
                    q, residuals_Q[:, ph],
                    alpha_p=alpha_p, alpha_q=alpha_q,
                    use_normalized_shape=use_normalized_shape,
                    w_corr=w_corr, w_shape=w_shape, w_scale=w_scale
                )
            )

        combined_scores = np.array([d[0] for d in details], dtype=float)
        pred_phase_idx = int(np.argmax(combined_scores))
        pred_phase = pred_phase_idx + 1

        residuals_P[:, pred_phase_idx] -= p
        residuals_Q[:, pred_phase_idx] -= q

        row = {
            "rank_by_size": rank,
            "load_index": int(i),
            "load_name": load_names[i] if load_names is not None else f"load_{i}",
            "score_phase1": float(combined_scores[0]),
            "score_phase2": float(combined_scores[1]),
            "score_phase3": float(combined_scores[2]),
            "scoreP_phase1": details[0][1],
            "scoreP_phase2": details[1][1],
            "scoreP_phase3": details[2][1],
            "scoreQ_phase1": details[0][2],
            "scoreQ_phase2": details[1][2],
            "scoreQ_phase3": details[2][2],
            "pred_phase": pred_phase,
        }
        if true_phase is not None:
            row["true_phase"] = int(true_phase[i])
            row["correct"] = bool(pred_phase == int(true_phase[i]))
        rows.append(row)

    return pd.DataFrame(rows), residuals_P, residuals_Q, sort_order


def iterative_phase_assignment_window_vote_knowledge_reasoning_PQ(
    P_loads, Q_loads, Pfz_W, Qfz_var,
    load_names=None, true_phase=None,
    use_normalized_shape=False,
    win_len=60, step=15,
    alpha_p=0.5, alpha_q=0.5,
    w_corr=0.45, w_shape=0.35, w_scale=0.20
):
    P_loads = np.asarray(P_loads, dtype=float)
    Q_loads = np.asarray(Q_loads, dtype=float)
    Pfz_W = np.asarray(Pfz_W, dtype=float)
    Qfz_var = np.asarray(Qfz_var, dtype=float)

    n_loads, T = P_loads.shape
    starts = build_starts(T, win_len, step)
    sort_order = np.argsort(-np.nanmean(P_loads, axis=1))
    residuals_P = Pfz_W.copy()
    residuals_Q = Qfz_var.copy()
    rows = []

    for rank, i in enumerate(sort_order, start=1):
        p = P_loads[i].copy()
        q = Q_loads[i].copy()
        win_wins = np.zeros(3, dtype=int)
        win_score_sum = np.zeros(3, dtype=float)

        for s in starts:
            e = s + win_len
            scores = np.zeros(3, dtype=float)
            for ph in range(3):
                scores[ph] = knowledge_reasoning_score_PQ(
                    p[s:e], residuals_P[s:e, ph],
                    q[s:e], residuals_Q[s:e, ph],
                    alpha_p=alpha_p, alpha_q=alpha_q,
                    use_normalized_shape=use_normalized_shape,
                    w_corr=w_corr, w_shape=w_shape, w_scale=w_scale
                )[0]

            best = int(np.argmax(scores))
            win_wins[best] += 1
            win_score_sum += scores

        pred_phase_idx = int(np.argmax(win_wins))
        tied = np.where(win_wins == np.max(win_wins))[0]
        if len(tied) > 1:
            pred_phase_idx = int(tied[np.argmax(win_score_sum[tied])])
        pred_phase = pred_phase_idx + 1

        residuals_P[:, pred_phase_idx] -= p
        residuals_Q[:, pred_phase_idx] -= q

        row = {
            "rank_by_size": rank,
            "load_index": int(i),
            "load_name": load_names[i] if load_names is not None else f"load_{i}",
            "wins_phase1": int(win_wins[0]),
            "wins_phase2": int(win_wins[1]),
            "wins_phase3": int(win_wins[2]),
            "score_sum_phase1": float(win_score_sum[0]),
            "score_sum_phase2": float(win_score_sum[1]),
            "score_sum_phase3": float(win_score_sum[2]),
            "pred_phase": pred_phase,
        }
        if true_phase is not None:
            row["true_phase"] = int(true_phase[i])
            row["correct"] = bool(pred_phase == int(true_phase[i]))
        rows.append(row)

    return pd.DataFrame(rows), residuals_P, residuals_Q, sort_order


# ============================================================
# Paper-style Elastic-Net method from Liao et al. (2024)
# ============================================================
def aggregate_time_axis_customers_and_phases(P_loads, Pfz_W, block_minutes=None, reducer="mean"):
    """
    Aggregate user profiles (N,T) and transformer phase profiles (T,3).

    Liao et al. test 15-minute and 5-minute sampling intervals. Your source data
    are usually 1-minute. Set block_minutes=5 or 15 for a closer sampling setup.
    For active power, mean aggregation is appropriate.
    """
    P_loads = np.asarray(P_loads, dtype=float)
    Pfz_W = np.asarray(Pfz_W, dtype=float)

    if block_minutes is None or block_minutes <= 1:
        return P_loads.copy(), Pfz_W.copy()

    usable = (P_loads.shape[1] // block_minutes) * block_minutes
    if usable < block_minutes:
        raise ValueError("Not enough samples for requested aggregation.")

    P2 = P_loads[:, :usable].reshape(P_loads.shape[0], -1, block_minutes)
    F2 = Pfz_W[:usable, :].reshape(-1, block_minutes, Pfz_W.shape[1])

    if reducer == "sum":
        return np.nansum(P2, axis=2), np.nansum(F2, axis=1)
    return np.nanmean(P2, axis=2), np.nanmean(F2, axis=1)


def paper_elasticnet_phase_assignment(
    P_loads,
    Pfz_W,
    load_names=None,
    true_phase=None,
    lambda_penalty=0.0015,
    rho=0.5,
    positive=False,
    aggregate_minutes=None,
    coefficient_threshold=None,
    use_normalized_shape=False,
):
    """
    Phase-identification stage adapted from Liao et al. (2024).

    Paper model:
        P_T,phi = sum_l alpha_l,phi * P_B,l + error
        alpha_hat = argmin ||P_T,phi - alpha P_B||_2^2
                    + lambda*rho*||alpha||_1
                    + lambda*(1-rho)/2*||alpha||_2^2

    Important limitations of this adaptation:
    - It reproduces the user-phase Elastic-Net stage only.
    - The paper also uses branch-terminal active power and AMIE reasoning to infer
      transformer-phase-line-user topology. That cannot be fully reproduced here
      unless branch-terminal measurements are available.
    - The paper does not state a non-negative coefficient constraint, so the default
      here is positive=False.
    """
    if not SKLEARN_AVAILABLE:
        raise RuntimeError("scikit-learn is required for paper_elasticnet_phase_assignment.")

    P_use, F_use = aggregate_time_axis_customers_and_phases(
        P_loads, Pfz_W, block_minutes=aggregate_minutes, reducer="mean"
    )

    # Users are columns, time samples are rows, matching the paper's PB matrix usage.
    X = build_load_matrix(P_use, use_normalized_shape=False)
    Y = F_use

    if use_normalized_shape:
        X = np.column_stack([normalize_shape(X[:, i]) for i in range(X.shape[1])])
        Y = np.column_stack([normalize_shape(Y[:, ph]) for ph in range(Y.shape[1])])

    mask = np.all(np.isfinite(X), axis=1) & np.all(np.isfinite(Y), axis=1)
    Xv = X[mask]
    Yv = Y[mask]

    n_loads = P_use.shape[0]
    coef_matrix = np.zeros((n_loads, 3), dtype=float)
    fitted_phases = np.zeros_like(Y, dtype=float)
    phase_rows = []

    for ph in range(3):
        model = ElasticNet(
            alpha=lambda_penalty,
            l1_ratio=rho,
            fit_intercept=False,
            max_iter=250000,
            positive=positive,
            selection="cyclic",
            tol=1e-6,
        )
        model.fit(Xv, Yv[:, ph])
        coef = model.coef_.ravel()
        coef_matrix[:, ph] = coef
        fitted_phases[:, ph] = X @ coef
        sse = float(np.sum((Y[:, ph] - fitted_phases[:, ph]) ** 2))
        tss = float(np.sum((Y[:, ph] - np.mean(Y[:, ph])) ** 2))
        phase_rows.append({
            "phase": ph + 1,
            "sse": sse,
            "r2": 1.0 - sse / tss if tss > 1e-12 else np.nan,
            "lambda_penalty": lambda_penalty,
            "rho": rho,
            "positive": positive,
            "n_nonzero": int(np.sum(np.abs(coef) > 1e-12)),
        })

    rows = []
    for i in range(n_loads):
        coefs = coef_matrix[i, :].copy()
        pred_phase = int(np.argmax(coefs)) + 1

        if coefficient_threshold is not None and np.max(coefs) < coefficient_threshold:
            pred_phase = 0  # unassigned / low-confidence

        row = {
            "load_index": int(i),
            "load_name": load_names[i] if load_names is not None else f"load_{i}",
            "coef_phase1": float(coefs[0]),
            "coef_phase2": float(coefs[1]),
            "coef_phase3": float(coefs[2]),
            "pred_phase": pred_phase,
            "paper_lambda": lambda_penalty,
            "paper_rho": rho,
            "aggregate_minutes": aggregate_minutes,
            "load_mean_W": float(np.nanmean(P_loads[i])),
            "load_max_W": float(np.nanmax(P_loads[i])),
        }
        if true_phase is not None:
            row["true_phase"] = int(true_phase[i])
            row["correct"] = bool(pred_phase == int(true_phase[i]))
        rows.append(row)

    return pd.DataFrame(rows), coef_matrix, fitted_phases, Y - fitted_phases, pd.DataFrame(phase_rows)


# ============================================================
# Paper-style Elastic-Net P+Q extension
# NOTE: this P+Q version is an experimental extension; it is not the
# active-power-only formulation stated in Liao et al. (2024).
# ============================================================
def paper_elasticnet_phase_assignment_PQ(
    P_loads, Q_loads, Pfz_W, Qfz_var,
    load_names=None, true_phase=None,
    lambda_penalty=0.0015, rho=0.5,
    positive=False,
    alpha_p=0.5, alpha_q=0.5,
    coefficient_threshold=None,
    use_normalized_shape=False
):
    if not SKLEARN_AVAILABLE:
        raise RuntimeError("scikit-learn is required for paper_elasticnet_phase_assignment_PQ.")

    Xpq = build_load_matrix_PQ(
        P_loads, Q_loads,
        alpha_p=alpha_p, alpha_q=alpha_q,
        use_normalized_shape=use_normalized_shape
    )

    n_loads, T = np.asarray(P_loads).shape
    coef_matrix = np.zeros((n_loads, 3), dtype=float)
    fitted_p = np.zeros((T, 3), dtype=float)
    fitted_q = np.zeros((T, 3), dtype=float)
    phase_rows = []

    for ph in range(3):
        ypq = build_phase_target_PQ(
            Pfz_W[:, ph], Qfz_var[:, ph],
            alpha_p=alpha_p, alpha_q=alpha_q,
            use_normalized_shape=use_normalized_shape
        )

        mask = np.isfinite(ypq) & np.all(np.isfinite(Xpq), axis=1)
        model = ElasticNet(
            alpha=lambda_penalty,
            l1_ratio=rho,
            fit_intercept=False,
            max_iter=250000,
            positive=positive,
            selection="cyclic",
            tol=1e-6,
        )
        model.fit(Xpq[mask], ypq[mask])
        coef = model.coef_.ravel()
        coef_matrix[:, ph] = coef

        fitted_p[:, ph] = np.asarray(P_loads).T @ coef
        fitted_q[:, ph] = np.asarray(Q_loads).T @ coef

        joint_hat = Xpq @ coef
        sse = float(np.sum((ypq - joint_hat) ** 2))
        tss = float(np.sum((ypq - np.mean(ypq)) ** 2))
        phase_rows.append({
            "phase": ph + 1,
            "joint_sse": sse,
            "joint_r2": 1.0 - sse / tss if tss > 1e-12 else np.nan,
            "lambda_penalty": lambda_penalty,
            "rho": rho,
            "positive": positive,
            "n_nonzero": int(np.sum(np.abs(coef) > 1e-12)),
        })

    rows = []
    for i in range(n_loads):
        coefs = coef_matrix[i, :].copy()
        pred_phase = int(np.argmax(coefs)) + 1
        if coefficient_threshold is not None and np.max(coefs) < coefficient_threshold:
            pred_phase = 0

        row = {
            "load_index": int(i),
            "load_name": load_names[i] if load_names is not None else f"load_{i}",
            "coef_phase1": float(coefs[0]),
            "coef_phase2": float(coefs[1]),
            "coef_phase3": float(coefs[2]),
            "pred_phase": pred_phase,
            "load_mean_P": float(np.nanmean(P_loads[i])),
            "load_mean_Q": float(np.nanmean(Q_loads[i])),
        }
        if true_phase is not None:
            row["true_phase"] = int(true_phase[i])
            row["correct"] = bool(pred_phase == int(true_phase[i]))
        rows.append(row)

    return (
        pd.DataFrame(rows), coef_matrix,
        fitted_p, fitted_q,
        np.asarray(Pfz_W) - fitted_p,
        np.asarray(Qfz_var) - fitted_q,
        pd.DataFrame(phase_rows)
    )


# ============================================================
# Global methods kept
# ============================================================
# Missing-data handling copied from the original missing-data experiment.
# Partial gaps: linear interpolation; fully absent meter: zeros.
def interpolate_1d(x):
    x = np.asarray(x, dtype=float).ravel()
    idx = np.arange(len(x))
    valid = np.isfinite(x)
    if np.all(valid):
        return x.copy()
    if not np.any(valid):
        return np.zeros_like(x)
    out = x.copy()
    out[~valid] = np.interp(idx[~valid], idx[valid], x[valid])
    return out

def build_load_matrix(P_loads, use_normalized_shape=False):
    P_loads = np.asarray(P_loads, dtype=float)
    n_loads, T = P_loads.shape
    X = np.zeros((T, n_loads), dtype=float)

    for i in range(n_loads):
        x = P_loads[i].copy()
        if not np.all(np.isfinite(x)):
            x = interpolate_1d(x)
        if use_normalized_shape:
            x = normalize_shape(x)
        X[:, i] = x
    return X

def fit_global_sparse_per_phase(
    X, y, method="lasso",
    alpha=1e-3, l1_ratio=0.5, positive=True
):
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float).ravel()

    mask = np.isfinite(y) & np.all(np.isfinite(X), axis=1)
    Xv = X[mask]
    yv = y[mask]

    if method == "lasso":
        model = Lasso(alpha=alpha, fit_intercept=False, max_iter=50000, positive=positive)
    elif method == "elasticnet":
        model = ElasticNet(
            alpha=alpha,
            l1_ratio=l1_ratio,
            fit_intercept=False,
            max_iter=250000,
            tol=1e-4,
            positive=positive,
            selection="random",
            random_state=0,
        )
    else:
        raise ValueError(f"Unknown method: {method}")

    model.fit(Xv, yv)

    coef = np.zeros(X.shape[1], dtype=float)
    coef[:] = model.coef_.ravel()

    yhat = X @ coef
    sse = float(np.sum((y - yhat) ** 2))
    tss = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - sse / tss if tss > 1e-12 else np.nan
    return coef, yhat, sse, r2

def global_sparse_phase_assignment(
    P_loads, Pfz_W, load_names=None, true_phase=None,
    method="lasso", alpha=1e-3, l1_ratio=0.5, positive=True,
    use_normalized_shape=False
):
    P_loads = np.asarray(P_loads, dtype=float)
    Pfz_W = np.asarray(Pfz_W, dtype=float)

    X = build_load_matrix(P_loads, use_normalized_shape=use_normalized_shape)
    n_loads, T = P_loads.shape

    coef_matrix = np.zeros((n_loads, 3), dtype=float)
    fitted_phases = np.zeros((T, 3), dtype=float)
    phase_rows = []

    for ph in range(3):
        coef, yhat, sse, r2 = fit_global_sparse_per_phase(
            X=X, y=Pfz_W[:, ph], method=method, alpha=alpha,
            l1_ratio=l1_ratio, positive=positive
        )
        coef_matrix[:, ph] = coef
        fitted_phases[:, ph] = yhat
        phase_rows.append({
            "phase": ph + 1,
            "sse": sse,
            "r2": r2,
            "n_nonzero": int(np.sum(np.abs(coef) > 1e-12))
        })

    residuals = Pfz_W - fitted_phases

    rows = []
    for i in range(n_loads):
        c1, c2, c3 = coef_matrix[i, 0], coef_matrix[i, 1], coef_matrix[i, 2]
        pred_phase = int(np.argmax([c1, c2, c3])) + 1

        row = {
            "load_index": int(i),
            "load_name": load_names[i] if load_names is not None else f"load_{i}",
            "coef_phase1": float(c1),
            "coef_phase2": float(c2),
            "coef_phase3": float(c3),
            "pred_phase": pred_phase,
            "load_mean_W": float(np.mean(P_loads[i])),
            "load_max_W": float(np.max(P_loads[i])),
        }
        if true_phase is not None:
            row["true_phase"] = int(true_phase[i])
            row["correct"] = bool(pred_phase == int(true_phase[i]))
        rows.append(row)

    return pd.DataFrame(rows), coef_matrix, fitted_phases, residuals, pd.DataFrame(phase_rows)

def estimate_noise_variance(y):
    y = np.asarray(y, dtype=float).ravel()
    y = y[np.isfinite(y)]
    if len(y) < 3:
        return 1.0
    v = float(np.var(y))
    if not np.isfinite(v) or v < 1e-12:
        v = 1.0
    return v

def bayesian_linear_regression_posterior_mean(
    X, y, lambda_prior=1.0, noise_var=None, positive=False
):
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float).ravel()

    mask = np.isfinite(y) & np.all(np.isfinite(X), axis=1)
    Xv = X[mask]
    yv = y[mask]

    if Xv.shape[0] < 3:
        coef = np.zeros(X.shape[1], dtype=float)
        yhat = X @ coef
        return coef, yhat, np.inf, np.nan

    if noise_var is None:
        noise_var = estimate_noise_variance(yv)

    XtX = Xv.T @ Xv
    Xty = Xv.T @ yv

    A = XtX / noise_var + lambda_prior * np.eye(Xv.shape[1], dtype=float)
    b = Xty / noise_var

    try:
        coef = np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        coef = np.linalg.pinv(A) @ b

    if positive:
        coef = np.maximum(coef, 0.0)

    yhat = X @ coef
    sse = float(np.sum((y - yhat) ** 2))
    tss = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - sse / tss if tss > 1e-12 else np.nan
    return coef, yhat, sse, r2

def global_bayesian_phase_assignment(
    P_loads, Pfz_W, load_names=None, true_phase=None,
    lambda_prior=1.0, noise_var=None, positive=True,
    use_normalized_shape=False
):
    X = build_load_matrix(P_loads, use_normalized_shape=use_normalized_shape)
    n_loads, T = P_loads.shape

    coef_matrix = np.zeros((n_loads, 3), dtype=float)
    fitted_phases = np.zeros((T, 3), dtype=float)
    phase_rows = []

    for ph in range(3):
        nv = noise_var if noise_var is not None else estimate_noise_variance(Pfz_W[:, ph])
        coef, yhat, sse, r2 = bayesian_linear_regression_posterior_mean(
            X=X, y=Pfz_W[:, ph], lambda_prior=lambda_prior, noise_var=nv, positive=positive
        )
        coef_matrix[:, ph] = coef
        fitted_phases[:, ph] = yhat
        phase_rows.append({
            "phase": ph + 1,
            "sse": sse,
            "r2": r2,
            "noise_var": nv,
            "n_nonzero": int(np.sum(np.abs(coef) > 1e-12))
        })

    residuals = Pfz_W - fitted_phases

    rows = []
    for i in range(n_loads):
        c1, c2, c3 = coef_matrix[i, 0], coef_matrix[i, 1], coef_matrix[i, 2]
        pred_phase = int(np.argmax([c1, c2, c3])) + 1
        row = {
            "load_index": int(i),
            "load_name": load_names[i] if load_names is not None else f"load_{i}",
            "coef_phase1": float(c1),
            "coef_phase2": float(c2),
            "coef_phase3": float(c3),
            "pred_phase": pred_phase,
            "load_mean_W": float(np.mean(P_loads[i])),
            "load_max_W": float(np.max(P_loads[i])),
        }
        if true_phase is not None:
            row["true_phase"] = int(true_phase[i])
            row["correct"] = bool(pred_phase == int(true_phase[i]))
        rows.append(row)

    return pd.DataFrame(rows), coef_matrix, fitted_phases, residuals, pd.DataFrame(phase_rows)

# ============================================================
# Global P+Q methods kept
# ============================================================
def build_load_matrix_PQ(
    P_loads, Q_loads, alpha_p=0.5, alpha_q=0.5, use_normalized_shape=False
):
    P_loads = np.asarray(P_loads, dtype=float)
    Q_loads = np.asarray(Q_loads, dtype=float)

    n_loads, T = P_loads.shape
    Xp = np.zeros((T, n_loads), dtype=float)
    Xq = np.zeros((T, n_loads), dtype=float)

    for i in range(n_loads):
        p = P_loads[i].copy()
        q = Q_loads[i].copy()
        if not np.all(np.isfinite(p)):
            p = interpolate_1d(p)
        if not np.all(np.isfinite(q)):
            q = interpolate_1d(q)

        if use_normalized_shape:
            p = normalize_shape(p)
            q = normalize_shape(q)

        Xp[:, i] = np.sqrt(alpha_p) * p
        Xq[:, i] = np.sqrt(alpha_q) * q

    return np.vstack([Xp, Xq])

def build_phase_target_PQ(
    Pfz_col, Qfz_col, alpha_p=0.5, alpha_q=0.5, use_normalized_shape=False
):
    p = np.asarray(Pfz_col, dtype=float).ravel()
    q = np.asarray(Qfz_col, dtype=float).ravel()

    if use_normalized_shape:
        p = normalize_shape(p)
        q = normalize_shape(q)

    return np.concatenate([
        np.sqrt(alpha_p) * p,
        np.sqrt(alpha_q) * q
    ])

def global_sparse_phase_assignment_PQ(
    P_loads, Q_loads, Pfz_W, Qfz_var, load_names=None, true_phase=None,
    method="lasso", alpha=1e-2, l1_ratio=0.7, positive=True,
    alpha_p=0.5, alpha_q=0.5, use_normalized_shape=False
):
    Xpq = build_load_matrix_PQ(
        P_loads, Q_loads, alpha_p=alpha_p, alpha_q=alpha_q,
        use_normalized_shape=use_normalized_shape
    )

    n_loads, T = P_loads.shape
    coef_matrix = np.zeros((n_loads, 3), dtype=float)
    fitted_p = np.zeros((T, 3), dtype=float)
    fitted_q = np.zeros((T, 3), dtype=float)
    phase_rows = []

    for ph in range(3):
        ypq = build_phase_target_PQ(
            Pfz_W[:, ph], Qfz_var[:, ph],
            alpha_p=alpha_p, alpha_q=alpha_q,
            use_normalized_shape=use_normalized_shape
        )

        coef, _, sse, r2 = fit_global_sparse_per_phase(
            X=Xpq, y=ypq, method=method, alpha=alpha,
            l1_ratio=l1_ratio, positive=positive
        )

        coef_matrix[:, ph] = coef
        fitted_p[:, ph] = np.asarray(P_loads).T @ coef
        fitted_q[:, ph] = np.asarray(Q_loads).T @ coef

        phase_rows.append({
            "phase": ph + 1,
            "joint_sse": sse,
            "joint_r2": r2,
            "n_nonzero": int(np.sum(np.abs(coef) > 1e-12))
        })

    residuals_p = Pfz_W - fitted_p
    residuals_q = Qfz_var - fitted_q

    rows = []
    for i in range(n_loads):
        c1, c2, c3 = coef_matrix[i, 0], coef_matrix[i, 1], coef_matrix[i, 2]
        pred_phase = int(np.argmax([c1, c2, c3])) + 1
        row = {
            "load_index": int(i),
            "load_name": load_names[i] if load_names is not None else f"load_{i}",
            "coef_phase1": float(c1),
            "coef_phase2": float(c2),
            "coef_phase3": float(c3),
            "pred_phase": pred_phase,
            "load_mean_P": float(np.mean(P_loads[i])),
            "load_mean_Q": float(np.mean(Q_loads[i])),
        }
        if true_phase is not None:
            row["true_phase"] = int(true_phase[i])
            row["correct"] = bool(pred_phase == int(true_phase[i]))
        rows.append(row)

    return pd.DataFrame(rows), coef_matrix, fitted_p, fitted_q, residuals_p, residuals_q, pd.DataFrame(phase_rows)

def global_bayesian_phase_assignment_PQ(
    P_loads, Q_loads, Pfz_W, Qfz_var, load_names=None, true_phase=None,
    lambda_prior=1.0, noise_var=None, positive=True,
    alpha_p=0.5, alpha_q=0.5, use_normalized_shape=False
):
    Xpq = build_load_matrix_PQ(
        P_loads, Q_loads, alpha_p=alpha_p, alpha_q=alpha_q,
        use_normalized_shape=use_normalized_shape
    )

    n_loads, T = P_loads.shape
    coef_matrix = np.zeros((n_loads, 3), dtype=float)
    fitted_p = np.zeros((T, 3), dtype=float)
    fitted_q = np.zeros((T, 3), dtype=float)
    phase_rows = []

    for ph in range(3):
        ypq = build_phase_target_PQ(
            Pfz_W[:, ph], Qfz_var[:, ph],
            alpha_p=alpha_p, alpha_q=alpha_q,
            use_normalized_shape=use_normalized_shape
        )

        nv = noise_var if noise_var is not None else estimate_noise_variance(ypq)

        coef, _, sse, r2 = bayesian_linear_regression_posterior_mean(
            X=Xpq, y=ypq, lambda_prior=lambda_prior, noise_var=nv, positive=positive
        )

        coef_matrix[:, ph] = coef
        fitted_p[:, ph] = np.asarray(P_loads).T @ coef
        fitted_q[:, ph] = np.asarray(Q_loads).T @ coef

        phase_rows.append({
            "phase": ph + 1,
            "joint_sse": sse,
            "joint_r2": r2,
            "noise_var": nv,
            "n_nonzero": int(np.sum(np.abs(coef) > 1e-12))
        })

    residuals_p = Pfz_W - fitted_p
    residuals_q = Qfz_var - fitted_q

    rows = []
    for i in range(n_loads):
        c1, c2, c3 = coef_matrix[i, 0], coef_matrix[i, 1], coef_matrix[i, 2]
        pred_phase = int(np.argmax([c1, c2, c3])) + 1
        row = {
            "load_index": int(i),
            "load_name": load_names[i] if load_names is not None else f"load_{i}",
            "coef_phase1": float(c1),
            "coef_phase2": float(c2),
            "coef_phase3": float(c3),
            "pred_phase": pred_phase,
            "load_mean_P": float(np.mean(P_loads[i])),
            "load_mean_Q": float(np.mean(Q_loads[i])),
        }
        if true_phase is not None:
            row["true_phase"] = int(true_phase[i])
            row["correct"] = bool(pred_phase == int(true_phase[i]))
        rows.append(row)

    return pd.DataFrame(rows), coef_matrix, fitted_p, fitted_q, residuals_p, residuals_q, pd.DataFrame(phase_rows)

# ============================================================
# Comparison helpers
# ============================================================
def accuracy_from_df(df):
    if df is None or len(df) == 0:
        return np.nan
    if "true_phase" not in df.columns or "pred_phase" not in df.columns:
        return np.nan
    return float(np.mean(df["pred_phase"] == df["true_phase"]))

def make_comparison_row(method_name, df, win_len=np.nan, win_step=np.nan, category="P_only"):
    return {
        "category": category,
        "method": method_name,
        "accuracy": accuracy_from_df(df),
        "n_loads": len(df) if df is not None else 0,
        "win_len": win_len,
        "win_step": win_step
    }

def finalize_comparison_df(rows):
    df = pd.DataFrame(rows)
    if len(df) == 0:
        return df
    return df.sort_values(
        by=["category", "accuracy", "method"],
        ascending=[True, False, True]
    ).reset_index(drop=True)

# ============================================================
# Plot helpers
# ============================================================
def get_top_load_indices(P_loads, top_k=5, sort_by="mean"):
    if sort_by == "max":
        sizes = np.nanmax(P_loads, axis=1)
    else:
        sizes = np.nanmean(P_loads, axis=1)
    sort_order = np.argsort(-sizes)
    return sort_order[:top_k], sizes

def get_top_load_indices_Q(Q_loads, top_k=5, sort_by="mean"):
    if sort_by == "max":
        sizes = np.nanmax(Q_loads, axis=1)
    else:
        sizes = np.nanmean(Q_loads, axis=1)
    sort_order = np.argsort(-sizes)
    return sort_order[:top_k], sizes

def plot_each_phase_with_all_loads(P_loads, Pfz_W, alpha_loads=0.10):
    n_loads, T = P_loads.shape
    t = np.arange(T)

    for ph in range(3):
        plt.figure(figsize=(14, 6))
        for i in range(n_loads):
            plt.plot(t, P_loads[i], color="gray", alpha=alpha_loads, linewidth=0.8)

        plt.plot(t, Pfz_W[:, ph], color="red", linewidth=2.5, label=f"Transformer phase {ph+1}")
        plt.title(f"Transformer Phase {ph+1} with All Loads")
        plt.xlabel("15-minute interval")
        plt.ylabel("Power (W)")
        plt.grid(True)
        plt.legend()
        plt.tight_layout()
        plt.show()

def plot_top_loads_vs_all_phases(P_loads, Pfz_W, load_names=None, top_k=5, sort_by="mean"):
    _, T = P_loads.shape
    t = np.arange(T)
    top_idx, sizes = get_top_load_indices(P_loads, top_k=top_k, sort_by=sort_by)

    for rank, i in enumerate(top_idx, start=1):
        plt.figure(figsize=(14, 6))
        name = load_names[i] if load_names is not None else f"load_{i}"

        plt.plot(t, P_loads[i], linewidth=2.5, label=f"Load index={i}, name={name}")
        plt.plot(t, Pfz_W[:, 0], linestyle="--", linewidth=1.5, label="Phase 1")
        plt.plot(t, Pfz_W[:, 1], linestyle="--", linewidth=1.5, label="Phase 2")
        plt.plot(t, Pfz_W[:, 2], linestyle="--", linewidth=1.5, label="Phase 3")

        plt.title(f"Top Load #{rank} | load_index={i} | {name} | {sort_by}={sizes[i]:.2f}")
        plt.xlabel("15-minute interval")
        plt.ylabel("Power (W)")
        plt.grid(True)
        plt.legend()
        plt.tight_layout()
        plt.show()

def plot_top_loads_vs_all_phases_normalized(P_loads, Pfz_W, load_names=None, top_k=5, sort_by="mean"):
    _, T = P_loads.shape
    t = np.arange(T)
    top_idx, sizes = get_top_load_indices(P_loads, top_k=top_k, sort_by=sort_by)

    for rank, i in enumerate(top_idx, start=1):
        plt.figure(figsize=(14, 6))
        name = load_names[i] if load_names is not None else f"load_{i}"

        plt.plot(t, zscore_curve(P_loads[i]), linewidth=2.5, label=f"Load index={i}, name={name}")
        plt.plot(t, zscore_curve(Pfz_W[:, 0]), linestyle="--", linewidth=1.5, label="Phase 1")
        plt.plot(t, zscore_curve(Pfz_W[:, 1]), linestyle="--", linewidth=1.5, label="Phase 2")
        plt.plot(t, zscore_curve(Pfz_W[:, 2]), linestyle="--", linewidth=1.5, label="Phase 3")

        plt.title(f"Top Load #{rank} | load_index={i} | {name} | Normalized | {sort_by}={sizes[i]:.2f}")
        plt.xlabel("15-minute interval")
        plt.ylabel("Normalized value")
        plt.grid(True)
        plt.legend()
        plt.tight_layout()
        plt.show()

def plot_top_Qloads_vs_all_Qphases(Q_loads, Qfz_var, load_names=None, top_k=5, sort_by="mean"):
    _, T = Q_loads.shape
    t = np.arange(T)
    top_idx, sizes = get_top_load_indices_Q(Q_loads, top_k=top_k, sort_by=sort_by)

    for rank, i in enumerate(top_idx, start=1):
        plt.figure(figsize=(14, 6))
        name = load_names[i] if load_names is not None else f"load_{i}"

        plt.plot(t, Q_loads[i], linewidth=2.5, label=f"Load index={i}, name={name}")
        plt.plot(t, Qfz_var[:, 0], linestyle="--", linewidth=1.5, label="Q phase 1")
        plt.plot(t, Qfz_var[:, 1], linestyle="--", linewidth=1.5, label="Q phase 2")
        plt.plot(t, Qfz_var[:, 2], linestyle="--", linewidth=1.5, label="Q phase 3")

        plt.title(f"Top Q Load #{rank} | load_index={i} | {name} | {sort_by}={sizes[i]:.2f}")
        plt.xlabel("15-minute interval")
        plt.ylabel("Reactive Power (var)")
        plt.grid(True)
        plt.legend()
        plt.tight_layout()
        plt.show()

def plot_top_Qloads_vs_all_Qphases_normalized(Q_loads, Qfz_var, load_names=None, top_k=5, sort_by="mean"):
    _, T = Q_loads.shape
    t = np.arange(T)
    top_idx, sizes = get_top_load_indices_Q(Q_loads, top_k=top_k, sort_by=sort_by)

    for rank, i in enumerate(top_idx, start=1):
        plt.figure(figsize=(14, 6))
        name = load_names[i] if load_names is not None else f"load_{i}"

        plt.plot(t, zscore_curve(Q_loads[i]), linewidth=2.5, label=f"Load index={i}, name={name}")
        plt.plot(t, zscore_curve(Qfz_var[:, 0]), linestyle="--", linewidth=1.5, label="Q phase 1")
        plt.plot(t, zscore_curve(Qfz_var[:, 1]), linestyle="--", linewidth=1.5, label="Q phase 2")
        plt.plot(t, zscore_curve(Qfz_var[:, 2]), linestyle="--", linewidth=1.5, label="Q phase 3")

        plt.title(f"Top Q Load #{rank} | load_index={i} | {name} | Normalized | {sort_by}={sizes[i]:.2f}")
        plt.xlabel("15-minute interval")
        plt.ylabel("Normalized value")
        plt.grid(True)
        plt.legend()
        plt.tight_layout()
        plt.show()

def compute_window_correlation_debug(P_one_load, Pfz_W, win_len=60, step=15, use_normalized_shape=False):
    P_one_load = np.asarray(P_one_load, dtype=float)
    Pfz_W = np.asarray(Pfz_W, dtype=float)

    T = len(P_one_load)
    starts = build_starts(T, win_len, step)

    rows = []
    for w, s in enumerate(starts):
        e = s + win_len
        p_win = P_one_load[s:e]

        if use_normalized_shape:
            p_for_corr = normalize_shape(p_win)
            p1 = normalize_shape(Pfz_W[s:e, 0])
            p2 = normalize_shape(Pfz_W[s:e, 1])
            p3 = normalize_shape(Pfz_W[s:e, 2])
        else:
            p_for_corr = p_win
            p1 = Pfz_W[s:e, 0]
            p2 = Pfz_W[s:e, 1]
            p3 = Pfz_W[s:e, 2]

        c1 = safe_corr(p_for_corr, p1)
        c2 = safe_corr(p_for_corr, p2)
        c3 = safe_corr(p_for_corr, p3)
        winner = int(np.argmax([c1, c2, c3])) + 1

        rows.append({
            "window_idx": w,
            "start": s,
            "end": e,
            "corr_phase1": c1,
            "corr_phase2": c2,
            "corr_phase3": c3,
            "winner_phase": winner
        })

    return pd.DataFrame(rows)

def plot_window_correlation_debug(P_one_load, Pfz_W, load_name="", win_len=60, step=15, use_normalized_shape=False):
    dbg = compute_window_correlation_debug(
        P_one_load=P_one_load,
        Pfz_W=Pfz_W,
        win_len=win_len,
        step=step,
        use_normalized_shape=use_normalized_shape
    )

    x = dbg["window_idx"].to_numpy()

    plt.figure(figsize=(14, 6))
    plt.plot(x, dbg["corr_phase1"], label="Phase 1 corr", marker="o", linewidth=1.5)
    plt.plot(x, dbg["corr_phase2"], label="Phase 2 corr", marker="o", linewidth=1.5)
    plt.plot(x, dbg["corr_phase3"], label="Phase 3 corr", marker="o", linewidth=1.5)
    plt.title(f"Window-by-window correlation scores: {load_name}")
    plt.xlabel("Window index")
    plt.ylabel("Correlation")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(14, 3.5))
    plt.step(x, dbg["winner_phase"], where="mid")
    plt.yticks([1, 2, 3])
    plt.title(f"Winning phase per window: {load_name}")
    plt.xlabel("Window index")
    plt.ylabel("Winner")
    plt.grid(True)
    plt.tight_layout()
    plt.show()

def plot_method_comparison_bar(df, title="Accuracy Comparison of Methods"):
    plt.figure(figsize=(12, 5))
    plt.bar(df["method"], df["accuracy"])
    plt.title(title)
    plt.ylabel("Accuracy")
    plt.ylim(0, 1.05)
    plt.grid(True, axis="y")
    plt.xticks(rotation=35, ha="right")
    plt.tight_layout()
    plt.show()

# ============================================================
# Summary helper
# ============================================================
def summarize_top_loads_with_predicted_phases(
    P_loads,
    loads_df,
    phase_assignment_df,
    phase_assignment_window_df,
    phase_assignment_PQ_df,
    phase_assignment_window_PQ_df,
    top_k=5,
    sort_by="mean"
):
    top_idx, sizes = get_top_load_indices(P_loads, top_k=top_k, sort_by=sort_by)

    top_rows = []
    for rank, i in enumerate(top_idx, start=1):
        load_name = loads_df.iloc[i]["load_name"]

        row = {
            "rank": rank,
            "load_index": int(i),
            "load_name": load_name,
            f"{sort_by}_size": float(sizes[i]),
        }

        match_full = phase_assignment_df.loc[phase_assignment_df["load_index"] == i]
        row["pred_phase_P_fullcorr"] = int(match_full.iloc[0]["pred_phase"]) if len(match_full) > 0 else np.nan

        match_win = phase_assignment_window_df.loc[phase_assignment_window_df["load_index"] == i]
        row["pred_phase_P_windowvote"] = int(match_win.iloc[0]["pred_phase"]) if len(match_win) > 0 else np.nan

        match_pq_full = phase_assignment_PQ_df.loc[phase_assignment_PQ_df["load_index"] == i]
        row["pred_phase_PQ_fullcorr"] = int(match_pq_full.iloc[0]["pred_phase"]) if len(match_pq_full) > 0 else np.nan

        match_pq_win = phase_assignment_window_PQ_df.loc[phase_assignment_window_PQ_df["load_index"] == i]
        row["pred_phase_PQ_windowvote"] = int(match_pq_win.iloc[0]["pred_phase"]) if len(match_pq_win) > 0 else np.nan

        if "true_phase" in loads_df.columns:
            row["true_phase"] = int(loads_df.iloc[i]["true_phase"])

        top_rows.append(row)

    return pd.DataFrame(top_rows)
# ============================================================
# Wavelet-based phase identification method
# Adapted to phase identification from García et al. (2025):
#   - Haar DWT
#   - 2 decomposition levels
#   - Detail coefficients only
#   - Pearson correlation between customer and phase/feeder DWT features
#   - Iterative subtraction of already-identified customer features
#
# In the original paper this is feeder+phase topology identification using hourly
# active-energy measurements. Here it is adapted to your available transformer
# phase setting, so it identifies only phase 1/2/3.
# ============================================================
def aggregate_profiles_by_minutes(arr, block_minutes=None, reducer="mean"):
    """
    Optionally aggregate 1-minute profiles into coarser profiles.

    If block_minutes=None, returns the original array.
    If block_minutes=60, 1440 one-minute samples become 24 hourly samples.

    For power profiles, mean aggregation is usually appropriate. If your input is
    already incremental energy, use reducer="sum".
    """
    x = np.asarray(arr, dtype=float)
    if block_minutes is None:
        return x.copy()
    if block_minutes <= 1:
        return x.copy()

    if x.ndim == 1:
        usable = (len(x) // block_minutes) * block_minutes
        x2 = x[:usable].reshape(-1, block_minutes)
        return np.nanmean(x2, axis=1) if reducer == "mean" else np.nansum(x2, axis=1)

    if x.ndim == 2:
        # customers: (N,T) or transformer: (T,3)
        if x.shape[0] < x.shape[1]:
            # assume (N,T)
            usable = (x.shape[1] // block_minutes) * block_minutes
            x2 = x[:, :usable].reshape(x.shape[0], -1, block_minutes)
            return np.nanmean(x2, axis=2) if reducer == "mean" else np.nansum(x2, axis=2)
        else:
            # assume (T,3)
            usable = (x.shape[0] // block_minutes) * block_minutes
            x2 = x[:usable, :].reshape(-1, block_minutes, x.shape[1])
            return np.nanmean(x2, axis=1) if reducer == "mean" else np.nansum(x2, axis=1)

    raise ValueError("arr must be 1D or 2D")


def haar_dwt_detail_features(signal, levels=2):
    """
    Return concatenated Haar DWT detail coefficients.

    This avoids requiring PyWavelets. It uses the standard orthonormal Haar pair:
        approximation = (x[0] + x[1]) / sqrt(2)
        detail        = (x[0] - x[1]) / sqrt(2)

    If the length is odd at any level, the last value is repeated to make it even.
    """
    x = np.asarray(signal, dtype=float).ravel()

    # Replace NaN/inf with the finite mean so the DWT/correlation does not fail.
    finite = np.isfinite(x)
    if not np.any(finite):
        # A fully missing NTL meter still needs the same DWT feature length
        # as every other meter; zero input gives zero Haar detail coefficients.
        x = np.zeros_like(x)
        finite = np.ones_like(finite, dtype=bool)
    fill = float(np.nanmean(x[finite]))
    x = np.where(np.isfinite(x), x, fill)

    details = []
    approx = x.copy()
    sqrt2 = np.sqrt(2.0)

    for _ in range(int(levels)):
        if len(approx) < 2:
            break
        if len(approx) % 2 == 1:
            approx = np.append(approx, approx[-1])
        even = approx[0::2]
        odd = approx[1::2]
        detail = (even - odd) / sqrt2
        approx = (even + odd) / sqrt2
        details.append(detail)

    if not details:
        return np.zeros_like(x, dtype=float)
    return np.concatenate(details)


def build_wavelet_feature_matrix_profiles(P_loads, Pfz_W, levels=2, aggregate_minutes=None):
    """
    Build DWT feature matrices for customers and transformer phases.

    Returns
    -------
    C_dwt : ndarray, shape (n_customers, n_features)
    F_dwt : ndarray, shape (3, n_features)
    """
    P_use = aggregate_profiles_by_minutes(P_loads, aggregate_minutes, reducer="mean")
    F_use = aggregate_profiles_by_minutes(Pfz_W, aggregate_minutes, reducer="mean")

    C_dwt = np.vstack([haar_dwt_detail_features(P_use[i], levels=levels) for i in range(P_use.shape[0])])
    F_dwt = np.vstack([haar_dwt_detail_features(F_use[:, ph], levels=levels) for ph in range(3)])
    return C_dwt, F_dwt


def wavelet_similarity_score(corrs):
    """
    Same idea as the paper's score:
        score = max(correlation) + distance between best and second-best
    For scalar correlations, Euclidean distance is abs(best - second_best).
    """
    c = np.asarray(corrs, dtype=float)
    if len(c) == 0:
        return -np.inf
    order = np.sort(c)
    best = order[-1]
    second = order[-2] if len(order) >= 2 else 0.0
    return float(best + abs(best - second))


def wavelet_phase_assignment(
    P_loads,
    Pfz_W,
    load_names=None,
    true_phase=None,
    levels=2,
    aggregate_minutes=None
):
    """
    Wavelet-based phase identification adapted from García et al. (2025).

    Important adaptation:
    - The paper identifies feeder+phase topology. Your dataset has one transformer
      with three phase aggregate measurements, so this implementation identifies
      phase only.
    - The paper uses active energy; this code uses your P_loads/Pfz_W time series.
      If P_loads are power profiles, correlation-based assignment still works on
      the profile shape. For a closer hourly-paper setting, set
      WAVELET_AGGREGATE_MINUTES = 60.
    """
    P_loads = np.asarray(P_loads, dtype=float)
    Pfz_W = np.asarray(Pfz_W, dtype=float)
    n_loads, T = P_loads.shape
    if Pfz_W.shape != (T, 3):
        raise ValueError(f"Pfz_W must have shape ({T},3), got {Pfz_W.shape}")

    C_dwt, F_dwt_original = build_wavelet_feature_matrix_profiles(
        P_loads=P_loads,
        Pfz_W=Pfz_W,
        levels=levels,
        aggregate_minutes=aggregate_minutes
    )

    # Working copy, as in the paper: identified customer features are removed.
    F_work = F_dwt_original.copy()
    unidentified = set(range(n_loads))
    rows = []
    X_assign = np.zeros((3, n_loads), dtype=float)

    rank = 0
    while unidentified:
        best_customer = None
        best_corrs = None
        best_score = -np.inf

        for i in list(unidentified):
            corrs = np.array([safe_corr(C_dwt[i], F_work[ph]) for ph in range(3)], dtype=float)
            score = wavelet_similarity_score(corrs)
            if score > best_score:
                best_score = score
                best_customer = i
                best_corrs = corrs

        rank += 1
        pred_phase_idx = int(np.argmax(best_corrs))
        pred_phase = pred_phase_idx + 1
        i = best_customer

        X_assign[pred_phase_idx, i] = 1.0

        row = {
            "rank_by_wavelet_score": rank,
            "load_index": int(i),
            "load_name": load_names[i] if load_names is not None else f"load_{i}",
            "wavelet_score": float(best_score),
            "corr_phase1": float(best_corrs[0]),
            "corr_phase2": float(best_corrs[1]),
            "corr_phase3": float(best_corrs[2]),
            "pred_phase": pred_phase,
            "load_mean_W": float(np.nanmean(P_loads[i])),
            "load_max_W": float(np.nanmax(P_loads[i])),
        }
        if true_phase is not None:
            row["true_phase"] = int(true_phase[i])
            row["correct"] = bool(pred_phase == int(true_phase[i]))
        rows.append(row)

        # Remove this customer's DWT features from the predicted phase working features.
        # This is the phase-only equivalent of F_C^DWT = F_G^DWT - X_G C_G^DWT.
        F_work[pred_phase_idx, :] = F_work[pred_phase_idx, :] - C_dwt[i, :]
        unidentified.remove(i)

    return pd.DataFrame(rows), X_assign, C_dwt, F_dwt_original, F_work


# ============================================================
# Wavelet P+Q extension
# ============================================================
def build_wavelet_feature_matrix_profiles_PQ(
    P_loads, Q_loads, Pfz_W, Qfz_var,
    levels=2, aggregate_minutes=None
):
    C_p, F_p = build_wavelet_feature_matrix_profiles(
        P_loads, Pfz_W, levels=levels, aggregate_minutes=aggregate_minutes
    )
    C_q, F_q = build_wavelet_feature_matrix_profiles(
        Q_loads, Qfz_var, levels=levels, aggregate_minutes=aggregate_minutes
    )
    return C_p, C_q, F_p, F_q


def wavelet_phase_assignment_PQ(
    P_loads, Q_loads, Pfz_W, Qfz_var,
    load_names=None, true_phase=None,
    levels=2, aggregate_minutes=None,
    alpha_p=0.5, alpha_q=0.5
):
    """
    P+Q extension of the Haar-DWT iterative phase-identification method.

    For each customer/phase candidate:
        corr_combined = alpha_p*corr(DWT(P_customer), DWT(P_phase))
                      + alpha_q*corr(DWT(Q_customer), DWT(Q_phase))

    The combined phase correlations are then passed to the same wavelet
    similarity/ranking rule used by the P-only implementation.
    """
    P_loads = np.asarray(P_loads, dtype=float)
    Q_loads = np.asarray(Q_loads, dtype=float)
    Pfz_W = np.asarray(Pfz_W, dtype=float)
    Qfz_var = np.asarray(Qfz_var, dtype=float)

    n_loads, T = P_loads.shape
    if Q_loads.shape != (n_loads, T):
        raise ValueError("Q_loads must have same shape as P_loads")
    if Pfz_W.shape != (T, 3) or Qfz_var.shape != (T, 3):
        raise ValueError("Transformer P/Q arrays must have shape (T,3)")

    C_p, C_q, F_p_original, F_q_original = build_wavelet_feature_matrix_profiles_PQ(
        P_loads, Q_loads, Pfz_W, Qfz_var,
        levels=levels, aggregate_minutes=aggregate_minutes
    )

    F_p_work = F_p_original.copy()
    F_q_work = F_q_original.copy()

    unidentified = set(range(n_loads))
    X_assign = np.zeros((3, n_loads), dtype=float)
    rows = []
    rank = 0

    while unidentified:
        best_customer = None
        best_combined_corrs = None
        best_corrs_p = None
        best_corrs_q = None
        best_score = -np.inf

        for i in list(unidentified):
            corr_p = np.array(
                [safe_corr(C_p[i], F_p_work[ph]) for ph in range(3)],
                dtype=float
            )
            corr_q = np.array(
                [safe_corr(C_q[i], F_q_work[ph]) for ph in range(3)],
                dtype=float
            )
            combined_corrs = alpha_p * corr_p + alpha_q * corr_q
            score = wavelet_similarity_score(combined_corrs)

            if score > best_score:
                best_score = score
                best_customer = i
                best_combined_corrs = combined_corrs
                best_corrs_p = corr_p
                best_corrs_q = corr_q

        rank += 1
        i = best_customer
        pred_phase_idx = int(np.argmax(best_combined_corrs))
        pred_phase = pred_phase_idx + 1
        X_assign[pred_phase_idx, i] = 1.0

        row = {
            "rank_by_wavelet_score": rank,
            "load_index": int(i),
            "load_name": load_names[i] if load_names is not None else f"load_{i}",
            "wavelet_score": float(best_score),
            "combined_corr_phase1": float(best_combined_corrs[0]),
            "combined_corr_phase2": float(best_combined_corrs[1]),
            "combined_corr_phase3": float(best_combined_corrs[2]),
            "corrP_phase1": float(best_corrs_p[0]),
            "corrP_phase2": float(best_corrs_p[1]),
            "corrP_phase3": float(best_corrs_p[2]),
            "corrQ_phase1": float(best_corrs_q[0]),
            "corrQ_phase2": float(best_corrs_q[1]),
            "corrQ_phase3": float(best_corrs_q[2]),
            "pred_phase": pred_phase,
            "load_mean_P": float(np.nanmean(P_loads[i])),
            "load_mean_Q": float(np.nanmean(Q_loads[i])),
        }
        if true_phase is not None:
            row["true_phase"] = int(true_phase[i])
            row["correct"] = bool(pred_phase == int(true_phase[i]))
        rows.append(row)

        # Remove both P and Q DWT customer features from the selected phase.
        F_p_work[pred_phase_idx, :] -= C_p[i, :]
        F_q_work[pred_phase_idx, :] -= C_q[i, :]
        unidentified.remove(i)

    return (
        pd.DataFrame(rows), X_assign,
        C_p, C_q,
        F_p_original, F_q_original,
        F_p_work, F_q_work
    )


def extract_true_phases_from_dss(dss_path):
    """
    Extract phase number from OpenDSS Load definitions.

    Handles:
        bus1=650.1
        bus1=650.2
        bus1=650.3

    and also:
        bus1=650.1.4
        bus1=650.2.4
        bus1=650.3.4

    where .4 is neutral.

    Returns
    -------
    dict
        {
            load_name_lower: phase_int
        }
    """

    phase_map = {}

    with open(dss_path, "r") as f:
        lines = f.readlines()

    # =========================================================
    # DEBUG: print sample load lines
    # =========================================================
    print("\nSample DSS load lines:")

    count = 0

    for line in lines:

        if line.strip().lower().startswith("new load."):

            print(line.strip())

            count += 1

            if count >= 10:
                break

    # =========================================================
    # Parse all load definitions
    # =========================================================
    for line in lines:

        s = line.strip()

        if len(s) == 0:
            continue

        s_low = s.lower()

        if not s_low.startswith("new load."):
            continue

        # -----------------------------------------------------
        # Extract load name
        # -----------------------------------------------------
        m_name = re.search(r"new\s+load\.([^\s]+)", s_low)

        if m_name is None:
            continue

        load_name = m_name.group(1).strip()

        # -----------------------------------------------------
        # Extract bus1
        # Example:
        #   bus1=650.1
        #   bus1=650.2.4
        # -----------------------------------------------------
        m_bus = re.search(r"bus1\s*=\s*([^\s]+)", s_low)

        if m_bus is None:
            continue

        bus1 = m_bus.group(1)

        parts = bus1.split(".")

        # Need at least bus.phase
        if len(parts) < 2:
            continue

        # -----------------------------------------------------
        # Extract numeric nodes after bus name
        # Example:
        #   650.1.4 -> [1,4]
        # -----------------------------------------------------
        try:
            nodes = [int(x) for x in parts[1:] if x.isdigit()]
        except:
            continue

        # -----------------------------------------------------
        # Keep only actual phases
        # Ignore neutral node 4
        # -----------------------------------------------------
        phase_nodes = [x for x in nodes if x in [1, 2, 3]]

        if len(phase_nodes) == 0:
            continue

        # First phase node is actual phase
        phase = phase_nodes[0]

        phase_map[load_name] = phase

    # =========================================================
    # Summary
    # =========================================================
    print("\nTotal DSS loads parsed:", len(phase_map))

    sample_items = list(phase_map.items())[:10]

    print("\nSample parsed phases:")
    for k, v in sample_items:
        print(k, "->", v)

    return phase_map
# ============================================================
# BATCH EVALUATION + EXCEL EXPORT — TIME ASYNCHRONIZATION
# ============================================================
# IMPORTANT:
# - ALL original phase-identification methods above are unchanged.
# - The only injected data-quality issue is customer AMI time shifting.
# - Transformer P/Q stay on the original time reference.
# - Every customer receives one independent fixed offset:
#       s_c ~ UniformInteger[-f, +f]
# - The SAME offset is applied to that customer's P and Q.
# - No circular wraparound is used.
# - f samples are trimmed from both ends after shifting.
# - For each random realization, ALL methods receive the exact same shifted data.
# ============================================================

EVAL_SEASON = "summer"
MAINTENANCE_PERCENT = 0

# PV scenarios retained exactly as separate physical scenarios.
PV_SCENARIOS = [0, 10, 50, 100]

# Time-synchronization severity, following the 1–5 min maximum-offset idea.
TIME_SHIFT_MAX_MINUTES = [0, 1, 2, 3, 4, 5]

# Start with 1 for a quick check.
# Change to 30 for final mean ± SD results.
N_TIME_SHIFT_SEEDS = 30
TIME_SHIFT_SEEDS = [42] if N_TIME_SHIFT_SEEDS == 1 else list(range(1, N_TIME_SHIFT_SEEDS + 1))

OUTPUT_EXCEL = os.path.join(
    SCENARIO_ROOT,
    "phase_identification_time_shift_mean_std.xlsx"
)

# Fixed physical/export phase order.
FIXED_TRANSFORMER_PERM = (0, 1, 2)

DISPLAY_METHODS = [
    "PC Full (%)",
    "KR (%)",
    "Lasso (%)",
    "Bayesian (%)",
    "Wavelet (%)",
    "Elastic_Net_paper (%)",
]


def scenario_folder_from_pv(pv_pct):
    """Build folder name, e.g. summer_pvPen_050_maint_000."""
    return os.path.join(
        SCENARIO_ROOT,
        f"{EVAL_SEASON}_pvPen_{int(pv_pct):03d}_maint_{int(MAINTENANCE_PERCENT):03d}"
    )


def load_and_prepare_scenario(scenario_dir):
    """Load clean 1-minute P/Q data and apply only fixed physical preprocessing."""
    loads_csv = os.path.join(scenario_dir, "loads_with_pv_assignment.csv")
    p_csv = os.path.join(scenario_dir, "net_profiles_W.csv")
    q_csv = os.path.join(scenario_dir, "q_demand_profiles_var.csv")
    tr_csv = os.path.join(scenario_dir, "transformer_phase_power_and_q.csv")

    for fp in [loads_csv, p_csv, q_csv, tr_csv]:
        if not os.path.exists(fp):
            raise FileNotFoundError(f"Missing required scenario file: {fp}")

    loads_df = load_scenario_loads_csv(loads_csv)
    P = load_wide_profiles_csv(p_csv, loads_df, npts=NPTS)
    Q = load_wide_profiles_csv(q_csv, loads_df, npts=NPTS)
    TP, TQ = load_transformer_csv(tr_csv, npts=NPTS)

    if INVERT_TRANSFORMER_SIGN:
        TP = -TP
        TQ = -TQ

    # FIXED order only -- no accuracy-based permutation search.
    TP = TP[:, FIXED_TRANSFORMER_PERM]
    TQ = TQ[:, FIXED_TRANSFORMER_PERM]

    return loads_df, P, Q, TP, TQ


def make_time_shifted_copy(P, Q, TP, TQ, max_offset_min, seed):
    """
    Apply AMI time asynchronization to ALL customer meters.

    For each customer c:
        s_c ~ UniformInteger[-f, +f]

    Shift convention:
        P_async[c, i] = P[c, i + s_c]
        Q_async[c, i] = Q[c, i + s_c]

    The transformer is NOT shifted.

    The same s_c is used for customer P and Q because both channels are
    assumed to use the same smart-meter clock.

    To prevent artificial wraparound, f samples are removed from the
    beginning and end of all signals.
    """
    P = np.asarray(P, dtype=float)
    Q = np.asarray(Q, dtype=float)
    TP = np.asarray(TP, dtype=float)
    TQ = np.asarray(TQ, dtype=float)

    if P.shape != Q.shape:
        raise ValueError("P and Q customer arrays must have the same shape.")

    n_loads, T = P.shape
    f = int(max_offset_min)

    if f < 0:
        raise ValueError("max_offset_min must be >= 0.")
    if 2 * f >= T:
        raise ValueError("Time shift is too large for the available series.")

    if f == 0:
        offsets = np.zeros(n_loads, dtype=int)
        Pn, Qn, TPn, TQn = P.copy(), Q.copy(), TP.copy(), TQ.copy()
    else:
        rng = np.random.default_rng(seed)
        offsets = rng.integers(-f, f + 1, size=n_loads)

        # Common nominal time interval valid for every possible shift.
        t = np.arange(f, T - f)

        Pn = np.empty((n_loads, len(t)), dtype=float)
        Qn = np.empty((n_loads, len(t)), dtype=float)

        for c, s_c in enumerate(offsets):
            source_idx = t + int(s_c)
            Pn[c, :] = P[c, source_idx]
            Qn[c, :] = Q[c, source_idx]

        # Transformer remains the time reference; only crop its edges.
        TPn = TP[t, :].copy()
        TQn = TQ[t, :].copy()

    # Preserve the original temporal-processing step used by this code.
    Pn = aggregate_load_profiles(Pn, RESAMPLE_MINUTES)
    Qn = aggregate_load_profiles(Qn, RESAMPLE_MINUTES)
    TPn = aggregate_transformer_profiles(TPn, RESAMPLE_MINUTES)
    TQn = aggregate_transformer_profiles(TQn, RESAMPLE_MINUTES)

    return Pn, Qn, TPn, TQn, offsets


def compute_phase_metrics(prediction_df, category, method, runtime_seconds, confusion_collector=None):
    """Evaluate predictions without modifying any model's phase assignments."""
    true = prediction_df["true_phase"].to_numpy(dtype=int)
    pred = prediction_df["pred_phase"].to_numpy(dtype=int)
    row = {"Category": category, "Method": method,
           "Runtime_seconds": float(runtime_seconds),
           "Accuracy_percent": float(100.0 * np.mean(true == pred))}
    if "observable" in prediction_df:
        obs = prediction_df["observable"].to_numpy(dtype=bool)
        original = prediction_df["original_pred_phase"].to_numpy(dtype=int)
        row.update(Original_accuracy_percent=100.0 * np.mean(original == true),
                   Observable_accuracy_percent=100.0 * np.mean(pred[obs] == true[obs]) if obs.any() else np.nan,
                   Identification_coverage_percent=100.0 * np.mean(pred != 0),
                   N_unavailable=int((~obs).sum()),
                   N_artificial_correct=int(np.sum((~obs) & (original == true))),
                   Convergence_warnings=int(prediction_df["convergence_warnings"].iloc[0]))
    # Capture the full 3x3 confusion matrix from the exact model predictions.
    # Rows are actual A/B/C; columns are predicted A/B/C.
    # Predicted phase 0 (unassigned) is retained as a separate column.
    if confusion_collector is not None:
        for actual_phase in (1, 2, 3):
            for predicted_phase in (0, 1, 2, 3):
                confusion_collector.append({
                    "Category": category,
                    "Method": method,
                    "Actual_phase": "ABC"[actual_phase - 1],
                    "Predicted_phase": "Unassigned" if predicted_phase == 0 else "ABC"[predicted_phase - 1],
                    "Count": int(np.sum((true == actual_phase) & (pred == predicted_phase))),
                })
    f1_values, precision_values, recall_values = [], [], []
    for phase in (1, 2, 3):
        tp = int(np.sum((true == phase) & (pred == phase)))
        fp = int(np.sum((true != phase) & (pred == phase)))
        fn = int(np.sum((true == phase) & (pred != phase)))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        row[f"Precision_phase_{phase}_percent"] = 100.0 * precision
        row[f"Recall_phase_{phase}_percent"] = 100.0 * recall
        row[f"F1_phase_{phase}_percent"] = 100.0 * f1
        precision_values.append(precision)
        recall_values.append(recall)
        f1_values.append(f1)
    row["Macro_Precision_percent"] = 100.0 * float(np.mean(precision_values))
    row["Macro_Recall_percent"] = 100.0 * float(np.mean(recall_values))
    row["Macro_F1_percent"] = 100.0 * float(np.mean(f1_values))
    return row


def run_selected_methods_once(P, Q, TP, TQ, loads_df, metrics_collector=None, confusion_collector=None):
    """
    ORIGINAL MODEL IMPLEMENTATIONS:
    calls exactly the same model functions and hyperparameters as the
    previous Gaussian-noise batch code.
    """
    from sklearn.exceptions import ConvergenceWarning
    warning_counts = {}
    def checked(fn, **kwargs):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always', ConvergenceWarning)
            result = fn(**kwargs)
        warning_counts[id(result[0])] = sum(issubclass(w.category, ConvergenceWarning) for w in caught)
        for w in caught:
            if not issubclass(w.category, ConvergenceWarning):
                warnings.warn(str(w.message), w.category)
        return result
    unavailable = ~np.isfinite(P).any(axis=1)
    # Common interpolation prevents NaN propagation in sequential methods.
    P = np.vstack([interpolate_1d(x) for x in P])
    Q = np.vstack([interpolate_1d(x) for x in Q])
    def correct(df):
        count = warning_counts.get(id(df), 0)
        df = df.copy()
        df["convergence_warnings"] = count
        absent = unavailable[df['load_index'].to_numpy(dtype=int)]
        df['original_pred_phase'] = df['pred_phase']
        df['observable'] = ~absent
        df.loc[absent, 'pred_phase'] = 0
        df['correct'] = df['pred_phase'] == df['true_phase']
        return df

    names = loads_df["load_name"].to_list()
    true_phase = loads_df["true_phase"].to_numpy(int)

    p_results = {m: np.nan for m in DISPLAY_METHODS}
    pq_results = {m: np.nan for m in DISPLAY_METHODS}

    # -------------------- P ONLY --------------------
    _metric_start = time.perf_counter()
    pc_df, _, _ = checked(iterative_phase_assignment,
        P_loads=P, Pfz_W=TP, load_names=names, true_phase=true_phase,
        use_normalized_shape=False
    )
    pc_df = correct(pc_df)
    p_results["PC Full (%)"] = 100.0 * accuracy_from_df(pc_df)
    if metrics_collector is not None:
        metrics_collector.append(compute_phase_metrics(pc_df, 'P_only', "PC Full (%)", time.perf_counter() - _metric_start, confusion_collector=confusion_collector))

    if USE_KNOWLEDGE_REASONING:
        _metric_start = time.perf_counter()
        kr_df, _, _ = checked(iterative_phase_assignment_knowledge_reasoning,
            P_loads=P, Pfz_W=TP, load_names=names, true_phase=true_phase,
            use_normalized_shape=False,
            w_corr=KR_WEIGHT_CORR, w_shape=KR_WEIGHT_SHAPE, w_scale=KR_WEIGHT_SCALE
        )
        kr_df = correct(kr_df)
        p_results["KR (%)"] = 100.0 * accuracy_from_df(kr_df)
        if metrics_collector is not None:
            metrics_collector.append(compute_phase_metrics(kr_df, 'P_only', "KR (%)", time.perf_counter() - _metric_start, confusion_collector=confusion_collector))

    if SKLEARN_AVAILABLE and USE_GLOBAL_LASSO:
        _metric_start = time.perf_counter()
        lasso_df, *_ = checked(global_sparse_phase_assignment,
            P_loads=P, Pfz_W=TP, load_names=names, true_phase=true_phase,
            method="lasso", alpha=GLOBAL_LASSO_ALPHA, l1_ratio=0.5,
            positive=True, use_normalized_shape=False
        )
        lasso_df = correct(lasso_df)
        p_results["Lasso (%)"] = 100.0 * accuracy_from_df(lasso_df)
        if metrics_collector is not None:
            metrics_collector.append(compute_phase_metrics(lasso_df, 'P_only', "Lasso (%)", time.perf_counter() - _metric_start, confusion_collector=confusion_collector))

    if USE_GLOBAL_BAYESIAN:
        _metric_start = time.perf_counter()
        bayes_df, *_ = checked(global_bayesian_phase_assignment,
            P_loads=P, Pfz_W=TP, load_names=names, true_phase=true_phase,
            lambda_prior=GLOBAL_BAYES_LAMBDA_PRIOR,
            noise_var=GLOBAL_BAYES_NOISE_VAR,
            positive=True, use_normalized_shape=False
        )
        bayes_df = correct(bayes_df)
        p_results["Bayesian (%)"] = 100.0 * accuracy_from_df(bayes_df)
        if metrics_collector is not None:
            metrics_collector.append(compute_phase_metrics(bayes_df, 'P_only', "Bayesian (%)", time.perf_counter() - _metric_start, confusion_collector=confusion_collector))

    if USE_WAVELET_HAAR:
        _metric_start = time.perf_counter()
        wavelet_df, *_ = checked(wavelet_phase_assignment,
            P_loads=P, Pfz_W=TP, load_names=names, true_phase=true_phase,
            levels=WAVELET_LEVELS,
            aggregate_minutes=WAVELET_AGGREGATE_MINUTES
        )
        wavelet_df = correct(wavelet_df)
        p_results["Wavelet (%)"] = 100.0 * accuracy_from_df(wavelet_df)
        if metrics_collector is not None:
            metrics_collector.append(compute_phase_metrics(wavelet_df, 'P_only', "Wavelet (%)", time.perf_counter() - _metric_start, confusion_collector=confusion_collector))

    if SKLEARN_AVAILABLE and USE_PAPER_ELASTICNET:
        _metric_start = time.perf_counter()
        paper_df, *_ = checked(paper_elasticnet_phase_assignment,
            P_loads=P, Pfz_W=TP, load_names=names, true_phase=true_phase,
            lambda_penalty=PAPER_ENET_LAMBDA,
            rho=PAPER_ENET_RHO,
            positive=PAPER_ENET_POSITIVE,
            aggregate_minutes=PAPER_ENET_AGGREGATE_MINUTES,
            coefficient_threshold=PAPER_ENET_COEF_THRESHOLD,
            use_normalized_shape=False
        )
        paper_df = correct(paper_df)
        p_results["Elastic_Net_paper (%)"] = 100.0 * accuracy_from_df(paper_df)
        if metrics_collector is not None:
            metrics_collector.append(compute_phase_metrics(paper_df, 'P_only', "Elastic_Net_paper (%)", time.perf_counter() - _metric_start, confusion_collector=confusion_collector))

    if not RUN_P_PLUS_Q:
        return p_results, {}

    # -------------------- P + Q --------------------
    _metric_start = time.perf_counter()
    pc_pq_df, *_ = checked(iterative_phase_assignment_PQ,
        P_loads=P, Q_loads=Q, Pfz_W=TP, Qfz_var=TQ,
        load_names=names, true_phase=true_phase,
        use_normalized_shape=False,
        alpha_p=ALPHA_P, alpha_q=ALPHA_Q
    )
    pc_pq_df = correct(pc_pq_df)
    pq_results["PC Full (%)"] = 100.0 * accuracy_from_df(pc_pq_df)
    if metrics_collector is not None:
        metrics_collector.append(compute_phase_metrics(pc_pq_df, 'P_plus_Q', "PC Full (%)", time.perf_counter() - _metric_start, confusion_collector=confusion_collector))

    if USE_KNOWLEDGE_REASONING:
        _metric_start = time.perf_counter()
        kr_pq_df, *_ = checked(iterative_phase_assignment_knowledge_reasoning_PQ,
            P_loads=P, Q_loads=Q, Pfz_W=TP, Qfz_var=TQ,
            load_names=names, true_phase=true_phase,
            use_normalized_shape=False,
            alpha_p=ALPHA_P, alpha_q=ALPHA_Q,
            w_corr=KR_WEIGHT_CORR, w_shape=KR_WEIGHT_SHAPE, w_scale=KR_WEIGHT_SCALE
        )
        kr_pq_df = correct(kr_pq_df)
        pq_results["KR (%)"] = 100.0 * accuracy_from_df(kr_pq_df)
        if metrics_collector is not None:
            metrics_collector.append(compute_phase_metrics(kr_pq_df, 'P_plus_Q', "KR (%)", time.perf_counter() - _metric_start, confusion_collector=confusion_collector))

    if SKLEARN_AVAILABLE and USE_GLOBAL_LASSO:
        _metric_start = time.perf_counter()
        lasso_pq_df, *_ = checked(global_sparse_phase_assignment_PQ,
            P_loads=P, Q_loads=Q, Pfz_W=TP, Qfz_var=TQ,
            load_names=names, true_phase=true_phase,
            method="lasso", alpha=GLOBAL_LASSO_ALPHA, l1_ratio=0.5,
            positive=True,
            alpha_p=GLOBAL_PQ_ALPHA_P, alpha_q=GLOBAL_PQ_ALPHA_Q,
            use_normalized_shape=False
        )
        lasso_pq_df = correct(lasso_pq_df)
        pq_results["Lasso (%)"] = 100.0 * accuracy_from_df(lasso_pq_df)
        if metrics_collector is not None:
            metrics_collector.append(compute_phase_metrics(lasso_pq_df, 'P_plus_Q', "Lasso (%)", time.perf_counter() - _metric_start, confusion_collector=confusion_collector))

    if USE_GLOBAL_BAYESIAN:
        _metric_start = time.perf_counter()
        bayes_pq_df, *_ = checked(global_bayesian_phase_assignment_PQ,
            P_loads=P, Q_loads=Q, Pfz_W=TP, Qfz_var=TQ,
            load_names=names, true_phase=true_phase,
            lambda_prior=GLOBAL_BAYES_LAMBDA_PRIOR,
            noise_var=GLOBAL_BAYES_NOISE_VAR,
            positive=True,
            alpha_p=GLOBAL_PQ_ALPHA_P, alpha_q=GLOBAL_PQ_ALPHA_Q,
            use_normalized_shape=False
        )
        bayes_pq_df = correct(bayes_pq_df)
        pq_results["Bayesian (%)"] = 100.0 * accuracy_from_df(bayes_pq_df)
        if metrics_collector is not None:
            metrics_collector.append(compute_phase_metrics(bayes_pq_df, 'P_plus_Q', "Bayesian (%)", time.perf_counter() - _metric_start, confusion_collector=confusion_collector))

    if USE_WAVELET_HAAR:
        _metric_start = time.perf_counter()
        wavelet_pq_df, *_ = checked(wavelet_phase_assignment_PQ,
            P_loads=P, Q_loads=Q, Pfz_W=TP, Qfz_var=TQ,
            load_names=names, true_phase=true_phase,
            levels=WAVELET_LEVELS,
            aggregate_minutes=WAVELET_AGGREGATE_MINUTES,
            alpha_p=ALPHA_P, alpha_q=ALPHA_Q
        )
        wavelet_pq_df = correct(wavelet_pq_df)
        pq_results["Wavelet (%)"] = 100.0 * accuracy_from_df(wavelet_pq_df)
        if metrics_collector is not None:
            metrics_collector.append(compute_phase_metrics(wavelet_pq_df, 'P_plus_Q', "Wavelet (%)", time.perf_counter() - _metric_start, confusion_collector=confusion_collector))

    if SKLEARN_AVAILABLE and USE_PAPER_ELASTICNET:
        _metric_start = time.perf_counter()
        paper_pq_df, *_ = checked(paper_elasticnet_phase_assignment_PQ,
            P_loads=P, Q_loads=Q, Pfz_W=TP, Qfz_var=TQ,
            load_names=names, true_phase=true_phase,
            lambda_penalty=PAPER_ENET_LAMBDA,
            rho=PAPER_ENET_RHO,
            positive=PAPER_ENET_POSITIVE,
            alpha_p=GLOBAL_PQ_ALPHA_P, alpha_q=GLOBAL_PQ_ALPHA_Q,
            coefficient_threshold=PAPER_ENET_COEF_THRESHOLD,
            use_normalized_shape=False
        )
        paper_pq_df = correct(paper_pq_df)
        pq_results["Elastic_Net_paper (%)"] = 100.0 * accuracy_from_df(paper_pq_df)
        if metrics_collector is not None:
            metrics_collector.append(compute_phase_metrics(paper_pq_df, 'P_plus_Q', "Elastic_Net_paper (%)", time.perf_counter() - _metric_start, confusion_collector=confusion_collector))

    return p_results, pq_results


def mean_sd(values):
    """Return mean and sample SD; SD=0 for one deterministic/quick-test run."""
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return np.nan, np.nan
    mean = float(np.mean(x))
    sd = float(np.std(x, ddof=1)) if len(x) > 1 else 0.0
    return mean, sd


def format_mean_sd(mean, sd):
    if not np.isfinite(mean):
        return "N/A"
    if not np.isfinite(sd):
        sd = 0.0
    return f"{mean:.1f} ± {sd:.1f}"


def case_label(pv_pct, max_shift):
    if pv_pct == 0 and max_shift == 0:
        return "Original (No PV)"
    if max_shift == 0:
        return f"{pv_pct}% PV"
    if pv_pct == 0:
        return f"No PV + Time shift ±{max_shift} min"
    return f"{pv_pct}% PV + Time shift ±{max_shift} min"


def build_display_summary(stats_by_case, category):
    """Build wide copy-friendly table, matching the previous reporting style."""
    rows = []

    for pv_pct in PV_SCENARIOS:
        for max_shift in TIME_SHIFT_MAX_MINUTES:
            label = case_label(pv_pct, max_shift)
            s = stats_by_case[(pv_pct, max_shift, category)]

            row = {"Model": label}
            for method in DISPLAY_METHODS:
                row[method] = format_mean_sd(
                    s[method]["mean"],
                    s[method]["sd"]
                )
            rows.append(row)

        # blank separator between PV blocks
        if pv_pct != PV_SCENARIOS[-1]:
            rows.append({"Model": "", **{m: "" for m in DISPLAY_METHODS}})

    return pd.DataFrame(rows, columns=["Model"] + DISPLAY_METHODS)


def export_excel(summary_p, summary_pq, raw_runs_df, stats_numeric_df, offsets_df):
    config_df = pd.DataFrame({
        "Setting": [
            "Season",
            "Maintenance (%)",
            "PV scenarios (%)",
            "Maximum time shifts (min)",
            "Time-shift seeds per non-zero case",
            "Offset distribution",
            "Customers shifted",
            "Same offset applied to customer P and Q",
            "Transformer shifted",
            "Boundary handling",
            "Resample minutes",
            "Transformer phase order",
            "P+Q alpha P",
            "P+Q alpha Q",
        ],
        "Value": [
            EVAL_SEASON,
            MAINTENANCE_PERCENT,
            str(PV_SCENARIOS),
            str(TIME_SHIFT_MAX_MINUTES),
            N_TIME_SHIFT_SEEDS,
            "Independent discrete uniform integer in [-f,+f]",
            "All customers",
            True,
            False,
            "Trim f samples from beginning and end; no wraparound",
            RESAMPLE_MINUTES,
            "A,B,C fixed (0,1,2)",
            ALPHA_P,
            ALPHA_Q,
        ]
    })

    with pd.ExcelWriter(OUTPUT_EXCEL) as writer:
        summary_p.to_excel(writer, sheet_name="Summary_P_only", index=False)
        summary_pq.to_excel(writer, sheet_name="Summary_P_plus_Q", index=False)
        stats_numeric_df.to_excel(writer, sheet_name="Mean_SD_numeric", index=False)
        raw_runs_df.to_excel(writer, sheet_name="Raw_runs", index=False)
        offsets_df.to_excel(writer, sheet_name="Customer_offsets", index=False)
        config_df.to_excel(writer, sheet_name="Config", index=False)

    print(f"\nExcel results saved to:\n{OUTPUT_EXCEL}")


def export_additional_metric_tables(metric_runs_df):
    """Append per-run metrics and publication-ready mean ± sample-SD tables."""
    if metric_runs_df.empty:
        return
    metric_runs_df = metric_runs_df.copy()
    metric_runs_df["Accuracy_degradation_pp"] = np.nan
    # A separate no-shift baseline for each PV level, category and method.
    baseline = metric_runs_df.loc[
        metric_runs_df["Max_time_shift_min"] == 0,
        ["PV_percent", "Category", "Method", "Accuracy_percent"]
    ].groupby(["PV_percent", "Category", "Method"])["Accuracy_percent"].mean()
    for i, row in metric_runs_df.iterrows():
        key = (row["PV_percent"], row["Category"], row["Method"])
        if key in baseline.index:
            metric_runs_df.at[i, "Accuracy_degradation_pp"] = (
                float(baseline.loc[key]) - float(row["Accuracy_percent"])
            )

    metric_names = [
        ("Accuracy_percent", "Accuracy"),
        ("Macro_F1_percent", "Macro_F1"),
        ("Macro_Precision_percent", "Macro_Precision"),
        ("Macro_Recall_percent", "Macro_Recall"),
    ]
    for prefix in ("Precision", "Recall", "F1"):
        for phase, letter in enumerate("ABC", 1):
            metric_names.append((f"{prefix}_phase_{phase}_percent", f"{prefix}_{letter}"))
    metric_names.extend([
        ("Runtime_seconds", "Runtime_s"),
        ("Accuracy_degradation_pp", "Degradation_pp"),
    ])

    with pd.ExcelWriter(OUTPUT_EXCEL, engine="openpyxl", mode="a", if_sheet_exists="replace") as writer:
        metric_runs_df.to_excel(writer, sheet_name="Additional_metrics_runs", index=False)
        summary_rows = []
        for category, suffix in (("P_only", "P"), ("P_plus_Q", "PQ")):
            subset = metric_runs_df[metric_runs_df["Category"] == category]
            for field, label in metric_names:
                rows = []
                for pv_pct in PV_SCENARIOS:
                    for max_shift in TIME_SHIFT_MAX_MINUTES:
                        case = subset[(subset["PV_percent"] == pv_pct) &
                                      (subset["Max_time_shift_min"] == max_shift)]
                        result = {"Model": case_label(pv_pct, max_shift)}
                        for method in DISPLAY_METHODS:
                            values = case.loc[case["Method"] == method, field]
                            mean, sd = mean_sd(values)
                            if np.isfinite(mean):
                                digits = 3 if field == "Runtime_seconds" else 1
                                result[method] = f"{mean:.{digits}f} ± {sd:.{digits}f}"
                            else:
                                result[method] = "N/A"
                            summary_rows.append({
                                "Category": category, "Metric": field,
                                "PV_percent": pv_pct,
                                "Max_time_shift_min": max_shift,
                                "Method": method, "Mean": mean, "SD": sd,
                                "N_runs": len(values.dropna()),
                            })
                        rows.append(result)
                    if pv_pct != PV_SCENARIOS[-1]:
                        rows.append({"Model": "", **{m: "" for m in DISPLAY_METHODS}})
                sheet = f"{label}_{suffix}"
                pd.DataFrame(rows, columns=["Model"] + DISPLAY_METHODS).to_excel(
                    writer, sheet_name=sheet, index=False
                )
                ws = writer.sheets[sheet]
                ws.freeze_panes = "B2"
                ws.column_dimensions["A"].width = 37
                for col in "BCDEFG":
                    ws.column_dimensions[col].width = 27
        pd.DataFrame(summary_rows).to_excel(writer, sheet_name="Additional_metrics_mean_SD", index=False)
    print(f"Additional metric tables appended to: {OUTPUT_EXCEL}")




def export_confusion_matrices(confusion_runs_df):
    """Append raw and aggregated confusion matrices without changing existing sheets."""
    if confusion_runs_df.empty:
        return

    group_cols = ["PV_percent", "Max_time_shift_min", "Category", "Method",
                  "Actual_phase", "Predicted_phase"]
    summary = confusion_runs_df.groupby(group_cols, as_index=False, sort=False).agg(
        Mean_count=("Count", "mean"),
        SD_count=("Count", lambda x: float(np.std(x, ddof=1)) if len(x) > 1 else 0.0),
        Total_count=("Count", "sum"),
        N_runs=("Count", "size"),
    )
    summary.insert(0, "Model", summary.apply(
        lambda r: case_label(r["PV_percent"], r["Max_time_shift_min"]), axis=1))

    # One tidy table for all cases and methods; also offer a readable matrix layout.
    matrix_rows = []
    keys = ["PV_percent", "Max_time_shift_min", "Category", "Method"]
    for (pv, shift, category, method), part in summary.groupby(keys, sort=False):
        for actual in "ABC":
            row = {"Model": case_label(pv, shift), "PV_percent": pv,
                   "Max_time_shift_min": shift, "Category": category,
                   "Method": method, "Actual_phase": actual}
            for predicted in ("A", "B", "C", "Unassigned"):
                cell = part[(part["Actual_phase"] == actual) &
                            (part["Predicted_phase"] == predicted)]
                if cell.empty:
                    row[f"Pred_{predicted}"] = "N/A"
                else:
                    v = cell.iloc[0]
                    row[f"Pred_{predicted}"] = f'{v["Mean_count"]:.2f} ± {v["SD_count"]:.2f}'
            matrix_rows.append(row)

    with pd.ExcelWriter(OUTPUT_EXCEL, engine="openpyxl", mode="a",
                        if_sheet_exists="replace") as writer:
        confusion_runs_df.to_excel(writer, sheet_name="Confusion_runs", index=False)
        summary.to_excel(writer, sheet_name="Confusion_mean_SD", index=False)
        pd.DataFrame(matrix_rows).to_excel(writer, sheet_name="Confusion_matrices", index=False)
        for sheet in ("Confusion_runs", "Confusion_mean_SD", "Confusion_matrices"):
            ws = writer.sheets[sheet]
            ws.freeze_panes = "A2"
            ws.auto_filter.ref = ws.dimensions
            for column in ws.columns:
                letter = column[0].column_letter
                ws.column_dimensions[letter].width = min(38, max(14, max(
                    len(str(cell.value or "")) for cell in column[:min(100, len(column))]) + 2))
    print(f"Confusion matrices appended to: {OUTPUT_EXCEL}")


# Original corruption functions, copied without changes from the supplied scripts.
def add_gaussian_percentage_noise(arr, noise_percent=5.0, seed=None, mode="multiplicative"):
    """
    Add Gaussian percentage noise to a numpy array.

    Closest practical interpretation of the paper's statement:
    'Gaussian noise percentage of 5% is injected to the load and transformer power profiles.'

    Parameters
    ----------
    arr : np.ndarray
        Input array.
    noise_percent : float
        Noise level in percent, e.g. 5.0 means 5%.
    seed : int or None
        Random seed for reproducibility.
    mode : str
        "multiplicative": noisy = arr * (1 + sigma*z), sigma = noise_percent/100
        "additive_relative": noisy = arr + (abs(arr)*sigma)*z

    Returns
    -------
    np.ndarray
        Noisy array of same shape.
    """
    x = np.asarray(arr, dtype=float).copy()
    rng = np.random.default_rng(seed)
    sigma = float(noise_percent) / 100.0
    z = rng.normal(loc=0.0, scale=1.0, size=x.shape)

    if mode == "multiplicative":
        x_noisy = x * (1.0 + sigma * z)
    elif mode == "additive_relative":
        x_noisy = x + (np.abs(x) * sigma) * z
    else:
        raise ValueError("mode must be 'multiplicative' or 'additive_relative'")

    return x_noisy


def add_missing_intervals_subset_meters(arr, meter_fraction=0.05,
                                        missing_fraction=0.15,
                                        min_block=15,
                                        max_block=120,
                                        seed=None):
    """
    New realistic method.

    Only a subset of smart meters is affected.
    For each affected meter, continuous missing blocks are added until the target
    missing time is reached approximately.

    Example:
        meter_fraction = 0.05
        missing_fraction = 0.15

    Meaning:
        5% of meters are selected randomly.
        For each selected meter, about 15% of the day is missing.
        If T = 1440, then 0.15 * 1440 = 216 missing samples per affected meter.
    """
    x = np.asarray(arr, dtype=float).copy()
    rng = np.random.default_rng(seed)
    n_signals, T = x.shape

    n_affected = max(1, int(np.round(meter_fraction * n_signals)))
    n_affected = min(n_affected, n_signals)
    affected_idx = rng.choice(n_signals, size=n_affected, replace=False)

    missing_mask = np.zeros_like(x, dtype=bool)
    total_missing_target = int(np.round(missing_fraction * T))

    for i in affected_idx:
        missing = np.zeros(T, dtype=bool)
        current_missing = 0

        while current_missing < total_missing_target:
            block_len = int(rng.integers(min_block, max_block + 1))
            start = int(rng.integers(0, max(1, T - block_len + 1)))
            end = min(T, start + block_len)

            new_mask = ~missing[start:end]
            current_missing += int(np.sum(new_mask))
            missing[start:end] = True

        x[i, missing] = np.nan
        missing_mask[i, missing] = True

    return x, missing_mask, affected_idx


def add_ntl_underreport_subset_meters(arr, meter_fraction=0.10,
                                      reported_fraction=0.50,
                                      seed=None):
    """
    Non-technical loss:
    Meter under-reports consumption.

    Example:
        real = 600
        reported = 300
        transformer still sees 600
    """
    x = np.asarray(arr, dtype=float).copy()
    rng = np.random.default_rng(seed)

    n_signals, T = x.shape
    n_affected = max(1, int(np.round(meter_fraction * n_signals)))
    n_affected = min(n_affected, n_signals)

    affected_idx = rng.choice(n_signals, size=n_affected, replace=False)

    missing_mask = np.zeros_like(x, dtype=bool)
    x[affected_idx, :] = reported_fraction * x[affected_idx, :]

    return x, missing_mask, affected_idx



# ============================================================
# MIXED EXPERIMENT DRIVER
# Models: original run_selected_methods_once, unchanged.
# PV: existing precomputed physical PV scenario folders (no synthetic masking).
# Shifting: original make_time_shifted_copy, before 15-minute aggregation.
# Noise: original multiplicative Gaussian perturbation on all four channels.
# Missing: original subset-meter contiguous missing-block generator.
# NTL: six original NTL cases, one per mixed scenario variant.
# ============================================================

# Change this one path to the location of the existing PV scenario folders.
# The default below is taken directly from the uploaded time-shifting script.
NETWORK = "OpenDSS"  # IEEE or OpenDSS
RUN_P_PLUS_Q = False
OPENDSS_ROOT = r"C:\DSS_WORK\DGrid\PV_Scenarios_OpenDSS"
MIXED_SCENARIO_ROOT = SCENARIO_ROOT
MIXED_OUTPUT_DIR = os.path.join(MIXED_SCENARIO_ROOT, "mixed_scenario_results")
MIXED_N_SEEDS = 30  # set to 1 for a smoke test
MIXED_SEEDS = list(range(42, 42 + MIXED_N_SEEDS))

# All component levels below occur in the supplied scripts. Each ROW is a
# NEW simultaneous combination, not a previously tested individual condition.
# Missing block durations are in minutes and converted to sample counts after
# the original time-shift/aggregation procedure.
MIXED_SCENARIOS = [
    dict(name="mixed_mild", pv_pct=10, noise_pct=5, max_shift=1,
         missing_meter_fraction=0.05, missing_fraction=0.05,
         min_block=15, max_block=60),
    dict(name="mixed_moderate", pv_pct=50, noise_pct=5, max_shift=3,
         missing_meter_fraction=0.10, missing_fraction=0.25,
         min_block=30, max_block=180),
    dict(name="mixed_severe", pv_pct=100, noise_pct=10, max_shift=5,
         missing_meter_fraction=0.50, missing_fraction=0.20,
         min_block=30, max_block=120),
]

# One NTL no-data severity per mixed scenario (same mechanism as the original
# missing-data experiment). Keep the three original mixed scenarios only.
NTL_BY_SCENARIO = {
    "mixed_mild": 0.05,
    "mixed_moderate": 0.20,
    "mixed_severe": 0.50,
}

MIXED_SCENARIOS = [
    dict(**base,
         ntl_name=f"ntl_no_data_{int(NTL_BY_SCENARIO[base['name']] * 100)}pct_meters",
         ntl_type="ntl_no_data_subset_meters",
         ntl_meter_fraction=NTL_BY_SCENARIO[base["name"]],
         ntl_reported_fraction=np.nan)
    for base in MIXED_SCENARIOS
]


def make_mixed_copy(P, Q, TP, TQ, cfg, seed):
    # Exact original shift: fixed random integer per meter, same for P/Q,
    # transformer unchanged, trim both ends, then aggregate.
    P, Q, TP, TQ, offsets = make_time_shifted_copy(
        P, Q, TP, TQ, max_offset_min=cfg["max_shift"], seed=seed
    )

    # Exact original multiplicative Gaussian noise formula and independent
    # P/Q/customer/transformer realizations.
    for index, arr in enumerate((P, Q, TP, TQ), start=1):
        noisy = add_gaussian_percentage_noise(
            arr, noise_percent=cfg["noise_pct"],
            seed=int(seed) * 10 + index, mode="multiplicative"
        )
        if index == 1: P = noisy
        elif index == 2: Q = noisy
        elif index == 3: TP = noisy
        else: TQ = noisy

    # Apply the selected original NTL condition to the same meters in P and Q.
    # Physical transformer profiles remain unchanged.
    if cfg["ntl_type"] == "ntl_underreport_subset_meters":
        P, _, ntl_idx = add_ntl_underreport_subset_meters(
            P, meter_fraction=cfg["ntl_meter_fraction"],
            reported_fraction=cfg["ntl_reported_fraction"], seed=int(seed) * 100 + 5
        )
        Q[ntl_idx, :] *= cfg["ntl_reported_fraction"]
    elif cfg["ntl_type"] == "ntl_no_data_subset_meters":
        rng = np.random.default_rng(int(seed) * 100 + 5)
        n_affected = min(P.shape[0], max(1, int(np.round(cfg["ntl_meter_fraction"] * P.shape[0]))))
        ntl_idx = rng.choice(P.shape[0], size=n_affected, replace=False)
        P[ntl_idx, :] = np.nan
        Q[ntl_idx, :] = np.nan
    else:
        raise ValueError(f"Unknown NTL type: {cfg['ntl_type']}")

    # Exact original missing-block algorithm: random affected meters and
    # contiguous blocks, repeated until the target fraction is reached.
    # Original missing-data script converts minute durations into resampled
    # time steps using round(... / RESAMPLE_MINUTES).
    min_steps = max(1, int(round(cfg["min_block"] / RESAMPLE_MINUTES)))
    max_steps = max(min_steps, int(round(cfg["max_block"] / RESAMPLE_MINUTES)))
    P, missing_mask, missing_idx = add_missing_intervals_subset_meters(
        P, meter_fraction=cfg["missing_meter_fraction"],
        missing_fraction=cfg["missing_fraction"],
        min_block=min_steps, max_block=max_steps,
        seed=int(seed) * 100 + 6
    )
    Q[missing_mask] = np.nan
    # Transformer values are retained, as in the original subset-meter case.
    return P, Q, TP, TQ, offsets, ntl_idx, missing_idx, missing_mask


def run_mixed_experiment():
    global MIXED_SCENARIO_ROOT, MIXED_OUTPUT_DIR
    if NETWORK not in ("IEEE", "OpenDSS") or RESAMPLE_MINUTES not in (1, 15):
        raise ValueError("Invalid network or resolution")
    MIXED_SCENARIO_ROOT = select_ieee_dataset_root() if NETWORK == "IEEE" else OPENDSS_ROOT
    MIXED_OUTPUT_DIR = os.path.join(MIXED_SCENARIO_ROOT, "mixed_scenario_results")
    os.makedirs(MIXED_OUTPUT_DIR, exist_ok=True)
    raw_rows, metric_rows, confusion_rows, affected_rows = [], [], [], []
    cache = {}

    for cfg in MIXED_SCENARIOS:
        pv_pct = cfg["pv_pct"]
        if pv_pct not in cache:
            folder = os.path.join(MIXED_SCENARIO_ROOT,
                f"{EVAL_SEASON}_pvPen_{pv_pct:03d}_maint_{MAINTENANCE_PERCENT:03d}")
            if not os.path.isdir(folder):
                raise FileNotFoundError(
                    f"PV scenario folder not found: {folder}. "
                    "Set MIXED_SCENARIO_ROOT to your existing PV dataset root."
                )
            cache[pv_pct] = load_and_prepare_scenario(folder)
        loads_df, P0, Q0, TP0, TQ0 = cache[pv_pct]
        names = loads_df["load_name"].tolist()
        print(f"\n=== {cfg['name']} | PV={pv_pct}% | {MIXED_N_SEEDS} seeds ===", flush=True)

        for run_index, seed in enumerate(MIXED_SEEDS, start=1):
            print(f"  Run {run_index}/{len(MIXED_SEEDS)} seed={seed}", flush=True)
            P, Q, TP, TQ, offsets, ntl_idx, missing_idx, missing_mask = make_mixed_copy(
                P0, Q0, TP0, TQ0, cfg, seed
            )
            # No model is changed: this calls the EXACT original model runner.
            one_metrics, one_confusion = [], []
            p_result, pq_result = run_selected_methods_once(
                P, Q, TP, TQ, loads_df,
                metrics_collector=one_metrics, confusion_collector=one_confusion
            )
            common = dict(Network=NETWORK, Scenario=cfg["name"], PV_percent=pv_pct, Seed=seed,
                          Resolution_minutes=RESAMPLE_MINUTES,
                          Noise_percent=cfg["noise_pct"],
                          Max_shift_minutes=cfg["max_shift"],
                          NTL_scenario=cfg["ntl_name"],
                          NTL_type=cfg["ntl_type"],
                          NTL_meter_fraction=cfg["ntl_meter_fraction"],
                          NTL_reported_fraction=cfg["ntl_reported_fraction"])
            for category, results in (("P_only", p_result), ("P_plus_Q", pq_result)):
                for method, accuracy in results.items():
                    raw_rows.append(dict(**common, Category=category,
                                         Method=method, Accuracy_percent=accuracy,
                                         N_time_samples=P.shape[1]))
            metric_rows.extend(dict(**common, **m) for m in one_metrics)
            confusion_rows.extend(dict(**common, **c) for c in one_confusion)
            ntl_set, missing_set = set(ntl_idx), set(missing_idx)
            for i, name in enumerate(names):
                affected_rows.append(dict(**common, Load_name=name,
                    Assigned_offset_min=int(offsets[i]),
                    NTL_underreported=(i in ntl_set and cfg["ntl_type"] == "ntl_underreport_subset_meters"),
                    NTL_no_data=(i in ntl_set and cfg["ntl_type"] == "ntl_no_data_subset_meters"),
                    Missing_data_affected=i in missing_set,
                    Missing_samples=int(missing_mask[i].sum())))

    raw = pd.DataFrame(raw_rows)
    metrics = pd.DataFrame(metric_rows)
    confusion = pd.DataFrame(confusion_rows)
    affected = pd.DataFrame(affected_rows)
    grouped = raw.groupby(["Scenario", "PV_percent", "Resolution_minutes",
                           "Category", "Method"], dropna=False)["Accuracy_percent"]
    summary = grouped.agg(Mean_accuracy_percent="mean",
                          SD_accuracy_percent="std", N_runs="count").reset_index()
    if not metrics.empty:
        metric_summary = (metrics.groupby(["Scenario", "Category", "Method"], dropna=False)
            [["Macro_F1_percent", "Macro_Precision_percent", "Macro_Recall_percent",
              "Original_accuracy_percent", "Observable_accuracy_percent", "Identification_coverage_percent",
              "N_unavailable", "N_artificial_correct", "Convergence_warnings"]]
            .agg(["mean", "std"]))
        metric_summary.columns = ["_".join(x) for x in metric_summary.columns]
        metric_summary = metric_summary.reset_index()
    else:
        metric_summary = pd.DataFrame()
    config = pd.DataFrame(MIXED_SCENARIOS)
    output = os.path.join(MIXED_OUTPUT_DIR, f"mixed_{NETWORK}_{RESAMPLE_MINUTES}min_corrected_prior001_{MIXED_N_SEEDS}seeds.xlsx")
    with pd.ExcelWriter(output) as writer:
        summary.to_excel(writer, "Accuracy_mean_SD", index=False)
        metric_summary.to_excel(writer, "Metrics_mean_SD", index=False)
        raw.to_excel(writer, "Accuracy_each_seed", index=False)
        metrics.to_excel(writer, "All_metrics_each_seed", index=False)
        confusion.to_excel(writer, "Confusion_each_seed", index=False)
        affected.to_excel(writer, "Meter_disturbance_log", index=False)
        config.to_excel(writer, "Scenario_config", index=False)
    print("\nSaved:", output)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    run_mixed_experiment()
