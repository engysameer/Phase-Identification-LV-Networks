# ============================================================
# PHASE IDENTIFICATION + METHOD COMPARISON
# 15-MINUTE SAMPLING + AMI TIME-ASYNCHRONIZATION TEST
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
SCENARIO_ROOT = r"C:\DSS_WORK\DGrid\PV_Scenarios_OpenDSS"

# choose one scenario folder
SCENARIO_DIR = os.path.join(SCENARIO_ROOT, "summer_pvPen_050_maint_000")

LOADS_ASSIGN_CSV = os.path.join(SCENARIO_DIR, "loads_with_pv_assignment.csv")
P_LOADS_CSV      = os.path.join(SCENARIO_DIR, "net_profiles_W.csv")
Q_LOADS_CSV      = os.path.join(SCENARIO_DIR, "q_demand_profiles_var.csv")
TR_CSV           = os.path.join(SCENARIO_DIR, "transformer_phase_power_and_q.csv")

NPTS = 1440
RESAMPLE_MINUTES = 1
NPTS_RESAMPLED = NPTS // RESAMPLE_MINUTES

# For your new OpenDSS-generated data, start with False
INVERT_TRANSFORMER_SIGN = False



# =========================
# Controls
# =========================
WIN_LEN = 60     # 4 samples x 15 minutes = 60-minute window
WIN_STEP = 15     # 1 sample x 15 minutes = 15-minute step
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

def normalize_shape(x):
    x = np.asarray(x, dtype=float)
    m = np.mean(x)
    s = np.std(x)
    if s < 1e-12:
        return np.zeros_like(x)
    return (x - m) / s




# ============================================================
# Knowledge reasoning helpers
# ============================================================



# ============================================================
# Original methods kept
# ============================================================




# ============================================================
# Knowledge reasoning methods kept
# ============================================================



# ============================================================
# Knowledge reasoning P+Q extensions
# ============================================================






# ============================================================
# Paper-style Elastic-Net method from Liao et al. (2024)
# ============================================================




# ============================================================
# Paper-style Elastic-Net P+Q extension
# NOTE: this P+Q version is an experimental extension; it is not the
# active-power-only formulation stated in Liao et al. (2024).
# ============================================================


# ============================================================
# Global methods kept
# ============================================================
def build_load_matrix(P_loads, use_normalized_shape=False):
    P_loads = np.asarray(P_loads, dtype=float)
    n_loads, T = P_loads.shape
    X = np.zeros((T, n_loads), dtype=float)

    for i in range(n_loads):
        x = P_loads[i].copy()
        if use_normalized_shape:
            x = normalize_shape(x)
        X[:, i] = x
    return X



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



# ============================================================
# Plot helpers
# ============================================================










# ============================================================
# Summary helper
# ============================================================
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










# ============================================================
# Wavelet P+Q extension
# ============================================================




# ============================================================
# BATCH EVALUATION + EXCEL EXPORT
# 15-MINUTE SAMPLING + AMI TIME ASYNCHRONIZATION
# ============================================================
#
# IMPORTANT:
# - All phase-identification model implementations above are unchanged.
# - Source data are 1-minute profiles.
# - Customer time shifts are applied FIRST on the 1-minute data.
# - The shifted data are THEN averaged into 15-minute samples.
# - Transformer P/Q remain on the original clock and are not shifted.
# - Every customer receives one independent fixed offset:
#
#       s_c ~ UniformInteger[-f, +f]
#
# - The same s_c is applied to that customer's P and Q.
# - No circular wraparound is used.
# - f samples are trimmed from the beginning and end before aggregation.
# - All methods receive exactly the same shifted dataset for a given seed.
# ============================================================

EVAL_SEASON = "summer"
MAINTENANCE_PERCENT = 0

PV_SCENARIOS = [0, 10, 50, 100]

# Maximum allowed customer clock offset in minutes.
TIME_SHIFT_MAX_MINUTES = [0, 1, 2, 3, 4, 5]

# Use 1 while checking the implementation.
# For final mean ± SD results, change to 30.
N_TIME_SHIFT_SEEDS = 30
TIME_SHIFT_SEEDS = (
    [42]
    if N_TIME_SHIFT_SEEDS == 1
    else list(range(1, N_TIME_SHIFT_SEEDS + 1))
)

OUTPUT_EXCEL = os.path.join(
    SCENARIO_ROOT,
    f"Bayesian_only_OpenDSS_time_shift_{RESAMPLE_MINUTES}min_prior_001.xlsx"
)

# Fixed physical/export phase order.
FIXED_TRANSFORMER_PERM = (0, 1, 2)

DISPLAY_METHODS = ["Bayesian (%)"]


def scenario_folder_from_pv(pv_pct):
    """Build folder name, e.g. summer_pvPen_050_maint_000."""
    return os.path.join(
        SCENARIO_ROOT,
        f"{EVAL_SEASON}_pvPen_{int(pv_pct):03d}_maint_{int(MAINTENANCE_PERCENT):03d}"
    )


def load_and_prepare_scenario(scenario_dir):
    """
    Load the original clean 1-minute customer and transformer P/Q data.
    Time shifting and 15-minute aggregation are done later.
    """
    loads_csv = os.path.join(
        scenario_dir,
        "loads_with_pv_assignment.csv"
    )
    p_csv = os.path.join(
        scenario_dir,
        "net_profiles_W.csv"
    )
    q_csv = os.path.join(
        scenario_dir,
        "q_demand_profiles_var.csv"
    )
    tr_csv = os.path.join(
        scenario_dir,
        "transformer_phase_power_and_q.csv"
    )

    for fp in [loads_csv, p_csv, q_csv, tr_csv]:
        if not os.path.exists(fp):
            raise FileNotFoundError(
                f"Missing required scenario file: {fp}"
            )

    loads_df = load_scenario_loads_csv(loads_csv)

    P = load_wide_profiles_csv(
        p_csv,
        loads_df,
        npts=NPTS
    )

    Q = load_wide_profiles_csv(
        q_csv,
        loads_df,
        npts=NPTS
    )

    TP, TQ = load_transformer_csv(
        tr_csv,
        npts=NPTS
    )

    if INVERT_TRANSFORMER_SIGN:
        TP = -TP
        TQ = -TQ

    TP = TP[:, FIXED_TRANSFORMER_PERM]
    TQ = TQ[:, FIXED_TRANSFORMER_PERM]

    return loads_df, P, Q, TP, TQ


def make_time_shifted_15min_copy(
    P,
    Q,
    TP,
    TQ,
    max_offset_min,
    seed
):
    """
    Apply AMI time asynchronization to all customer meters at
    1-minute resolution, then aggregate to 15-minute samples.

    For each customer c:
        s_c ~ UniformInteger[-f, +f]

    Shift convention:
        P_async[c, i] = P[c, i + s_c]
        Q_async[c, i] = Q[c, i + s_c]

    Example:
        s_c = +3 means that at nominal time 10:00,
        the customer contributes its original 10:03 measurement.

    Transformer P/Q are not shifted.

    After shifting, the common valid interval is retained and then
    averaged into RESAMPLE_MINUTES-minute blocks.
    """
    P = np.asarray(P, dtype=float)
    Q = np.asarray(Q, dtype=float)
    TP = np.asarray(TP, dtype=float)
    TQ = np.asarray(TQ, dtype=float)

    if P.shape != Q.shape:
        raise ValueError(
            "Customer P and Q arrays must have the same shape."
        )

    n_loads, T = P.shape
    f = int(max_offset_min)

    if f < 0:
        raise ValueError(
            "max_offset_min must be >= 0."
        )

    if 2 * f >= T:
        raise ValueError(
            "Time shift is too large for the available time series."
        )

    if f == 0:
        offsets = np.zeros(
            n_loads,
            dtype=int
        )

        P_shifted = P.copy()
        Q_shifted = Q.copy()
        TP_ref = TP.copy()
        TQ_ref = TQ.copy()

    else:
        rng = np.random.default_rng(seed)

        # One fixed independent offset for every customer.
        offsets = rng.integers(
            -f,
            f + 1,
            size=n_loads
        )

        # Nominal timestamps that are valid for every possible shift.
        t = np.arange(
            f,
            T - f
        )

        P_shifted = np.empty(
            (n_loads, len(t)),
            dtype=float
        )

        Q_shifted = np.empty(
            (n_loads, len(t)),
            dtype=float
        )

        for c, s_c in enumerate(offsets):
            source_idx = t + int(s_c)

            P_shifted[c, :] = P[c, source_idx]
            Q_shifted[c, :] = Q[c, source_idx]

        # Transformer stays synchronized.
        TP_ref = TP[t, :].copy()
        TQ_ref = TQ[t, :].copy()

    # --------------------------------------------------------
    # Convert shifted 1-minute profiles to 15-minute samples.
    # These helper functions use the mean of each block.
    # --------------------------------------------------------
    P_15 = aggregate_load_profiles(
        P_shifted,
        RESAMPLE_MINUTES
    )

    Q_15 = aggregate_load_profiles(
        Q_shifted,
        RESAMPLE_MINUTES
    )

    TP_15 = aggregate_transformer_profiles(
        TP_ref,
        RESAMPLE_MINUTES
    )

    TQ_15 = aggregate_transformer_profiles(
        TQ_ref,
        RESAMPLE_MINUTES
    )

    return P_15, Q_15, TP_15, TQ_15, offsets


# Evaluation metrics: unassigned predictions (0) count as incorrect.
def evaluate_predictions(df, elapsed_seconds):
    y_true = df["true_phase"].to_numpy(dtype=int)
    y_pred = df["pred_phase"].to_numpy(dtype=int)
    if not np.isin(y_true, [1, 2, 3]).all():
        raise ValueError("Expected true phases 1, 2, 3")
    if not np.isin(y_pred, [0, 1, 2, 3]).all():
        raise ValueError("Expected predicted phases 0, 1, 2, 3")
    cm = np.zeros((3, 4), dtype=int)
    for actual, predicted in zip(y_true, y_pred):
        cm[actual - 1, predicted if predicted == 0 else predicted] += 1
    # Column 0 is Unassigned; columns 1,2,3 are phases A,B,C.
    if cm.sum() != len(y_true):
        raise AssertionError("Confusion matrix total does not match customer count")
    metrics = {
        "Accuracy_percent": 100.0 * np.mean(y_true == y_pred),
        "Execution_time_seconds": float(elapsed_seconds),
        "N_customers": int(len(y_true)),
        "N_unassigned": int(np.sum(y_pred == 0)),
    }
    prec, rec, f1 = [], [], []
    for phase, letter in [(1, "A"), (2, "B"), (3, "C")]:
        tp = int(cm[phase - 1, phase])
        fp = int(cm[:, phase].sum() - tp)
        fn = int(cm[phase - 1, :].sum() - tp)
        pp = tp / (tp + fp) if tp + fp else 0.0
        rr = tp / (tp + fn) if tp + fn else 0.0
        ff = 2 * pp * rr / (pp + rr) if pp + rr else 0.0
        metrics.update({f"Precision_{letter}": pp, f"Recall_{letter}": rr, f"F1_{letter}": ff})
        prec.append(pp); rec.append(rr); f1.append(ff)
    metrics.update({"Macro_precision": float(np.mean(prec)),
                    "Macro_recall": float(np.mean(rec)),
                    "Macro_F1": float(np.mean(f1))})
    confusion = []
    for phase, letter in [(1, "A"), (2, "B"), (3, "C")]:
        for predicted, label in [(0, "Unassigned"), (1, "A"), (2, "B"), (3, "C")]:
            confusion.append({"True_phase": letter, "Predicted_phase": label,
                              "Count": int(cm[phase - 1, predicted])})
    return metrics, confusion


def run_selected_methods_once(P, Q, TP, TQ, loads_df):
    names = loads_df["load_name"].to_list()
    true_phase = loads_df["true_phase"].to_numpy(int)
    evaluation_details = {}
    p_results = {}
    pq_results = {}
    if USE_GLOBAL_BAYESIAN:
        started_at = time.perf_counter()
        bayes_df, *_ = global_bayesian_phase_assignment(
            P_loads=P,
            Pfz_W=TP,
            load_names=names,
            true_phase=true_phase,
            lambda_prior=GLOBAL_BAYES_LAMBDA_PRIOR,
            noise_var=GLOBAL_BAYES_NOISE_VAR,
            positive=True,
            use_normalized_shape=False
        )

        _metrics, _confusion = evaluate_predictions(bayes_df, time.perf_counter() - started_at)

        evaluation_details[("P_only", "Bayesian (%)")] = (_metrics, _confusion)


        p_results["Bayesian (%)"] = (
            100.0 * accuracy_from_df(bayes_df)
        )

    if USE_GLOBAL_BAYESIAN:
        started_at = time.perf_counter()
        bayes_pq_df, *_ = (
            global_bayesian_phase_assignment_PQ(
                P_loads=P,
                Q_loads=Q,
                Pfz_W=TP,
                Qfz_var=TQ,
                load_names=names,
                true_phase=true_phase,
                lambda_prior=GLOBAL_BAYES_LAMBDA_PRIOR,
                noise_var=GLOBAL_BAYES_NOISE_VAR,
                positive=True,
                alpha_p=GLOBAL_PQ_ALPHA_P,
                alpha_q=GLOBAL_PQ_ALPHA_Q,
                use_normalized_shape=False
            )
        )

        _metrics, _confusion = evaluate_predictions(bayes_pq_df, time.perf_counter() - started_at)

        evaluation_details[("P_plus_Q", "Bayesian (%)")] = (_metrics, _confusion)


        pq_results["Bayesian (%)"] = (
            100.0 * accuracy_from_df(bayes_pq_df)
        )
    return p_results, pq_results, evaluation_details


def mean_sd(values):
    x = np.asarray(
        values,
        dtype=float
    )

    x = x[np.isfinite(x)]

    if len(x) == 0:
        return np.nan, np.nan

    mean = float(np.mean(x))

    sd = (
        float(np.std(x, ddof=1))
        if len(x) > 1
        else 0.0
    )

    return mean, sd


def format_mean_sd(mean, sd):
    if not np.isfinite(mean):
        return "N/A"

    if not np.isfinite(sd):
        sd = 0.0

    return f"{mean:.1f} ± {sd:.1f}"


def case_label(
    pv_pct,
    max_shift
):
    if pv_pct == 0 and max_shift == 0:
        return "Original (No PV)"

    if max_shift == 0:
        return f"{pv_pct}% PV"

    if pv_pct == 0:
        return (
            f"No PV + Time shift ±{max_shift} min"
        )

    return (
        f"{pv_pct}% PV + Time shift ±{max_shift} min"
    )


def build_display_summary(
    stats_by_case,
    category
):
    """
    Build wide copy-friendly table.
    """
    rows = []

    for pv_pct in PV_SCENARIOS:
        for max_shift in TIME_SHIFT_MAX_MINUTES:

            label = case_label(
                pv_pct,
                max_shift
            )

            s = stats_by_case[
                (
                    pv_pct,
                    max_shift,
                    category
                )
            ]

            row = {
                "Model": label
            }

            for method in DISPLAY_METHODS:
                row[method] = format_mean_sd(
                    s[method]["mean"],
                    s[method]["sd"]
                )

            rows.append(row)

        if pv_pct != PV_SCENARIOS[-1]:
            rows.append({
                "Model": "",
                **{
                    m: ""
                    for m in DISPLAY_METHODS
                }
            })

    return pd.DataFrame(
        rows,
        columns=[
            "Model"
        ] + DISPLAY_METHODS
    )


def export_excel(
    summary_p,
    summary_pq,
    raw_runs_df,
    stats_numeric_df,
    offsets_df,
    metrics_runs_df, metrics_mean_sd_df, confusion_runs_df, confusion_mean_sd_df, confusion_matrices_df
):
    config_df = pd.DataFrame({
        "Setting": [
            "Season",
            "Maintenance (%)",
            "PV scenarios (%)",
            "Source resolution (min)",
            "Output sampling interval (min)",
            "Maximum time shifts (min)",
            "Time-shift seeds per non-zero case",
            "Offset distribution",
            "Customers shifted",
            "Same offset applied to customer P and Q",
            "Transformer shifted",
            "Boundary handling",
            "Transformer phase order",
            "P+Q alpha P",
            "P+Q alpha Q",
            "Bayesian lambda prior",
            "Bayesian noise variance",
        ],
        "Value": [
            EVAL_SEASON,
            MAINTENANCE_PERCENT,
            str(PV_SCENARIOS),
            1,
            RESAMPLE_MINUTES,
            str(TIME_SHIFT_MAX_MINUTES),
            N_TIME_SHIFT_SEEDS,
            "Independent discrete uniform integer in [-f,+f]",
            "All customers",
            True,
            False,
            "Trim f 1-minute samples from each edge; then average into output-resolution blocks",
            "A,B,C fixed (0,1,2)",
            ALPHA_P,
            ALPHA_Q,
            GLOBAL_BAYES_LAMBDA_PRIOR,
            str(GLOBAL_BAYES_NOISE_VAR),
        ]
    })

    with pd.ExcelWriter(
        OUTPUT_EXCEL
    ) as writer:

        summary_p.to_excel(
            writer,
            sheet_name="Summary_P_only",
            index=False
        )

        summary_pq.to_excel(
            writer,
            sheet_name="Summary_P_plus_Q",
            index=False
        )

        stats_numeric_df.to_excel(
            writer,
            sheet_name="Mean_SD_numeric",
            index=False
        )

        raw_runs_df.to_excel(
            writer,
            sheet_name="Raw_runs",
            index=False
        )

        offsets_df.to_excel(
            writer,
            sheet_name="Customer_offsets",
            index=False
        )

        metrics_runs_df.to_excel(writer, sheet_name="Metrics_runs", index=False)
        metrics_mean_sd_df.to_excel(writer, sheet_name="Metrics_mean_SD", index=False)
        confusion_runs_df.to_excel(writer, sheet_name="Confusion_runs", index=False)
        confusion_mean_sd_df.to_excel(writer, sheet_name="Confusion_mean_SD", index=False)
        confusion_matrices_df.to_excel(writer, sheet_name="Confusion_matrices", index=False)

        config_df.to_excel(
            writer,
            sheet_name="Config",
            index=False
        )

    print(
        f"\nExcel results saved to:\n{OUTPUT_EXCEL}"
    )


if __name__ == "__main__":

    pd.set_option(
        "display.max_columns",
        None
    )

    pd.set_option(
        "display.width",
        260
    )

    raw_rows = []
    stats_by_case = {}
    numeric_rows = []
    offset_rows = []
    metric_rows = []
    confusion_rows = []

    for pv_pct in PV_SCENARIOS:

        scenario_dir = scenario_folder_from_pv(
            pv_pct
        )

        print(
            "\n" + "#" * 80
        )

        print(
            f"PV SCENARIO: {pv_pct}%"
        )

        print(
            f"Scenario folder: {scenario_dir}"
        )

        print(
            "#" * 80
        )

        (
            loads_df,
            P_clean,
            Q_clean,
            TP_clean,
            TQ_clean
        ) = load_and_prepare_scenario(
            scenario_dir
        )

        load_names = (
            loads_df["load_name"]
            .to_list()
        )

        for max_shift in TIME_SHIFT_MAX_MINUTES:

            label = case_label(
                pv_pct,
                max_shift
            )

            print(
                "\n" + "=" * 80
            )

            print(
                f"CASE: {label}"
            )

            print(
                "=" * 80
            )

            seeds = (
                [0]
                if max_shift == 0
                else TIME_SHIFT_SEEDS
            )

            case_values = {
                "P_only": {
                    m: []
                    for m in DISPLAY_METHODS
                },
                "P_plus_Q": {
                    m: []
                    for m in DISPLAY_METHODS
                },
            }

            for run_number, seed in enumerate(
                seeds,
                start=1
            ):

                print(
                    f"  Run {run_number}/{len(seeds)} | "
                    f"max time shift=±{max_shift} min | "
                    f"{RESAMPLE_MINUTES}-min sampling | seed={seed}"
                )

                (
                    P,
                    Q,
                    TP,
                    TQ,
                    offsets
                ) = make_time_shifted_15min_copy(
                    P_clean,
                    Q_clean,
                    TP_clean,
                    TQ_clean,
                    max_offset_min=max_shift,
                    seed=seed
                )

                for i, s_c in enumerate(
                    offsets
                ):
                    offset_rows.append({
                        "Model": label,
                        "PV_percent": pv_pct,
                        "Max_time_shift_min": max_shift,
                        "Seed": seed,
                        "Load_index": i,
                        "Load_name": load_names[i],
                        "Assigned_offset_min": int(s_c),
                    })

                p_res, pq_res, evaluation_details = (
                    run_selected_methods_once(
                        P,
                        Q,
                        TP,
                        TQ,
                        loads_df
                    )
                )

                for (category, method), (metrics, confusion) in evaluation_details.items():
                    metadata = {"Model": label, "PV_percent": pv_pct,
                                "Max_time_shift_min": max_shift,
                                "Sampling_interval_min": RESAMPLE_MINUTES,
                                "Seed": seed, "Category": category, "Method": method}
                    metric_rows.append({**metadata, **metrics})
                    confusion_rows.extend({**metadata, **cell} for cell in confusion)

                for category, result_dict in [
                    ("P_only", p_res),
                    ("P_plus_Q", pq_res)
                ]:

                    for method, accuracy_pct in (
                        result_dict.items()
                    ):

                        case_values[
                            category
                        ][
                            method
                        ].append(
                            accuracy_pct
                        )

                        raw_rows.append({
                            "Model": label,
                            "PV_percent": pv_pct,
                            "Max_time_shift_min": max_shift,
                            "Sampling_interval_min": RESAMPLE_MINUTES,
                            "Seed": seed,
                            "Category": category,
                            "Method": method,
                            "Accuracy_percent": accuracy_pct,
                            "N_time_samples_used": P.shape[1],
                        })

            for category in [
                "P_only",
                "P_plus_Q"
            ]:

                stats_by_case[
                    (
                        pv_pct,
                        max_shift,
                        category
                    )
                ] = {}

                for method in DISPLAY_METHODS:

                    mean, sd = mean_sd(
                        case_values[
                            category
                        ][
                            method
                        ]
                    )

                    stats_by_case[
                        (
                            pv_pct,
                            max_shift,
                            category
                        )
                    ][
                        method
                    ] = {
                        "mean": mean,
                        "sd": sd
                    }

                    numeric_rows.append({
                        "Model": label,
                        "PV_percent": pv_pct,
                        "Max_time_shift_min": max_shift,
                        "Sampling_interval_min": RESAMPLE_MINUTES,
                        "Category": category,
                        "Method": method,
                        "Mean_accuracy_percent": mean,
                        "SD_accuracy_percent": sd,
                        "N_runs": len(seeds),
                    })

    summary_p = build_display_summary(
        stats_by_case,
        "P_only"
    )

    summary_pq = build_display_summary(
        stats_by_case,
        "P_plus_Q"
    )

    raw_runs_df = pd.DataFrame(
        raw_rows
    )

    stats_numeric_df = pd.DataFrame(
        numeric_rows
    )

    offsets_df = pd.DataFrame(
        offset_rows
    )

    metrics_runs_df = pd.DataFrame(metric_rows)
    confusion_runs_df = pd.DataFrame(confusion_rows)
    grouping = ["Model", "PV_percent", "Max_time_shift_min", "Sampling_interval_min", "Category", "Method"]
    metric_columns = [c for c in metrics_runs_df.columns if c not in grouping + ["Seed"]]
    metrics_mean_sd_df = metrics_runs_df.groupby(grouping, dropna=False)[metric_columns].agg(["mean", "std"])
    metrics_mean_sd_df.columns = [f"{metric}_{stat.upper()}" for metric, stat in metrics_mean_sd_df.columns]
    metrics_mean_sd_df = metrics_mean_sd_df.reset_index()
    metrics_mean_sd_df["N_runs"] = metrics_runs_df.groupby(grouping, dropna=False).size().to_numpy()
    # SD is undefined for a single run, rather than evidence of zero variability.
    confusion_grouping = grouping + ["True_phase", "Predicted_phase"]
    confusion_mean_sd_df = confusion_runs_df.groupby(confusion_grouping, dropna=False)["Count"].agg(["mean", "std"]).reset_index()
    confusion_mean_sd_df = confusion_mean_sd_df.rename(columns={"mean": "Count_MEAN", "std": "Count_SD"})
    confusion_matrices_df = confusion_runs_df.pivot_table(
        index=grouping + ["Seed", "True_phase"], columns="Predicted_phase",
        values="Count", aggfunc="sum", fill_value=0
    ).reset_index()
    confusion_matrices_df = confusion_matrices_df.reindex(
        columns=grouping + ["Seed", "True_phase", "A", "B", "C", "Unassigned"], fill_value=0
    )

    print(
        "\n=== P-ONLY SUMMARY — SAMPLING (mean ± SD) ==="
    )

    print(
        summary_p.to_string(
            index=False
        )
    )

    print(
        "\n=== P+Q SUMMARY — SAMPLING (mean ± SD) ==="
    )

    print(
        summary_pq.to_string(
            index=False
        )
    )

    export_excel(
        summary_p,
        summary_pq,
        raw_runs_df,
        stats_numeric_df,
        offsets_df,
        metrics_runs_df, metrics_mean_sd_df, confusion_runs_df, confusion_mean_sd_df, confusion_matrices_df
    )
