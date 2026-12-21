# -*- coding: utf-8 -*-
"""
Created on Wed Apr 22 17:17:19 2026

@author: Engy

Updated version:
- Keeps your original corruption experiments.
- Adds realistic smart-meter missing-data scenarios:
    1) Missing only for a subset of meters.
    2) Some meters have no data at all for the whole day.
"""

import os
import time
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ============================================================
# Optional external methods
# ============================================================
SCIPY_AVAILABLE = True
try:
    from scipy.signal import savgol_filter
except Exception:
    SCIPY_AVAILABLE = False
    warnings.warn("scipy not available. Savitzky-Golay filter will be disabled.")

PYWT_AVAILABLE = True
try:
    import pywt
except Exception:
    PYWT_AVAILABLE = False
    warnings.warn("pywt not available. Wavelet denoising will be disabled.")

SKLEARN_AVAILABLE = True
try:
    from sklearn.impute import KNNImputer
    from sklearn.linear_model import Lasso, ElasticNet
except Exception:
    SKLEARN_AVAILABLE = False
    warnings.warn(
        "scikit-learn not available. KNN imputation and Elastic Net will be disabled."
    )

# ============================================================
# OPENDSS DATASET
# ============================================================
SCENARIO_ROOT = r"C:\DSS_WORK\DGrid\PV_Scenarios_OpenDSS"
SCENARIO_DIR = os.path.join(
    SCENARIO_ROOT,
    "summer_pvPen_000_maint_000"
)

LOADS_ASSIGN_CSV = os.path.join(SCENARIO_DIR, "loads_with_pv_assignment.csv")
P_LOADS_CSV      = os.path.join(SCENARIO_DIR, "net_profiles_W.csv")
Q_LOADS_CSV      = os.path.join(SCENARIO_DIR, "q_demand_profiles_var.csv")
TR_CSV           = os.path.join(SCENARIO_DIR, "transformer_phase_power_and_q.csv")

NPTS = 1440
RESAMPLE_MINUTES = 1

# OpenDSS transformer values already use the required sign convention.
INVERT_TRANSFORMER_SIGN = False

# ============================================================
# Lasso controls
# ============================================================
USE_GLOBAL_LASSO = True
GLOBAL_LASSO_ALPHA = 1e-2

# ============================================================
# Bayesian controls
# ============================================================
GLOBAL_BAYES_LAMBDA_PRIOR = 0.01
GLOBAL_BAYES_NOISE_VAR = None

# ============================================================
# Paper-style Elastic Net controls
# ============================================================
USE_PAPER_ELASTICNET = True
PAPER_ENET_LAMBDA = 0.0015
PAPER_ENET_RHO = 0.5
PAPER_ENET_POSITIVE = False
PAPER_ENET_COEF_THRESHOLD = None

# ============================================================
# Preprocessing controls
# ============================================================
USE_MOVING_AVERAGE = True
MOVING_AVERAGE_WINDOW = 5

USE_MEDIAN_FILTER = True
MEDIAN_FILTER_WINDOW = 5

USE_INTERPOLATION = True
USE_INTERP_PLUS_MA = True

USE_SAVGOL = True and SCIPY_AVAILABLE
SAVGOL_WINDOW = 11
SAVGOL_POLYORDER = 2

USE_WAVELET = True and PYWT_AVAILABLE
WAVELET_NAME = "db4"
WAVELET_MODE = "soft"
WAVELET_LEVEL = None

USE_KNN_IMPUTATION = True and SKLEARN_AVAILABLE
KNN_NEIGHBORS = 5

PLOT_EXAMPLE_LOADS = True
N_EXAMPLE_LOADS = 2

# ============================================================
# Corruption experiment controls
# ============================================================
RANDOM_SEED = 42
N_SEEDS = 30

CORRUPTION_CONFIGS = [
    {"name": "clean", "type": "clean"},

    # {"name": "gaussian_noise_10pct", "type": "gaussian_noise",
    #  "noise_percent": 10.0, "mode": "multiplicative"},

    # # Original missing-data case:
    # # 10% missing time for every load/meter.
    # {"name": "missing_intervals_10pct_all_meters", "type": "missing_intervals",
    #  "missing_fraction": 0.10, "min_block": 15, "max_block": 120},

    # {"name": "spikes_1pct_amp3", "type": "spikes",
    #  "spike_fraction": 0.01, "spike_scale": 3.0},

    # {"name": "nonstationary_noise", "type": "nonstationary_noise",
    #  "low_noise_percent": 2.0, "high_noise_percent": 15.0,
    #  "change_point": 720, "mode": "multiplicative"},

    # {"name": "pv_masking_mild", "type": "pv_masking",
    #  "pv_strength": 0.25, "solar_start": 540, "solar_end": 1020},

    # {"name": "mixed_pv_noise_missing", "type": "mixed",
    #  "noise_percent": 10.0,
    #  "missing_fraction": 0.10,
    #  "min_block": 15,
    #  "max_block": 120,
    #  "pv_strength": 0.25,
    #  "solar_start": 540,
    #  "solar_end": 1020,
    #  "mode": "multiplicative"},

    # ========================================================
    # New realistic subset-meter missing-data scenarios
    # ========================================================

    # Your requested case:
    # 5% of smart meters are affected.
    # Each affected meter loses about 15% of the day.
    # 15% of 1440 = about 216 missing minutes per affected meter.
    {"name": "missing_15pct_time_5pct_meters", "type": "missing_subset_meters",
     "meter_fraction": 0.05,
     "missing_fraction": 0.15,
     "min_block": 15,
     "max_block": 120},

    # Few meters, mild missing data.
    {"name": "missing_5pct_time_5pct_meters", "type": "missing_subset_meters",
     "meter_fraction": 0.05,
     "missing_fraction": 0.05,
     "min_block": 15,
     "max_block": 60},

    # Some meters with serious communication dropouts.
    {"name": "missing_25pct_time_10pct_meters", "type": "missing_subset_meters",
     "meter_fraction": 0.10,
     "missing_fraction": 0.25,
     "min_block": 30,
     "max_block": 180},

    # Many meters with short gaps.
    {"name": "missing_5pct_time_30pct_meters", "type": "missing_subset_meters",
     "meter_fraction": 0.30,
     "missing_fraction": 0.05,
     "min_block": 5,
     "max_block": 30},

    # Few meters but very unreliable.
    {"name": "missing_40pct_time_5pct_meters", "type": "missing_subset_meters",
     "meter_fraction": 0.05,
     "missing_fraction": 0.40,
     "min_block": 60,
     "max_block": 240},

    # Widespread moderate communication degradation.
    {"name": "missing_20pct_time_50pct_meters", "type": "missing_subset_meters",
     "meter_fraction": 0.50,
     "missing_fraction": 0.20,
     "min_block": 30,
     "max_block": 120},

    # ========================================================
    # New full-missing-load scenarios
    # ========================================================

    # # Some smart meters provide no data at all for the whole day.
    # # Example: 5% of meters are completely unavailable.
    # {"name": "no_data_5pct_meters", "type": "no_data_subset_meters",
    #  "meter_fraction": 0.05},

    # # More severe case: 10% of meters have no data at all.
    # {"name": "no_data_10pct_meters", "type": "no_data_subset_meters",
    #  "meter_fraction": 0.10},
    
        # ========================================================
    # Non-technical loss scenarios
    # ========================================================
    
    # {"name": "ntl_no_data_5pct_meters", "type": "ntl_no_data_subset_meters",
    #  "meter_fraction": 0.05},
    
    # {"name": "ntl_no_data_10pct_meters", "type": "ntl_no_data_subset_meters",
    #  "meter_fraction": 0.10},
    
    # {"name": "ntl_underreport_50pct_for_10pct_meters", "type": "ntl_underreport_subset_meters",
    #  "meter_fraction": 0.10,
    #  "reported_fraction": 0.50},
    
    # ========================================================
    # Non-technical loss scenarios
    # ========================================================
    
    {"name": "ntl_no_data_5pct_meters", "type": "ntl_no_data_subset_meters",
     "meter_fraction": 0.05},
    
    {"name": "ntl_no_data_10pct_meters", "type": "ntl_no_data_subset_meters",
     "meter_fraction": 0.10},
    
    {"name": "ntl_no_data_20pct_meters", "type": "ntl_no_data_subset_meters",
     "meter_fraction": 0.20},
    
    {"name": "ntl_no_data_25pct_meters", "type": "ntl_no_data_subset_meters",
     "meter_fraction": 0.25},
    
    {"name": "ntl_no_data_50pct_meters", "type": "ntl_no_data_subset_meters",
     "meter_fraction": 0.50},
    
    {"name": "ntl_underreport_50pct_for_10pct_meters", "type": "ntl_underreport_subset_meters",
     "meter_fraction": 0.10,
     "reported_fraction": 0.50},
]

# ============================================================
# Readers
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
        raise ValueError(f"{os.path.basename(path)} missing load columns. Examples: {missing_cols[:10]}")

    return df[load_names].to_numpy(dtype=float).T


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
# Basic helpers
# ============================================================
def normalize_shape(x):
    x = np.asarray(x, dtype=float)
    m = np.mean(x)
    s = np.std(x)
    if s < 1e-12:
        return np.zeros_like(x)
    return (x - m) / s


def accuracy_from_df(df):
    if df is None or len(df) == 0:
        return np.nan
    if "true_phase" not in df.columns or "pred_phase" not in df.columns:
        return np.nan
    return float(np.mean(df["pred_phase"] == df["true_phase"]))


def estimate_noise_variance(y):
    y = np.asarray(y, dtype=float).ravel()
    y = y[np.isfinite(y)]
    if len(y) < 3:
        return 1.0
    v = float(np.var(y))
    if not np.isfinite(v) or v < 1e-12:
        v = 1.0
    return v


def reconstruction_mse(arr_hat, arr_true):
    arr_hat = np.asarray(arr_hat, dtype=float)
    arr_true = np.asarray(arr_true, dtype=float)
    mask = np.isfinite(arr_hat) & np.isfinite(arr_true)
    if not np.any(mask):
        return np.nan
    return float(np.mean((arr_hat[mask] - arr_true[mask]) ** 2))


def reconstruction_mse_on_mask(arr_hat, arr_true, mask):
    arr_hat = np.asarray(arr_hat, dtype=float)
    arr_true = np.asarray(arr_true, dtype=float)
    mask = np.asarray(mask, dtype=bool)
    valid = mask & np.isfinite(arr_hat) & np.isfinite(arr_true)
    if not np.any(valid):
        return np.nan
    return float(np.mean((arr_hat[valid] - arr_true[valid]) ** 2))

# ============================================================
# Corruption helpers
# ============================================================
def add_gaussian_percentage_noise(arr, noise_percent=5.0, seed=None, mode="multiplicative"):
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


def add_missing_intervals(arr, missing_fraction=0.1, min_block=15, max_block=120, seed=None):
    """
    Original method.

    Missing intervals are added to every signal/load.
    Example: missing_fraction=0.10 means about 10% of time is missing for every load.
    """
    x = np.asarray(arr, dtype=float).copy()
    rng = np.random.default_rng(seed)
    n_signals, T = x.shape

    total_missing_target = int(np.round(missing_fraction * T))
    missing_mask = np.zeros_like(x, dtype=bool)

    for i in range(n_signals):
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

    return x, missing_mask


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


def add_no_data_subset_meters(arr, meter_fraction=0.05, seed=None):
    """
    New realistic severe method.

    Some smart meters have no data at all for the whole day.

    Example:
        meter_fraction = 0.05

    Meaning:
        5% of meters are selected randomly.
        For each selected meter, all 1440 samples are set to NaN.
    """
    x = np.asarray(arr, dtype=float).copy()
    rng = np.random.default_rng(seed)
    n_signals, T = x.shape

    n_affected = max(1, int(np.round(meter_fraction * n_signals)))
    n_affected = min(n_affected, n_signals)
    affected_idx = rng.choice(n_signals, size=n_affected, replace=False)

    missing_mask = np.zeros_like(x, dtype=bool)
    x[affected_idx, :] = np.nan
    missing_mask[affected_idx, :] = True

    return x, missing_mask, affected_idx

def add_ntl_no_data_subset_meters(arr, meter_fraction=0.05, seed=None):
    """
    Non-technical loss:
    Meter reports NOTHING but load still exists physically.
    """
    x = np.asarray(arr, dtype=float).copy()
    rng = np.random.default_rng(seed)

    n_signals, T = x.shape
    n_affected = max(1, int(np.round(meter_fraction * n_signals)))
    n_affected = min(n_affected, n_signals)

    affected_idx = rng.choice(n_signals, size=n_affected, replace=False)

    missing_mask = np.zeros_like(x, dtype=bool)
    x[affected_idx, :] = np.nan
    missing_mask[affected_idx, :] = True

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

def add_spikes(arr, spike_fraction=0.01, spike_scale=3.0, seed=None):
    x = np.asarray(arr, dtype=float).copy()
    rng = np.random.default_rng(seed)
    n_signals, T = x.shape
    n_spikes = max(1, int(np.round(spike_fraction * T)))

    for i in range(n_signals):
        idx = rng.choice(T, size=n_spikes, replace=False)
        signs = rng.choice([-1.0, 1.0], size=n_spikes)
        local_scale = np.nanstd(x[i])
        if not np.isfinite(local_scale) or local_scale < 1e-12:
            local_scale = max(np.nanmean(np.abs(x[i])), 1.0)
        x[i, idx] = x[i, idx] + signs * spike_scale * local_scale

    return x


def add_nonstationary_noise(arr, low_noise_percent=2.0, high_noise_percent=15.0,
                            change_point=720, seed=None, mode="multiplicative"):
    x = np.asarray(arr, dtype=float).copy()
    n_signals, T = x.shape
    cp = int(np.clip(change_point, 1, T - 1))

    x1 = add_gaussian_percentage_noise(x[:, :cp], noise_percent=low_noise_percent, seed=seed, mode=mode)
    x2 = add_gaussian_percentage_noise(
        x[:, cp:], noise_percent=high_noise_percent,
        seed=None if seed is None else seed + 1, mode=mode
    )
    return np.concatenate([x1, x2], axis=1)


def solar_shape(T=1440, solar_start=540, solar_end=1020):
    t = np.arange(T)
    shape = np.zeros(T, dtype=float)
    mask = (t >= solar_start) & (t <= solar_end)
    if np.any(mask):
        phase = (t[mask] - solar_start) / max(1, (solar_end - solar_start))
        shape[mask] = np.sin(np.pi * phase) ** 2
    return shape


def add_pv_masking(arr, pv_strength=0.25, solar_start=540, solar_end=1020):
    x = np.asarray(arr, dtype=float).copy()
    n_signals, T = x.shape
    s = solar_shape(T=T, solar_start=solar_start, solar_end=solar_end)

    for i in range(n_signals):
        mean_signal = np.nanmean(np.abs(x[i]))
        mask_signal = pv_strength * mean_signal * s
        x[i] = x[i] - mask_signal

    return x


def apply_corruption_signals(arr_clean, config, seed=42):
    ctype = config["type"]
    missing_mask = np.zeros_like(arr_clean, dtype=bool)

    if ctype == "clean":
        return arr_clean.copy(), missing_mask

    if ctype == "gaussian_noise":
        x = add_gaussian_percentage_noise(
            arr_clean,
            noise_percent=config["noise_percent"],
            seed=seed,
            mode=config.get("mode", "multiplicative")
        )
        return x, missing_mask

    if ctype == "missing_intervals":
        x, missing_mask = add_missing_intervals(
            arr_clean,
            missing_fraction=config["missing_fraction"],
            min_block=config["min_block"],
            max_block=config["max_block"],
            seed=seed
        )
        return x, missing_mask

    if ctype == "missing_subset_meters":
        x, missing_mask, affected_idx = add_missing_intervals_subset_meters(
            arr_clean,
            meter_fraction=config["meter_fraction"],
            missing_fraction=config["missing_fraction"],
            min_block=config["min_block"],
            max_block=config["max_block"],
            seed=seed
        )
        print(f"Affected meters for {config['name']}: {len(affected_idx)} / {arr_clean.shape[0]}")
        return x, missing_mask

    if ctype == "no_data_subset_meters":
        x, missing_mask, affected_idx = add_no_data_subset_meters(
            arr_clean,
            meter_fraction=config["meter_fraction"],
            seed=seed
        )
        print(f"Meters with no data for {config['name']}: {len(affected_idx)} / {arr_clean.shape[0]}")
        return x, missing_mask

    if ctype == "ntl_no_data_subset_meters":
        x, missing_mask, affected_idx = add_ntl_no_data_subset_meters(
            arr_clean,
            meter_fraction=config["meter_fraction"],
            seed=seed
        )
        print(f"NTL no-data meters for {config['name']}: {len(affected_idx)} / {arr_clean.shape[0]}")
        return x, missing_mask

    if ctype == "ntl_underreport_subset_meters":
        x, missing_mask, affected_idx = add_ntl_underreport_subset_meters(
            arr_clean,
            meter_fraction=config["meter_fraction"],
            reported_fraction=config["reported_fraction"],
            seed=seed
        )
        print(f"NTL underreporting meters for {config['name']}: {len(affected_idx)} / {arr_clean.shape[0]}")
        return x, missing_mask

    if ctype == "spikes":
        x = add_spikes(
            arr_clean,
            spike_fraction=config["spike_fraction"],
            spike_scale=config["spike_scale"],
            seed=seed
        )
        return x, missing_mask

    if ctype == "nonstationary_noise":
        x = add_nonstationary_noise(
            arr_clean,
            low_noise_percent=config["low_noise_percent"],
            high_noise_percent=config["high_noise_percent"],
            change_point=config["change_point"],
            seed=seed,
            mode=config.get("mode", "multiplicative")
        )
        return x, missing_mask

    if ctype == "pv_masking":
        x = add_pv_masking(
            arr_clean,
            pv_strength=config["pv_strength"],
            solar_start=config["solar_start"],
            solar_end=config["solar_end"]
        )
        return x, missing_mask

    if ctype == "mixed":
        x = add_pv_masking(
            arr_clean,
            pv_strength=config["pv_strength"],
            solar_start=config["solar_start"],
            solar_end=config["solar_end"]
        )
        x = add_gaussian_percentage_noise(
            x,
            noise_percent=config["noise_percent"],
            seed=seed,
            mode=config.get("mode", "multiplicative")
        )
        x, missing_mask = add_missing_intervals(
            x,
            missing_fraction=config["missing_fraction"],
            min_block=config["min_block"],
            max_block=config["max_block"],
            seed=None if seed is None else seed + 10
        )
        return x, missing_mask

    raise ValueError(f"Unknown corruption type: {ctype}")


def apply_corruption_loads(P_clean, config, seed=42):
    return apply_corruption_signals(P_clean, config, seed=seed)


def apply_corruption_transformer(Pfz_clean, config, seed=42):
    Pfz_sig = Pfz_clean.T
    Pfz_corrupt_sig, tr_missing_mask_sig = apply_corruption_signals(Pfz_sig, config, seed=seed)
    return Pfz_corrupt_sig.T, tr_missing_mask_sig.T


def recompute_transformer_from_loads(P_loads, true_phase):
    P_loads = np.asarray(P_loads, dtype=float)
    true_phase = np.asarray(true_phase, dtype=int)

    T = P_loads.shape[1]
    Pfz = np.zeros((T, 3), dtype=float)

    for ph in [1, 2, 3]:
        idx = np.where(true_phase == ph)[0]
        Pfz[:, ph - 1] = np.nansum(P_loads[idx, :], axis=0)

    return Pfz

# ============================================================
# 15-minute aggregation helpers
# IMPORTANT: aggregate clean signals FIRST to 15-minute averages,
# then apply corruption to the aggregated signals.
# ============================================================
def aggregate_customer_power(P_loads, block_minutes=15):
    P_loads = np.asarray(P_loads, dtype=float)
    n_loads, T = P_loads.shape
    usable = (T // block_minutes) * block_minutes
    P2 = P_loads[:, :usable].reshape(n_loads, -1, block_minutes)
    # Keep a block missing only when all 1-minute values in that block are missing.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        return np.nanmean(P2, axis=2)


def aggregate_transformer_power(Pfz, block_minutes=15):
    Pfz = np.asarray(Pfz, dtype=float)
    T, n_phases = Pfz.shape
    usable = (T // block_minutes) * block_minutes
    F2 = Pfz[:usable, :].reshape(-1, block_minutes, n_phases)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        return np.nanmean(F2, axis=1)


def aggregate_customer_mask(mask, block_minutes=15):
    mask = np.asarray(mask, dtype=bool)
    n_loads, T = mask.shape
    usable = (T // block_minutes) * block_minutes
    M2 = mask[:, :usable].reshape(n_loads, -1, block_minutes)
    # The aggregated point is missing only if every 1-minute point was missing.
    return np.all(M2, axis=2)


def aggregate_transformer_mask(mask, block_minutes=15):
    mask = np.asarray(mask, dtype=bool)
    T, n_phases = mask.shape
    usable = (T // block_minutes) * block_minutes
    M2 = mask[:usable, :].reshape(-1, block_minutes, n_phases)
    return np.all(M2, axis=1)


# ============================================================
# Preprocessing helpers
# ============================================================
def interpolate_1d(x):
    x = np.asarray(x, dtype=float).ravel()
    n = len(x)
    idx = np.arange(n)
    mask = np.isfinite(x)

    if np.all(mask):
        return x.copy()
    if np.sum(mask) == 0:
        # Important for the new "no data at all" scenario.
        # If an entire meter is missing, simple interpolation is impossible.
        # Here it is replaced by zeros so the Bayesian method can still run.
        return np.zeros_like(x)

    out = x.copy()
    out[~mask] = np.interp(idx[~mask], idx[mask], x[mask])
    return out


def interpolate_missing(arr):
    arr = np.asarray(arr, dtype=float)
    out = np.zeros_like(arr)
    for i in range(arr.shape[0]):
        out[i] = interpolate_1d(arr[i])
    return out


def moving_average_1d(x, window=5):
    x = np.asarray(x, dtype=float).ravel()
    if window <= 1:
        return x.copy()
    kernel = np.ones(window, dtype=float) / float(window)
    x_fill = x.copy()
    if np.isnan(x_fill).any():
        x_fill = interpolate_1d(x_fill)
    return np.convolve(x_fill, kernel, mode="same")


def moving_average_denoise(arr, window=5):
    arr = np.asarray(arr, dtype=float)
    out = np.zeros_like(arr)
    for i in range(arr.shape[0]):
        out[i] = moving_average_1d(arr[i], window=window)
    return out


def median_filter_1d(x, window=5):
    x = np.asarray(x, dtype=float).ravel()
    if window <= 1:
        return x.copy()
    if window % 2 == 0:
        raise ValueError("Median filter window must be odd.")
    x_fill = x.copy()
    if np.isnan(x_fill).any():
        x_fill = interpolate_1d(x_fill)

    pad = window // 2
    xp = np.pad(x_fill, pad_width=pad, mode="edge")
    out = np.zeros_like(x_fill)
    for i in range(len(x_fill)):
        out[i] = np.median(xp[i:i + window])
    return out


def median_filter_denoise(arr, window=5):
    arr = np.asarray(arr, dtype=float)
    out = np.zeros_like(arr)
    for i in range(arr.shape[0]):
        out[i] = median_filter_1d(arr[i], window=window)
    return out


def interpolate_then_moving_average(arr, ma_window=5):
    return moving_average_denoise(interpolate_missing(arr), window=ma_window)


def safe_odd_window(window, max_len):
    w = int(window)
    if w > max_len:
        w = max_len if max_len % 2 == 1 else max_len - 1
    if w < 3:
        w = 3 if max_len >= 3 else max_len
    if w % 2 == 0:
        w -= 1
    return max(w, 1)


def savgol_1d(x, window=11, polyorder=2):
    x = np.asarray(x, dtype=float).ravel()
    if len(x) < 3:
        return x.copy()
    x_fill = x.copy()
    if np.isnan(x_fill).any():
        x_fill = interpolate_1d(x_fill)

    w = safe_odd_window(window, len(x_fill))
    p = min(polyorder, w - 1)
    if w < 3 or p < 1:
        return x_fill.copy()

    return savgol_filter(x_fill, window_length=w, polyorder=p, mode="interp")


def savgol_denoise(arr, window=11, polyorder=2):
    arr = np.asarray(arr, dtype=float)
    out = np.zeros_like(arr)
    for i in range(arr.shape[0]):
        out[i] = savgol_1d(arr[i], window=window, polyorder=polyorder)
    return out


def wavelet_denoise_1d(x, wavelet="db4", mode="soft", level=None):
    x = np.asarray(x, dtype=float).ravel()
    if len(x) < 4:
        return x.copy()

    x_fill = x.copy()
    if np.isnan(x_fill).any():
        x_fill = interpolate_1d(x_fill)

    coeffs = pywt.wavedec(x_fill, wavelet=wavelet, level=level)
    detail_coeffs = coeffs[1:]

    if len(detail_coeffs) == 0:
        return x_fill.copy()

    sigma = np.median(np.abs(detail_coeffs[-1])) / 0.6745
    uthresh = sigma * np.sqrt(2 * np.log(len(x_fill)))

    coeffs_thresh = [coeffs[0]]
    for c in coeffs[1:]:
        coeffs_thresh.append(pywt.threshold(c, value=uthresh, mode=mode))

    out = pywt.waverec(coeffs_thresh, wavelet=wavelet)
    return out[:len(x_fill)]


def wavelet_denoise(arr, wavelet="db4", mode="soft", level=None):
    arr = np.asarray(arr, dtype=float)
    out = np.zeros_like(arr)
    for i in range(arr.shape[0]):
        out[i] = wavelet_denoise_1d(arr[i], wavelet=wavelet, mode=mode, level=level)
    return out


def knn_impute_signals(arr, n_neighbors=5):
    arr = np.asarray(arr, dtype=float)
    if not np.isnan(arr).any():
        return arr.copy()

    imputer = KNNImputer(n_neighbors=n_neighbors, weights="distance")
    out = imputer.fit_transform(arr)

    # KNNImputer can drop columns that are entirely missing in some sklearn versions/cases.
    # This protects the rest of the pipeline.
    if out.shape != arr.shape:
        warnings.warn(
            "KNNImputer output shape changed. Falling back to interpolation for this case."
        )
        return interpolate_missing(arr)

    return out

# ============================================================
# Transformer preprocessing wrapper
# ============================================================
def preprocess_transformer_columns(Pfz_input, method,
                                   ma_window=5,
                                   med_window=5,
                                   sg_window=11,
                                   sg_polyorder=2,
                                   wavelet_name="db4",
                                   wavelet_mode="soft",
                                   wavelet_level=None,
                                   knn_neighbors=5):
    X = Pfz_input.T

    if method == "raw":
        Xp = X.copy()
    elif method == "moving_average":
        Xp = moving_average_denoise(X, window=ma_window)
    elif method == "median":
        Xp = median_filter_denoise(X, window=med_window)
    elif method == "interpolation":
        Xp = interpolate_missing(X)
    elif method == "interp_plus_ma":
        Xp = interpolate_then_moving_average(X, ma_window=ma_window)
    elif method == "savgol":
        Xp = savgol_denoise(X, window=sg_window, polyorder=sg_polyorder)
    elif method == "wavelet":
        Xp = wavelet_denoise(X, wavelet=wavelet_name, mode=wavelet_mode, level=wavelet_level)
    elif method == "knn":
        Xp = knn_impute_signals(X, n_neighbors=knn_neighbors)
    else:
        raise ValueError(f"Unknown transformer preprocessing method: {method}")

    return Xp.T

# ============================================================
# Bayesian phase assignment
# ============================================================
def build_load_matrix(P_loads, use_normalized_shape=False):
    P_loads = np.asarray(P_loads, dtype=float)
    n_loads, T = P_loads.shape
    X = np.zeros((T, n_loads), dtype=float)

    for i in range(n_loads):
        x = P_loads[i].copy()
        if np.isnan(x).any():
            x = interpolate_1d(x)
        if use_normalized_shape:
            x = normalize_shape(x)
        X[:, i] = x
    return X


def fill_transformer_nans(Pfz_W):
    Pfz_W = np.asarray(Pfz_W, dtype=float)
    out = Pfz_W.copy()
    for ph in range(out.shape[1]):
        if np.isnan(out[:, ph]).any():
            out[:, ph] = interpolate_1d(out[:, ph])
    return out


def bayesian_linear_regression_posterior_mean(X, y, lambda_prior=1.0, noise_var=None, positive=False):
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


def global_bayesian_phase_assignment(P_loads, Pfz_W, load_names=None, true_phase=None,
                                     lambda_prior=1.0, noise_var=None, positive=True,
                                     use_normalized_shape=False):
    P_loads = np.asarray(P_loads, dtype=float)
    Pfz_W = fill_transformer_nans(np.asarray(Pfz_W, dtype=float))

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
            "pred_phase": pred_phase
        }
        if true_phase is not None:
            row["true_phase"] = int(true_phase[i])
            row["correct"] = bool(pred_phase == int(true_phase[i]))
        rows.append(row)

    return pd.DataFrame(rows), coef_matrix, fitted_phases, residuals, pd.DataFrame(phase_rows)


# ============================================================
# Global Lasso phase assignment
# ============================================================
def global_lasso_phase_assignment(
    P_loads,
    Pfz_W,
    load_names=None,
    true_phase=None,
    alpha=1e-2,
    positive=True,
    use_normalized_shape=False,
):
    if not SKLEARN_AVAILABLE:
        raise RuntimeError("scikit-learn is required for Lasso.")

    P_loads = np.asarray(P_loads, dtype=float)
    Pfz_W = fill_transformer_nans(np.asarray(Pfz_W, dtype=float))
    X = build_load_matrix(P_loads, use_normalized_shape=use_normalized_shape)

    n_loads, T = P_loads.shape
    coef_matrix = np.zeros((n_loads, 3), dtype=float)
    fitted_phases = np.zeros((T, 3), dtype=float)
    phase_rows = []

    for ph in range(3):
        y = Pfz_W[:, ph]
        mask = np.isfinite(y) & np.all(np.isfinite(X), axis=1)
        Xv = X[mask]
        yv = y[mask]

        if Xv.shape[0] < 3:
            coef = np.zeros(n_loads, dtype=float)
            yhat = np.zeros(T, dtype=float)
            sse = np.nan
            r2 = np.nan
        else:
            model = Lasso(
                alpha=alpha,
                fit_intercept=False,
                max_iter=50000,
                positive=positive,
            )
            model.fit(Xv, yv)
            coef = model.coef_.ravel()
            yhat = X @ coef
            sse = float(np.sum((y - yhat) ** 2))
            tss = float(np.sum((y - np.mean(y)) ** 2))
            r2 = 1.0 - sse / tss if tss > 1e-12 else np.nan

        coef_matrix[:, ph] = coef
        fitted_phases[:, ph] = yhat
        phase_rows.append({
            "phase": ph + 1,
            "sse": sse,
            "r2": r2,
            "alpha": alpha,
            "n_nonzero": int(np.sum(np.abs(coef) > 1e-12)),
        })

    rows = []
    for i in range(n_loads):
        coefs = coef_matrix[i, :].copy()
        pred_phase = int(np.argmax(coefs)) + 1
        row = {
            "load_index": int(i),
            "load_name": load_names[i] if load_names is not None else f"load_{i}",
            "coef_phase1": float(coefs[0]),
            "coef_phase2": float(coefs[1]),
            "coef_phase3": float(coefs[2]),
            "pred_phase": pred_phase,
            "lasso_alpha": alpha,
        }
        if true_phase is not None:
            row["true_phase"] = int(true_phase[i])
            row["correct"] = bool(pred_phase == int(true_phase[i]))
        rows.append(row)

    residuals = Pfz_W - fitted_phases
    return (
        pd.DataFrame(rows),
        coef_matrix,
        fitted_phases,
        residuals,
        pd.DataFrame(phase_rows),
    )


# ============================================================
# Paper-style Elastic Net phase assignment
# ============================================================
def paper_elasticnet_phase_assignment(
    P_loads,
    Pfz_W,
    load_names=None,
    true_phase=None,
    lambda_penalty=0.0015,
    rho=0.5,
    positive=False,
    coefficient_threshold=None,
):
    """Active-power paper-style Elastic Net phase identification."""
    if not SKLEARN_AVAILABLE:
        raise RuntimeError("scikit-learn is required for Elastic Net.")

    P_loads = np.asarray(P_loads, dtype=float)
    Pfz_W = fill_transformer_nans(np.asarray(Pfz_W, dtype=float))
    X = build_load_matrix(P_loads, use_normalized_shape=False)

    n_loads, T = P_loads.shape
    coef_matrix = np.zeros((n_loads, 3), dtype=float)
    fitted_phases = np.zeros((T, 3), dtype=float)
    phase_rows = []

    for ph in range(3):
        y = Pfz_W[:, ph]
        mask = np.isfinite(y) & np.all(np.isfinite(X), axis=1)
        Xv = X[mask]
        yv = y[mask]

        if Xv.shape[0] < 3:
            coef = np.zeros(n_loads, dtype=float)
            yhat = np.zeros(T, dtype=float)
            sse = np.nan
            r2 = np.nan
        else:
            model = ElasticNet(
                alpha=lambda_penalty,
                l1_ratio=rho,
                fit_intercept=False,
                max_iter=250000,
                positive=positive,
                selection="cyclic",
                tol=1e-6,
            )
            model.fit(Xv, yv)
            coef = model.coef_.ravel()
            yhat = X @ coef
            sse = float(np.sum((y - yhat) ** 2))
            tss = float(np.sum((y - np.mean(y)) ** 2))
            r2 = 1.0 - sse / tss if tss > 1e-12 else np.nan

        coef_matrix[:, ph] = coef
        fitted_phases[:, ph] = yhat
        phase_rows.append({
            "phase": ph + 1,
            "sse": sse,
            "r2": r2,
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
            "paper_lambda": lambda_penalty,
            "paper_rho": rho,
        }
        if true_phase is not None:
            row["true_phase"] = int(true_phase[i])
            row["correct"] = bool(pred_phase == int(true_phase[i]))
        rows.append(row)

    residuals = Pfz_W - fitted_phases
    return pd.DataFrame(rows), coef_matrix, fitted_phases, residuals, pd.DataFrame(phase_rows)


# ============================================================
# Evaluation
# ============================================================
def evaluate_pipeline(
    corruption_name,
    pipeline_name,
    P_input,
    P_clean,
    Pfz_input,
    Pfz_clean,
    load_names,
    true_phase,
    model_name,
    load_missing_mask=None,
    tr_missing_mask=None,
):
    if model_name == "Lasso":
        result_df, coef_matrix, fitted_phases, residuals, phase_summary = global_lasso_phase_assignment(
            P_loads=P_input,
            Pfz_W=Pfz_input,
            load_names=load_names,
            true_phase=true_phase,
            alpha=GLOBAL_LASSO_ALPHA,
            positive=True,
            use_normalized_shape=False
        )
    elif model_name == "Bayesian":
        result_df, coef_matrix, fitted_phases, residuals, phase_summary = global_bayesian_phase_assignment(
            P_loads=P_input,
            Pfz_W=Pfz_input,
            load_names=load_names,
            true_phase=true_phase,
            lambda_prior=GLOBAL_BAYES_LAMBDA_PRIOR,
            noise_var=GLOBAL_BAYES_NOISE_VAR,
            positive=True,
            use_normalized_shape=False
        )
    elif model_name == "ElasticNet_Paper":
        result_df, coef_matrix, fitted_phases, residuals, phase_summary = paper_elasticnet_phase_assignment(
            P_loads=P_input,
            Pfz_W=Pfz_input,
            load_names=load_names,
            true_phase=true_phase,
            lambda_penalty=PAPER_ENET_LAMBDA,
            rho=PAPER_ENET_RHO,
            positive=PAPER_ENET_POSITIVE,
            coefficient_threshold=PAPER_ENET_COEF_THRESHOLD,
        )
    else:
        raise ValueError(f"Unknown model_name: {model_name}")

    # Evaluate complete meter unavailability using the original missing mask,
    # not the restored profiles or the regression coefficients.
    fully_unavailable = (np.all(load_missing_mask, axis=1)
                         if load_missing_mask is not None
                         else np.all(~np.isfinite(P_input), axis=1))
    observable = ~fully_unavailable
    actual = result_df["true_phase"].to_numpy(dtype=int)
    original_pred = result_df["pred_phase"].to_numpy(dtype=int).copy()
    original_correct = original_pred == actual
    original_accuracy = float(np.mean(original_correct))
    n_artificial_correct = int(np.sum(fully_unavailable & original_correct))

    # Keep the fitted models unchanged; abstain only for fully missing meters.
    result_df = result_df.copy()
    result_df.loc[fully_unavailable, "pred_phase"] = 0
    result_df["correct"] = result_df["pred_phase"] == result_df["true_phase"]
    corrected_pred = result_df["pred_phase"].to_numpy(dtype=int)
    true_idx = actual - 1
    true_coef = coef_matrix[np.arange(len(actual)), true_idx]
    other_coef = coef_matrix.copy()
    other_coef[np.arange(len(actual)), true_idx] = -np.inf
    margins = true_coef - np.max(other_coef, axis=1)

    # Classification metrics across phases 1, 2, 3. Unassigned predictions
    # (if enabled) count as false negatives for their true class.
    y_true = np.asarray(true_phase, dtype=int)
    y_pred = result_df["pred_phase"].to_numpy(dtype=int)
    metrics = {}
    for phase in (1, 2, 3):
        tp = int(np.sum((y_true == phase) & (y_pred == phase)))
        fp = int(np.sum((y_true != phase) & (y_pred == phase)))
        fn = int(np.sum((y_true == phase) & (y_pred != phase)))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        f2 = 5 * precision * recall / (4 * precision + recall) if 4 * precision + recall else 0.0
        for key, value in (("precision", precision), ("recall", recall), ("f1", f1), ("f2", f2)):
            metrics[f"{key}_{phase}"] = value
    for key in ("precision", "recall", "f1", "f2"):
        metrics[f"macro_{key}"] = np.mean([metrics[f"{key}_{phase}"] for phase in (1, 2, 3)])

    row = {
        "corruption": corruption_name,
        "pipeline": pipeline_name,
        "model": model_name,
        "phase_accuracy": accuracy_from_df(result_df),
        "phase_accuracy_original": original_accuracy,
        "accuracy_observable": (float(np.mean(corrected_pred[observable] == actual[observable]))
                                if np.any(observable) else np.nan),
        "identification_coverage": float(np.mean(np.isin(corrected_pred, [1, 2, 3]))),
        "n_fully_unavailable": int(np.sum(fully_unavailable)),
        "n_artificial_correct": n_artificial_correct,
        "mean_margin_observable": (float(np.mean(margins[observable]))
                                   if np.any(observable) else np.nan),
        "n_customers": len(y_true),
        "n_unassigned": int(np.sum(~np.isin(y_pred, [1, 2, 3]))),
        **metrics,
        **{f"confusion_true_{actual}_pred_{pred}": int(np.sum((y_true == actual) & (y_pred == pred)))
           for actual in (1, 2, 3) for pred in (0, 1, 2, 3)},
        "load_reconstruction_mse_to_clean": reconstruction_mse(P_input, P_clean),
        "transformer_reconstruction_mse_to_clean": reconstruction_mse(Pfz_input, Pfz_clean),
    }

    if load_missing_mask is not None and np.any(load_missing_mask):
        row["load_mse_on_missing_only"] = reconstruction_mse_on_mask(P_input, P_clean, load_missing_mask)
    else:
        row["load_mse_on_missing_only"] = np.nan

    if tr_missing_mask is not None and np.any(tr_missing_mask):
        row["transformer_mse_on_missing_only"] = reconstruction_mse_on_mask(Pfz_input, Pfz_clean, tr_missing_mask)
    else:
        row["transformer_mse_on_missing_only"] = np.nan

    return row


def append_model_results(
    all_rows,
    corruption_name,
    pipeline_name,
    P_input,
    P_clean,
    Pfz_input,
    Pfz_clean,
    load_names,
    true_phase,
    load_missing_mask=None,
    tr_missing_mask=None,
):
    model_names = []
    if USE_GLOBAL_LASSO and SKLEARN_AVAILABLE:
        model_names.append("Lasso")
    model_names.append("Bayesian")
    if USE_PAPER_ELASTICNET and SKLEARN_AVAILABLE:
        model_names.append("ElasticNet_Paper")

    for model_name in model_names:
        start_time = time.perf_counter()
        result_row = evaluate_pipeline(
                corruption_name=corruption_name,
                pipeline_name=pipeline_name,
                P_input=P_input,
                P_clean=P_clean,
                Pfz_input=Pfz_input,
                Pfz_clean=Pfz_clean,
                load_names=load_names,
                true_phase=true_phase,
                model_name=model_name,
                load_missing_mask=load_missing_mask,
                tr_missing_mask=tr_missing_mask,
            )
        result_row["model_runtime_seconds"] = time.perf_counter() - start_time
        all_rows.append(result_row)

def plot_example_restorations(P_clean, P_corrupt, restored_dict, loads_df, n_examples=2, title_prefix=""):
    n_examples = min(n_examples, P_clean.shape[0])
    t = np.arange(P_clean.shape[1])
    mean_sizes = np.mean(np.abs(P_clean), axis=1)
    idxs = np.argsort(-mean_sizes)[:n_examples]

    for i in idxs:
        name = loads_df.iloc[i]["load_name"]

        plt.figure(figsize=(14, 5))
        plt.plot(t, P_clean[i], label="Clean", linewidth=2.0)
        plt.plot(t, P_corrupt[i], label="Corrupted", linewidth=1.2, alpha=0.9)

        for label, arr in restored_dict.items():
            plt.plot(t, arr[i], label=label, linewidth=1.4)

        plt.title(f"{title_prefix} | Load: {name}")
        plt.xlabel(f"{RESAMPLE_MINUTES}-minute sample index")
        plt.ylabel("Power (W)")
        plt.grid(True)
        plt.legend()
        plt.tight_layout()
        plt.show()

# ============================================================
# Main
# ============================================================
if __name__ == "__main__":
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 320)
    pd.set_option("display.max_colwidth", None)

    print("Using scenario folder:")
    print(SCENARIO_DIR)

    loads_df = load_scenario_loads_csv(LOADS_ASSIGN_CSV)
    P_loads_clean = load_wide_profiles_csv(P_LOADS_CSV, loads_df, npts=NPTS)
    Q_loads_clean = load_wide_profiles_csv(Q_LOADS_CSV, loads_df, npts=NPTS)
    Pfz_W_clean, Qfz_var_clean = load_transformer_csv(TR_CSV, npts=NPTS)

    # Transformer sign handling for the OpenDSS dataset.
    if INVERT_TRANSFORMER_SIGN:
        Pfz_W_clean = -Pfz_W_clean
        Qfz_var_clean = -Qfz_var_clean

    print("Scenario customers found:", len(loads_df))
    print("Loaded P_loads_clean:", P_loads_clean.shape)
    print("Loaded Pfz_W_clean:", Pfz_W_clean.shape)

    true_phase = loads_df["true_phase"].to_numpy(int)
    load_names = loads_df["load_name"].to_list()

    # Aggregate the original clean 1-minute measurements once, before corruption.
    P_loads_clean_eval = aggregate_customer_power(P_loads_clean, RESAMPLE_MINUTES)
    Pfz_W_clean_eval = aggregate_transformer_power(Pfz_W_clean, RESAMPLE_MINUTES)

    all_rows = []
    for seed in range(RANDOM_SEED, RANDOM_SEED + N_SEEDS):
        print(f"\n========== SEED {seed} ==========")
        row_start = len(all_rows)
        for c_idx, config in enumerate(CORRUPTION_CONFIGS):
            config = config.copy()
            for key in ("min_block", "max_block", "change_point", "solar_start", "solar_end"):
                if key in config:
                    config[key] = max(1, int(round(config[key] / RESAMPLE_MINUTES)))
            cname = config["name"]
            print(f"\n===== Corruption: {cname} =====")

            P_corrupt, load_missing_mask = apply_corruption_loads(
                P_loads_clean_eval,
                config,
                seed=seed + 100 * c_idx
            )

            if config["type"] == "missing_subset_meters":
                # Smart-meter communication/data loss only.
                # Loads are missing from meter data, but physical consumption still exists.
                # Transformer measurement stays clean.
                print("--- Transformer mode: clean_transformer_meter_data_loss_only ---")
                Pfz_corrupt = Pfz_W_clean_eval.copy()
                tr_missing_mask = np.zeros_like(Pfz_W_clean_eval, dtype=bool)

            elif config["type"] == "no_data_subset_meters":
                # Physical load removal / disconnection.
                # The load is absent from meter data AND absent from transformer aggregation.
                print("--- Transformer mode: recomputed_transformer_loads_removed ---")
                Pfz_corrupt = recompute_transformer_from_loads(P_corrupt, true_phase)
                tr_missing_mask = np.zeros_like(Pfz_W_clean_eval, dtype=bool)

            elif config["type"] in ["ntl_no_data_subset_meters", "ntl_underreport_subset_meters"]:
                # Non-technical loss.
                # Meter data is missing or underreported, but transformer still sees true consumption.
                print("--- Transformer mode: clean_transformer_ntl_true_consumption ---")
                Pfz_corrupt = Pfz_W_clean_eval.copy()
                tr_missing_mask = np.zeros_like(Pfz_W_clean_eval, dtype=bool)

            else:
                # Independent corruption mode:
                # both load measurements and transformer measurements are corrupted separately.
                print("--- Transformer mode: independent_corruption ---")
                Pfz_corrupt, tr_missing_mask = apply_corruption_transformer(
                    Pfz_W_clean_eval,
                    config,
                    seed=seed + 100 * c_idx + 1
                )

            print(f"After {RESAMPLE_MINUTES}-min aggregation + corruption:")
            print("P_corrupt shape:", P_corrupt.shape)
            print("Pfz_corrupt shape:", Pfz_corrupt.shape)

            restored_load_versions = {}

            # ---------------- raw ----------------
            append_model_results(
                    all_rows=all_rows,

                    corruption_name=cname,
                    pipeline_name="raw_corrupted",
                    P_input=P_corrupt,
                    P_clean=P_loads_clean_eval,
                    Pfz_input=Pfz_corrupt,
                    Pfz_clean=Pfz_W_clean_eval,
                    load_names=load_names,
                    true_phase=true_phase,
                    load_missing_mask=load_missing_mask,
                    tr_missing_mask=tr_missing_mask
            
                )

            # ---------------- moving average ----------------
            if USE_MOVING_AVERAGE:
                P_ma = moving_average_denoise(P_corrupt, window=MOVING_AVERAGE_WINDOW)
                Pfz_ma = preprocess_transformer_columns(
                    Pfz_corrupt,
                    method="moving_average",
                    ma_window=MOVING_AVERAGE_WINDOW,
                    med_window=MEDIAN_FILTER_WINDOW
                )
                restored_load_versions[f"MovingAvg_w{MOVING_AVERAGE_WINDOW}"] = P_ma

                append_model_results(
                    all_rows=all_rows,

                        corruption_name=cname,
                        pipeline_name=f"moving_average_w{MOVING_AVERAGE_WINDOW}",
                        P_input=P_ma,
                        P_clean=P_loads_clean_eval,
                        Pfz_input=Pfz_ma,
                        Pfz_clean=Pfz_W_clean_eval,
                        load_names=load_names,
                        true_phase=true_phase,
                        load_missing_mask=load_missing_mask,
                        tr_missing_mask=tr_missing_mask
                
                )

            # ---------------- median ----------------
            if USE_MEDIAN_FILTER:
                P_med = median_filter_denoise(P_corrupt, window=MEDIAN_FILTER_WINDOW)
                Pfz_med = preprocess_transformer_columns(
                    Pfz_corrupt,
                    method="median",
                    ma_window=MOVING_AVERAGE_WINDOW,
                    med_window=MEDIAN_FILTER_WINDOW
                )
                restored_load_versions[f"Median_w{MEDIAN_FILTER_WINDOW}"] = P_med

                append_model_results(
                    all_rows=all_rows,

                        corruption_name=cname,
                        pipeline_name=f"median_filter_w{MEDIAN_FILTER_WINDOW}",
                        P_input=P_med,
                        P_clean=P_loads_clean_eval,
                        Pfz_input=Pfz_med,
                        Pfz_clean=Pfz_W_clean_eval,
                        load_names=load_names,
                        true_phase=true_phase,
                        load_missing_mask=load_missing_mask,
                        tr_missing_mask=tr_missing_mask
                
                )

            # ---------------- interpolation ----------------
            if USE_INTERPOLATION:
                P_interp = interpolate_missing(P_corrupt)
                Pfz_interp = preprocess_transformer_columns(
                    Pfz_corrupt,
                    method="interpolation",
                    ma_window=MOVING_AVERAGE_WINDOW,
                    med_window=MEDIAN_FILTER_WINDOW
                )
                restored_load_versions["Interpolation"] = P_interp

                append_model_results(
                    all_rows=all_rows,

                        corruption_name=cname,
                        pipeline_name="interpolation",
                        P_input=P_interp,
                        P_clean=P_loads_clean_eval,
                        Pfz_input=Pfz_interp,
                        Pfz_clean=Pfz_W_clean_eval,
                        load_names=load_names,
                        true_phase=true_phase,
                        load_missing_mask=load_missing_mask,
                        tr_missing_mask=tr_missing_mask
                
                )

            # ---------------- interpolation + moving average ----------------
            if USE_INTERP_PLUS_MA:
                P_interp_ma = interpolate_then_moving_average(
                    P_corrupt,
                    ma_window=MOVING_AVERAGE_WINDOW
                )
                Pfz_interp_ma = preprocess_transformer_columns(
                    Pfz_corrupt,
                    method="interp_plus_ma",
                    ma_window=MOVING_AVERAGE_WINDOW,
                    med_window=MEDIAN_FILTER_WINDOW
                )
                restored_load_versions[f"Interp+MA_w{MOVING_AVERAGE_WINDOW}"] = P_interp_ma

                append_model_results(
                    all_rows=all_rows,

                        corruption_name=cname,
                        pipeline_name=f"interp_plus_ma_w{MOVING_AVERAGE_WINDOW}",
                        P_input=P_interp_ma,
                        P_clean=P_loads_clean_eval,
                        Pfz_input=Pfz_interp_ma,
                        Pfz_clean=Pfz_W_clean_eval,
                        load_names=load_names,
                        true_phase=true_phase,
                        load_missing_mask=load_missing_mask,
                        tr_missing_mask=tr_missing_mask
                
                )

            # ---------------- Savitzky-Golay ----------------
            if USE_SAVGOL:
                P_sg = savgol_denoise(
                    P_corrupt,
                    window=SAVGOL_WINDOW,
                    polyorder=SAVGOL_POLYORDER
                )
                Pfz_sg = preprocess_transformer_columns(
                    Pfz_corrupt,
                    method="savgol",
                    sg_window=SAVGOL_WINDOW,
                    sg_polyorder=SAVGOL_POLYORDER,
                    ma_window=MOVING_AVERAGE_WINDOW,
                    med_window=MEDIAN_FILTER_WINDOW
                )
                restored_load_versions[f"Savgol_w{SAVGOL_WINDOW}_p{SAVGOL_POLYORDER}"] = P_sg

                append_model_results(
                    all_rows=all_rows,

                        corruption_name=cname,
                        pipeline_name=f"savgol_w{SAVGOL_WINDOW}_p{SAVGOL_POLYORDER}",
                        P_input=P_sg,
                        P_clean=P_loads_clean_eval,
                        Pfz_input=Pfz_sg,
                        Pfz_clean=Pfz_W_clean_eval,
                        load_names=load_names,
                        true_phase=true_phase,
                        load_missing_mask=load_missing_mask,
                        tr_missing_mask=tr_missing_mask
                
                )

            # ---------------- Wavelet denoising ----------------
            if USE_WAVELET:
                P_wav = wavelet_denoise(
                    P_corrupt,
                    wavelet=WAVELET_NAME,
                    mode=WAVELET_MODE,
                    level=WAVELET_LEVEL
                )
                Pfz_wav = preprocess_transformer_columns(
                    Pfz_corrupt,
                    method="wavelet",
                    wavelet_name=WAVELET_NAME,
                    wavelet_mode=WAVELET_MODE,
                    wavelet_level=WAVELET_LEVEL,
                    ma_window=MOVING_AVERAGE_WINDOW,
                    med_window=MEDIAN_FILTER_WINDOW
                )
                restored_load_versions[f"Wavelet_{WAVELET_NAME}"] = P_wav

                append_model_results(
                    all_rows=all_rows,

                        corruption_name=cname,
                        pipeline_name=f"wavelet_{WAVELET_NAME}",
                        P_input=P_wav,
                        P_clean=P_loads_clean_eval,
                        Pfz_input=Pfz_wav,
                        Pfz_clean=Pfz_W_clean_eval,
                        load_names=load_names,
                        true_phase=true_phase,
                        load_missing_mask=load_missing_mask,
                        tr_missing_mask=tr_missing_mask
                
                )

            # ---------------- KNN imputation ----------------
            if USE_KNN_IMPUTATION:
                P_knn = knn_impute_signals(P_corrupt, n_neighbors=KNN_NEIGHBORS)
                Pfz_knn = preprocess_transformer_columns(
                    Pfz_corrupt,
                    method="knn",
                    knn_neighbors=KNN_NEIGHBORS,
                    ma_window=MOVING_AVERAGE_WINDOW,
                    med_window=MEDIAN_FILTER_WINDOW
                )
                restored_load_versions[f"KNNImp_k{KNN_NEIGHBORS}"] = P_knn

                append_model_results(
                    all_rows=all_rows,

                        corruption_name=cname,
                        pipeline_name=f"knn_impute_k{KNN_NEIGHBORS}",
                        P_input=P_knn,
                        P_clean=P_loads_clean_eval,
                        Pfz_input=Pfz_knn,
                        Pfz_clean=Pfz_W_clean_eval,
                        load_names=load_names,
                        true_phase=true_phase,
                        load_missing_mask=load_missing_mask,
                        tr_missing_mask=tr_missing_mask
                
                )

            if PLOT_EXAMPLE_LOADS and seed == RANDOM_SEED and cname != "clean":
                plot_example_restorations(
                    P_clean=P_loads_clean_eval,
                    P_corrupt=P_corrupt,
                    restored_dict=restored_load_versions,
                    loads_df=loads_df,
                    n_examples=N_EXAMPLE_LOADS,
                    title_prefix=f"{cname} | LOAD SIDE | independent transformer"
                )

        for row in all_rows[row_start:]:
            row["seed"] = seed

    results_df = pd.DataFrame(all_rows)
    # Degradation uses the clean scenario of the same model, pipeline and seed.
    clean_baseline = (results_df[results_df["corruption"] == "clean"]
                      .set_index(["seed", "model", "pipeline"])["phase_accuracy"])
    results_df["clean_phase_accuracy"] = [
        clean_baseline.get((int(r.seed), r.model, r.pipeline), np.nan)
        for r in results_df.itertuples(index=False)
    ]
    results_df["accuracy_degradation_pp"] = 100.0 * (
        results_df["clean_phase_accuracy"] - results_df["phase_accuracy"]
    )
    results_df["accuracy_degradation_relative_pct"] = np.where(
        results_df["clean_phase_accuracy"] > 0,
        100.0 * (results_df["clean_phase_accuracy"] - results_df["phase_accuracy"])
        / results_df["clean_phase_accuracy"], np.nan
    )
    # Mean and sample standard deviation across the 30 seeds.
    group_cols = ["model", "corruption", "pipeline"]
    numeric_cols = [c for c in results_df.select_dtypes(include="number").columns
                    if c != "seed"]
    means = results_df.groupby(group_cols, as_index=False)[numeric_cols].mean()
    sds = results_df.groupby(group_cols, as_index=False)[numeric_cols].std()
    summary = means.merge(sds, on=group_cols, suffixes=("_mean", "_sd"))
    best_df = (summary.sort_values("phase_accuracy_mean", ascending=False)
               .groupby(["model", "corruption"], as_index=False).first())
    pivot_acc = means.pivot_table(index=["model", "corruption"],
                                  columns="pipeline", values="phase_accuracy")
    pivot_model = means.pivot_table(index=["corruption", "pipeline"],
                                    columns="model", values="phase_accuracy")
    mse_df = means.drop_duplicates(subset=["corruption", "pipeline"])
    pivot_load_mse = mse_df.pivot(index="corruption", columns="pipeline",
                                  values="load_reconstruction_mse_to_clean")
    pivot_tr_mse = mse_df.pivot(index="corruption", columns="pipeline",
                                values="transformer_reconstruction_mse_to_clean")
    prefix = "lasso_bayesian_elasticnet_unassigned_prior001"
    outputs = {
        f"{prefix}_all_results_{RESAMPLE_MINUTES}min.xlsx": results_df,
        f"{prefix}_mean_sd_{RESAMPLE_MINUTES}min.xlsx": {"Mean": means, "SD": sds, "Mean_SD": summary},
        f"{prefix}_best_pipeline_per_corruption_{RESAMPLE_MINUTES}min.xlsx": best_df,
        f"{prefix}_phase_accuracy_pivot_{RESAMPLE_MINUTES}min.xlsx": pivot_acc,
        f"{prefix}_phase_accuracy_pivot_percent_{RESAMPLE_MINUTES}min.xlsx": pivot_acc * 100,
        f"{prefix}_model_accuracy_{RESAMPLE_MINUTES}min.xlsx": pivot_model,
        f"{prefix}_model_accuracy_percent_{RESAMPLE_MINUTES}min.xlsx": pivot_model * 100,
        f"{prefix}_load_mse_pivot_{RESAMPLE_MINUTES}min.xlsx": pivot_load_mse,
        f"{prefix}_transformer_mse_pivot_{RESAMPLE_MINUTES}min.xlsx": pivot_tr_mse,
    }
    for filename, data in outputs.items():
        path = os.path.join(SCENARIO_DIR, filename)
        if isinstance(data, dict):
            with pd.ExcelWriter(path) as writer:
                for sheet_name, frame in data.items():
                    frame.to_excel(writer, sheet_name=sheet_name, index=False)
        else:
            data.to_excel(path, index=not isinstance(data.index, pd.RangeIndex))
        print("Saved:", path)
    print("Completed", N_SEEDS, "seeds.")
