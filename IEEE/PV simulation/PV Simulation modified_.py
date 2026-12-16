# ============================================================
# RECONSTRUCT ORIGINAL LV NETWORK FROM CSV TABLES
# + PV DATASET GENERATION WITH ONLY 4 SCENARIOS
#
# What this script does:
#   1) Rebuilds your original feeder in pandapower from:
#        - Buses.csv / Buscoords.csv
#        - Lines.csv
#        - LineCodes.csv
#        - Loads.csv
#        - LoadShapes.csv
#        - Transformer.csv
#        - Source.txt / source settings
#   2) Builds minute-level customer demand profiles from Load_profile_*.csv
#   3) Reads 3 Renewables.ninja city PV CSVs
#   4) Builds summer/winter minute PV profiles
#   5) Generates ONLY 4 PV scenarios
#   6) Runs 3-phase time-series power flow on your reconstructed feeder
#   7) Saves demand / PV / net / transformer outputs
#
# IMPORTANT:
#   - Edit the USER PATHS section to match your files
#   - This script assumes your bus names are numeric-like strings (e.g. "1", "34")
#   - It uses pandapower asymmetric elements for single-phase loads and PV
#   - It keeps the same core logic as before, but uses YOUR feeder instead of
#     the built-in pandapower network
#
# PAPER-MATCH CHANGE MADE:
#   - Removed normalization of each selected PV day to a 10 kW peak.
#   - The Renewables.ninja CSV is now treated as already being the absolute
#     power output of a 10 kW PV system.
# ============================================================

import os
import json
import re
import numpy as np
import pandas as pd
import pandapower as pp
import copy
try:
    from pandapower.pf.runpp_3ph import runpp_3ph
except Exception:
    from pandapower import runpp_3ph


# ============================================================
# USER PATHS  (EDIT THESE)
# ============================================================
DATA_ROOT = r"C:\Users\Engy\Documents\Engy\PhD\PhD\IEEE\European_LV_Test_Feeder_v2\European_LV_CSV"

BUSCOORDS_CSV      = os.path.join(DATA_ROOT, "Buscoords.csv")      # or Buses.csv if that is the name you have
LINECODES_CSV      = os.path.join(DATA_ROOT, "LineCodes.csv")
LINES_CSV          = os.path.join(DATA_ROOT, "Lines.csv")
LOADS_CSV          = os.path.join(DATA_ROOT, "Loads.csv")
LOADSHAPES_CSV     = os.path.join(DATA_ROOT, "LoadShapes.csv")     # the table mapping Shape_i -> Load_profile_i.csv
LOAD_PROFILES_DIR  = os.path.join(DATA_ROOT, "Load Profiles")

# If your source is stored in a text file, point to it here.
# If not, just keep these values below and ignore SOURCE_TXT.
SOURCE_TXT         = os.path.join(DATA_ROOT, "Source.txt")

TRANSFORMER_CSV    = os.path.join(DATA_ROOT, "Transformer.csv")

OUT_ROOT           = r"C:\Users\Engy\Documents\Engy\PhD\PhD\IEEE\PV_Scenarios_Variability3"

BASEL_PV_CSV       = r"C:\Users\Engy\Documents\Engy\PhD\PhD\IEEE\PV_Profiles\Basel.csv"
GENEVA_PV_CSV      = r"C:\Users\Engy\Documents\Engy\PhD\PhD\IEEE\PV_Profiles\Geneva.csv"
ZURICH_PV_CSV      = r"C:\Users\Engy\Documents\Engy\PhD\PhD\IEEE\PV_Profiles\Zurich.csv"


# ============================================================
# TIME SETTINGS
# ============================================================
NPTS = 1440
STEP_MIN = 1.0


# ============================================================
# ONLY 4 SCENARIOS
# Edit this list if you want different 4 scenarios
# ============================================================
SCENARIOS = [
    # Original no-PV baseline
    {"season": "summer", "pv_penetration": 0.00, "pv_maintenance": 0.00},
    {"season": "winter", "pv_penetration": 0.00, "pv_maintenance": 0.00},

    # 10% PV
    {"season": "summer", "pv_penetration": 0.10, "pv_maintenance": 0.00},
    {"season": "summer", "pv_penetration": 0.10, "pv_maintenance": 0.25},
    {"season": "summer", "pv_penetration": 0.10, "pv_maintenance": 0.75},
    {"season": "summer", "pv_penetration": 0.10, "pv_maintenance": 1.00},

    {"season": "winter", "pv_penetration": 0.10, "pv_maintenance": 0.00},
    {"season": "winter", "pv_penetration": 0.10, "pv_maintenance": 0.25},
    {"season": "winter", "pv_penetration": 0.10, "pv_maintenance": 0.75},
    {"season": "winter", "pv_penetration": 0.10, "pv_maintenance": 1.00},

    # 50% PV
    {"season": "summer", "pv_penetration": 0.50, "pv_maintenance": 0.00},
    {"season": "summer", "pv_penetration": 0.50, "pv_maintenance": 0.25},
    {"season": "summer", "pv_penetration": 0.50, "pv_maintenance": 0.75},
    {"season": "summer", "pv_penetration": 0.50, "pv_maintenance": 1.00},

    {"season": "winter", "pv_penetration": 0.50, "pv_maintenance": 0.00},
    {"season": "winter", "pv_penetration": 0.50, "pv_maintenance": 0.25},
    {"season": "winter", "pv_penetration": 0.50, "pv_maintenance": 0.75},
    {"season": "winter", "pv_penetration": 0.50, "pv_maintenance": 1.00},

    # 100% PV
    {"season": "summer", "pv_penetration": 1.00, "pv_maintenance": 0.00},
    {"season": "summer", "pv_penetration": 1.00, "pv_maintenance": 0.25},
    {"season": "summer", "pv_penetration": 1.00, "pv_maintenance": 0.75},
    {"season": "summer", "pv_penetration": 1.00, "pv_maintenance": 1.00},

    {"season": "winter", "pv_penetration": 1.00, "pv_maintenance": 0.00},
    {"season": "winter", "pv_penetration": 1.00, "pv_maintenance": 0.25},
    {"season": "winter", "pv_penetration": 1.00, "pv_maintenance": 0.75},
    {"season": "winter", "pv_penetration": 1.00, "pv_maintenance": 1.00},
]

RNG_SEED = 42

SUMMER_MONTHS = {6, 7, 8}
WINTER_MONTHS = {12, 1, 2}

FORCE_SUMMER_DATE = None
FORCE_WINTER_DATE = None

PHASE_MAP = {"A": 1, "B": 2, "C": 3, "1": 1, "2": 2, "3": 3}

DEFAULT_PF = 0.95
FIXED_PV_RATED_KW = 10.0

# Optional safety clamp:
# If your Renewables.ninja CSVs were exported for a 10 kW system already,
# leave this True so values above 10 kW are clipped.
# If you know the CSVs are already physically valid and never exceed 10 kW,
# this changes nothing.
CLIP_PV_TO_RATED_POWER = True

# Source defaults in case SOURCE_TXT is not used
SOURCE_VOLTAGE_KV = 11.0
SOURCE_PU = 1.05
SOURCE_ISC3_A = 3000.0
SOURCE_ISC1_A = 5.0   # verify this in your data; it looks suspiciously low


# ============================================================
# BASIC HELPERS
# ============================================================
def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def normalize_columns(df):
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    return df


def find_file_or_raise(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"File not found: {path}")
    return path


def parse_numeric_bus_name(bus):
    s = str(bus).strip()
    return s


def phase_letter_to_pp_cols(phase):
    phase = int(phase)
    if phase == 1:
        return "a"
    elif phase == 2:
        return "b"
    elif phase == 3:
        return "c"
    else:
        raise ValueError(f"Invalid phase: {phase}")


def pf_to_q_from_p(P_w, pf):
    pf = float(abs(pf))
    if pf <= 0 or pf > 1:
        raise ValueError(f"Invalid PF: {pf}")
    tan_phi = np.tan(np.arccos(pf))
    return np.abs(P_w) * tan_phi


def line_length_to_km(length_value, units):
    L = float(length_value)
    u = str(units).strip().lower()

    if u in {"m", "meter", "meters"}:
        return L / 1000.0
    if u in {"km", "kilometer", "kilometers"}:
        return L
    if u in {"ft", "feet"}:
        return L * 0.0003048
    if u in {"mi", "mile", "miles"}:
        return L * 1.609344

    raise ValueError(f"Unsupported line length units: {units}")


def ohm_per_unit_to_ohm_per_km(value, units):
    x = float(value)
    u = str(units).strip().lower()

    if u in {"km", "kilometer", "kilometers"}:
        return x
    if u in {"m", "meter", "meters"}:
        return x * 1000.0
    if u in {"ft", "feet"}:
        return x / 0.0003048
    if u in {"mi", "mile", "miles"}:
        return x / 1.609344

    raise ValueError(f"Unsupported linecode impedance units: {units}")


# ============================================================
# READ INPUT TABLES
# ============================================================
def load_buscoords_csv(path):
    df = normalize_columns(pd.read_csv(path))
    expected_first = df.columns[0]
    if expected_first.lower() not in {"busname", "name", "bus"}:
        pass

    bus_col = None
    for c in df.columns:
        cl = c.strip().lower()
        if cl in {"busname", "bus", "name"}:
            bus_col = c
            break
    if bus_col is None:
        bus_col = df.columns[0]

    df["bus_name"] = df[bus_col].astype(str).str.strip()
    return df[["bus_name"]].drop_duplicates().reset_index(drop=True)


def load_linecodes_csv(path):
    df = normalize_columns(pd.read_csv(path, sep=None, engine="python"))

    req = ["Name", "nphases", "R1", "X1", "R0", "X0", "Units"]
    missing = [c for c in req if c not in df.columns]
    if missing:
        raise ValueError(f"LineCodes.csv missing columns: {missing}")

    df["code_name"] = df["Name"].astype(str).str.strip()
    return df.reset_index(drop=True)


def load_lines_csv(path):
    df = normalize_columns(pd.read_csv(path, sep=None, engine="python"))

    req = ["Name", "Bus1", "Bus2", "Phases", "Length", "Units", "LineCode"]
    missing = [c for c in req if c not in df.columns]
    if missing:
        raise ValueError(f"Lines.csv missing columns: {missing}")

    df["line_name"] = df["Name"].astype(str).str.strip()
    df["bus1_name"] = df["Bus1"].astype(str).str.strip()
    df["bus2_name"] = df["Bus2"].astype(str).str.strip()
    df["linecode_name"] = df["LineCode"].astype(str).str.strip()
    return df.reset_index(drop=True)


def load_loads_csv(path):
    df = normalize_columns(pd.read_csv(path, sep=None, engine="python"))

    req = ["Name", "numPhases", "Bus", "phases", "kV", "kW", "Yearly"]
    missing = [c for c in req if c not in df.columns]
    if missing:
        raise ValueError(f"Loads.csv missing columns: {missing}")

    df = df[df["numPhases"].astype(int) == 1].copy()

    df["true_phase"] = df["phases"].astype(str).str.strip().str.upper().map(PHASE_MAP)
    if df["true_phase"].isna().any():
        bad = df.loc[df["true_phase"].isna(), ["Name", "phases"]]
        raise ValueError(f"Unmapped phase values:\n{bad}")

    df["kW"] = pd.to_numeric(df["kW"], errors="coerce")
    df["kV"] = pd.to_numeric(df["kV"], errors="coerce")
    if df["kW"].isna().any() or df["kV"].isna().any():
        raise ValueError("Invalid kW or kV values in Loads.csv")

    if "PF" in df.columns:
        df["PF"] = pd.to_numeric(df["PF"], errors="coerce").fillna(DEFAULT_PF)
    else:
        df["PF"] = DEFAULT_PF

    df["shape_name"] = df["Yearly"].astype(str).str.strip()
    df["load_name"] = df["Name"].astype(str).str.strip()
    df["bus_name"] = df["Bus"].astype(str).str.strip()

    return df.reset_index(drop=True)


def load_loadshapes_csv(path):
    df = normalize_columns(pd.read_csv(path, sep=None, engine="python"))

    req = ["Name", "File"]
    missing = [c for c in req if c not in df.columns]
    if missing:
        raise ValueError(f"LoadShapes.csv missing columns: {missing}")

    df["shape_name"] = df["Name"].astype(str).str.strip()
    df["profile_file"] = df["File"].astype(str).str.strip()
    return df.reset_index(drop=True)


def load_transformer_csv(path):
    df = normalize_columns(pd.read_csv(path, sep=None, engine="python"))
    if len(df) != 1:
        print("Warning: Transformer.csv has more than one row; using first row.")
    r = df.iloc[0]

    req = ["Name", "phases", "bus1", "bus2", "kV_pri", "kV_sec", "MVA", "Conn_pri", "Conn_sec", "%XHL", "% resistance"]
    missing = [c for c in req if c not in df.columns]
    if missing:
        raise ValueError(f"Transformer.csv missing columns: {missing}")

    return {
        "name": str(r["Name"]).strip(),
        "phases": int(r["phases"]),
        "bus1": str(r["bus1"]).strip(),
        "bus2": str(r["bus2"]).strip(),
        "kV_pri": float(r["kV_pri"]),
        "kV_sec": float(r["kV_sec"]),
        "MVA": float(r["MVA"]),
        "Conn_pri": str(r["Conn_pri"]).strip().lower(),
        "Conn_sec": str(r["Conn_sec"]).strip().lower(),
        "x_percent": float(r["%XHL"]),
        "r_percent": float(r["% resistance"]),
    }


def load_source_from_text(path):
    vals = {
        "Voltage_kV": SOURCE_VOLTAGE_KV,
        "pu": SOURCE_PU,
        "ISC3_A": SOURCE_ISC3_A,
        "ISC1_A": SOURCE_ISC1_A,
    }

    if not os.path.exists(path):
        return vals

    txt = open(path, "r", encoding="utf-8").read()

    m = re.search(r"Voltage\s*=\s*([0-9.]+)\s*kV", txt, flags=re.I)
    if m:
        vals["Voltage_kV"] = float(m.group(1))

    m = re.search(r"pu\s*=\s*([0-9.]+)", txt, flags=re.I)
    if m:
        vals["pu"] = float(m.group(1))

    m = re.search(r"ISC3\s*=\s*([0-9.]+)\s*A", txt, flags=re.I)
    if m:
        vals["ISC3_A"] = float(m.group(1))

    m = re.search(r"ISC1\s*=\s*([0-9.]+)\s*A", txt, flags=re.I)
    if m:
        vals["ISC1_A"] = float(m.group(1))

    return vals


# ============================================================
# LOAD PROFILE READING
# ============================================================
def read_mult_profile_csv(path, npts=1440):
    df = pd.read_csv(path, sep=r"[,\t; ]+", engine="python")
    cols = [c.lower().strip() for c in df.columns]

    if "mult" in cols:
        mult_col = df.columns[cols.index("mult")]
    else:
        if df.shape[1] < 2:
            raise ValueError(f"Could not find multiplier column in {path}")
        mult_col = df.columns[1]

    mult = pd.to_numeric(df[mult_col], errors="coerce").dropna().to_numpy(dtype=float)

    if mult.shape[0] < npts:
        raise ValueError(f"Too few rows in {os.path.basename(path)}: {mult.shape[0]} < {npts}")
    if mult.shape[0] > npts:
        mult = mult[:npts]

    return mult


def build_customer_demand_profiles(loads_df, loadshapes_df, load_profiles_dir, npts=1440):
    shape_to_file = dict(zip(loadshapes_df["shape_name"], loadshapes_df["profile_file"]))

    nL = len(loads_df)
    P_demand_W = np.full((nL, npts), np.nan, dtype=float)
    Q_demand_var = np.full((nL, npts), np.nan, dtype=float)

    missing = []
    for i, r in loads_df.iterrows():
        shape_name = r["shape_name"]
        profile_name = shape_to_file.get(shape_name, None)

        if profile_name is None:
            missing.append({
                "load_name": r["load_name"],
                "shape_name": shape_name,
                "reason": "Shape not found in LoadShapes.csv"
            })
            continue

        fp = os.path.join(load_profiles_dir, profile_name)
        if not os.path.exists(fp):
            missing.append({
                "load_name": r["load_name"],
                "shape_name": shape_name,
                "reason": f"Missing file: {fp}"
            })
            continue

        try:
            mult = read_mult_profile_csv(fp, npts=npts)
            base_kw = float(r["kW"])
            pf = float(r["PF"])

            P_demand_W[i, :] = mult * base_kw * 1000.0
            Q_demand_var[i, :] = pf_to_q_from_p(P_demand_W[i, :], pf)

        except Exception as e:
            missing.append({
                "load_name": r["load_name"],
                "shape_name": shape_name,
                "reason": str(e)
            })

    missing_df = pd.DataFrame(missing)

    ok = np.isfinite(P_demand_W).all(axis=1) & np.isfinite(Q_demand_var).all(axis=1)
    if not ok.all():
        bad_names = loads_df.loc[~ok, "load_name"].tolist()
        raise ValueError(f"Some demand profiles failed. Examples: {bad_names[:10]}")

    return P_demand_W, Q_demand_var, missing_df


# ============================================================
# RENEWABLES.NINJA HOURLY PV READER
# ============================================================
def _find_time_column(df):
    for c in df.columns:
        cl = c.strip().lower()
        if cl in {"time", "datetime", "date", "timestamp", "utc_time", "local_time"}:
            return c
    return None


def _find_power_column(df):
    candidates = []
    for c in df.columns:
        cl = c.strip().lower().replace(" ", "").replace("-", "").replace("_", "")
        if cl in {"electricity", "power", "p", "pkw", "powerkw", "generation", "output", "pv"}:
            candidates.append(c)

    if candidates:
        return candidates[0]

    for c in df.columns:
        vals = pd.to_numeric(df[c], errors="coerce")
        if vals.notna().sum() > 0:
            return c
    return None


def read_renewables_ninja_hourly(csv_path):
    df = pd.read_csv(csv_path, comment="#")

    if df.shape[1] <= 1:
        df = pd.read_csv(csv_path, comment="#", skiprows=1)

    df = df.dropna(axis=1, how="all").copy()
    df.columns = [str(c).strip() for c in df.columns]

    time_col = _find_time_column(df)
    power_col = _find_power_column(df)

    if time_col is None or power_col is None:
        raise ValueError(
            f"Could not identify time/power columns in {csv_path}. "
            f"Columns found: {df.columns.tolist()}"
        )

    out = pd.DataFrame({
        "dt": pd.to_datetime(df[time_col], errors="coerce"),
        "p_kw": pd.to_numeric(df[power_col], errors="coerce"),
    }).dropna()

    if out.empty:
        raise ValueError(f"No valid datetime/power rows in {csv_path}")

    out = out.sort_values("dt").reset_index(drop=True)
    return out


def choose_daily_profile(hourly_df, season, force_date=None):
    df = hourly_df.copy()
    df["date"] = df["dt"].dt.date
    df["month"] = df["dt"].dt.month

    if force_date is not None:
        target_date = pd.to_datetime(force_date).date()
        day = df[df["date"] == target_date].copy()
        if len(day) != 24:
            raise ValueError(f"Forced date {force_date} does not have exactly 24 hourly points.")
        return day.sort_values("dt")

    if season.lower() == "summer":
        day_pool = df[df["month"].isin(SUMMER_MONTHS)].copy()
    elif season.lower() == "winter":
        day_pool = df[df["month"].isin(WINTER_MONTHS)].copy()
    else:
        raise ValueError(f"Unknown season: {season}")

    if day_pool.empty:
        raise ValueError(f"No rows found for season={season}")

    valid_days = []
    for d, sub in day_pool.groupby("date"):
        if len(sub) == 24:
            valid_days.append((d, sub["p_kw"].sum()))

    if not valid_days:
        raise ValueError(f"No complete 24-hour days found for season={season}")

    best_date = sorted(valid_days, key=lambda x: x[1], reverse=True)[0][0]
    day = day_pool[day_pool["date"] == best_date].copy().sort_values("dt")
    return day


def hourly_day_to_minute_profile(day_df, npts=1440, rated_kW=10.0):
    """
    PAPER-MATCH VERSION:
    Treat the Renewables.ninja hourly series as already being the absolute
    output of a 10 kW PV system, instead of normalizing each selected day
    to its own peak and forcing every day to hit exactly 10 kW.

    So this function now:
      1) keeps the original hourly magnitudes,
      2) optionally clips them to rated_kW,
      3) interpolates to minute resolution.
    """
    if len(day_df) != 24:
        raise ValueError(f"Expected exactly 24 hourly points, got {len(day_df)}")

    y_hour_kw = day_df["p_kw"].to_numpy(dtype=float)

    # Keep physically valid nonnegative generation only
    y_hour_kw = np.maximum(y_hour_kw, 0.0)

    # Optional safety clamp to 10 kW rated power
    if CLIP_PV_TO_RATED_POWER:
        y_hour_kw = np.minimum(y_hour_kw, float(rated_kW))

    x_hour = np.arange(24) * 60.0
    x_min = np.arange(npts, dtype=float)

    x_hour_ext = np.append(x_hour, 1440.0)
    y_hour_ext = np.append(y_hour_kw, y_hour_kw[-1])

    y_min_kw = np.interp(x_min, x_hour_ext, y_hour_ext)
    y_min_W = y_min_kw * 1000.0
    return y_min_W


def build_city_season_profiles():
    city_files = {
        "Basel": BASEL_PV_CSV,
        "Geneva": GENEVA_PV_CSV,
        "Zurich": ZURICH_PV_CSV,
    }

    pv_profiles = {}

    for city, fp in city_files.items():
        hourly_df = read_renewables_ninja_hourly(fp)

        summer_day = choose_daily_profile(hourly_df, "summer", force_date=FORCE_SUMMER_DATE)
        winter_day = choose_daily_profile(hourly_df, "winter", force_date=FORCE_WINTER_DATE)

        pv_profiles[city] = {
            "summer": hourly_day_to_minute_profile(summer_day, npts=NPTS, rated_kW=FIXED_PV_RATED_KW),
            "winter": hourly_day_to_minute_profile(winter_day, npts=NPTS, rated_kW=FIXED_PV_RATED_KW),
            "summer_date": str(summer_day["dt"].dt.date.iloc[0]),
            "winter_date": str(winter_day["dt"].dt.date.iloc[0]),
        }

    return pv_profiles


# ============================================================
# PV ASSIGNMENT
# ============================================================
def pick_pv_customers(n_loads, penetration, rng):
    n_pv = int(round(penetration * n_loads))
    if n_pv <= 0:
        return np.array([], dtype=int)
    return np.sort(rng.choice(n_loads, size=n_pv, replace=False))


def pick_maintenance_subset(pv_indices, maintenance_share, rng):
    n = len(pv_indices)
    n_off = int(round(maintenance_share * n))
    if n_off <= 0:
        return np.array([], dtype=int)
    return np.sort(rng.choice(pv_indices, size=n_off, replace=False))


def assign_city_per_pv_customer(pv_indices, rng):
    cities = np.array(["Basel", "Geneva", "Zurich"], dtype=object)
    assigned = rng.choice(cities, size=len(pv_indices), replace=True)
    return {int(i): str(city) for i, city in zip(pv_indices.tolist(), assigned.tolist())}


def build_pv_profiles_for_customers(loads_df, pv_indices, pv_off_indices,
                                    city_assignment, pv_profiles_by_city, season):
    nL = len(loads_df)
    P_pv_W = np.zeros((nL, NPTS), dtype=float)

    pv_off_set = set(int(i) for i in pv_off_indices.tolist())

    for i in pv_indices.tolist():
        if i in pv_off_set:
            continue
        city = city_assignment[int(i)]
        P_pv_W[int(i), :] = pv_profiles_by_city[city][season].copy()

    return P_pv_W


def add_assignment_columns(loads_df, pv_indices, pv_off_indices, city_assignment, season):
    out = loads_df.copy()
    out["has_pv"] = False
    out["pv_under_maintenance"] = False
    out["pv_city"] = ""
    out["pv_season"] = ""

    out.loc[pv_indices, "has_pv"] = True
    out.loc[pv_indices, "pv_season"] = season

    for idx, city in city_assignment.items():
        out.loc[int(idx), "pv_city"] = city

    if len(pv_off_indices) > 0:
        out.loc[pv_off_indices, "pv_under_maintenance"] = True

    return out


# ============================================================
# EXPORT HELPERS
# ============================================================
def export_profiles_wide_csv(path, loads_df, P_W):
    df = pd.DataFrame({"minute_idx": np.arange(P_W.shape[1], dtype=int)})
    for i, name in enumerate(loads_df["load_name"].tolist()):
        df[name] = P_W[i, :]
    df.to_csv(path, index=False)


# ============================================================
# NETWORK RECONSTRUCTION
# ============================================================
def build_bus_set(buscoords_df, lines_df, loads_df, transformer_dict):
    buses = set(buscoords_df["bus_name"].astype(str).tolist())
    buses.update(lines_df["bus1_name"].astype(str).tolist())
    buses.update(lines_df["bus2_name"].astype(str).tolist())
    buses.update(loads_df["bus_name"].astype(str).tolist())
    buses.add(str(transformer_dict["bus2"]))
    return sorted(buses, key=lambda x: (not str(x).isdigit(), str(x)))


def calc_external_grid_s_sc_mva(voltage_kv, isc3_a):
    return np.sqrt(3.0) * float(voltage_kv) * (float(isc3_a) / 1000.0)


def reconstruct_network():
    buscoords_df = load_buscoords_csv(find_file_or_raise(BUSCOORDS_CSV))
    linecodes_df = load_linecodes_csv(find_file_or_raise(LINECODES_CSV))
    lines_df = load_lines_csv(find_file_or_raise(LINES_CSV))
    loads_df = load_loads_csv(find_file_or_raise(LOADS_CSV))
    loadshapes_df = load_loadshapes_csv(find_file_or_raise(LOADSHAPES_CSV))
    trafo = load_transformer_csv(find_file_or_raise(TRANSFORMER_CSV))
    source = load_source_from_text(SOURCE_TXT)

    all_bus_names = build_bus_set(buscoords_df, lines_df, loads_df, trafo)

    net = pp.create_empty_network(sn_mva=1.0)

    bus_lookup = {}

    source_bus_name = str(trafo["bus1"])
    hv_bus_idx = pp.create_bus(net, vn_kv=trafo["kV_pri"], name=source_bus_name, type="b")
    bus_lookup[source_bus_name] = hv_bus_idx

    for bname in all_bus_names:
        if bname == source_bus_name:
            continue
        if bname not in bus_lookup:
            bus_lookup[bname] = pp.create_bus(net, vn_kv=trafo["kV_sec"], name=bname, type="b")

    s_sc_max_mva = calc_external_grid_s_sc_mva(source["Voltage_kV"], source["ISC3_A"])
    pp.create_ext_grid(
        net,
        bus=bus_lookup[source_bus_name],
        vm_pu=source["pu"],
        va_degree=0.0,
        s_sc_max_mva=s_sc_max_mva,
        s_sc_min_mva=s_sc_max_mva,
        rx_max=0.1,
        rx_min=0.1,
        r0x0_max=1.0,
        x0x_max=1.0,
        name="Grid"
    )

    pp.create_transformer_from_parameters(
        net,
        hv_bus=bus_lookup[source_bus_name],
        lv_bus=bus_lookup[str(trafo["bus2"])],
        sn_mva=trafo["MVA"],
        vn_hv_kv=trafo["kV_pri"],
        vn_lv_kv=trafo["kV_sec"],
        vk_percent=trafo["x_percent"],
        vkr_percent=trafo["r_percent"],
        pfe_kw=0.0,
        i0_percent=0.0,
        shift_degree=0.0,
        name=trafo["name"],
        vector_group="Dyn" if ("delta" in trafo["Conn_pri"] and "wye" in trafo["Conn_sec"]) else "Dyn"
    )

    net.trafo["vk0_percent"] = net.trafo["vk_percent"].astype(float)
    net.trafo["vkr0_percent"] = net.trafo["vkr_percent"].astype(float)
    net.trafo["mag0_percent"] = 100.0
    net.trafo["mag0_rx"] = 0.0
    net.trafo["si0_hv_partial"] = 0.9

    lc_lookup = {}
    for _, r in linecodes_df.iterrows():
        code = str(r["code_name"]).strip()
        units = str(r["Units"]).strip()
        lc_lookup[code] = {
            "r1_ohm_per_km": ohm_per_unit_to_ohm_per_km(r["R1"], units),
            "x1_ohm_per_km": ohm_per_unit_to_ohm_per_km(r["X1"], units),
            "r0_ohm_per_km": ohm_per_unit_to_ohm_per_km(r["R0"], units),
            "x0_ohm_per_km": ohm_per_unit_to_ohm_per_km(r["X0"], units),
        }

    for _, r in lines_df.iterrows():
        code = r["linecode_name"]
        if code not in lc_lookup:
            raise ValueError(f"Line code {code} not found in LineCodes.csv")

        pars = lc_lookup[code]
        length_km = line_length_to_km(r["Length"], r["Units"])

        pp.create_line_from_parameters(
            net,
            from_bus=bus_lookup[r["bus1_name"]],
            to_bus=bus_lookup[r["bus2_name"]],
            length_km=length_km,
            r_ohm_per_km=pars["r1_ohm_per_km"],
            x_ohm_per_km=pars["x1_ohm_per_km"],
            c_nf_per_km=0.0,
            max_i_ka=1.0,
            r0_ohm_per_km=pars["r0_ohm_per_km"],
            x0_ohm_per_km=pars["x0_ohm_per_km"],
            c0_nf_per_km=0.0,
            name=str(r["line_name"])
        )

    return net, bus_lookup, loads_df, loadshapes_df, linecodes_df, lines_df, trafo, source


# ============================================================
# PANDAPOWER ELEMENT CREATION FOR LOADS/PV
# ============================================================
def create_customer_elements(net, loads_df, bus_lookup):
    """
    Creates one asymmetric load and one asymmetric sgen per customer.
    The load and PV are connected on the customer's single phase.
    """
    pp_load_idx = []
    pp_sgen_idx = []

    for _, r in loads_df.iterrows():
        bus = bus_lookup[str(r["bus_name"])]
        ph = int(r["true_phase"])
        tag = phase_letter_to_pp_cols(ph)

        p_a = p_b = p_c = 0.0
        q_a = q_b = q_c = 0.0

        if tag == "a":
            p_a, q_a = 0.0, 0.0
        elif tag == "b":
            p_b, q_b = 0.0, 0.0
        else:
            p_c, q_c = 0.0, 0.0

        lidx = pp.create_asymmetric_load(
            net,
            bus=bus,
            p_a_mw=p_a, p_b_mw=p_b, p_c_mw=p_c,
            q_a_mvar=q_a, q_b_mvar=q_b, q_c_mvar=q_c,
            name=str(r["load_name"])
        )
        pp_load_idx.append(int(lidx))

        sidx = pp.create_asymmetric_sgen(
            net,
            bus=bus,
            p_a_mw=0.0, p_b_mw=0.0, p_c_mw=0.0,
            q_a_mvar=0.0, q_b_mvar=0.0, q_c_mvar=0.0,
            sn_mva=FIXED_PV_RATED_KW / 1000.0,
            name=f"PV_{r['load_name']}",
            type="wye",
            in_service=True
        )
        pp_sgen_idx.append(int(sidx))

    out = loads_df.copy()
    out["pp_load_idx"] = pp_load_idx
    out["pp_sgen_idx"] = pp_sgen_idx
    return out


def write_minute_to_net(net, loads_map_df, P_demand_W, Q_demand_var, P_pv_W, t):
    for _, r in loads_map_df.iterrows():
        lidx = int(r["pp_load_idx"])
        sidx = int(r["pp_sgen_idx"])
        ph = int(r["true_phase"])
        tag = phase_letter_to_pp_cols(ph)

        p_load_mw = P_demand_W[int(r.name), t] / 1e6
        q_load_mvar = Q_demand_var[int(r.name), t] / 1e6
        p_pv_mw = P_pv_W[int(r.name), t] / 1e6

        for suffix in ["a", "b", "c"]:
            net.asymmetric_load.at[lidx, f"p_{suffix}_mw"] = 0.0
            net.asymmetric_load.at[lidx, f"q_{suffix}_mvar"] = 0.0
            net.asymmetric_sgen.at[sidx, f"p_{suffix}_mw"] = 0.0
            net.asymmetric_sgen.at[sidx, f"q_{suffix}_mvar"] = 0.0

        net.asymmetric_load.at[lidx, f"p_{tag}_mw"] = p_load_mw
        net.asymmetric_load.at[lidx, f"q_{tag}_mvar"] = q_load_mvar
        net.asymmetric_sgen.at[sidx, f"p_{tag}_mw"] = p_pv_mw
        net.asymmetric_sgen.at[sidx, f"q_{tag}_mvar"] = 0.0


def get_transformer_result_columns(df, kind="p", side="lv"):
    cols = [str(c) for c in df.columns]
    norm = {c.lower().replace(" ", ""): c for c in cols}

    side = side.lower()

    if kind == "p":
        keys = [
            f"p_a_{side}_mw",
            f"p_b_{side}_mw",
            f"p_c_{side}_mw",
        ]
    else:
        keys = [
            f"q_a_{side}_mvar",
            f"q_b_{side}_mvar",
            f"q_c_{side}_mvar",
        ]

    if all(k in norm for k in keys):
        return [norm[k] for k in keys]

    raise RuntimeError(
        f"Could not find {kind} columns for side={side}. "
        f"Available columns: {cols}"
    )

def run_time_series_and_extract_transformer_phase_power(
    net,
    loads_map_df,
    P_demand_W,
    Q_demand_var,
    P_pv_W,
):

    npts = P_demand_W.shape[1]

    Pfz_W = np.full((npts, 3), np.nan)
    Qfz_var = np.full((npts, 3), np.nan)

    for t in range(npts):

        write_minute_to_net(
            net,
            loads_map_df,
            P_demand_W,
            Q_demand_var,
            P_pv_W,
            t,
        )

        runpp_3ph(net, numba=False)

        if not hasattr(net, "res_trafo_3ph") or len(net.res_trafo_3ph) == 0:
            raise RuntimeError(
                "pandapower did not create net.res_trafo_3ph."
            )

        tr = net.res_trafo_3ph.iloc[0]

        # ---------- use LV-side quantities ----------
        pcols = get_transformer_result_columns(
            net.res_trafo_3ph,
            kind="p",
            side="lv",
        )

        qcols = get_transformer_result_columns(
            net.res_trafo_3ph,
            kind="q",
            side="lv",
        )

        # Store -LV so positive means power supplied to customers
        Pfz_W[t, 0] = -float(tr[pcols[0]]) * 1e6
        Pfz_W[t, 1] = -float(tr[pcols[1]]) * 1e6
        Pfz_W[t, 2] = -float(tr[pcols[2]]) * 1e6

        Qfz_var[t, 0] = -float(tr[qcols[0]]) * 1e6
        Qfz_var[t, 1] = -float(tr[qcols[1]]) * 1e6
        Qfz_var[t, 2] = -float(tr[qcols[2]]) * 1e6

        if (t + 1) % 120 == 0:
            print(f"Solved minute {t+1}/{npts}")

    return Pfz_W, Qfz_var

# ============================================================
# SCENARIO GENERATOR
# ============================================================
def generate_one_scenario(base_net, base_loads_map_df,
                          P_demand_W, Q_demand_var, pv_profiles_by_city,
                          season, pv_penetration, pv_maintenance,
                          out_dir, rng):
    ensure_dir(out_dir)

    loads_df = base_loads_map_df.copy().reset_index(drop=True)
    nL = len(loads_df)

    pv_idx = pick_pv_customers(nL, pv_penetration, rng)
    pv_off_idx = pick_maintenance_subset(pv_idx, pv_maintenance, rng)
    city_assignment = assign_city_per_pv_customer(pv_idx, rng)

    P_pv_W = build_pv_profiles_for_customers(
        loads_df=loads_df,
        pv_indices=pv_idx,
        pv_off_indices=pv_off_idx,
        city_assignment=city_assignment,
        pv_profiles_by_city=pv_profiles_by_city,
        season=season
    )

    P_net_W = P_demand_W - P_pv_W

    net = copy.deepcopy(base_net)

    Pfz_W, Qfz_var = run_time_series_and_extract_transformer_phase_power(
        net=net,
        loads_map_df=loads_df,
        P_demand_W=P_demand_W,
        Q_demand_var=Q_demand_var,
        P_pv_W=P_pv_W
    )
    
    # =========================================================
    # POWER BALANCE CHECK
    # =========================================================
    customer_net = np.sum(P_demand_W - P_pv_W, axis=0)
    
    transformer = np.sum(Pfz_W, axis=1)
    
    print("\n==============================")
    print("POWER BALANCE CHECK")
    print("==============================")
    
    print("Mean customer net:", np.mean(customer_net)/1000, "kW")
    print("Mean transformer:", np.mean(transformer)/1000, "kW")
    print("Mean difference:", np.mean(transformer-customer_net)/1000, "kW")
    print("Correlation:", np.corrcoef(customer_net, transformer)[0,1])
    

    
    loads_assign_df = add_assignment_columns(
        loads_df[["load_name", "bus_name", "true_phase", "kW", "PF", "shape_name"]].copy(),
        pv_idx, pv_off_idx, city_assignment, season
    )

    loads_assign_df.to_csv(os.path.join(out_dir, "loads_with_pv_assignment.csv"), index=False)

    export_profiles_wide_csv(os.path.join(out_dir, "demand_profiles_W.csv"), loads_df, P_demand_W)
    export_profiles_wide_csv(os.path.join(out_dir, "q_demand_profiles_var.csv"), loads_df, Q_demand_var)
    export_profiles_wide_csv(os.path.join(out_dir, "pv_profiles_W.csv"), loads_df, P_pv_W)
    export_profiles_wide_csv(os.path.join(out_dir, "net_profiles_W.csv"), loads_df, P_net_W)

    tr_df = pd.DataFrame({
        "minute_idx": np.arange(Pfz_W.shape[0], dtype=int),
        "TrP_A_W": Pfz_W[:, 0],
        "TrP_B_W": Pfz_W[:, 1],
        "TrP_C_W": Pfz_W[:, 2],
        "TrQ_A_var": Qfz_var[:, 0],
        "TrQ_B_var": Qfz_var[:, 1],
        "TrQ_C_var": Qfz_var[:, 2],
    })
    tr_df.to_csv(os.path.join(out_dir, "transformer_phase_power_and_q.csv"), index=False)

    city_profile_export = pd.DataFrame({"minute_idx": np.arange(NPTS, dtype=int)})
    for city in ["Basel", "Geneva", "Zurich"]:
        city_profile_export[f"{city}_{season}_W"] = pv_profiles_by_city[city][season]
    city_profile_export.to_csv(os.path.join(out_dir, f"city_{season}_minute_profiles_W.csv"), index=False)

    meta = {
        "season": season,
        "pv_penetration": float(pv_penetration),
        "pv_maintenance_share": float(pv_maintenance),
        "n_customers": int(len(loads_df)),
        "n_pv_assigned": int(len(pv_idx)),
        "n_pv_under_maintenance": int(len(pv_off_idx)),
        "network_type": "reconstructed_from_csv_tables",
        "fixed_pv_rated_kW": FIXED_PV_RATED_KW,
        "paper_style_pv_assumptions": {
            "rated_power_kW": FIXED_PV_RATED_KW,
            "connection": "single-phase",
            "same_phase_as_customer_load": True,
            "cities": ["Basel", "Geneva", "Zurich"],
            "summer_profile_assigned": True,
            "winter_profile_assigned": True,
            "transformer_profile_from_power_flow": True,
            "daily_peak_normalization_removed": True
        },
        "selected_city_days": {
            city: {
                "summer_date": pv_profiles_by_city[city]["summer_date"],
                "winter_date": pv_profiles_by_city[city]["winter_date"]
            }
            for city in ["Basel", "Geneva", "Zurich"]
        }
    }

    with open(os.path.join(out_dir, "scenario_metadata.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    return {
        "P_pv_W": P_pv_W,
        "P_net_W": P_net_W,
        "Pfz_W": Pfz_W,
        "Qfz_var": Qfz_var,
        "loads_assign_df": loads_assign_df,
        "tr_df": tr_df,
        "meta": meta
    }


# ============================================================
# MAIN
# ============================================================
if __name__ == "__main__":
    ensure_dir(OUT_ROOT)

    print("Reconstructing network from CSV tables...")
    net_base, bus_lookup, loads_df, loadshapes_df, linecodes_df, lines_df, trafo, source = reconstruct_network()

    print(f"Network reconstructed.")
    print(f"  buses: {len(net_base.bus)}")
    print(f"  lines: {len(net_base.line)}")
    print(f"  trafos: {len(net_base.trafo)}")
    print(f"  customers (single-phase loads in CSV): {len(loads_df)}")

    print("Creating customer asymmetric load and PV elements...")
    loads_map_df = create_customer_elements(net_base, loads_df, bus_lookup)

    print("Building customer demand profiles...")
    P_demand_W, Q_demand_var, missing_profiles_df = build_customer_demand_profiles(
        loads_df=loads_map_df,
        loadshapes_df=loadshapes_df,
        load_profiles_dir=LOAD_PROFILES_DIR,
        npts=NPTS
    )
    print("Demand matrix:", P_demand_W.shape)
    print("Reactive demand matrix:", Q_demand_var.shape)

    if len(missing_profiles_df) > 0:
        missing_profiles_df.to_csv(os.path.join(OUT_ROOT, "missing_profiles.csv"), index=False)
        print("Saved missing_profiles.csv")

    print("Reading Renewables.ninja city files...")
    pv_profiles_by_city = build_city_season_profiles()

    for city in ["Basel", "Geneva", "Zurich"]:
        print(
            f"{city}: "
            f"summer_date={pv_profiles_by_city[city]['summer_date']}, "
            f"winter_date={pv_profiles_by_city[city]['winter_date']}, "
            f"summer_max_kW={pv_profiles_by_city[city]['summer'].max()/1000:.3f}, "
            f"winter_max_kW={pv_profiles_by_city[city]['winter'].max()/1000:.3f}"
        )

    rng = np.random.default_rng(RNG_SEED)
    scenario_rows = []

    print(f"\nGenerating {len(SCENARIOS)} scenarios only...")

    for s in SCENARIOS:
        season = s["season"]
        pv_pen = float(s["pv_penetration"])
        pv_maint = float(s["pv_maintenance"])

        scenario_name = (
            f"{season}_pvPen_{int(round(100*pv_pen)):03d}"
            f"_maint_{int(round(100*pv_maint)):03d}"
        )
        out_dir = os.path.join(OUT_ROOT, scenario_name)

        print(f"\n=== Generating scenario: {scenario_name} ===")

        result = generate_one_scenario(
            base_net=net_base,
            base_loads_map_df=loads_map_df,
            P_demand_W=P_demand_W,
            Q_demand_var=Q_demand_var,
            pv_profiles_by_city=pv_profiles_by_city,
            season=season,
            pv_penetration=pv_pen,
            pv_maintenance=pv_maint,
            out_dir=out_dir,
            rng=rng
        )

        scenario_rows.append({
            "scenario_name": scenario_name,
            "season": season,
            "pv_penetration": pv_pen,
            "pv_maintenance_share": pv_maint,
            "n_customers": len(result["loads_assign_df"]),
            "out_dir": out_dir
        })

    scenario_summary_df = pd.DataFrame(scenario_rows)
    scenario_summary_df.to_csv(os.path.join(OUT_ROOT, "scenario_summary.csv"), index=False)

    print("\nDone.")
    print(f"Saved {len(SCENARIOS)} scenario folders in:")
    print(OUT_ROOT)