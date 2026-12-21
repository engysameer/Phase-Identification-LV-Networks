# ============================================================
# DGrid OpenDSS — 1-day, 1-min PV scenario dataset generator
# Python reads load profiles directly; OpenDSS solves power flow
# ============================================================

import os
import re
import json
from math import sqrt

import numpy as np
import pandas as pd
import opendssdirect as dss


# ============================================================
# CONFIG
# ============================================================
from pathlib import Path

dss_file = Path(r"C:\DSS_WORK\DGrid\DGrid_OpenDSS.dss")
linecode_file = Path(r"C:\DSS_WORK\DGrid\linecode.txt")

text = dss_file.read_text(encoding="utf-8", errors="ignore")

# Remove old linecode redirect anywhere
text = re.sub(
    r'(?im)^\s*Redirect\s+"?C:\\DSS_WORK\\DGrid\\linecode\.txt"?\s*\n?',
    '',
    text
)

lines = text.splitlines()

new_lines = []
inserted = False

for line in lines:
    new_lines.append(line)

    if (not inserted) and re.search(r'(?i)^\s*new\s+circuit\.', line):
        new_lines.append(f'Redirect "{linecode_file}"')
        inserted = True

if not inserted:
    raise RuntimeError("Could not find New Circuit line in DGrid_OpenDSS.dss")

dss_file.write_text("\n".join(new_lines) + "\n", encoding="utf-8")

print("Inserted linecode redirect after New Circuit:")
print(f'Redirect "{linecode_file}"')
WORK_BASE = r"C:\DSS_WORK\DGrid"
DSS_MASTER = os.path.join(WORK_BASE, "DGrid_OpenDSS.dss")
LOADSHAPE_DIR = r"C:\DSS_WORK\DGrid\LoadShape"

OUT_ROOT = r"C:\DSS_WORK\DGrid\PV_Scenarios_OpenDSS"

BASEL_PV_CSV  = r"C:\Users\Engy\Documents\Engy\PhD\PhD\IEEE\PV_Profiles\Basel.csv"
GENEVA_PV_CSV = r"C:\Users\Engy\Documents\Engy\PhD\PhD\IEEE\PV_Profiles\Geneva.csv"
ZURICH_PV_CSV = r"C:\Users\Engy\Documents\Engy\PhD\PhD\IEEE\PV_Profiles\Zurich.csv"

NPTS = 1440
STEP_MIN = 1
STEP_HOURS = STEP_MIN / 60.0

RNG_SEED = 42

VBASE_LL_V = 400.0
VBASE_LN_V = VBASE_LL_V / sqrt(3)

DEFAULT_PF = 0.95

FIXED_PV_RATED_KW = 10.0
CLIP_PV_TO_RATED_POWER = True

SUMMER_MONTHS = {6, 7, 8}
WINTER_MONTHS = {12, 1, 2}

FORCE_SUMMER_DATE = None
FORCE_WINTER_DATE = None

SCENARIOS = [
    {"season": "summer", "pv_penetration": 0.00, "pv_maintenance": 0.00},
    {"season": "winter", "pv_penetration": 0.00, "pv_maintenance": 0.00},

    {"season": "summer", "pv_penetration": 0.10, "pv_maintenance": 0.00},
    {"season": "summer", "pv_penetration": 0.10, "pv_maintenance": 0.25},
    {"season": "summer", "pv_penetration": 0.10, "pv_maintenance": 0.75},
    {"season": "summer", "pv_penetration": 0.10, "pv_maintenance": 1.00},

    {"season": "winter", "pv_penetration": 0.10, "pv_maintenance": 0.00},
    {"season": "winter", "pv_penetration": 0.10, "pv_maintenance": 0.25},
    {"season": "winter", "pv_penetration": 0.10, "pv_maintenance": 0.75},
    {"season": "winter", "pv_penetration": 0.10, "pv_maintenance": 1.00},

    {"season": "summer", "pv_penetration": 0.50, "pv_maintenance": 0.00},
    {"season": "summer", "pv_penetration": 0.50, "pv_maintenance": 0.25},
    {"season": "summer", "pv_penetration": 0.50, "pv_maintenance": 0.75},
    {"season": "summer", "pv_penetration": 0.50, "pv_maintenance": 1.00},

    {"season": "winter", "pv_penetration": 0.50, "pv_maintenance": 0.00},
    {"season": "winter", "pv_penetration": 0.50, "pv_maintenance": 0.25},
    {"season": "winter", "pv_penetration": 0.50, "pv_maintenance": 0.75},
    {"season": "winter", "pv_penetration": 0.50, "pv_maintenance": 1.00},

    {"season": "summer", "pv_penetration": 1.00, "pv_maintenance": 0.00},
    {"season": "summer", "pv_penetration": 1.00, "pv_maintenance": 0.25},
    {"season": "summer", "pv_penetration": 1.00, "pv_maintenance": 0.75},
    {"season": "summer", "pv_penetration": 1.00, "pv_maintenance": 1.00},

    {"season": "winter", "pv_penetration": 1.00, "pv_maintenance": 0.00},
    {"season": "winter", "pv_penetration": 1.00, "pv_maintenance": 0.25},
    {"season": "winter", "pv_penetration": 1.00, "pv_maintenance": 0.75},
    {"season": "winter", "pv_penetration": 1.00, "pv_maintenance": 1.00},
]


# ============================================================
# BASIC HELPERS
# ============================================================

def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def info(msg):
    print("ℹ️  " + msg)


def ok(msg):
    print("✅ " + msg)


def warn(msg):
    print("⚠️  " + msg)


def die(msg):
    print("❌ " + msg)
    raise SystemExit(1)


def _strip_quotes(s):
    s = str(s).strip()
    if (s.startswith('"') and s.endswith('"')) or (s.startswith("'") and s.endswith("'")):
        return s[1:-1]
    return s


def _is_abs(p):
    return (
        os.path.isabs(p)
        or bool(re.match(r"^[A-Za-z]:\\", str(p)))
        or str(p).startswith("\\\\")
    )


def pf_to_q_from_p(P_w, pf):
    pf = float(abs(pf))
    if pf <= 0 or pf > 1:
        pf = DEFAULT_PF
    return np.abs(P_w) * np.tan(np.arccos(pf))


# ============================================================
# DSS COMPILE
# ============================================================

# ============================================================
# DSS COMPILE — RECURSIVE PATCH VERSION
# ============================================================

def neutralize_loadshape_file_refs(line):
    if not re.search(r'(?i)\bnew\s+loadshape\.', line):
        return line

    # Remove direct file references like:
    # mult=(file=LoadShape\PQxxx.csv)
    # pmult=(file=...)
    # qmult=(file=...)
    line = re.sub(
        r'(?i)\b(pmult|qmult|mult)\s*=\s*\(\s*(file|csvfile)\s*=\s*[^)\s]+(?:\s+col\s*=\s*\d+)?\s*\)',
        r'\1=1',
        line,
    )

    # Remove plain file/csvfile references
    line = re.sub(
        r'(?i)\b(file|csvfile)\s*=\s*["\']?[^"\'\s\)]+["\']?',
        '',
        line,
    )

    # Remove any leftover LoadShape\xxx.csv token
    line = re.sub(
        r'(?i)["\']?LoadShape[\\/][^"\'\s\)]+\.csv["\']?',
        '',
        line,
    )

    if not re.search(r'(?i)\bnpts\s*=', line):
        line += " npts=1"
    if not re.search(r'(?i)\b(interval|minterval|sinterval)\s*=', line):
        line += " interval=1"
    if not re.search(r'(?i)\b(pmult|mult)\s*=', line):
        line += " mult=1"

    return line


def patch_dss_file_recursive(src_path, patch_root, original_root, visited=None):
    if visited is None:
        visited = set()

    src_path = os.path.abspath(src_path)
    original_root = os.path.abspath(original_root)

    if src_path in visited:
        rel = os.path.relpath(src_path, original_root)
        return os.path.join(patch_root, rel), 0

    visited.add(src_path)

    rel = os.path.relpath(src_path, original_root)
    dst_path = os.path.join(patch_root, rel)
    os.makedirs(os.path.dirname(dst_path), exist_ok=True)

    inc_re = re.compile(r'(?i)^\s*(redirect|compile)\s+(.+?)\s*$')
    set_dp_re = re.compile(r'(?i)^\s*set\s+datapath\s*=')

    rewritten = 0
    patched_lines = []

    with open(src_path, "r", encoding="utf-8", errors="ignore") as f:
        lines = f.readlines()

    src_dir = os.path.dirname(src_path)

    for line in lines:
        raw_line = line.rstrip("\n")
        no_comment = raw_line.split("!")[0].strip()

    
        if not no_comment:
            patched_lines.append(line)
            continue
        
        # Skip Solve commands during compile.
        # Python will solve minute-by-minute later.
        if re.match(r'(?i)^\s*solve\b', no_comment):
            continue

        if set_dp_re.match(no_comment):
            patched_lines.append(f'Set DataPath="{patch_root}"\n')
            continue

        m = inc_re.match(no_comment)
        if m:
            cmd = m.group(1)
            arg = _strip_quotes(m.group(2).strip())
            ext = os.path.splitext(arg)[1].lower()

            if ext in [".csv", ".dat"]:
                continue

            child_src = arg if _is_abs(arg) else os.path.abspath(os.path.join(src_dir, arg))

            if os.path.exists(child_src):
                child_dst, child_rewritten = patch_dss_file_recursive(
                    child_src, patch_root, original_root, visited
                )
                patched_lines.append(f'{cmd} "{child_dst}"\n')
                rewritten += 1 + child_rewritten
            else:
                patched_lines.append(line)

            continue

        patched_lines.append(neutralize_loadshape_file_refs(raw_line) + "\n")

    with open(dst_path, "w", encoding="utf-8") as f:
        f.writelines(patched_lines)

    return dst_path, rewritten


def compile_dss(master_path, out_dir):
    print("USING RECURSIVE PATCH VERSION")

    dss.Basic.ClearAll()

    master_path = os.path.abspath(master_path)
    dss_dir = os.path.dirname(master_path)
    ensure_dir(out_dir)

    patch_root = os.path.join(dss_dir, "_patched_for_python_profiles")
    ensure_dir(patch_root)

    patched_master, rewritten = patch_dss_file_recursive(
        src_path=master_path,
        patch_root=patch_root,
        original_root=dss_dir,
    )

    info(f"Patched master written: {patched_master}")
    info(f"Rewrote {rewritten} Redirect/Compile line(s).")

    os.chdir(patch_root)
    dss.Text.Command(f'Set DataPath="{patch_root}"')
    dss.Text.Command(f'CD "{patch_root}"')
    dss.Text.Command(f'Compile "{patched_master}"')
    dss.Text.Command(f'Set DataPath="{out_dir}"')





def setup_solution_snapshot():
    dss.Text.Command("Set ControlMode=Static")
    dss.Text.Command("Set Mode=Snap")
    dss.Text.Command("Set Number=1")


# ============================================================
# LOAD METADATA FROM OPENDSS
# ============================================================

def parse_bus_spec(bus_spec):
    s = str(bus_spec).strip()
    parts = s.split(".")
    bus_base = parts[0]
    phases = []

    for p in parts[1:]:
        try:
            phases.append(int(p))
        except Exception:
            pass

    return bus_base, phases


def get_load_bus1(load_name):
    dss.Circuit.SetActiveElement(f"Load.{load_name}")
    buses = dss.CktElement.BusNames()
    if buses:
        return str(buses[0]).strip()
    return ""


def get_load_phase_from_bus(bus1):
    _, phases = parse_bus_spec(bus1)
    if len(phases) > 0:
        return int(phases[0])
    return 1


def get_load_property(load_name, prop_name, default=""):
    try:
        dss.Circuit.SetActiveElement(f"Load.{load_name}")
        dss.Properties.Name(prop_name)
        v = dss.Properties.Value()
        if v is None:
            return default
        v = str(v).strip()
        if v == "":
            return default
        return v
    except Exception:
        return default


def get_load_kv(load_name):
    dss.Loads.Name(load_name)
    try:
        return float(dss.Loads.kV())
    except Exception:
        return VBASE_LN_V / 1000.0


def get_load_kw(load_name):
    dss.Loads.Name(load_name)
    try:
        return float(dss.Loads.kW())
    except Exception:
        return np.nan


def get_load_pf(load_name):
    dss.Loads.Name(load_name)
    try:
        pf = float(dss.Loads.PF())
        if not np.isfinite(pf) or abs(pf) <= 0 or abs(pf) > 1:
            return DEFAULT_PF
        return abs(pf)
    except Exception:
        return DEFAULT_PF


def get_load_shape_name(load_name):
    yearly = get_load_property(load_name, "yearly", "")
    daily = get_load_property(load_name, "daily", "")
    duty = get_load_property(load_name, "duty", "")

    for s in [yearly, daily, duty]:
        s = str(s).strip()
        if s and s.lower() not in {"none", "null"}:
            return _strip_quotes(s)

    return ""


def get_load_metadata():
    load_names = list(dss.Loads.AllNames())

    rows = []
    for ln in load_names:
        bus1 = get_load_bus1(ln)
        bus_base, _ = parse_bus_spec(bus1)

        rows.append({
            "load_name": str(ln).strip(),
            "bus_name": bus_base,
            "bus1": bus1,
            "true_phase": get_load_phase_from_bus(bus1),
            "kV": get_load_kv(ln),
            "kW": get_load_kw(ln),
            "PF": get_load_pf(ln),
            "shape_name": get_load_shape_name(ln),
        })

    return pd.DataFrame(rows).reset_index(drop=True)


# ============================================================
# LOAD PROFILE READER — DIRECT PYTHON CSV READ
# ============================================================

def read_pq_profile_file(path):
    """
    Reads smart-meter load profile files.

    Expected structure:
      column 1 = active power P in W
      column 2 = reactive power Q in var
      1440 rows = 1-minute profile
    """
    if path is None or not os.path.exists(path):
        return None, None

    try:
        df = pd.read_csv(
            path,
            sep=r"[,\s;]+",
            engine="python",
            header=None,
            comment="!",
            skip_blank_lines=True,
        )

        df = df.apply(pd.to_numeric, errors="coerce")
        df = df.dropna(how="all")

        if df.shape[1] < 2:
            return None, None

        P = df.iloc[:, 0].to_numpy(dtype=float)
        Q = df.iloc[:, 1].to_numpy(dtype=float)

        mask = np.isfinite(P) & np.isfinite(Q)
        P = P[mask]
        Q = Q[mask]

        if len(P) == 0 or len(Q) == 0:
            return None, None

        return P, Q

    except Exception:
        return None, None


def get_loadshape_profile(shape_name):
    shape_name = str(shape_name).strip()
    shape_name = _strip_quotes(shape_name)

    # Clean OpenDSS style names
    shape_name = shape_name.replace("LoadShape.", "")
    shape_name = shape_name.replace("loadshape.", "")
    shape_name = shape_name.strip()

    # Remove extension if OpenDSS returned one
    shape_name = os.path.splitext(shape_name)[0]

    if not shape_name:
        return None, None, None, "empty shape name"

    # Try exact file
    candidates = [
        os.path.join(LOADSHAPE_DIR, f"{shape_name}.csv"),
        os.path.join(LOADSHAPE_DIR, shape_name),
    ]

    # Try case-insensitive search inside LoadShape folder
    existing = {}
    for fn in os.listdir(LOADSHAPE_DIR):
        existing[fn.lower()] = fn

    for cand in candidates:
        base = os.path.basename(cand).lower()
        if base in existing:
            fp = os.path.join(LOADSHAPE_DIR, existing[base])
            P, Q = read_pq_profile_file(fp)

            if P is not None and Q is not None:
                return P, Q, fp, "direct Python read: matched CSV file"

            return None, None, fp, "CSV found but could not be read as P/Q profile"

    return None, None, os.path.join(LOADSHAPE_DIR, f"{shape_name}.csv"), "CSV file not found by cleaned shape-name mapping"


def resample_profile_to_1440(mult):
    mult = np.asarray(mult, dtype=float).ravel()
    mult = mult[np.isfinite(mult)]

    if mult.size == 0:
        return np.ones(NPTS, dtype=float)

    if mult.size == 1440:
        return mult.copy()

    if mult.size == 672:
        day = mult[:96]
        x_old = np.linspace(0, 1440, 96, endpoint=False)
        x_new = np.arange(1440)
        return np.interp(x_new, np.append(x_old, 1440), np.append(day, day[-1]))

    if mult.size == 96:
        x_old = np.linspace(0, 1440, 96, endpoint=False)
        x_new = np.arange(1440)
        return np.interp(x_new, np.append(x_old, 1440), np.append(mult, mult[-1]))

    if mult.size == 24:
        x_old = np.arange(24) * 60.0
        x_new = np.arange(1440)
        return np.interp(x_new, np.append(x_old, 1440), np.append(mult, mult[-1]))

    if mult.size > 1440:
        return mult[:1440].copy()

    x_old = np.linspace(0, 1440, mult.size, endpoint=False)
    x_new = np.arange(1440)
    return np.interp(x_new, np.append(x_old, 1440), np.append(mult, mult[-1]))


def build_demand_profiles_from_existing_loadshapes(loads_df):
    nL = len(loads_df)

    P_demand_W = np.full((nL, NPTS), np.nan, dtype=float)
    Q_demand_var = np.full((nL, NPTS), np.nan, dtype=float)

    missing_shapes = []
    profile_sources = []

    for i, r in loads_df.iterrows():
        load_name = str(r["load_name"])
        shape_name = str(r["shape_name"]).strip()        

        if not shape_name:
            shape_name = str(r["load_name"]).strip()

        base_kw = float(r["kW"])
        pf = float(r["PF"])

        P_raw, Q_raw, source_file, source_note = get_loadshape_profile(shape_name)
        print(load_name, repr(shape_name), source_note, source_file)

        if P_raw is None or Q_raw is None:
            missing_shapes.append({
                "load_name": load_name,
                "shape_name": shape_name,
                "expected_file": source_file if source_file else "",
                "reason": source_note,
                "fallback": "flat OpenDSS kW/PF",
            })

            P_1440 = np.ones(NPTS, dtype=float) * base_kw * 1000.0
            Q_1440 = pf_to_q_from_p(P_1440, pf)
        else:
            P_1440 = resample_profile_to_1440(P_raw)
            Q_1440 = resample_profile_to_1440(Q_raw)

        P_demand_W[int(i), :] = P_1440
        Q_demand_var[int(i), :] = Q_1440

        profile_sources.append({
            "load_name": load_name,
            "shape_name": shape_name,
            "source_file": source_file if source_file else "",
            "source_note": source_note,
            "original_npts": 0 if P_raw is None else int(len(P_raw)),
            "resampled_npts": NPTS,
            "profile_units": "P(W), Q(var)",
            "base_kw_from_opendss": base_kw,
            "pf_from_opendss": pf,
        })

    return (
        P_demand_W,
        Q_demand_var,
        pd.DataFrame(missing_shapes),
        pd.DataFrame(profile_sources),
    )


def write_loads_to_dss(loads_df, P_demand_W, Q_demand_var, t):
    for i, r in loads_df.iterrows():
        lname = str(r["load_name"])
        p_kw = float(P_demand_W[int(i), t]) / 1000.0
        q_kvar = float(Q_demand_var[int(i), t]) / 1000.0

        dss.Loads.Name(lname)
        dss.Loads.kW(p_kw)
        dss.Loads.kvar(q_kvar)


# ============================================================
# PV PROFILE FUNCTIONS
# ============================================================

def _find_time_column(df):
    for c in df.columns:
        cl = str(c).strip().lower()
        if cl in {"time", "datetime", "date", "timestamp", "utc_time", "local_time"}:
            return c
    return None


def _find_power_column(df):
    for c in df.columns:
        cl = str(c).strip().lower().replace(" ", "").replace("-", "").replace("_", "")
        if cl in {"electricity", "power", "p", "pkw", "powerkw", "generation", "output", "pv"}:
            return c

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
            f"Could not identify time/power columns in {csv_path}. Columns: {df.columns.tolist()}"
        )

    out = pd.DataFrame({
        "dt": pd.to_datetime(df[time_col], errors="coerce"),
        "p_kw": pd.to_numeric(df[power_col], errors="coerce"),
    }).dropna()

    if out.empty:
        raise ValueError(f"No valid datetime/power rows in {csv_path}")

    return out.sort_values("dt").reset_index(drop=True)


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

    valid_days = []
    for d, sub in day_pool.groupby("date"):
        if len(sub) == 24:
            valid_days.append((d, sub["p_kw"].sum()))

    if not valid_days:
        raise ValueError(f"No complete 24-hour days found for season={season}")

    best_date = sorted(valid_days, key=lambda x: x[1], reverse=True)[0][0]
    return day_pool[day_pool["date"] == best_date].copy().sort_values("dt")


def hourly_day_to_minute_profile(day_df, npts=1440, rated_kW=10.0):
    if len(day_df) != 24:
        raise ValueError(f"Expected 24 hourly points, got {len(day_df)}")

    y_hour_kw = day_df["p_kw"].to_numpy(dtype=float)
    y_hour_kw = np.maximum(y_hour_kw, 0.0)

    if CLIP_PV_TO_RATED_POWER:
        y_hour_kw = np.minimum(y_hour_kw, float(rated_kW))

    x_hour = np.arange(24) * 60.0
    x_min = np.arange(npts, dtype=float)

    return np.interp(
        x_min,
        np.append(x_hour, 1440.0),
        np.append(y_hour_kw, y_hour_kw[-1]),
    ) * 1000.0


def build_city_season_profiles():
    city_files = {
        "Basel": BASEL_PV_CSV,
        "Geneva": GENEVA_PV_CSV,
        "Zurich": ZURICH_PV_CSV,
    }

    pv_profiles = {}

    for city, fp in city_files.items():
        hourly_df = read_renewables_ninja_hourly(fp)

        summer_day = choose_daily_profile(hourly_df, "summer", FORCE_SUMMER_DATE)
        winter_day = choose_daily_profile(hourly_df, "winter", FORCE_WINTER_DATE)

        pv_profiles[city] = {
            "summer": hourly_day_to_minute_profile(summer_day, NPTS, FIXED_PV_RATED_KW),
            "winter": hourly_day_to_minute_profile(winter_day, NPTS, FIXED_PV_RATED_KW),
            "summer_date": str(summer_day["dt"].dt.date.iloc[0]),
            "winter_date": str(winter_day["dt"].dt.date.iloc[0]),
        }

    return pv_profiles


# ============================================================
# PV ASSIGNMENT
# ============================================================

def pick_pv_customers(n_loads, penetration, rng):
    n_pv = int(round(float(penetration) * n_loads))
    if n_pv <= 0:
        return np.array([], dtype=int)
    return np.sort(rng.choice(n_loads, size=n_pv, replace=False))


def pick_maintenance_subset(pv_indices, maintenance_share, rng):
    n = len(pv_indices)
    n_off = int(round(float(maintenance_share) * n))
    if n_off <= 0:
        return np.array([], dtype=int)
    return np.sort(rng.choice(pv_indices, size=n_off, replace=False))


def assign_city_per_pv_customer(pv_indices, rng):
    cities = np.array(["Basel", "Geneva", "Zurich"], dtype=object)
    assigned = rng.choice(cities, size=len(pv_indices), replace=True)
    return {int(i): str(city) for i, city in zip(pv_indices.tolist(), assigned.tolist())}


def build_pv_profiles_for_customers(
    loads_df,
    pv_indices,
    pv_off_indices,
    city_assignment,
    pv_profiles_by_city,
    season,
):
    nL = len(loads_df)
    P_pv_W = np.zeros((nL, NPTS), dtype=float)

    pv_off_set = set(int(i) for i in pv_off_indices.tolist())

    for i in pv_indices.tolist():
        i = int(i)
        if i in pv_off_set:
            continue

        city = city_assignment[i]
        P_pv_W[i, :] = pv_profiles_by_city[city][season].copy()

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
# OPENDSS PV GENERATORS
# ============================================================

def delete_existing_pv_generators():
    gens = list(dss.Generators.AllNames())
    for g in gens:
        if str(g).lower().startswith("pv_"):
            dss.Text.Command(f"Delete Generator.{g}")


def create_pv_generators(loads_df):
    delete_existing_pv_generators()

    pv_names = []

    for _, r in loads_df.iterrows():
        load_name = str(r["load_name"])
        bus1 = str(r["bus1"])
        kv = float(r["kV"])

        gen_name = f"PV_{load_name}"
        gen_name = re.sub(r"[^A-Za-z0-9_]+", "_", gen_name)

        cmd = (
            f"New Generator.{gen_name} "
            f"phases=1 "
            f"bus1={bus1} "
            f"kV={kv} "
            f"kW=0 "
            f"kvar=0 "
            f"model=1"
        )
        dss.Text.Command(cmd)

        pv_names.append(gen_name)

    out = loads_df.copy()
    out["pv_generator_name"] = pv_names
    return out


def set_pv_outputs(loads_df, P_pv_W, t):
    for i, r in loads_df.iterrows():
        gname = str(r["pv_generator_name"])
        pv_kw = float(P_pv_W[int(i), t]) / 1000.0

        dss.Generators.Name(gname)
        dss.Generators.kW(pv_kw)
        dss.Generators.kvar(0.0)


# ============================================================
# TRANSFORMER EXTRACTION
# ============================================================

def detect_transformer_name():
    names = list(dss.Transformers.AllNames())
    if names:
        return names[0]
    return None
def debug_transformer_power_extraction(transformer_name):
    dss.Circuit.SetActiveElement(f"Transformer.{transformer_name}")

    print("\nDEBUG TRANSFORMER:")
    print("Transformer name:", transformer_name)
    print("BusNames:", dss.CktElement.BusNames())
    print("NumTerminals:", dss.CktElement.NumTerminals())
    print("NumConductors:", dss.CktElement.NumConductors())
    print("NumPhases:", dss.CktElement.NumPhases())

    pq = np.array(dss.CktElement.Powers(), dtype=float)
    print("Raw CktElement.Powers length:", len(pq))
    print("Raw CktElement.Powers:")
    print(pq)

    nc = dss.CktElement.NumConductors()
    nt = dss.CktElement.NumTerminals()

    print("\nGrouped by terminal/conductor:")
    idx = 0
    for term in range(nt):
        print(f"Terminal {term + 1}")
        for cond in range(nc):
            if idx + 1 < len(pq):
                print(
                    f"  conductor {cond + 1}: "
                    f"P_kW={pq[idx]:.6f}, Q_kvar={pq[idx+1]:.6f}"
                )
            idx += 2

def transformer_phase_power_W_var(transformer_name):
    dss.Circuit.SetActiveElement(f"Transformer.{transformer_name}")
    pq = np.array(dss.CktElement.Powers(), dtype=float)

    P = np.full(3, np.nan, dtype=float)
    Q = np.full(3, np.nan, dtype=float)

    # Transformer has 2 terminals, 4 conductors each.
    # Terminal 2 starts at index 8 in CktElement.Powers().
    # Use Terminal 2 conductors 1,2,3.
    if pq.size >= 14:
        P[0] = -float(pq[8])  * 1000.0
        Q[0] = -float(pq[9])  * 1000.0

        P[1] = -float(pq[10]) * 1000.0
        Q[1] = -float(pq[11]) * 1000.0

        P[2] = -float(pq[12]) * 1000.0
        Q[2] = -float(pq[13]) * 1000.0

    return P, Q


def export_profiles_wide_csv(path, loads_df, arr_W):
    df = pd.DataFrame({"minute_idx": np.arange(arr_W.shape[1], dtype=int)})

    for i, name in enumerate(loads_df["load_name"].tolist()):
        df[name] = arr_W[i, :]

    df.to_csv(path, index=False)


# ============================================================
# RUN ONE SCENARIO
# ============================================================

def run_one_scenario(
    season,
    pv_penetration,
    pv_maintenance,
    pv_profiles_by_city,
    out_dir,
    rng,
):
    ensure_dir(out_dir)

    compile_dss(DSS_MASTER, out_dir)
    setup_solution_snapshot()

    loads_df = get_load_metadata().reset_index(drop=True)

    if loads_df.empty:
        die("No loads found in OpenDSS model.")

    P_demand_W, Q_demand_var, missing_shapes_df, profile_sources_df = (
        build_demand_profiles_from_existing_loadshapes(loads_df)
    )

    profile_sources_df.to_csv(
        os.path.join(out_dir, "loadshape_profile_sources.csv"),
        index=False,
    )

    if len(missing_shapes_df) > 0:
        missing_shapes_df.to_csv(
            os.path.join(out_dir, "missing_or_flat_loadshapes.csv"),
            index=False,
        )
        warn(f"{len(missing_shapes_df)} loadshape(s) could not be read; flat OpenDSS kW/PF fallback used.")
    else:
        ok("All loadshape profiles were read successfully by Python.")

    loads_df = create_pv_generators(loads_df)
    tr_name = detect_transformer_name()
    if tr_name is None:
        die("No transformer found in OpenDSS model.")
    
   
    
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
        season=season,
    )

    P_net_W = P_demand_W - P_pv_W

    Pfz_W = np.full((NPTS, 3), np.nan, dtype=float)
    Qfz_var = np.full((NPTS, 3), np.nan, dtype=float)
    converged = np.zeros(NPTS, dtype=int)

    info(f"Running scenario for {NPTS} minutes...")

    for t in range(NPTS):
        write_loads_to_dss(loads_df, P_demand_W, Q_demand_var, t)
        set_pv_outputs(loads_df, P_pv_W, t)

        dss.Solution.DblHour(float(t * STEP_HOURS))
        dss.Solution.Solve()
        if t == 0:
            debug_transformer_power_extraction(tr_name)

        try:
            converged[t] = 1 if dss.Solution.Converged() else 0
        except Exception:
            converged[t] = 0

        P_tr, Q_tr = transformer_phase_power_W_var(tr_name)
        Pfz_W[t, :] = P_tr
        Qfz_var[t, :] = Q_tr

        if (t + 1) % 120 == 0:
            print(f"  solved minute {t + 1}/{NPTS}")

    loads_assign_df = add_assignment_columns(
        loads_df[[
            "load_name",
            "bus_name",
            "bus1",
            "true_phase",
            "kV",
            "kW",
            "PF",
            "shape_name",
        ]].copy(),
        pv_idx,
        pv_off_idx,
        city_assignment,
        season,
    )

    loads_assign_df.to_csv(
        os.path.join(out_dir, "loads_with_pv_assignment.csv"),
        index=False,
    )

    export_profiles_wide_csv(os.path.join(out_dir, "demand_profiles_W.csv"), loads_assign_df, P_demand_W)
    export_profiles_wide_csv(os.path.join(out_dir, "q_demand_profiles_var.csv"), loads_assign_df, Q_demand_var)
    export_profiles_wide_csv(os.path.join(out_dir, "pv_profiles_W.csv"), loads_assign_df, P_pv_W)
    export_profiles_wide_csv(os.path.join(out_dir, "net_profiles_W.csv"), loads_assign_df, P_net_W)

    tr_df = pd.DataFrame({
        "minute_idx": np.arange(NPTS, dtype=int),
        "TrP_A_W": Pfz_W[:, 0],
        "TrP_B_W": Pfz_W[:, 1],
        "TrP_C_W": Pfz_W[:, 2],
        "TrQ_A_var": Qfz_var[:, 0],
        "TrQ_B_var": Qfz_var[:, 1],
        "TrQ_C_var": Qfz_var[:, 2],
        "converged": converged,
    })

    tr_df.to_csv(
        os.path.join(out_dir, "transformer_phase_power_and_q.csv"),
        index=False,
    )

    city_profile_export = pd.DataFrame({"minute_idx": np.arange(NPTS, dtype=int)})
    for city in ["Basel", "Geneva", "Zurich"]:
        city_profile_export[f"{city}_{season}_W"] = pv_profiles_by_city[city][season]

    city_profile_export.to_csv(
        os.path.join(out_dir, f"city_{season}_minute_profiles_W.csv"),
        index=False,
    )

    meta = {
        "season": season,
        "pv_penetration": float(pv_penetration),
        "pv_maintenance_share": float(pv_maintenance),
        "n_customers": int(nL),
        "n_pv_assigned": int(len(pv_idx)),
        "n_pv_under_maintenance": int(len(pv_off_idx)),
        "network_type": "OpenDSS_DGrid",
        "time_resolution_minutes": STEP_MIN,
        "npts": NPTS,
        "fixed_pv_rated_kW": FIXED_PV_RATED_KW,
        "transformer_name": tr_name,
        "demand_profile_source": "Python direct read: LOADSHAPE_DIR / shape_name.csv",
        "opendss_loadshape_csv_reading": False,
        "pv_connection": "single-phase Generator at same bus/phase as customer load",
        "net_profiles_W": "demand_profiles_W minus pv_profiles_W",
        "transformer_profile_from_power_flow": True,
        "daily_peak_normalization_removed": True,
        "n_missing_or_flat_loadshapes": int(len(missing_shapes_df)),
        "selected_city_days": {
            city: {
                "summer_date": pv_profiles_by_city[city]["summer_date"],
                "winter_date": pv_profiles_by_city[city]["winter_date"],
            }
            for city in ["Basel", "Geneva", "Zurich"]
        },
    }

    with open(os.path.join(out_dir, "scenario_metadata.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    return {
        "scenario_dir": out_dir,
        "n_customers": nL,
        "n_pv_assigned": len(pv_idx),
        "n_pv_under_maintenance": len(pv_off_idx),
        "n_missing_or_flat_loadshapes": len(missing_shapes_df),
    }


# ============================================================
# DEBUG HELPERS
# ============================================================

def print_profile_file_test():
    test_fp = os.path.join(LOADSHAPE_DIR, "PQ1986223S.csv")
    print("\nProfile file test:")
    print(test_fp)
    print("exists =", os.path.exists(test_fp))


def print_compile_reference_lines():
    files = [
        DSS_MASTER,
        os.path.join(WORK_BASE, "_MASTER_PATCHED.dss"),
    ]

    for fp in files:
        if not os.path.exists(fp):
            continue

        print("\n====================")
        print(fp)
        print("====================")

        with open(fp, "r", encoding="utf-8", errors="ignore") as f:
            for i, line in enumerate(f, start=1):
                low = line.lower()
                if (
                    "vsource.source" in low
                    or "redirect" in low
                    or "compile" in low
                    or "loadshape" in low
                    or "csv" in low
                ):
                    print(f"{i}: {line.rstrip()}")


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":
    ensure_dir(OUT_ROOT)

    if not os.path.exists(DSS_MASTER):
        die(f"DSS master not found: {DSS_MASTER}")

    if not os.path.isdir(LOADSHAPE_DIR):
        die(f"LoadShape directory not found: {LOADSHAPE_DIR}")

    print_profile_file_test()

    print("\nReading PV profiles...")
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

    print(f"\nGenerating {len(SCENARIOS)} OpenDSS PV scenarios...")

    for s in SCENARIOS:
        season = s["season"]
        pv_pen = float(s["pv_penetration"])
        pv_maint = float(s["pv_maintenance"])

        scenario_name = (
            f"{season}_pvPen_{int(round(100 * pv_pen)):03d}"
            f"_maint_{int(round(100 * pv_maint)):03d}"
        )

        out_dir = os.path.join(OUT_ROOT, scenario_name)

        print(f"\n=== Scenario: {scenario_name} ===")

        result = run_one_scenario(
            season=season,
            pv_penetration=pv_pen,
            pv_maintenance=pv_maint,
            pv_profiles_by_city=pv_profiles_by_city,
            out_dir=out_dir,
            rng=rng,
        )

        scenario_rows.append({
            "scenario_name": scenario_name,
            "season": season,
            "pv_penetration": pv_pen,
            "pv_maintenance_share": pv_maint,
            "n_customers": result["n_customers"],
            "n_pv_assigned": result["n_pv_assigned"],
            "n_pv_under_maintenance": result["n_pv_under_maintenance"],
            "n_missing_or_flat_loadshapes": result["n_missing_or_flat_loadshapes"],
            "out_dir": result["scenario_dir"],
        })

    scenario_summary_df = pd.DataFrame(scenario_rows)
    scenario_summary_df.to_csv(os.path.join(OUT_ROOT, "scenario_summary.csv"), index=False)

    print("\nDone.")
    print("Saved scenario folders in:")
    print(OUT_ROOT)

    print_compile_reference_lines()
