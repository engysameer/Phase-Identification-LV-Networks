
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm, LinearSegmentedColormap

# =====================================================
# 1. FILE PATHS
# =====================================================

folder = Path(
    r"C:\Users\Engy\Documents\Engy\PhD - Second Year\Scripts\Papers\Updated\All metrics"
)

files = {
    "IEEE — 1 min": folder / "IEEE_1 min _time_shifting_all_metrics_confusion.xlsx",
    "IEEE — 15 min": folder / "IEEE_15 mins _time_shifting_all_metrics_confusion.xlsx",
    "OpenDSS — 1 min": folder / "Ychine_1min_time shift_P and Q_all_metrics.xlsx",
    "OpenDSS — 15 min": folder / "Ychine_15min_time shift_P and Q_all_metrics.xlsx"
}

# Updated Bayesian results (prior = 0.01)
ieee_bayesian_folder = Path(
    r"C:\Users\Engy\Documents\Engy\PhD\PhD\IEEE\PV_Scenarios_Variability3"
)
opendss_bayesian_folder = Path(
    r"C:\DSS_WORK\DGrid\PV_Scenarios_OpenDSS"
)

bayesian_files = {
    "IEEE — 1 min": ieee_bayesian_folder / "Bayesian_only_IEEE_time_shift_1min_prior_001.xlsx",
    "IEEE — 15 min": ieee_bayesian_folder / "Bayesian_only_IEEE_time_shift_15min_prior_001.xlsx",
    "OpenDSS — 1 min": opendss_bayesian_folder / "Bayesian_only_OpenDSS_time_shift_1min_prior_001.xlsx",
    "OpenDSS — 15 min": opendss_bayesian_folder / "Bayesian_only_OpenDSS_time_shift_15min_prior_001.xlsx",
}

# =====================================================
# 2. EXPERIMENTAL SETTINGS
# =====================================================

methods = {
    "PC Full (%)": "Pearson",
    "KR (%)": "Knowledge reasoning",
    "Lasso (%)": "Lasso",
    "Bayesian (%)": "Bayesian",
    "Wavelet (%)": "Wavelet",
    "Elastic_Net_paper (%)": "Elastic Net"
}

pv_levels = [0, 10, 50, 100]
shift_levels = [0, 1, 2, 3, 4, 5]
plot_shift_levels = [1, 2, 3, 4, 5]

required_columns = [
    "Category",
    "Method",
    "PV_percent",
    "Max_time_shift_min",
    "Mean_accuracy_percent",
    "SD_accuracy_percent"
]

# =====================================================
# 3. READ AND VALIDATE DATA
# =====================================================

validated_data = {}
errors = []

for network, file_path in files.items():

    print(f"\nChecking: {network}")

    if not file_path.is_file():
        errors.append(
            f"FILE NOT FOUND: {network}: {file_path}"
        )
        continue

    try:
        df = pd.read_excel(
            file_path,
            sheet_name="Mean_SD_numeric"
        )
    except Exception as e:
        errors.append(
            f"CANNOT READ: {network}: {e}"
        )
        continue

    df.columns = df.columns.str.strip()

    # Replace only Bayesian rows, including the synchronized baseline.
    bayesian_path = bayesian_files[network]
    if not bayesian_path.is_file():
        errors.append(f"BAYESIAN FILE NOT FOUND: {network}: {bayesian_path}")
        continue
    try:
        bayesian_df = pd.read_excel(bayesian_path, sheet_name="Mean_SD_numeric")
    except Exception as e:
        errors.append(f"CANNOT READ BAYESIAN FILE: {network}: {e}")
        continue
    bayesian_df.columns = bayesian_df.columns.str.strip()
    missing_original = [c for c in required_columns if c not in df.columns]
    missing_bayesian = [c for c in required_columns if c not in bayesian_df.columns]
    if missing_original or missing_bayesian:
        errors.append(f"{network}: Missing original columns: {missing_original}; "
                      f"Missing Bayesian columns: {missing_bayesian}")
        continue
    df["Method"] = df["Method"].astype(str).str.strip()
    bayesian_df["Method"] = bayesian_df["Method"].astype(str).str.strip()
    bayesian_df = bayesian_df[bayesian_df["Method"] == "Bayesian (%)"].copy()
    df = pd.concat([df[df["Method"] != "Bayesian (%)"], bayesian_df], ignore_index=True)
    print(f"Updated Bayesian results loaded: {network}")

    missing_columns = [
        c for c in required_columns
        if c not in df.columns
    ]

    if missing_columns:
        errors.append(
            f"{network}: Missing columns: {missing_columns}\n"
            f"Available: {df.columns.tolist()}"
        )
        continue

    df["Category"] = df["Category"].astype(str).str.strip()
    df["Method"] = df["Method"].astype(str).str.strip()

    # Only active-power measurements
    df = df[df["Category"] == "P_only"].copy()

    if df.empty:
        errors.append(f"{network}: No P_only data")
        continue

    numeric_cols = [
        "PV_percent",
        "Max_time_shift_min",
        "Mean_accuracy_percent",
        "SD_accuracy_percent"
    ]

    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Check every expected method/PV/shift combination
    for method, label in methods.items():
        for pv in pv_levels:
            for shift in shift_levels:

                subset = df[
                    (df["Method"] == method) &
                    (df["PV_percent"] == pv) &
                    (df["Max_time_shift_min"] == shift)
                ]

                condition = (
                    f"{network} | {label} | "
                    f"PV={pv}% | Shift={shift} min"
                )

                if len(subset) == 0:
                    errors.append(f"MISSING: {condition}")
                    continue

                if len(subset) > 1:
                    errors.append(
                        f"DUPLICATE: {condition}, "
                        f"{len(subset)} rows"
                    )
                    continue

                mean = subset["Mean_accuracy_percent"].iloc[0]
                sd = subset["SD_accuracy_percent"].iloc[0]

                if pd.isna(mean) or not 0 <= mean <= 100:
                    errors.append(
                        f"INVALID ACCURACY: {condition}: {mean}"
                    )

                if pd.isna(sd) or sd < 0:
                    errors.append(
                        f"INVALID SD: {condition}: {sd}"
                    )

    validated_data[network] = df

# =====================================================
# 4. VALIDATION REPORT
# =====================================================

print("\n" + "=" * 60)
print("VALIDATION REPORT")
print("=" * 60)

if errors:
    for i, error in enumerate(errors, 1):
        print(f"{i}. {error}")

    raise ValueError(
        f"Validation failed: {len(errors)} problem(s). "
        "Figure not generated."
    )

expected = (
    len(files) * len(methods) *
    len(pv_levels) * len(shift_levels)
)

print("SUCCESS: All required data are valid.")
print(f"Verified {expected} combinations.")

# =====================================================
# 5. CALCULATE ACCURACY LOSS
# =====================================================

loss_matrices = {}
all_losses = []

for network, df in validated_data.items():

    for pv in pv_levels:

        matrix = np.zeros(
            (len(methods), len(shift_levels))
        )

        for i, method in enumerate(methods):

            method_data = df[
                (df["Method"] == method) &
                (df["PV_percent"] == pv)
            ]

            # Synchronized accuracy for SAME method and PV
            baseline = method_data.loc[
                method_data["Max_time_shift_min"] == 0,
                "Mean_accuracy_percent"
            ].iloc[0]

            for j, shift in enumerate(shift_levels):

                shifted_accuracy = method_data.loc[
                    method_data["Max_time_shift_min"] == shift,
                    "Mean_accuracy_percent"
                ].iloc[0]

                # Positive = degradation
                # Negative = improvement
                loss = baseline - shifted_accuracy

                matrix[i, j] = loss

                all_losses.append(loss)

        loss_matrices[(network, pv)] = matrix

# =====================================================
# 6. CREATE HEATMAP FIGURE
# =====================================================

fig, axes = plt.subplots(
    4, 4,
    figsize=(17, 13),
    sharex=True,
    sharey=True
)

# Fixed asymmetric color scale: -16.6 to +61.9, centered at zero.
norm = TwoSlopeNorm(vmin=-16.6, vcenter=0.0, vmax=61.9)
if min(all_losses) < -16.6 or max(all_losses) > 61.9:
    print(f"WARNING: Accuracy drops range from {min(all_losses):.2f} to {max(all_losses):.2f} pp; "
          "some values exceed the fixed color scale.")

# Keep the restrained original RdBu_r direction.
# Negative losses are blue; positive losses are red.
original_cmap = plt.get_cmap("RdBu_r")
cmap = LinearSegmentedColormap.from_list(
    "RdBu_r_restrained_losses",
    [
        (0.0000, original_cmap(0.15)),  # -16.6: blue
        (0.2500, original_cmap(0.32)),  # negative: lighter blue
        (0.5000, original_cmap(0.50)),  #   0: near white
        (0.5808, original_cmap(0.53)),  # +10: very light red
        (0.7019, original_cmap(0.66)),  # +25: soft red
        (1.0000, original_cmap(0.75)),  # +61.9: muted red
    ],
    N=256,
)

for row, network in enumerate(files):

    for col, pv in enumerate(pv_levels):

        ax = axes[row, col]

        matrix = loss_matrices[(network, pv)][:, 1:]

        im = ax.imshow(
            matrix,
            cmap=cmap,
            norm=norm,
            aspect="auto",
            interpolation="nearest"
        )

        # Values inside heatmap cells
        for i in range(len(methods)):
            for j in range(len(plot_shift_levels)):

                value = matrix[i, j]

                # White text on strongly colored cells
                text_color = "black"  # Muted colors keep all annotations readable

                ax.text(
                    j, i,
                    f"{value:+.1f}",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color=text_color
                )

        # Column titles
        if row == 0:
            ax.set_title(
                f"PV penetration: {pv}%",
                fontsize=12,
                fontweight="bold"
            )

        # Method labels
        ax.set_yticks(range(len(methods)))
        if col == 0:
            ax.set_yticklabels(
                list(methods.values()),
                fontsize=9
            )
            ax.set_ylabel(
                network,
                fontsize=11,
                labelpad=12
            )
        else:
            ax.tick_params(labelleft=False)

        # Time-shift labels
        ax.set_xticks(range(len(plot_shift_levels)))

        if row == 3:
            ax.set_xticklabels(plot_shift_levels)
            ax.set_xlabel(
                "Maximum time shift (min)",
                fontsize=10
            )
        else:
            ax.tick_params(labelbottom=False)

        # Cell boundaries
        ax.set_xticks(
            np.arange(-0.5, len(plot_shift_levels), 1),
            minor=True
        )
        ax.set_yticks(
            np.arange(-0.5, len(methods), 1),
            minor=True
        )

        ax.grid(
            which="minor",
            color="white",
            linewidth=1
        )

        ax.tick_params(
            which="minor",
            bottom=False,
            left=False
        )

# =====================================================
# 7. SHARED COLORBAR
# =====================================================

fig.subplots_adjust(
    left=0.15,
    right=0.88,
    bottom=0.09,
    top=0.93,
    wspace=0.12,
    hspace=0.18
)

cbar_ax = fig.add_axes([
    0.90, 0.16, 0.018, 0.68
])

cbar = fig.colorbar(
    im,
    cax=cbar_ax
)

cbar.set_label(
    "Accuracy drop (percentage points)",
    fontsize=11
)
cbar.set_ticks([-16.6, -10, 0, 10, 20, 30, 40, 50, 61.9])

# =====================================================
# 8. SAVE FIGURE
# =====================================================

output_path = folder / "Time_shift_accuracy_loss_heatmap_updated.pdf"

plt.savefig(
    output_path,
    format="pdf",
    bbox_inches="tight"
)

plt.show()

print(f"\nFigure saved to:\n{output_path}")

# =====================================================
# 9. OPTIONAL: EXPORT ACCURACY LOSS TO EXCEL
# =====================================================

records = []

for (network, pv), matrix in loss_matrices.items():

    for i, method in enumerate(methods.values()):
        for j, shift in enumerate(shift_levels):

            records.append({
                "Network": network,
                "PV_percent": pv,
                "Method": method,
                "Max_time_shift_min": shift,
                "Accuracy_loss_pp": matrix[i, j]
            })

loss_df = pd.DataFrame(records)

excel_path = folder / "Time_shift_accuracy_loss_updated.xlsx"

loss_df.to_excel(
    excel_path,
    index=False
)

print(f"Accuracy-loss data saved to:\n{excel_path}")
