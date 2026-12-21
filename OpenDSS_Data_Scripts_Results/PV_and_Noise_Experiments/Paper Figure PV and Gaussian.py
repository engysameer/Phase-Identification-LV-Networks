from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

# =====================================================
# 1. FILE PATHS
# =====================================================

folder = Path(
    r"C:\Users\Engy\Documents\Engy\PhD - Second Year\Scripts\Papers\Updated\All metrics"
)

files = {
    "IEEE — 1 min": folder / "IEEE 1 min P and Q all metrics.xlsx",

    "IEEE — 15 min": Path(
        r"C:\Users\Engy\Documents\Engy\PhD\PhD\IEEE\PV_Scenarios_Variability3"
    ) / "phase_identification_variability2_15min_aggregate_before_noise.xlsx",

    "OpenDSS — 1 min": folder / "Ychine 1 min all metrics.xlsx",

    "OpenDSS — 15 min": folder / "Ychine_15min_P and Q_all_metrics.xlsx"
}
# Updated Bayesian results (lambda_prior = 0.01)
ieee_bayesian_folder = Path(
    r"C:\Users\Engy\Documents\Engy\PhD\PhD\IEEE\PV_Scenarios_Variability3"
)

opendss_bayesian_folder = Path(
    r"C:\DSS_WORK\DGrid\PV_Scenarios_OpenDSS"
)

bayesian_files = {
    "IEEE — 1 min": (
        ieee_bayesian_folder /
        "Bayesian_only_IEEE_1min_prior_001.xlsx"
    ),
    "IEEE — 15 min": (
        ieee_bayesian_folder /
        "Bayesian_only_IEEE_15min_prior_001_aggregate_before_noise.xlsx"
        
    ),
    "OpenDSS — 1 min": (
        opendss_bayesian_folder /
        "Bayesian_only_OpenDSS_1min_prior_001.xlsx"
    ),
    "OpenDSS — 15 min": (
        opendss_bayesian_folder /
        "Bayesian_only_OpenDSS_15min_prior_001.xlsx"
    )
}

sheet_name = "Mean_SD_numeric"

# =====================================================
# 2. METHODS AND CONDITIONS
# =====================================================

methods = {
    "PC Full (%)": "Pearson correlation",
    "KR (%)": "Knowledge reasoning",
    "Lasso (%)": "Lasso",
    "Bayesian (%)": "Bayesian",
    "Wavelet (%)": "Wavelet",
    "Elastic_Net_paper (%)": "Elastic Net"
}

pv_levels = [10, 50, 100]
noise_levels = [0, 5, 10]

required_columns = [
    "Category",
    "Method",
    "PV_percent",
    "Gaussian_noise_percent",
    "Mean_accuracy_percent",
    "SD_accuracy_percent"
]

numeric_columns = [
    "PV_percent",
    "Gaussian_noise_percent",
    "Mean_accuracy_percent",
    "SD_accuracy_percent"
]

# =====================================================
# 3. VALIDATE ALL DATA BEFORE PLOTTING
# =====================================================

validated_data = {}
errors = []

for network, file_path in files.items():

    print(f"\n{'=' * 60}")
    print(f"CHECKING: {network}")
    print(f"{'=' * 60}")

    # -------------------------------------------------
    # 3.1 Read original results
    # -------------------------------------------------

    if not file_path.is_file():
        errors.append(
            f"{network}: File not found:\n{file_path}"
        )
        continue

    try:
        with pd.ExcelFile(file_path) as excel:

            if sheet_name not in excel.sheet_names:
                errors.append(
                    f"{network}: Sheet '{sheet_name}' not found. "
                    f"Available sheets: {excel.sheet_names}"
                )
                continue

            df = pd.read_excel(
                excel,
                sheet_name=sheet_name
            )

    except Exception as e:
        errors.append(
            f"{network}: Cannot read workbook: {e}"
        )
        continue

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        errors.append(
            f"{network}: Missing columns: {missing_columns}\n"
            f"Available columns: {df.columns.tolist()}"
        )
        continue

    df = df[df["Category"] == "P_only"].copy()

    if df.empty:
        errors.append(
            f"{network}: No rows with Category='P_only'."
        )
        continue

    # -------------------------------------------------
    # 3.2 Read updated Bayesian results
    # -------------------------------------------------

    bayesian_path = bayesian_files[network]

    if not bayesian_path.is_file():
        errors.append(
            f"{network}: Updated Bayesian file not found:\n"
            f"{bayesian_path}"
        )
        continue

    try:
        with pd.ExcelFile(bayesian_path) as excel:

            if sheet_name not in excel.sheet_names:
                errors.append(
                    f"{network}: Sheet '{sheet_name}' not found "
                    f"in updated Bayesian workbook. "
                    f"Available sheets: {excel.sheet_names}"
                )
                continue

            df_bayesian = pd.read_excel(
                excel,
                sheet_name=sheet_name
            )

    except Exception as e:
        errors.append(
            f"{network}: Cannot read Bayesian workbook: {e}"
        )
        continue

    missing_bayesian_columns = [
        col for col in required_columns
        if col not in df_bayesian.columns
    ]

    if missing_bayesian_columns:
        errors.append(
            f"{network}: Missing Bayesian columns: "
            f"{missing_bayesian_columns}\n"
            f"Available columns: {df_bayesian.columns.tolist()}"
        )
        continue

    # Keep only updated P-only Bayesian results
    df_bayesian = df_bayesian[
        (df_bayesian["Category"] == "P_only") &
        (df_bayesian["Method"] == "Bayesian (%)")
    ].copy()

    if df_bayesian.empty:
        errors.append(
            f"{network}: No updated P-only Bayesian results found."
        )
        continue

    # -------------------------------------------------
    # 3.3 Replace old Bayesian results
    # -------------------------------------------------

    old_bayesian_count = (
        df["Method"] == "Bayesian (%)"
    ).sum()

    # Remove old Bayesian results
    df = df[
        df["Method"] != "Bayesian (%)"
    ].copy()

    # Insert updated Bayesian results
    df = pd.concat(
        [df, df_bayesian],
        ignore_index=True
    )

    print(f"Old Bayesian rows removed: {old_bayesian_count}")
    print(f"New Bayesian rows inserted: {len(df_bayesian)}")
    print(f"Bayesian results source:\n{bayesian_path}")

    # -------------------------------------------------
    # 3.4 Validate numeric columns
    # -------------------------------------------------

    for column in numeric_columns:

        original = df[column].copy()

        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

        invalid = original.notna() & df[column].isna()

        if invalid.any():
            errors.append(
                f"{network}: Column '{column}' has "
                f"non-numeric values at combined dataframe "
                f"indices {df.index[invalid].tolist()}."
            )

    # -------------------------------------------------
    # 3.5 Validate all method-condition combinations
    # -------------------------------------------------

    for method, label in methods.items():
        for pv in pv_levels:
            for noise in noise_levels:

                data = df[
                    (df["Method"] == method) &
                    (df["PV_percent"] == pv) &
                    (df["Gaussian_noise_percent"] == noise)
                ]

                condition = (
                    f"{network} | {label} | "
                    f"PV={pv}% | Noise={noise}%"
                )

                if len(data) == 0:

                    errors.append(
                        f"MISSING: {condition}"
                    )

                elif len(data) > 1:

                    errors.append(
                        f"DUPLICATE: {condition} "
                        f"({len(data)} rows)"
                    )

                else:

                    result = data.iloc[0]

                    if pd.isna(result["Mean_accuracy_percent"]):

                        errors.append(
                            f"MISSING ACCURACY: {condition}"
                        )

                    elif not (
                        0 <= result["Mean_accuracy_percent"] <= 100
                    ):

                        errors.append(
                            f"INVALID ACCURACY: {condition} "
                            f"= {result['Mean_accuracy_percent']}"
                        )

                    if pd.isna(result["SD_accuracy_percent"]):

                        errors.append(
                            f"MISSING SD: {condition}"
                        )

                    elif not (
                        0 <= result["SD_accuracy_percent"] < float("inf")
                    ):

                        errors.append(
                            f"INVALID SD: {condition}"
                        )

    validated_data[network] = df

    print(f"P-only rows found: {len(df)}")
    print(f"Methods found: {df['Method'].unique().tolist()}")

    # -------------------------------------------------
    # 3.6 Print updated Bayesian results for verification
    # -------------------------------------------------

    bayesian_check = df[
        (df["Method"] == "Bayesian (%)") &
        (df["PV_percent"].isin(pv_levels)) &
        (df["Gaussian_noise_percent"].isin(noise_levels))
    ].sort_values(
        ["PV_percent", "Gaussian_noise_percent"]
    )

    print("\nUPDATED BAYESIAN RESULTS:")

    print(
        bayesian_check[
            [
                "PV_percent",
                "Gaussian_noise_percent",
                "Mean_accuracy_percent",
                "SD_accuracy_percent"
            ]
        ].to_string(index=False)
    )

    print("\nValidation completed.")

# =====================================================
# 4. REPORT ERRORS
# =====================================================

print(f"\n{'=' * 60}")
print("DATA VALIDATION REPORT")
print(f"{'=' * 60}")

if errors:

    print(f"\nFound {len(errors)} problem(s):\n")

    for i, error in enumerate(errors, start=1):
        print(f"{i}. {error}")

    raise ValueError(
        f"Validation failed: {len(errors)} problem(s). "
        "Figure was not generated."
    )

print("SUCCESS: All required data are present and valid.")

print(
    f"Verified "
    f"{len(files) * len(methods) * len(pv_levels) * len(noise_levels)} "
    "method-condition results."
)

print(
    f"Updated Bayesian results: "
    f"{len(files) * len(pv_levels) * len(noise_levels)}"
)

print(
    f"Preserved original results: "
    f"{len(files) * (len(methods) - 1) * len(pv_levels) * len(noise_levels)}"
)

# =====================================================
# 5. CREATE FIGURE — REFERENCE STYLE (4 ROWS × 6 COLUMNS)
# =====================================================

fig, axes = plt.subplots(
    4, 6,
    figsize=(17, 12),
    sharex=True,
    sharey=True
)

noise_styles = {
    0: {
        "color": "#454C55",
        "marker": "o",
        "linestyle": "--",
        "label": "0% noise"
    },
    5: {
        "color": "#087DBA",
        "marker": "^",
        "linestyle": "-",
        "label": "5% noise"
    },
    10: {
        "color": "#E75B12",
        "marker": "s",
        "linestyle": ":",
        "label": "10% noise"
    }
}

row_names = [
    "(a) IEEE\n1 min",
    "(b) IEEE\n15 min",
    "(c) OpenDSS\n1 min",
    "(d) OpenDSS\n15 min"
]

for row, (network, df) in enumerate(validated_data.items()):

    for col, (method, method_label) in enumerate(methods.items()):

        ax = axes[row, col]

        for noise in noise_levels:

            data = df[
                (df["Method"] == method) &
                (df["PV_percent"].isin(pv_levels)) &
                (df["Gaussian_noise_percent"] == noise)
            ].sort_values("PV_percent")

            style = noise_styles[noise]

            ax.errorbar(
                data["PV_percent"],
                data["Mean_accuracy_percent"],
                yerr=data["SD_accuracy_percent"],
                color=style["color"],
                marker=style["marker"],
                linestyle=style["linestyle"],
                markerfacecolor=(
                    "white" if noise != 10 else style["color"]
                ),
                markeredgewidth=1.3,
                markersize=5.5,
                linewidth=1.6,
                capsize=2,
                elinewidth=0.9,
                label=style["label"]
            )

        if row == 0:

            title = method_label.replace(
                "Pearson correlation",
                "Pearson\ncorrelation"
            ).replace(
                "Knowledge reasoning",
                "Knowledge\nreasoning"
            )

            ax.set_title(
                title,
                fontsize=12,
                fontweight="bold",
                pad=16
            )

        if col == 0:

            ax.set_ylabel(
                row_names[row],
                fontsize=11,
                fontweight="bold",
                labelpad=24
            )

        ax.set_xticks(pv_levels)
        ax.set_ylim(0, 105)
        ax.set_yticks([0, 50, 100])

        ax.grid(
            axis="y",
            color="#D6DDE3",
            linewidth=0.75
        )

        ax.set_axisbelow(True)

        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#AAB4BF")
        ax.spines["bottom"].set_color("#AAB4BF")

        ax.tick_params(
            labelsize=9,
            colors="#4B5563"
        )

        if row == 3:
            ax.tick_params(labelbottom=True)

# =====================================================
# 6. SHARED LEGEND AND AXIS LABELS
# =====================================================

handles, labels = axes[0, 0].get_legend_handles_labels()

fig.legend(
    handles,
    labels,
    loc="upper center",
    bbox_to_anchor=(0.5, 0.995),
    ncol=3,
    fontsize=12,
    frameon=False,
    columnspacing=2.5,
    handlelength=2.8
)

fig.supxlabel(
    "PV penetration (%)",
    fontsize=14,
    y=0.035
)

fig.supylabel(
    "Phase-identification accuracy (%)",
    fontsize=14,
    x=0.018
)

fig.subplots_adjust(
    left=0.12,
    right=0.99,
    bottom=0.10,
    top=0.85,
    wspace=0.18,
    hspace=0.30
)

# =====================================================
# 7. SAVE UPDATED FIGURE
# =====================================================

output_path = folder / "PV_noise_comparison_updated_Bayesian.pdf"

plt.savefig(
    output_path,
    format="pdf",
    bbox_inches="tight"
)

plt.show()

print(f"\nFigure successfully saved to:\n{output_path}")