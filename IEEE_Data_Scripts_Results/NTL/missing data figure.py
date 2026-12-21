from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

# ============================================================
# File paths
# ============================================================

folder = Path(
    r'C:\Users\Engy\Documents\Engy\PhD - Second Year'
    r'\Scripts\Papers\Updated\All metrics'
)

ieee_folder = Path(
    r'C:\Users\Engy\Documents\Engy\PhD\PhD\IEEE'
    r'\PV_Scenarios_Variability3\summer_pvPen_000_maint_000'
)

opendss_folder = Path(
    r'C:\DSS_WORK\DGrid\PV_Scenarios_OpenDSS'
    r'\summer_pvPen_000_maint_000'
)

files = {
    'IEEE · 1 min': ieee_folder /
        'lasso_bayesian_elasticnet_unassigned_prior001_mean_sd_1min.xlsx',

    'IEEE · 15 min': ieee_folder /
        'lasso_bayesian_elasticnet_unassigned_prior001_mean_sd_15min.xlsx',

    'OpenDSS · 1 min': opendss_folder /
        'lasso_bayesian_elasticnet_unassigned_prior001_mean_sd_1min.xlsx',

    'OpenDSS · 15 min': opendss_folder /
        'lasso_bayesian_elasticnet_unassigned_prior001_mean_sd_15min.xlsx',
}

# ============================================================
# Methods and visualization settings
# ============================================================

methods = {
    'Lasso': 'Lasso',
    'Bayesian': 'Bayesian',
    'ElasticNet_Paper': 'Elastic Net'
}

order = ['Lasso', 'Bayesian', 'Elastic Net']

colors = {
    'Lasso': '#8F3654',
    'Bayesian': '#507C9B',
    'Elastic Net': '#C6A56B'
}

markers = {
    'Lasso': 'o',
    'Bayesian': 's',
    'Elastic Net': '^'
}

# ============================================================
# Scenarios
# ============================================================

missing = [
    ('missing_5pct_time_5pct_meters', '5% time · 5% meters'),
    ('missing_15pct_time_5pct_meters', '15% time · 5% meters'),
    ('missing_40pct_time_5pct_meters', '40% time · 5% meters'),
    ('missing_25pct_time_10pct_meters', '25% time · 10% meters'),
    ('missing_5pct_time_30pct_meters', '5% time · 30% meters'),
    ('missing_20pct_time_50pct_meters', '20% time · 50% meters'),
]

ntl = [
    ('ntl_no_data_5pct_meters', 'No data · 5% meters'),
    ('ntl_no_data_10pct_meters', 'No data · 10% meters'),
    ('ntl_no_data_20pct_meters', 'No data · 20% meters'),
    ('ntl_no_data_25pct_meters', 'No data · 25% meters'),
    ('ntl_no_data_50pct_meters', 'No data · 50% meters'),
    ('ntl_underreport_50pct_for_10pct_meters',
     'Underreport 50% · 10% meters'),
]

# ============================================================
# Load corrected results
# ============================================================

parts = []

for network, filepath in files.items():

    if not filepath.exists():
        raise FileNotFoundError(f'Missing workbook: {filepath}')

    df = pd.read_excel(filepath, sheet_name='Mean_SD')

    # Standardize column names across IEEE and OpenDSS.
    # Some workbooks use metric_mean, while others use metric.
    df.columns = df.columns.astype(str).str.strip()

    df = df.rename(columns={
        c: c[:-5]
        for c in df.columns
        if c.endswith('_mean')
    })

    # Ensure column normalization has not introduced duplicates.
    if df.columns.duplicated().any():
        raise ValueError(
            f'{network}: duplicate columns after normalization'
        )

    # Validate that the corrected evaluation metrics exist.
    required = {
        'model',
        'corruption',
        'pipeline',
        'phase_accuracy',
        'phase_accuracy_sd',
        'phase_accuracy_original',
        'accuracy_observable',
        'identification_coverage',
        'mean_margin_observable'
    }

    missing_columns = required - set(df.columns)

    if missing_columns:
        raise ValueError(
            f'{network}: missing columns {sorted(missing_columns)}'
        )

    # Use only the raw pipeline and the three selected methods.
    df = df.loc[
        df['pipeline'].eq('raw_corrupted') &
        df['model'].isin(methods)
    ].copy()

    if df.duplicated(['model', 'corruption']).any():
        raise ValueError(
            f'{network}: duplicate method/scenario entries'
        )

    df['Method'] = df['model'].map(methods)

    # Corrected overall phase-identification accuracy.
    # Completely unavailable meters are counted as unassigned.
    df['Accuracy'] = pd.to_numeric(
        df['phase_accuracy'], errors='coerce'
    ) * 100

    df['SD'] = pd.to_numeric(
        df['phase_accuracy_sd'], errors='coerce'
    ) * 100

    df['Network'] = network

    parts.append(df)

    print(f'Successfully loaded: {network}')

results = pd.concat(parts, ignore_index=True)

# ============================================================
# Figure settings
# ============================================================

plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 10,
    'axes.labelsize': 10,
    'axes.titlesize': 11,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'legend.fontsize': 10,
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
    'savefig.facecolor': 'white'
})

fig, axes = plt.subplots(
    2, 4,
    figsize=(17, 8),
    sharey=True,
    facecolor='white'
)

bar_width = 0.24

# ============================================================
# Compact scenario labels
# ============================================================

missing_labels = [
    'Clean',
    '5% / 5%',
    '15% / 5%',
    '40% / 5%',
    '25% / 10%',
    '5% / 30%',
    '20% / 50%'
]

ntl_labels = [
    'Clean',
    '5%',
    '10%',
    '20%',
    '25%',
    '50%',
    'UR'
]

# ============================================================
# Panel plotting function
# ============================================================

def plot_panel(ax, network, scenarios, labels):

    rows = [('clean', 'Clean baseline')] + scenarios
    x = np.arange(len(rows))

    for k, method in enumerate(order):

        means = []
        stds = []

        for scenario_id, _ in rows:

            matched = results.loc[
                (results['Network'] == network) &
                (results['corruption'] == scenario_id) &
                (results['Method'] == method)
            ]

            if len(matched) != 1:
                raise ValueError(
                    f'Expected one result for {network}, '
                    f'{scenario_id}, {method}'
                )

            mean = float(matched['Accuracy'].iloc[0])
            sd = float(matched['SD'].iloc[0])

            if not np.isfinite(mean) or not 0 <= mean <= 100:
                raise ValueError(
                    f'Invalid accuracy: {network}, '
                    f'{scenario_id}, {method}'
                )

            if not np.isfinite(sd) or sd < 0:
                raise ValueError(
                    f'Invalid standard deviation: {network}, '
                    f'{scenario_id}, {method}'
                )

            means.append(mean)
            stds.append(sd)

        offset = (k - 1) * bar_width

        ax.bar(
            x + offset,
            means,
            width=bar_width,
            yerr=stds,
            color=colors[method],
            edgecolor='white',
            linewidth=0.5,
            label=method,
            capsize=2,
            error_kw={
                'elinewidth': 0.8,
                'capthick': 0.8,
                'ecolor': '#333333'
            },
            zorder=3
        )

    # Reference line at 100% accuracy
    ax.axhline(
        100,
        color='#777777',
        linestyle='--',
        linewidth=0.8,
        zorder=2
    )

    # Separate clean baseline from degradation scenarios
    ax.axvline(
        0.5,
        color='#AAAAAA',
        linestyle=':',
        linewidth=0.8,
        zorder=1
    )

    ax.set_xticks(x)
    ax.set_xticklabels(
        labels,
        rotation=40,
        ha='right'
    )

    ax.set_ylim(0, 110)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_xlim(-0.55, len(rows) - 0.45)

    ax.grid(
        axis='y',
        color='#DDDDDD',
        linestyle='-',
        linewidth=0.6,
        alpha=0.8,
        zorder=0
    )

    ax.set_axisbelow(True)

    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    ax.spines['left'].set_color('#AAAAAA')
    ax.spines['bottom'].set_color('#AAAAAA')

    ax.tick_params(
        axis='both',
        length=3,
        width=0.6
    )


# ============================================================
# Generate eight panels
# ============================================================

for j, network in enumerate(files):

    # Row 1: Intermittent missing data
    plot_panel(
        axes[0, j],
        network,
        missing,
        missing_labels
    )

    axes[0, j].set_title(
        network,
        fontweight='bold',
        pad=10
    )

    axes[0, j].set_xlabel(
        'Missing time / affected meters'
    )

    # Row 2: Non-technical losses
    plot_panel(
        axes[1, j],
        network,
        ntl,
        ntl_labels
    )

    axes[1, j].set_xlabel(
        'Unavailable meters'
    )

# ============================================================
# Shared axis labels
# ============================================================

axes[0, 0].set_ylabel(
    'Identification accuracy (%)'
)

axes[1, 0].set_ylabel(
    'Identification accuracy (%)'
)

# ============================================================
# Section headings
# ============================================================

fig.text(
    0.5,
    0.865,
    '(a) Intermittent missing data',
    ha='center',
    fontsize=12,
    fontweight='bold'
)

fig.text(
    0.5,
    0.435,
    '(b) Non-technical losses',
    ha='center',
    fontsize=12,
    fontweight='bold'
)

# ============================================================
# Shared legend
# ============================================================

handles, labels = axes[0, 0].get_legend_handles_labels()

fig.legend(
    handles,
    labels,
    loc='upper center',
    bbox_to_anchor=(0.5, 0.98),
    ncol=3,
    frameon=False,
    columnspacing=2.5
)

# ============================================================
# Scenario clarification
# ============================================================

fig.text(
    0.5,
    0.025,
    'UR: 50% consumption underreporting for 10% of meters. '
    'Error bars represent standard deviations across 30 realizations.',
    ha='center',
    fontsize=9,
    color='#444444'
)

# ============================================================
# Layout
# ============================================================

fig.subplots_adjust(
    left=0.065,
    right=0.985,
    top=0.80,
    bottom=0.14,
    wspace=0.15,
    hspace=0.85
)

# ============================================================
# Save figure
# ============================================================

folder.mkdir(parents=True, exist_ok=True)

for ext in ('png', 'pdf'):

    dest = folder / f'Missing_NTL_accuracy_grouped.{ext}'

    fig.savefig(
        dest,
        dpi=600,
        bbox_inches='tight',
        facecolor='white'
    )

    print('Saved:', dest)

plt.show()
plt.close(fig)