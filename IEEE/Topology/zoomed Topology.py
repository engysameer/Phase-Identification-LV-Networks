"""Single-panel phase identification schematic for a real IEEE LV load.

The load name and bus are read from Loads.csv. Its true phase is intentionally
NOT shown: the phase connection is the unknown to be identified.
The conductors are conceptual, not reconstructed geographic line geometry.
"""
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

DATA_ROOT = Path(r"C:\Users\Engy\Documents\Engy\PhD\PhD\IEEE\European_LV_Test_Feeder_v2\European_LV_CSV")
SELECTED_LOAD = "LOAD1"
ORANGE = "#D55E00"
BLUE = "#0072B2"
RED = "#C62828"
GRAY = "#8C9299"


def read_load_bus():
    df = pd.read_csv(DATA_ROOT / "Loads.csv", sep=None, engine="python")
    df.columns = df.columns.astype(str).str.strip()
    cols = {c.lower(): c for c in df.columns}
    name_col = next((cols[k] for k in ("name", "load_name") if k in cols), None)
    bus_col = next((cols[k] for k in ("bus", "bus1", "bus_name") if k in cols), None)
    if not name_col or not bus_col:
        raise ValueError(f"Missing load name or bus column: {list(df.columns)}")
    selected = df[df[name_col].astype(str).str.strip().str.casefold() == SELECTED_LOAD.casefold()]
    if len(selected) != 1:
        raise ValueError(f"Expected exactly one {SELECTED_LOAD}; found {len(selected)}")
    return str(selected.iloc[0][bus_col]).strip().split(".")[0]


def draw(bus):
    fig, ax = plt.subplots(figsize=(9, 3.9))
    fig.patch.set_facecolor("white")
    ax.set_xlim(0, 10.3)
    ax.set_ylim(-0.55, 3.8)
    ax.set_aspect("equal")
    ax.axis("off")

    ys = {"A": 3.0, "B": 2.1, "C": 1.2}
    for phase, y in ys.items():
        ax.plot([2.7, 8.65], [y, y], color=ORANGE, lw=2.8,
                solid_capstyle="round")
        ax.text(8.85, y, f"Phase {phase}", va="center", fontsize=12)

    # A single BLUE circle, consistent with the load-bus markers in the topology.
    # A grey dotted guide indicates an unknown connection, not a known phase.
    x, load_y = 1.15, 2.1
    ax.scatter([x], [load_y], s=170, marker="o", color=BLUE,
               edgecolors="white", linewidths=0.8, zorder=5)
    # Three grey dotted candidate connections: A, B, or C (not physical wires).
    # They all start from LOAD1 and terminate at the left end of each phase.
    for phase, phase_y in ys.items():
        ax.plot([x + 0.18, 2.7], [load_y, phase_y],
                color=GRAY, lw=1.6, linestyle=(0, (2, 3)), zorder=2)
    ax.text(1.92, 2.23, "?", color=RED, ha="center", va="center",
            fontsize=21, fontweight="bold", zorder=6)
    ax.text(x, load_y - 0.42, f"{SELECTED_LOAD} (bus {bus})",
            ha="center", va="center", fontsize=11, color=BLUE, fontweight="bold")

    ax.set_title("", fontsize=13, pad=14)
    fig.text(0.5, 0.035, "",
             ha="center", fontsize=9, color="#666666")
    fig.tight_layout(rect=[0, 0.07, 1, 1], pad=0.5)

    output_dir = DATA_ROOT / "paper_figures"
    output_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        path = output_dir / f"ieee_{SELECTED_LOAD.lower()}_phase_identification_problem.{ext}"
        fig.savefig(path, dpi=400, bbox_inches="tight", facecolor="white")
        print("Saved:", path)
    plt.show()


if __name__ == "__main__":
    draw(read_load_bus())
