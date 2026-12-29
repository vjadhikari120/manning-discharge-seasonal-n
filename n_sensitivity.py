"""Sensitivity of discharge to Manning's n.

For every date, Q = K / n with K = A * R^(2/3) * sqrt(S). Plots Q against n for three
representative dates per season and Q_sim / Q_gauge against n for all measured dates.

Inputs  (DATA_DIR): master_profile.csv, final_wse_slope_table.csv
Outputs (OUT_DIR) : sens_inputs.csv, sens_Q_vs_n.png, sens_ratio_vs_n.png
"""

import os

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from hydraulics import compute_apr

DATA_DIR = os.environ.get("THESIS_DATA_DIR", "data")
OUT_DIR = os.environ.get("THESIS_OUTPUT_DIR", "outputs")
os.makedirs(OUT_DIR, exist_ok=True)

pr = pd.read_csv(os.path.join(DATA_DIR, "master_profile.csv")).sort_values("chainage")
x = pr.chainage.values
z = pr.elevation.values
d = pd.read_csv(os.path.join(DATA_DIR, "final_wse_slope_table.csv"))
rows = []
for _, r in d.iterrows():
    a = compute_apr(x, z, r.wse_dem_datum_m, walls=True)
    k = a["A"] * a["R"] ** (2 / 3) * np.sqrt(r.slope_final_m_per_m)
    rows.append(
        dict(
            date=r.date,
            season=r.season,
            q=r.q_gauge_m3s,
            src=r.q_source,
            k=k,
            A=a["A"],
            R=a["R"],
            S=r.slope_final_m_per_m,
        )
    )
D = pd.DataFrame(rows)
M = D[D.src == "measured"].copy()
M["n_day"] = M.k / M.q
print(M.groupby("season").n_day.agg(["count", "median", "mean"]))
D.to_csv(os.path.join(OUT_DIR, "sens_inputs.csv"), index=False)
BG = "#FFFFFF"
INK = "#14232B"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "figure.facecolor": BG,
        "axes.facecolor": BG,
        "axes.edgecolor": "#444",
    }
)
SEAS = [
    ("monsoon", "Monsoon", 0.026, (0.023, 0.028)),
    ("post", "Post-monsoon", 0.023, (0.019, 0.029)),
    ("dry", "Dry season", 0.032, (0.023, 0.049)),
]
cols = ["#440154", "#31688e", "#35b779", "#fde725"]
n = np.linspace(0.015, 0.06, 200)
# ---- Fig 1: reference style, Q vs n, 3 representative dates per season
fig, axs = plt.subplots(1, 3, figsize=(17, 5.2), sharex=True)
for ax, (s, lab, nc, ci) in zip(axs, SEAS):
    g = M[M.season == s].sort_values("q")
    idx = [0, len(g) // 2, len(g) - 1]
    cs = ["#31688e", "#35b779", "#d98e04"]
    ax.axvspan(*ci, color="#DDE6F0", alpha=0.7, label=f"90% CI of seasonal n")
    for i, c, t in zip(idx, cs, ["lowest", "median", "highest"]):
        r = g.iloc[i]
        ax.plot(n, r.k / n, color=c, lw=2.4, label=f"{r.date}  ({t} Q)")
        ax.axhline(r.q, color=c, ls="--", lw=1.6)
        ax.plot(r.n_day, r.q, "o", color=c, ms=7, mec="k")
    ax.axvline(nc, color="k", lw=1.4)
    ax.text(
        nc,
        ax.get_ylim()[1] if False else 1,
        "",
    )
    ax.set_yscale("log")
    ax.set_title(f"{lab}  (n = {nc}, {len(g)} measured dates)", fontweight="bold")
    ax.set_xlabel("Manning's n")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=9, loc="upper right")
axs[0].set_ylabel("Discharge Q (m³/s)")
fig.suptitle(
    "Sensitivity of discharge to Manning's n  (solid = model, dashed = gauge Q of the same date, dot = n that matches the gauge, black line = seasonal n)",
    fontweight="bold",
    fontsize=12.5,
)
fig.tight_layout(rect=[0, 0, 1, 0.93])
fig.savefig(os.path.join(OUT_DIR, "sens_Q_vs_n.png"), dpi=200)
# ---- Fig 2: Q_sim/Q_gauge vs n, all measured dates
fig, axs = plt.subplots(1, 3, figsize=(17, 5.0), sharex=True, sharey=True)
for ax, (s, lab, nc, ci) in zip(axs, SEAS):
    g = M[M.season == s]
    for _, r in g.iterrows():
        ax.plot(n, r.k / n / r.q, color="#6b7f94", lw=1, alpha=0.55)
    ax.plot(
        n,
        np.median([r.k / n / r.q for _, r in g.iterrows()], axis=0),
        color="#1F62B8",
        lw=3,
        label="median of dates",
    )
    ax.axhspan(0.8, 1.2, color="#e9f3ec")
    ax.axhline(1, color="#B8420F", ls="--", lw=2, label="Q model = gauge")
    ax.axvspan(*ci, color="#DDE6F0", alpha=0.6)
    ax.axvline(nc, color="k", lw=1.4, label=f"seasonal n = {nc}")
    ax.set_yscale("log")
    ax.set_ylim(0.25, 8)
    ax.set_title(f"{lab}  ({len(g)} dates)", fontweight="bold")
    ax.set_xlabel("Manning's n")
    ax.grid(alpha=0.25)
    ax.set_yticks([0.3, 0.5, 0.8, 1, 2, 4, 8])
    ax.set_yticklabels(["0.3", "0.5", "0.8", "1", "2", "4", "8"])
    ax.legend(fontsize=9, loc="upper right")
axs[0].set_ylabel("Q model / Q gauge")
fig.suptitle(
    "How far off is discharge if n is wrong?  Each grey line is one measured-Q date; green band = within ±20% of the gauge",
    fontweight="bold",
    fontsize=12.5,
)
fig.tight_layout(rect=[0, 0, 1, 0.93])
fig.savefig(os.path.join(OUT_DIR, "sens_ratio_vs_n.png"), dpi=200)
