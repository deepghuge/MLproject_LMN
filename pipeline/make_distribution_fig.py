"""Cartoon distributions of angular error -- visual summary of summary table.

Run from repo root:
    python pipeline/make_distribution_fig.py
"""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
OUT  = ROOT / "figs"
OUT.mkdir(parents=True, exist_ok=True)

d  = np.load(ROOT / "results" / "phys_results.npz")
ds = np.load(ROOT / "data"    / "lmn_dataset.npz", allow_pickle=True)

err_mva  = d["err_mva"]
err_phys = d["err_phys"]
sel      = d["event_idx"]
regime   = ds["regime"][sel]

REGS = ["force_free", "hall", "harris_guide"]
LBLS = {"force_free": "Force-free\n(easy)",
        "hall":       "Hall\n(medium)",
        "harris_guide": "Harris + guide\n(hard)"}
COL_MVA  = "#7da7d8"
COL_PHYS = "#e08383"

fig, ax = plt.subplots(figsize=(11, 6))

x_centers = np.arange(len(REGS)) * 3.0
offset = 0.55
positions_mva  = x_centers - offset
positions_phys = x_centers + offset

data_mva  = [err_mva[regime == r]  for r in REGS]
data_phys = [err_phys[regime == r] for r in REGS]

bp1 = ax.violinplot(data_mva,  positions=positions_mva,  widths=0.9,
                    showmeans=False, showmedians=True, showextrema=False)
bp2 = ax.violinplot(data_phys, positions=positions_phys, widths=0.9,
                    showmeans=False, showmedians=True, showextrema=False)

for body in bp1["bodies"]:
    body.set_facecolor(COL_MVA);  body.set_edgecolor("black"); body.set_alpha(0.75)
for body in bp2["bodies"]:
    body.set_facecolor(COL_PHYS); body.set_edgecolor("black"); body.set_alpha(0.75)
bp1["cmedians"].set_color("black"); bp1["cmedians"].set_linewidth(2)
bp2["cmedians"].set_color("black"); bp2["cmedians"].set_linewidth(2)

for arr, pos in zip(data_mva, positions_mva):
    m = np.median(arr)
    ax.text(pos, m + 1.5, f"{m:.1f}", ha="center", fontsize=11,
            fontweight="bold", color="navy")
for arr, pos in zip(data_phys, positions_phys):
    m = np.median(arr)
    ax.text(pos, m + 1.5, f"{m:.1f}", ha="center", fontsize=11,
            fontweight="bold", color="darkred")

ax.set_xticks(x_centers)
ax.set_xticklabels([LBLS[r] for r in REGS], fontsize=12)
ax.set_ylabel(r"Angular error $\Delta\theta$  (degrees)", fontsize=12)
ax.set_title("Per-regime error distributions  --  MVA  vs  PINN",
             fontsize=14, fontweight="bold")
ax.set_ylim(-2, 75)
ax.grid(True, axis="y", alpha=0.3)

from matplotlib.patches import Patch
ax.legend(handles=[Patch(facecolor=COL_MVA, edgecolor="black", label="MVA"),
                   Patch(facecolor=COL_PHYS, edgecolor="black", label="PINN")],
          loc="upper left", fontsize=12)

def annot(x, y_top, y_bot, text, color):
    ax.annotate("", xy=(x, y_bot), xytext=(x, y_top),
                arrowprops=dict(arrowstyle="-|>", color=color, lw=2))
    ax.text(x + 0.2, (y_top + y_bot) / 2, text, color=color,
            fontsize=10, fontweight="bold", va="center")

annot(x_centers[0] + 1.2, 7.3, 2.9, "MVA wins\n(clean sheets)", "navy")
annot(x_centers[1] + 1.2, 13.4, 8.7, "PINN wins\n(noisy)", "darkred")
annot(x_centers[2] + 1.2, 16.4, 8.2, "PINN wins\n(guide field)", "darkred")

plt.tight_layout()
plt.savefig(OUT / "slide_distribution_summary.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved:", OUT / "slide_distribution_summary.png")
