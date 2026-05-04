"""
Slide cartoon: magnetic reconnection at a current sheet, showing
   - field reversal across the sheet
   - X-point and outflow jets
   - LMN frame aligned with the sheet
   - GSE frame (arbitrary spacecraft frame)
   - spacecraft trajectory through the sheet
The MVA problem in one picture: find the rotation GSE -> LMN.
"""

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

ROOT = Path(__file__).resolve().parent.parent
OUT  = ROOT / "figs"
OUT.mkdir(parents=True, exist_ok=True)

fig, ax = plt.subplots(1, 1, figsize=(13, 7))

ax.fill_between([-7.5, 7.5], -0.35, 0.35, color="gold", alpha=0.35, zorder=0)
ax.text(-9.4, 0, "current\nsheet", fontsize=11, color="goldenrod",
        fontweight="bold", va="center", ha="center")

for y in [1.4, 2.4, 3.4]:
    ax.annotate("", xy=(7, y), xytext=(-7, y),
                arrowprops=dict(arrowstyle="->", color="tab:blue", lw=2.2))
ax.text(-7.3, 2.4, r"$\vec{B}_+$", fontsize=16, color="tab:blue",
        fontweight="bold", ha="right", va="center")

for y in [-1.4, -2.4, -3.4]:
    ax.annotate("", xy=(-7, y), xytext=(7, y),
                arrowprops=dict(arrowstyle="->", color="tab:red", lw=2.2))
ax.text(-7.3, -2.4, r"$\vec{B}_-$", fontsize=16, color="tab:red",
        fontweight="bold", ha="right", va="center")

ax.plot([-1.6, 1.6], [ 1.6, -1.6], color="0.4", lw=1.6, ls="-", alpha=0.8)
ax.plot([-1.6, 1.6], [-1.6,  1.6], color="0.4", lw=1.6, ls="-", alpha=0.8)
ax.plot(0, 0, "ko", markersize=9, zorder=5)
ax.text(0.0, -0.8, "X-point", fontsize=10, ha="center", style="italic")

for sign in [1, -1]:
    ax.annotate("", xy=(sign * 6.5, 0), xytext=(sign * 2.0, 0),
                arrowprops=dict(arrowstyle="-|>", color="darkorange",
                                lw=5, mutation_scale=22))
ax.text( 4.3, 0.55, "outflow", color="darkorange", fontsize=12,
        ha="center", style="italic", fontweight="bold")
ax.text(-4.3, 0.55, "outflow", color="darkorange", fontsize=12,
        ha="center", style="italic", fontweight="bold")

ax.plot([2.7, 2.7], [-4.3, 4.3], "k--", lw=1.3, alpha=0.55)
ax.plot([2.7], [0.7], "ko", markersize=13, zorder=6)
ax.text(2.95, 4.0, "spacecraft\ntrajectory", fontsize=10)

lx, ly = 8.6, -3.2
ax.annotate("", xy=(lx + 1.4, ly), xytext=(lx, ly),
            arrowprops=dict(arrowstyle="->", color="tab:blue", lw=3))
ax.text(lx + 1.55, ly, r"$\hat{L}$", fontsize=15, color="tab:blue",
        fontweight="bold", va="center")
ax.annotate("", xy=(lx, ly + 1.4), xytext=(lx, ly),
            arrowprops=dict(arrowstyle="->", color="darkgreen", lw=3))
ax.text(lx, ly + 1.6, r"$\hat{N}$", fontsize=15, color="darkgreen",
        fontweight="bold", ha="center")
ax.add_patch(Circle((lx, ly), 0.16, color="tab:purple", zorder=4))
ax.plot(lx, ly, "wo", markersize=4, zorder=5)
ax.text(lx + 0.30, ly - 0.45, r"$\hat{M}$ (out)", fontsize=12,
        color="tab:purple", fontweight="bold")
ax.text(lx - 0.2, ly - 1.0, "LMN frame\n(aligned with sheet)",
        fontsize=10, style="italic", color="dimgray", ha="center")

gx, gy = -8.2, -3.2
ang  = np.deg2rad(28)
ca, sa = np.cos(ang), np.sin(ang)
v = np.array([1.4 * ca, 1.4 * sa])
ax.annotate("", xy=(gx + v[0], gy + v[1]), xytext=(gx, gy),
            arrowprops=dict(arrowstyle="->", color="black", lw=2.5))
ax.text(gx + v[0] * 1.18, gy + v[1] * 1.18 + 0.05,
        r"$x_{\rm GSE}$", fontsize=12)
v = np.array([-1.4 * sa, 1.4 * ca])
ax.annotate("", xy=(gx + v[0], gy + v[1]), xytext=(gx, gy),
            arrowprops=dict(arrowstyle="->", color="black", lw=2.5))
ax.text(gx + v[0] * 1.18 - 0.45, gy + v[1] * 1.18,
        r"$y_{\rm GSE}$", fontsize=12)
ax.add_patch(Circle((gx, gy), 0.14, color="black", zorder=4))
ax.plot(gx, gy, "wo", markersize=3, zorder=5)
ax.text(gx + 0.35, gy - 0.45, r"$z_{\rm GSE}$ (out)", fontsize=11)
ax.text(gx + 0.4, gy - 1.0, "GSE frame\n(spacecraft / arbitrary)",
        fontsize=10, style="italic", color="dimgray", ha="center")

ax.annotate("", xy=(7.6, -3.2), xytext=(-6.5, -3.2),
            arrowprops=dict(arrowstyle="->", color="purple",
                            lw=2.5, ls="--"))
ax.text(0.5, -3.0, r"rotation matrix $R_{\rm GSE\to LMN}$"
        + "\n(this is what MVA estimates)",
        fontsize=12, ha="center", color="purple", fontweight="bold")

ax.set_xlim(-11, 11)
ax.set_ylim(-4.7, 4.7)
ax.set_aspect("equal")
ax.axis("off")

fig.suptitle("Magnetic reconnection at a current sheet  --  the MVA problem",
             fontsize=15, fontweight="bold", y=0.98)
plt.tight_layout()
plt.savefig(OUT / "slide_reconnection_lmn.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved:", OUT / "slide_reconnection_lmn.png")
