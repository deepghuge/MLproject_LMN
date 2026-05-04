"""Single simple illustration of what covariance means."""

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
OUT  = ROOT / "figs"
OUT.mkdir(parents=True, exist_ok=True)

np.random.seed(0)

fig, axes = plt.subplots(1, 3, figsize=(13, 4.5))

cases = [
    ("cov(x,y) > 0", "x and y move together",  1.0,  "tab:blue"),
    ("cov(x,y) = 0", "x and y unrelated",      0.0,  "tab:gray"),
    ("cov(x,y) < 0", "x up $\\Rightarrow$ y down", -1.0, "tab:red"),
]

for ax, (title, sub, slope, color) in zip(axes, cases):
    n = 120
    x = np.random.randn(n)
    y = slope * x + np.random.randn(n) * 0.7
    ax.scatter(x, y, c=color, s=22, alpha=0.6, edgecolor="none")
    if slope != 0:
        xs = np.array([-3, 3])
        ax.plot(xs, slope * xs, color="k", lw=1.5, ls="--")
    ax.axhline(0, color="0.8", lw=0.5)
    ax.axvline(0, color="0.8", lw=0.5)
    ax.set_xlim(-3, 3); ax.set_ylim(-3, 3)
    ax.set_aspect("equal")
    ax.set_xlabel("x", fontsize=13)
    ax.set_ylabel("y", fontsize=13)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.text(0.5, -0.22, sub, transform=ax.transAxes,
            fontsize=11, ha="center", style="italic")
    ax.set_xticks([]); ax.set_yticks([])

fig.suptitle("Covariance = how two variables vary together",
             fontsize=15, fontweight="bold", y=1.02)
plt.tight_layout()
plt.savefig(OUT / "slide_covariance.png", dpi=150, bbox_inches="tight")
plt.close()

print("Saved:", OUT / "slide_covariance.png")
