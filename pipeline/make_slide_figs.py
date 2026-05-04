"""

from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
OUT  = str(ROOT / "figs")
(ROOT / "figs").mkdir(parents=True, exist_ok=True)

Two presentation-ready illustrations:
  (1) slide_mva_concept.png  -- what MVA is and why it works
  (2) slide_mva_fails.png    -- why MVA fails and need for physics constraint
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse

# (OUT defined via pathlib below)
np.random.seed(42)

# =========================================================================
# FIGURE 1: WHAT IS MVA
# =========================================================================
fig = plt.figure(figsize=(16, 5))

# --- (a) Cartoon: spacecraft + current sheet
ax1 = fig.add_subplot(1, 3, 1)
ax1.fill_between([-3.5, 3.5], -0.3, 0.3, color="gold", alpha=0.4, zorder=0)
for x in np.linspace(-2.5, 2.5, 6):
    ax1.annotate("", xy=(x + 0.7, 1.4), xytext=(x, 1.4),
                 arrowprops=dict(arrowstyle="->", color="tab:blue", lw=2.5))
    ax1.annotate("", xy=(x - 0.7, -1.4), xytext=(x, -1.4),
                 arrowprops=dict(arrowstyle="->", color="tab:red", lw=2.5))
ax1.text(3.6, 1.4, r"$\vec{B}_+$", fontsize=15, color="tab:blue",
         va="center", fontweight="bold")
ax1.text(-3.6, -1.4, r"$\vec{B}_-$", fontsize=15, color="tab:red",
         va="center", ha="right", fontweight="bold")
ax1.text(0, -1.95, "current sheet", ha="center", fontsize=12,
         style="italic", color="goldenrod")
ax1.plot([0.4, 0.4], [-2.4, 2.4], "k--", lw=1.5)
ax1.plot([0.4], [0], "ko", markersize=14, zorder=5)
ax1.text(0.7, 2.2, "spacecraft\ntrajectory", fontsize=11)
ax1.annotate("", xy=(2.5, 0), xytext=(0.4, 0),
             arrowprops=dict(arrowstyle="->", color="darkgreen", lw=3.5))
ax1.text(1.5, 0.45, r"$\hat{n}$", fontsize=18, color="darkgreen",
         fontweight="bold")
ax1.set_xlim(-4.2, 4.2); ax1.set_ylim(-2.7, 2.7)
ax1.set_aspect("equal"); ax1.axis("off")
ax1.set_title("(a) Spacecraft crosses a current sheet",
              fontsize=13, fontweight="bold")

# --- (b) B time series in LMN
ax2 = fig.add_subplot(1, 3, 2)
t = np.linspace(-1, 1, 250)
BL = 30 * np.tanh(3 * t) + np.random.randn(250) * 1.2
BM = 18 * np.tanh(3 * t) / np.cosh(3 * t) + np.random.randn(250) * 1.0
BN = np.random.randn(250) * 0.8
ax2.plot(t, BL, color="tab:blue",   label=r"$B_L$  (max var)",         lw=2)
ax2.plot(t, BM, color="tab:orange", label=r"$B_M$  (intermediate)",     lw=2)
ax2.plot(t, BN, color="tab:green",  label=r"$B_N \approx 0$  (min var)",lw=2)
ax2.axhline(0, color="k", lw=0.5)
ax2.set_xlabel("time", fontsize=12)
ax2.set_ylabel(r"$B$ [nT]", fontsize=12)
ax2.legend(fontsize=11, frameon=False, loc="lower right")
ax2.set_title("(b) Field components in LMN frame",
              fontsize=13, fontweight="bold")
ax2.grid(True, alpha=0.3)

# --- (c) Hodogram with eigenvectors
ax3 = fig.add_subplot(1, 3, 3)
ax3.scatter(BL, BM, c=t, cmap="viridis", s=20, alpha=0.75)
data = np.vstack([BL, BM]).T
cov = np.cov(data.T)
w, v = np.linalg.eigh(cov); idx = np.argsort(w)[::-1]
w, v = w[idx], v[:, idx]
center = data.mean(axis=0)
angle = np.degrees(np.arctan2(v[1, 0], v[0, 0]))
ell = Ellipse(center, 3 * np.sqrt(w[0]), 3 * np.sqrt(w[1]),
              angle=angle, fill=False, edgecolor="k", lw=2, ls="--")
ax3.add_patch(ell)
for k, color, name in zip([0, 1], ["tab:red", "tab:purple"],
                          [r"$\hat{L}$", r"$\hat{M}$"]):
    vec = v[:, k] * np.sqrt(w[k]) * 1.5
    ax3.annotate("", xy=center + vec, xytext=center,
                 arrowprops=dict(arrowstyle="->", color=color, lw=3))
    ax3.text(center[0] + vec[0] * 1.18, center[1] + vec[1] * 1.18, name,
             color=color, fontsize=15, fontweight="bold",
             ha="center", va="center")
ax3.set_xlabel(r"$B_L$ [nT]", fontsize=12)
ax3.set_ylabel(r"$B_M$ [nT]", fontsize=12)
ax3.set_title("(c) Hodogram: variance ellipsoid",
              fontsize=13, fontweight="bold")
ax3.grid(True, alpha=0.3)
ax3.text(0.04, 0.95,
         "MVA = eigenvectors\nof covariance matrix\n\n"
         + r"$\hat{N}$" + " = min-eigenvalue\ndirection (out of page)",
         transform=ax3.transAxes, fontsize=11, va="top",
         bbox=dict(boxstyle="round", facecolor="palegreen", alpha=0.85))

plt.tight_layout()
plt.savefig(f"{OUT}/slide_mva_concept.png", dpi=150, bbox_inches="tight")
plt.close()


# =========================================================================
# FIGURE 2: WHY MVA FAILS
# =========================================================================
fig, axes = plt.subplots(1, 3, figsize=(16, 5))

# --- (a) Good case: high anisotropy
ax = axes[0]
np.random.seed(0)
lam_max, lam_min = 35.0, 1.2
data_good = np.random.randn(250, 2) @ np.diag([np.sqrt(lam_max), np.sqrt(lam_min)])
ax.scatter(data_good[:, 0], data_good[:, 1], color="tab:gray", s=15, alpha=0.6)
ax.add_patch(Ellipse((0, 0), 3 * np.sqrt(lam_max), 3 * np.sqrt(lam_min),
                     fill=False, edgecolor="k", lw=2, ls="--"))
ax.annotate("", xy=(np.sqrt(lam_max) * 1.4, 0), xytext=(0, 0),
            arrowprops=dict(arrowstyle="->", color="tab:red", lw=3))
ax.text(np.sqrt(lam_max) * 1.55, 0.3, r"$\hat{L}$", color="tab:red",
        fontsize=15, fontweight="bold")
ax.annotate("", xy=(0, np.sqrt(lam_min) * 2.2), xytext=(0, 0),
            arrowprops=dict(arrowstyle="->", color="darkgreen", lw=3))
ax.text(0.3, np.sqrt(lam_min) * 2.6, r"$\hat{N}$", color="darkgreen",
        fontsize=15, fontweight="bold")
ax.text(0.04, 0.95,
        f"$\\lambda_{{\\max}}/\\lambda_{{\\min}} = {lam_max/lam_min:.0f}$\n"
        "(strong contrast)\n\n"
        + r"$\hat{N}$ uniquely defined" + "\n$\\Rightarrow$ MVA reliable",
        transform=ax.transAxes, fontsize=11, va="top",
        bbox=dict(boxstyle="round", facecolor="lightgreen", alpha=0.85))
ax.set_xlim(-15, 15); ax.set_ylim(-15, 15)
ax.set_aspect("equal")
ax.set_title("(a) MVA works: anisotropic variance",
             fontsize=13, fontweight="bold")
ax.set_xlabel(r"$L$ direction", fontsize=11)
ax.set_ylabel(r"$N$ direction", fontsize=11)
ax.grid(True, alpha=0.3)

# --- (b) Bad case: near-degenerate
ax = axes[1]
np.random.seed(0)
lam_max, lam_min = 9.0, 7.0
data_bad = np.random.randn(250, 2) @ np.diag([np.sqrt(lam_max), np.sqrt(lam_min)])
ax.scatter(data_bad[:, 0], data_bad[:, 1], color="tab:gray", s=15, alpha=0.6)
ax.add_patch(Ellipse((0, 0), 3 * np.sqrt(lam_max), 3 * np.sqrt(lam_min),
                     fill=False, edgecolor="k", lw=2, ls="--"))
for theta in np.linspace(0.1, np.pi - 0.1, 5):
    vx, vy = np.cos(theta) * np.sqrt(lam_max) * 1.4, np.sin(theta) * np.sqrt(lam_max) * 1.4
    ax.plot([0, vx], [0, vy], color="red", alpha=0.35, lw=2)
ax.text(0, np.sqrt(lam_max) * 1.55, r"$\hat{N} = $ ?",
        color="red", fontsize=15, fontweight="bold", ha="center")
ax.text(0.04, 0.95,
        f"$\\lambda_{{\\max}}/\\lambda_{{\\min}} = {lam_max/lam_min:.1f}$\n"
        "(near-degenerate)\n\n"
        + r"$\hat{N}$ can rotate freely" + "\n$\\Rightarrow$ MVA unreliable",
        transform=ax.transAxes, fontsize=11, va="top",
        bbox=dict(boxstyle="round", facecolor="mistyrose", alpha=0.85))
ax.set_xlim(-15, 15); ax.set_ylim(-15, 15)
ax.set_aspect("equal")
ax.set_title("(b) MVA fails: isotropic variance",
             fontsize=13, fontweight="bold")
ax.set_xlabel("direction A", fontsize=11)
ax.set_ylabel("direction B", fontsize=11)
ax.grid(True, alpha=0.3)

# --- (c) Empirical fix
ax = axes[2]
regimes = ["Hall", "Force-free", "Harris\n+guide"]
mva_med  = [13.37, 2.94, 16.40]
phys_med = [ 8.71, 7.25,  8.18]
x = np.arange(3)
ax.bar(x - 0.2, mva_med,  0.4, color="tab:gray", label="MVA",
       edgecolor="k", lw=1)
ax.bar(x + 0.2, phys_med, 0.4, color="tab:red",
       label="Physics-fit (ours)", edgecolor="k", lw=1)
for v, xp in zip(mva_med,  x - 0.2):
    ax.text(xp, v + 0.4, f"{v:.1f}", ha="center", fontsize=10)
for v, xp in zip(phys_med, x + 0.2):
    ax.text(xp, v + 0.4, f"{v:.1f}", ha="center", fontsize=10)
ax.set_xticks(x); ax.set_xticklabels(regimes, fontsize=11)
ax.set_ylabel("median angular error [deg]", fontsize=12)
ax.set_title("(c) Adding " + r"$\vec{J}\perp\hat{n}$" + " closes the gap",
             fontsize=13, fontweight="bold")
ax.legend(fontsize=11, frameon=False, loc="upper left")
ax.grid(True, alpha=0.3, axis="y")
ax.set_ylim(0, 22)
ax.annotate("MVA fails:\nguide field\nbreaks variance\ncontrast",
            xy=(2.2, 16.4), xytext=(1.45, 19),
            arrowprops=dict(arrowstyle="->", color="darkred"),
            fontsize=10, color="darkred", ha="center")

plt.tight_layout()
plt.savefig(f"{OUT}/slide_mva_fails.png", dpi=150, bbox_inches="tight")
plt.close()

print(f"Saved: {OUT}/slide_mva_concept.png")
print(f"Saved: {OUT}/slide_mva_fails.png")
