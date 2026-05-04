"""
Bridge slide: covariance --> natural axes via PCA, then rotate the data
into that frame. Sets up MVA (which is exactly this for B-field components).
"""

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
OUT  = ROOT / "figs"
OUT.mkdir(parents=True, exist_ok=True)

np.random.seed(7)

n = 250
theta = np.deg2rad(35)
S = np.diag([2.6, 0.6])
R = np.array([[np.cos(theta), -np.sin(theta)],
              [np.sin(theta),  np.cos(theta)]])
data = np.random.randn(n, 2) @ S @ R.T

cov = np.cov(data.T)
w, v = np.linalg.eigh(cov)
order = np.argsort(w)[::-1]
w, v = w[order], v[:, order]
data_rot = data @ v

fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))

ax = axes[0]
ax.scatter(data[:, 0], data[:, 1], color="tab:blue", s=22, alpha=0.55,
           edgecolor="none")
ax.axhline(0, color="0.7", lw=0.7)
ax.axvline(0, color="0.7", lw=0.7)
for k, color, name in zip([0, 1], ["tab:red", "tab:purple"], ["PC1", "PC2"]):
    vec = v[:, k] * np.sqrt(w[k]) * 2.2
    ax.annotate("", xy=vec, xytext=(0, 0),
                arrowprops=dict(arrowstyle="->", color=color, lw=3))
    ax.text(vec[0] * 1.18, vec[1] * 1.18, name, color=color,
            fontsize=14, fontweight="bold", ha="center", va="center")
ax.set_xlim(-6, 6); ax.set_ylim(-6, 6)
ax.set_aspect("equal")
ax.set_xlabel("x  (measured)", fontsize=12)
ax.set_ylabel("y  (measured)", fontsize=12)
ax.set_title("(a) Data in measured frame\n"
             "axes are arbitrary -- cloud is tilted",
             fontsize=13, fontweight="bold")
ax.grid(True, alpha=0.3)
ax.text(0.04, 0.96,
        "Covariance matrix\n"
        + r"$\Sigma = \frac{1}{N}X^\top X$" + "\n\n"
        + "eigenvectors of $\\Sigma$\n= natural axes of cloud",
        transform=ax.transAxes, fontsize=10, va="top",
        bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.85))

ax = axes[1]
ax.scatter(data_rot[:, 0], data_rot[:, 1], color="tab:blue", s=22,
           alpha=0.55, edgecolor="none")
ax.axhline(0, color="0.7", lw=0.7)
ax.axvline(0, color="0.7", lw=0.7)
ax.annotate("", xy=(np.sqrt(w[0]) * 2.2, 0), xytext=(0, 0),
            arrowprops=dict(arrowstyle="->", color="tab:red", lw=3))
ax.text(np.sqrt(w[0]) * 2.4, 0.25, "PC1", color="tab:red",
        fontsize=14, fontweight="bold")
ax.annotate("", xy=(0, np.sqrt(w[1]) * 2.2), xytext=(0, 0),
            arrowprops=dict(arrowstyle="->", color="tab:purple", lw=3))
ax.text(0.25, np.sqrt(w[1]) * 2.4, "PC2", color="tab:purple",
        fontsize=14, fontweight="bold")
ax.set_xlim(-6, 6); ax.set_ylim(-6, 6)
ax.set_aspect("equal")
ax.set_xlabel("PC1  (max variance)", fontsize=12)
ax.set_ylabel("PC2  (min variance)", fontsize=12)
ax.set_title("(b) Same data, rotated into PC frame\n"
             "now axes align with the variance",
             fontsize=13, fontweight="bold")
ax.grid(True, alpha=0.3)
ax.text(0.04, 0.96,
        "$X_{\\mathrm{new}} = X \\cdot V$\n\n"
        + "where $V$ = eigenvectors\n(rotation matrix)",
        transform=ax.transAxes, fontsize=10, va="top",
        bbox=dict(boxstyle="round", facecolor="palegreen", alpha=0.85))

fig.text(0.495, 0.55, r"$\longrightarrow$", fontsize=30,
         ha="center", va="center")
fig.text(0.495, 0.45, "rotate by\n eigenvectors",
         fontsize=10, ha="center", va="center", style="italic")

fig.suptitle("PCA: use covariance to find natural axes, then rotate into them",
             fontsize=14, fontweight="bold", y=1.02)
plt.tight_layout()
plt.savefig(OUT / "slide_pca_bridge.png", dpi=150, bbox_inches="tight")
plt.close()

print("Saved:", OUT / "slide_pca_bridge.png")
