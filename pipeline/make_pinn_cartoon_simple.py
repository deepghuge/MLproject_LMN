"""
Clean vertical block diagram for inverse-PINN.
Strict spacing, orthogonal arrows, no overlap.
"""

from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = Path(__file__).resolve().parent.parent
OUT  = ROOT / "figs"
OUT.mkdir(parents=True, exist_ok=True)

fig, ax = plt.subplots(figsize=(11, 9))
ax.set_xlim(0, 11)
ax.set_ylim(0, 10.2)
ax.set_aspect("equal")
ax.axis("off")

C_IN   = "#a8d5a4"
C_NET  = "#cfd8ef"
C_OUT  = "#f4b9b9"
C_LOSS = "#fadbd8"
C_OPT  = "#d5e8d4"
C_NHAT = "#fce5a8"
C_DATA = "#eeeeee"
EDGE   = "#222"


def block(x, y, w, h, text, fc, fs=13, fw="bold"):
    ax.add_patch(FancyBboxPatch((x, y), w, h,
                 boxstyle="round,pad=0.08,rounding_size=0.16",
                 facecolor=fc, edgecolor=EDGE, lw=1.6, zorder=2))
    ax.text(x + w/2, y + h/2, text, ha="center", va="center",
            fontsize=fs, fontweight=fw, zorder=3)


def arrow(x1, y1, x2, y2, color=EDGE, lw=2.2, ls="-"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2),
                 arrowstyle="-|>", mutation_scale=22,
                 color=color, lw=lw, ls=ls, zorder=4))


ax.text(5.5, 9.7, "Inverse PINN  -  per-event sheet-normal estimation",
        ha="center", fontsize=15, fontweight="bold")

CX = 5.5
WIDE_W   = 5.0
NARROW_W = 1.6
H = 0.85

block(CX - NARROW_W/2, 8.4, NARROW_W, H, r"$t$", C_IN, fs=18)
ax.text(CX + NARROW_W/2 + 0.2, 8.825, "input: time",
        fontsize=10, style="italic", color="dimgray", va="center")

block(CX - WIDE_W/2, 7.0, WIDE_W, H,
      "Neural network  $B_\\theta$\n(3 layers . hidden 32 . tanh)",
      C_NET, fs=11)

block(CX - WIDE_W/2, 5.55, WIDE_W, H,
      r"smooth field $B_\theta(t)$  +  derivatives  $\dot B_\theta,\ \ddot B_\theta$",
      C_OUT, fs=11)

LOSS_Y = 3.6
LOSS_H = 1.2
block(0.4, LOSS_Y + 0.15, 2.1, LOSS_H - 0.3,
      r"$B_{\rm obs},\ J_{\rm obs}$" + "\n" + "(measured)",
      C_DATA, fs=11)
block(CX - WIDE_W/2, LOSS_Y, WIDE_W, LOSS_H,
      "TOTAL  LOSS\n"
      r"$\mathcal{L}_{\rm data} + \lambda\,\mathcal{L}_{\rm phys}"
      r" + \eta\,\mathcal{L}_{\rm smooth}$",
      C_LOSS, fs=12)
block(8.5, LOSS_Y + 0.15, 2.1, LOSS_H - 0.3,
      r"$\hat n$" + "\n" + "(trainable)", C_NHAT, fs=13)

block(CX - WIDE_W/2, 1.6, WIDE_W, H,
      "Adam  ->  updates  $\\theta$  AND  $\\hat n$  jointly",
      C_OPT, fs=13)

arrow(CX, 8.4,  CX, 7.85)
arrow(CX, 7.0,  CX, 6.4)
arrow(CX, 5.55, CX, 4.8)
arrow(CX, LOSS_Y, CX, 2.45)

arrow(2.5, LOSS_Y + LOSS_H/2, CX - WIDE_W/2, LOSS_Y + LOSS_H/2,
      color="dimgray")
arrow(8.5, LOSS_Y + LOSS_H/2, CX + WIDE_W/2, LOSS_Y + LOSS_H/2,
      color="#a47c0e")

ax.text(5.5, 0.85, "(no visual backprop loop drawn -- Adam closes the loop)",
        ha="center", fontsize=10, style="italic", color="purple")

plt.savefig(OUT / "slide_pinn_simple.png", dpi=170, bbox_inches="tight")
plt.close()
print("Saved:", OUT / "slide_pinn_simple.png")
