"""

from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
OUT  = str(ROOT / "figs")
(ROOT / "figs").mkdir(parents=True, exist_ok=True)

Slide cartoon: inverse-PINN architecture for current-sheet normal estimation.
Shows MLP smoother B_theta(t), trainable normal n_hat,
three losses (data + Ampere physics + smoothness),
and the backprop loop that updates both the network and n_hat.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

# (OUT defined via pathlib below)

fig, ax = plt.subplots(1, 1, figsize=(15, 8))
ax.set_xlim(0, 15)
ax.set_ylim(0, 8.5)
ax.axis("off")

# ---------- color scheme ----------
C_OBS   = "#cfe2f3"   # observations
C_TRAIN = "#b6d7a8"   # trainable
C_COMP  = "#dddddd"   # computed
C_LOSS  = "#f4cccc"   # loss
C_TOTAL = "#e6b8af"

def box(x, y, w, h, text, fc, fs=11, fw="bold"):
    p = FancyBboxPatch((x, y), w, h,
                       boxstyle="round,pad=0.05,rounding_size=0.18",
                       facecolor=fc, edgecolor="black", lw=1.4)
    ax.add_patch(p)
    ax.text(x + w/2, y + h/2, text, ha="center", va="center",
            fontsize=fs, fontweight=fw)

def arrow(x1, y1, x2, y2, color="black", lw=1.6, ls="-", text=None,
          tx=None, ty=None, ts=10):
    a = FancyArrowPatch((x1, y1), (x2, y2),
                        arrowstyle="-|>", mutation_scale=18,
                        color=color, lw=lw, ls=ls)
    ax.add_patch(a)
    if text:
        ax.text(tx if tx is not None else (x1+x2)/2,
                ty if ty is not None else (y1+y2)/2 + 0.25,
                text, ha="center", fontsize=ts, style="italic")

# =====================================================
# COLUMN 1: INPUTS
# =====================================================
box(0.2, 6.2, 1.7, 0.7, r"$t$  (time)",                 C_OBS, fs=12)
box(0.2, 4.6, 1.7, 0.7, r"$\vec{B}_{\rm obs}(t)$",      C_OBS, fs=12)
box(0.2, 2.6, 1.7, 0.7, r"$\vec{J}_{\rm obs}(t)$",      C_OBS, fs=12)
ax.text(1.05, 7.2, "spacecraft\nmeasurements", ha="center",
        fontsize=10, style="italic", color="dimgray")

# =====================================================
# COLUMN 2: NETWORK + TRAINABLE NORMAL
# =====================================================
box(2.6, 5.7, 2.6, 1.6, "MLP  $B_\\theta(t)$\n"
                       "3 layers · h=32\ntanh activations",
    C_TRAIN, fs=11)
ax.text(3.9, 7.55, "trainable network", ha="center",
        fontsize=10, style="italic", color="darkgreen")

box(2.6, 2.5, 2.6, 1.0, r"$\hat{n} = \vec{u}/\|\vec{u}\|$" + "\n"
                       r"trainable $\vec{u}\in\mathbb{R}^3$",
    C_TRAIN, fs=11)
ax.text(3.9, 3.7, "trainable normal", ha="center",
        fontsize=10, style="italic", color="darkgreen")

# t -> MLP
arrow(1.9, 6.55, 2.6, 6.55)

# =====================================================
# COLUMN 3: COMPUTED QUANTITIES (autograd outputs)
# =====================================================
box(6.0, 6.4, 2.2, 0.7, r"$\vec{B}_\theta(t)$",            C_COMP, fs=12)
box(6.0, 5.1, 2.2, 0.7, r"$\dot{\vec{B}}_\theta(t)$",      C_COMP, fs=12)
box(6.0, 3.8, 2.2, 0.7, r"$\ddot{\vec{B}}_\theta(t)$",     C_COMP, fs=12)

# MLP -> B
arrow(5.2, 6.5, 6.0, 6.75)
# B -> Bdot via autograd
arrow(7.1, 6.4, 7.1, 5.8, text=r"$\partial/\partial t$  (autograd)",
      tx=8.4, ty=6.05, ts=9)
# Bdot -> Bddot via autograd
arrow(7.1, 5.1, 7.1, 4.5, text=r"$\partial/\partial t$  (autograd)",
      tx=8.4, ty=4.75, ts=9)

# n cross Bdot composite node (between cols)
box(6.0, 2.5, 2.2, 1.0, r"$\hat{n}\times\dot{\vec{B}}_\theta$", C_COMP, fs=12)
arrow(5.2, 3.0, 6.0, 3.0)         # n -> cross
arrow(7.1, 5.1, 7.1, 3.5, color="0.4", lw=1.2, ls="--")  # Bdot down to cross
ax.text(7.4, 4.3, r"$\dot{\vec{B}}_\theta$", fontsize=9, color="0.3")

# =====================================================
# COLUMN 4: LOSSES
# =====================================================
box(9.2, 6.4, 3.2, 0.7,
    r"$\mathcal{L}_{\rm data} = \langle\|B_\theta - B_{\rm obs}\|^2\rangle$",
    C_LOSS, fs=10)
box(9.2, 5.1, 3.2, 0.7,
    r"$\mathcal{L}_{\rm smooth} = \langle\|\ddot B_\theta\|^2\rangle$",
    C_LOSS, fs=10)
box(9.2, 2.5, 3.2, 1.0,
    r"$\mathcal{L}_{\rm phys}$=$\langle 1-|\hat J_{\rm obs}\!\cdot\!\widehat{\hat n\times\dot B}|\rangle$",
    C_LOSS, fs=10)

# arrows into losses
arrow(8.2, 6.75, 9.2, 6.75)                # B -> L_data
arrow(2.0, 4.95, 9.2, 6.6, color="0.4", lw=1.0, ls="--")   # B_obs -> L_data
arrow(8.2, 4.15, 9.2, 5.4, color="0.4", lw=1.0, ls="--")   # Bddot -> L_smooth
arrow(8.2, 3.0, 9.2, 3.0)                  # n x Bdot -> L_phys
arrow(2.0, 2.95, 9.2, 2.85, color="0.4", lw=1.0, ls="--")  # J_obs -> L_phys

# =====================================================
# TOTAL LOSS + BACKPROP
# =====================================================
box(9.2, 0.7, 5.4, 1.0,
    r"$\mathcal{L} = \mathcal{L}_{\rm data} + \lambda\,\mathcal{L}_{\rm phys}"
    r" + \eta\,\mathcal{L}_{\rm smooth}$",
    C_TOTAL, fs=12)
arrow(10.5, 6.4, 10.5, 1.7, color="firebrick", lw=1.6)
arrow(10.5, 5.1, 10.5, 1.7, color="firebrick", lw=1.6)
arrow(10.5, 2.5, 10.5, 1.7, color="firebrick", lw=1.6)
ax.text(10.85, 4.2, "sum", color="firebrick", fontsize=10, style="italic")

# Backprop arrow (loop back to trainables)
back = FancyArrowPatch((9.2, 1.2), (3.9, 0.4),
                       arrowstyle="-|>", mutation_scale=20,
                       connectionstyle="arc3,rad=0.25",
                       color="purple", lw=2)
ax.add_patch(back)
ax.text(6.8, 0.05, "Adam backprop  (updates MLP weights $\\theta$  and  $\\vec{u}$)",
        ha="center", fontsize=11, color="purple", style="italic", fontweight="bold")

# arrows from backprop loop pointing up into the trainables
arrow(3.9, 0.4, 3.9, 2.5, color="purple", lw=1.4, ls=":")
arrow(3.9, 0.4, 3.9, 5.7, color="purple", lw=1.4, ls=":")

# =====================================================
# LEGEND
# =====================================================
def legend_box(x, y, color, label):
    p = FancyBboxPatch((x, y), 0.35, 0.25,
                       boxstyle="round,pad=0.02,rounding_size=0.05",
                       facecolor=color, edgecolor="k", lw=1)
    ax.add_patch(p)
    ax.text(x + 0.5, y + 0.12, label, fontsize=9, va="center")

legend_box(0.2, 7.95, C_OBS,   "observation")
legend_box(2.0, 7.95, C_TRAIN, "trainable")
legend_box(4.0, 7.95, C_COMP,  "computed")
legend_box(5.6, 7.95, C_LOSS,  "loss")

# =====================================================
# TITLE
# =====================================================
fig.suptitle("Inverse PINN for current-sheet normal estimation",
             fontsize=16, fontweight="bold", y=1.0)

plt.savefig(f"{OUT}/slide_inverse_pinn.png", dpi=150, bbox_inches="tight")
plt.close()
print(f"Saved: {OUT}/slide_inverse_pinn.png")
