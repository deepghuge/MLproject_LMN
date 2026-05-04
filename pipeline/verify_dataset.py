"""Quick sanity-check plot: pick 3 events, show LMN, observed (rotated), and true normal.

Run from repo root:
    python pipeline/verify_dataset.py
"""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
NPZ  = ROOT / "data" / "lmn_dataset.npz"
OUT  = ROOT / "figs" / "dataset_sanity.png"

d = np.load(NPZ, allow_pickle=True)
time = d["time"]
B_lmn = d["B_lmn"]; B_obs = d["B_obs"]
J_lmn = d["J_lmn"]; J_obs = d["J_obs"]
n_true = d["n_true"]
regime = d["regime"]

rng = np.random.default_rng(42)
picks = []
for r in ["hall", "force_free", "harris_guide"]:
    idxs = np.where(regime == r)[0]
    picks.append(int(rng.choice(idxs)))

fig, axs = plt.subplots(3, 4, figsize=(18, 9), sharex=True)
for r, idx in enumerate(picks):
    axs[r, 0].plot(time, B_lmn[idx, :, 0], label="$B_L$", color="tab:blue")
    axs[r, 0].plot(time, B_lmn[idx, :, 1], label="$B_M$", color="tab:orange")
    axs[r, 0].plot(time, B_lmn[idx, :, 2], label="$B_N$", color="tab:green")
    axs[r, 0].set_title(f"B in LMN -- {regime[idx]} (#{idx})")
    axs[r, 0].grid(True, ls="--", alpha=0.3); axs[r, 0].legend(fontsize=8)

    axs[r, 1].plot(time, J_lmn[idx, :, 0], label="$J_L$", color="tab:blue")
    axs[r, 1].plot(time, J_lmn[idx, :, 1], label="$J_M$", color="tab:orange")
    axs[r, 1].plot(time, J_lmn[idx, :, 2], label="$J_N$", color="tab:green")
    axs[r, 1].set_title("J in LMN (Ampere 1D)")
    axs[r, 1].grid(True, ls="--", alpha=0.3); axs[r, 1].legend(fontsize=8)

    axs[r, 2].plot(time, B_obs[idx, :, 0], label="$B_x$")
    axs[r, 2].plot(time, B_obs[idx, :, 1], label="$B_y$")
    axs[r, 2].plot(time, B_obs[idx, :, 2], label="$B_z$")
    axs[r, 2].set_title(f"B in spacecraft frame, $n^\\star$={n_true[idx].round(2)}")
    axs[r, 2].grid(True, ls="--", alpha=0.3); axs[r, 2].legend(fontsize=8)

    axs[r, 3].plot(time, J_obs[idx, :, 0], label="$J_x$")
    axs[r, 3].plot(time, J_obs[idx, :, 1], label="$J_y$")
    axs[r, 3].plot(time, J_obs[idx, :, 2], label="$J_z$")
    axs[r, 3].set_title("J in spacecraft frame")
    axs[r, 3].grid(True, ls="--", alpha=0.3); axs[r, 3].legend(fontsize=8)

for c in range(4):
    axs[-1, c].set_xlabel("Time [s]")
plt.suptitle("Dataset sanity check -- three regimes (LMN truth + spacecraft-frame observations)", y=1.005)
plt.tight_layout()
OUT.parent.mkdir(parents=True, exist_ok=True)
plt.savefig(OUT, dpi=130, bbox_inches="tight")
print("Saved", OUT)

R = d["R_true"]
err = np.linalg.norm(R[:, :, 2] - n_true, axis=-1)
print(f"n_true vs R[:,2] max abs error: {err.max():.2e}")

sample = 0
J_check = J_lmn[sample] @ R[sample].T
diff = np.abs(J_check - J_obs[sample]).max()
print(f"J_obs vs R @ J_lmn (sample 0) max abs error: {diff:.2e}")
