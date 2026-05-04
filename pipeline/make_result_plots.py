"""
Generate result plots: angular-error distributions, scatter, per-regime
breakdown, and angular error vs MVA reliability indicator (eigratio).

Run from repo root (after build_lmn_dataset, mva, physics_fit):
    python pipeline/make_result_plots.py
"""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

ROOT     = Path(__file__).resolve().parent.parent
NPZ_DATA = ROOT / "data"    / "lmn_dataset.npz"
NPZ_MVA  = ROOT / "results" / "mva_results.npz"
NPZ_PHYS = ROOT / "results" / "phys_results.npz"
FIG_DIR  = ROOT / "figs"
FIG_DIR.mkdir(parents=True, exist_ok=True)

d  = np.load(NPZ_DATA, allow_pickle=True)
dm = np.load(NPZ_MVA)
dp = np.load(NPZ_PHYS)

regime       = d["regime"]
err_mva_full = dm["err_deg"]
eigratios    = dm["eigratios"]

sel       = dp["event_idx"]
err_phys  = dp["err_phys"]
err_mva   = dp["err_mva"]

# (1) Histogram comparison
fig, ax = plt.subplots(1, 1, figsize=(8, 5))
bins = np.linspace(0, 90, 46)
ax.hist(err_mva,  bins=bins, alpha=0.55, label=f"MVA (median {np.median(err_mva):.1f} deg)", color="tab:gray")
ax.hist(err_phys, bins=bins, alpha=0.65, label=f"Physics-fit (median {np.median(err_phys):.1f} deg)", color="tab:red")
ax.set_xlabel(r"$\Delta\theta$ [deg]")
ax.set_ylabel("count")
ax.set_title(f"Angular error distribution (N={len(sel)} events)")
ax.legend(frameon=False); ax.grid(True, ls="--", alpha=0.35)
plt.tight_layout()
plt.savefig(FIG_DIR / "error_histograms.png", dpi=140, bbox_inches="tight")
plt.close()

# (2) Scatter MVA vs Phys
fig, ax = plt.subplots(1, 1, figsize=(6.5, 6))
ax.scatter(err_mva, err_phys, alpha=0.4, s=14, color="tab:purple")
mx = max(err_mva.max(), err_phys.max()) + 5
ax.plot([0, mx], [0, mx], color="k", ls="--", lw=1.0)
ax.set_xlabel(r"MVA $\Delta\theta$ [deg]")
ax.set_ylabel(r"Physics-fit $\Delta\theta$ [deg]")
ax.set_title("Per-event comparison")
ax.set_xlim(0, mx); ax.set_ylim(0, mx)
ax.grid(True, ls="--", alpha=0.35)
plt.tight_layout()
plt.savefig(FIG_DIR / "scatter_mva_vs_phys.png", dpi=140, bbox_inches="tight")
plt.close()

# (3) Per-regime breakdown
reg_sel = regime[sel]
fig, ax = plt.subplots(1, 1, figsize=(8.5, 5))
positions = []
labels = []
for k, r in enumerate(["hall", "force_free", "harris_guide"]):
    mask = (reg_sel == r)
    if mask.sum() == 0:
        continue
    positions += [k * 3 + 1, k * 3 + 2]
    labels += [f"MVA\n{r}", f"Phys\n{r}"]
    bp = ax.boxplot([err_mva[mask], err_phys[mask]],
                    positions=[k * 3 + 1, k * 3 + 2],
                    widths=0.7, patch_artist=True)
    bp["boxes"][0].set_facecolor("tab:gray")
    bp["boxes"][1].set_facecolor("tab:red")
ax.set_xticks(positions); ax.set_xticklabels(labels, fontsize=9)
ax.set_ylabel(r"$\Delta\theta$ [deg]")
ax.set_title("Per-regime angular error")
ax.grid(True, ls="--", alpha=0.35, axis="y")
plt.tight_layout()
plt.savefig(FIG_DIR / "per_regime_box.png", dpi=140, bbox_inches="tight")
plt.close()

# (4) angular error vs MVA reliability (eigratio)
fig, ax = plt.subplots(1, 1, figsize=(8, 5.5))
er_sel = eigratios[sel]
ax.scatter(er_sel, err_mva,  alpha=0.45, s=14, color="tab:gray", label="MVA")
ax.scatter(er_sel, err_phys, alpha=0.55, s=14, color="tab:red",  label="Physics-fit")
ax.set_xscale("log")
ax.set_xlabel(r"MVA eigratio $\lambda_2 / \lambda_1$ (reliability)")
ax.set_ylabel(r"$\Delta\theta$ [deg]")
ax.set_title("Error vs MVA reliability indicator (low ratio = MVA unreliable)")
ax.axvline(5, color="k", ls=":", lw=0.8, label="ratio=5 (rule-of-thumb)")
ax.legend(frameon=False)
ax.grid(True, ls="--", alpha=0.35, which="both")
plt.tight_layout()
plt.savefig(FIG_DIR / "error_vs_eigratio.png", dpi=140, bbox_inches="tight")
plt.close()

# (5) Bar chart of percentile statistics
percentiles = [50, 75, 90, 95]
mva_vals  = [np.percentile(err_mva,  p) for p in percentiles]
phys_vals = [np.percentile(err_phys, p) for p in percentiles]
fig, ax = plt.subplots(1, 1, figsize=(7, 4.5))
xpos = np.arange(len(percentiles))
ax.bar(xpos - 0.18, mva_vals,  width=0.34, color="tab:gray", label="MVA")
ax.bar(xpos + 0.18, phys_vals, width=0.34, color="tab:red",  label="Physics-fit")
ax.set_xticks(xpos); ax.set_xticklabels([f"p{p}" for p in percentiles])
ax.set_ylabel(r"$\Delta\theta$ [deg]")
ax.set_title("Angular error percentiles")
ax.legend(frameon=False); ax.grid(True, ls="--", alpha=0.35, axis="y")
for i, v in enumerate(mva_vals):  ax.text(xpos[i] - 0.18, v + 0.5, f"{v:.1f}", ha="center", fontsize=8)
for i, v in enumerate(phys_vals): ax.text(xpos[i] + 0.18, v + 0.5, f"{v:.1f}", ha="center", fontsize=8)
plt.tight_layout()
plt.savefig(FIG_DIR / "percentile_bars.png", dpi=140, bbox_inches="tight")
plt.close()

# print summary
print(f"=== ANGULAR ERROR SUMMARY (N={len(sel)}) ===")
print(f"             median   p25     p75     p95")
for name, e in [("MVA", err_mva), ("Phys", err_phys)]:
    print(f"  {name:6s}    {np.median(e):6.2f}  {np.percentile(e,25):6.2f}  "
          f"{np.percentile(e,75):6.2f}  {np.percentile(e,95):6.2f}")
print()
for r in ["hall", "force_free", "harris_guide"]:
    mask = (reg_sel == r)
    if mask.sum() == 0: continue
    print(f"  {r:14s}  N={mask.sum():3d}  "
          f"MVA med={np.median(err_mva[mask]):5.2f}  "
          f"Phys med={np.median(err_phys[mask]):5.2f}  "
          f"improvement={np.median(err_mva[mask])-np.median(err_phys[mask]):+5.2f}")

print("Plots saved to", FIG_DIR)
