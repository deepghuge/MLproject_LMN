"""
Re-run the physics fit on a small stratified subset, logging losses every
iteration, and plot the convergence curves.

Run from repo root:
    python pipeline/make_loss_curve_fig.py
"""
from pathlib import Path
import numpy as np
import torch
import matplotlib.pyplot as plt
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from physics_fit import BatchMLP

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

ROOT = Path(__file__).resolve().parent.parent
OUT  = ROOT / "figs"
OUT.mkdir(parents=True, exist_ok=True)

d  = np.load(ROOT / "data"    / "lmn_dataset.npz", allow_pickle=True)
dm = np.load(ROOT / "results" / "mva_results.npz")

time   = d["time"]
B_obs  = d["B_obs"]
J_obs  = d["J_obs"]
regime = d["regime"]
n_mva  = dm["n_mva"]

rng = np.random.default_rng(42)
PER_REG = 20
sel    = []
labels = []
for r in ["hall", "force_free", "harris_guide"]:
    idxs = np.where(regime == r)[0]
    pick = rng.choice(idxs, size=PER_REG, replace=False)
    sel.extend(pick.tolist())
    labels.extend([r] * PER_REG)
sel = np.array(sel)
labels = np.array(labels)

N_ITERS  = 500
WARMUP   = 80
K_STARTS = 4
LR       = 5e-3
LAM      = 1.0
ETA      = 1e-3

B = B_obs[sel]; J = J_obs[sel]
n_init = n_mva[sel]
N, T, _ = B.shape
NK = N * K_STARTS

B_t = torch.tensor(B, dtype=torch.float32, device=DEVICE)
J_t = torch.tensor(J, dtype=torch.float32, device=DEVICE)
B_rep = B_t.repeat_interleave(K_STARTS, dim=0)
J_rep = J_t.repeat_interleave(K_STARTS, dim=0)
J_norm = J_rep / (J_rep.norm(dim=-1, keepdim=True) + 1e-9)

t_np = time.astype(np.float32)
t_norm = 2.0 * (t_np - t_np[0]) / (t_np[-1] - t_np[0]) - 1.0
t_t = torch.tensor(t_norm, dtype=torch.float32, device=DEVICE)
t_t = t_t.view(1, T, 1).expand(NK, T, 1).contiguous()
t_t.requires_grad_(True)
scale_dt = 2.0 / float(t_np[-1] - t_np[0])

model = BatchMLP(NK, hidden=32, n_layers=3).to(DEVICE)

u_init = np.repeat(n_init, K_STARTS, axis=0).astype(np.float32)
for ev in range(N):
    for k in range(1, K_STARTS):
        u_init[ev * K_STARTS + k] += rng.normal(0, 0.5, size=3).astype(np.float32)
u = torch.tensor(u_init, device=DEVICE, requires_grad=True)

opt = torch.optim.Adam(list(model.parameters()) + [u], lr=LR)

log_data   = {r: [] for r in ["hall", "force_free", "harris_guide"]}
log_phys   = {r: [] for r in ["hall", "force_free", "harris_guide"]}
log_smooth = {r: [] for r in ["hall", "force_free", "harris_guide"]}

ones = torch.ones_like(B_rep[..., 0])
for it in range(N_ITERS):
    opt.zero_grad()
    B_pred = model(t_t)
    L_data = ((B_pred - B_rep) ** 2).mean(dim=(1, 2))

    dBdt = torch.zeros_like(B_pred)
    for j in range(3):
        g = torch.autograd.grad(B_pred[..., j], t_t, grad_outputs=ones,
                                create_graph=True, retain_graph=True)[0]
        dBdt[..., j] = g[..., 0] * scale_dt
    d2 = torch.zeros_like(B_pred)
    for j in range(3):
        g2 = torch.autograd.grad(dBdt[..., j], t_t, grad_outputs=ones,
                                 create_graph=True, retain_graph=True)[0]
        d2[..., j] = g2[..., 0] * scale_dt
    L_smooth = (d2 ** 2).mean(dim=(1, 2))

    n = u / (u.norm(dim=-1, keepdim=True) + 1e-9)
    n_b = n.unsqueeze(1).expand(-1, T, -1)
    cross = torch.cross(n_b, dBdt, dim=-1)
    cross_n = cross / (cross.norm(dim=-1, keepdim=True) + 1e-9)
    cosang = (J_norm * cross_n).sum(dim=-1).abs()
    L_phys = (1.0 - cosang).mean(dim=1)

    if it < WARMUP:
        loss = L_data.mean() + ETA * L_smooth.mean()
    else:
        loss = (L_data + LAM * L_phys + ETA * L_smooth).mean()
    loss.backward()
    opt.step()

    Lp_NK = L_phys.detach().view(N, K_STARTS).min(dim=1).values
    Ld_NK = L_data.detach().view(N, K_STARTS).mean(dim=1)
    Ls_NK = L_smooth.detach().view(N, K_STARTS).mean(dim=1)
    for r in ["hall", "force_free", "harris_guide"]:
        m = labels == r
        log_data[r].append(Ld_NK[m].mean().item())
        log_phys[r].append(Lp_NK[m].mean().item())
        log_smooth[r].append(Ls_NK[m].mean().item())

    if it % 50 == 0:
        print(f"  it {it:3d}  L_data={L_data.mean().item():.4f}  "
              f"L_phys={L_phys.mean().item():.4f}  L_smooth={L_smooth.mean().item():.4e}")

COLORS = {"hall": "#1f77b4", "force_free": "#2ca02c", "harris_guide": "#d62728"}
LBLS   = {"hall": "Hall", "force_free": "Force-free", "harris_guide": "Harris+guide"}

fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
iters = np.arange(N_ITERS)

ax = axes[0]
for r in ["hall", "force_free", "harris_guide"]:
    ax.plot(iters, log_data[r], color=COLORS[r], lw=2, label=LBLS[r])
ax.axvline(WARMUP, color="gray", ls=":", lw=1)
ax.text(WARMUP + 8, 0.95, "physics on", fontsize=9, color="gray", style="italic",
        transform=ax.get_xaxis_transform())
ax.set_yscale("log")
ax.set_xlabel("iteration")
ax.set_ylabel(r"$\mathcal{L}_{\rm data}$  (MSE)")
ax.set_title(r"data fit:  $\|B_\theta - B_{\rm obs}\|^2$",
             fontsize=12, fontweight="bold")
ax.grid(True, alpha=0.3, which="both")
ax.legend(fontsize=10, loc="upper right")

ax = axes[1]
for r in ["hall", "force_free", "harris_guide"]:
    ax.plot(iters, log_phys[r], color=COLORS[r], lw=2, label=LBLS[r])
ax.axvline(WARMUP, color="gray", ls=":", lw=1)
ax.text(WARMUP + 8, 0.95, "physics on", fontsize=9, color="gray",
        style="italic", transform=ax.get_xaxis_transform())
ax.set_xlabel("iteration")
ax.set_ylabel(r"$\mathcal{L}_{\rm phys}$  $= 1 - |\cos\angle|$")
ax.set_title(r"Ampere alignment:  $J \parallel \hat n \times \dot B_\theta$",
             fontsize=12, fontweight="bold")
ax.grid(True, alpha=0.3)
ax.legend(fontsize=10, loc="upper right")

ax = axes[2]
for r in ["hall", "force_free", "harris_guide"]:
    ax.plot(iters, log_smooth[r], color=COLORS[r], lw=2, label=LBLS[r])
ax.axvline(WARMUP, color="gray", ls=":", lw=1)
ax.set_yscale("log")
ax.set_xlabel("iteration")
ax.set_ylabel(r"$\mathcal{L}_{\rm smooth}$  $= \|\ddot B_\theta\|^2$")
ax.set_title("smoothness regularizer", fontsize=12, fontweight="bold")
ax.grid(True, alpha=0.3, which="both")
ax.legend(fontsize=10, loc="upper right")

fig.suptitle("Per-event PINN training curves  (mean across 20 events / regime)",
             fontsize=14, fontweight="bold", y=1.02)
plt.tight_layout()
plt.savefig(OUT / "slide_loss_curves.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved:", OUT / "slide_loss_curves.png")
