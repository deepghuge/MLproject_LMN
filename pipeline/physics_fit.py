"""
Physics-constrained per-event inverse fit (PINN-style).

For each event:
  - small MLP B_theta(t) (smooth surrogate fit to B_obs)
  - trainable u in R^3, n = u/||u|| (estimated normal)
  - loss = L_data + lambda * L_phys + eta * L_smooth
        L_data   = MSE(B_theta(t), B_obs(t))
        L_phys   = mean(1 - |J_obs_hat . (n x B_theta_dot)_hat|)
        L_smooth = mean ||d^2 B_theta / dt^2||^2

Batched implementation: N independent MLPs run in parallel via torch.bmm.
Multi-start: K random init for n per event, keep best by L_phys.

Run from repo root:
    python pipeline/physics_fit.py
"""

from pathlib import Path
import numpy as np
import torch
import torch.nn as nn

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("device:", DEVICE)


class BatchMLP(nn.Module):
    """N independent MLPs in parallel: input (N, T, 1) -> output (N, T, 3)."""

    def __init__(self, N, hidden=32, n_layers=3):
        super().__init__()
        self.N = N
        layers = []
        in_dim = 1
        for k in range(n_layers):
            out_dim = hidden if k < n_layers - 1 else 3
            W = nn.Parameter(torch.randn(N, in_dim, out_dim) * (1.0 / np.sqrt(in_dim)))
            b = nn.Parameter(torch.zeros(N, 1, out_dim))
            layers.append((W, b))
            in_dim = out_dim
        self.weights = nn.ParameterList([l[0] for l in layers])
        self.biases  = nn.ParameterList([l[1] for l in layers])

    def forward(self, t):
        x = t
        for k, (W, b) in enumerate(zip(self.weights, self.biases)):
            x = torch.bmm(x, W) + b
            if k < len(self.weights) - 1:
                x = torch.tanh(x)
        return x


def fit_physics_normal(B_obs, J_obs, time,
                       n_starts=4,
                       n_iters=500,
                       hidden=32,
                       lambda_phys=1.0,
                       eta_smooth=1e-3,
                       lr=5e-3,
                       data_warmup_steps=80,
                       n_init=None,
                       verbose=False):
    """
    B_obs : (N, T, 3) numpy
    J_obs : (N, T, 3) numpy
    time  : (T,) numpy
    n_init: optional (N, 3) warm-start (e.g., MVA result)

    Returns: n_pred (N, 3), L_phys_final (N,), L_data_final (N,)
    """
    N, T, _ = B_obs.shape
    K = n_starts

    NK = N * K
    B_obs_t = torch.tensor(B_obs, dtype=torch.float32, device=DEVICE)
    J_obs_t = torch.tensor(J_obs, dtype=torch.float32, device=DEVICE)
    B_rep   = B_obs_t.repeat_interleave(K, dim=0)
    J_rep   = J_obs_t.repeat_interleave(K, dim=0)

    J_norm = J_rep / (J_rep.norm(dim=-1, keepdim=True) + 1e-9)

    t_np = time.astype(np.float32)
    t_norm = 2.0 * (t_np - t_np[0]) / (t_np[-1] - t_np[0]) - 1.0
    t_t  = torch.tensor(t_norm, dtype=torch.float32, device=DEVICE)
    t_t  = t_t.view(1, T, 1).expand(NK, T, 1).contiguous()
    t_t.requires_grad_(True)

    dT = float(t_np[-1] - t_np[0])
    scale_dt = 2.0 / dT

    model = BatchMLP(NK, hidden=hidden, n_layers=3).to(DEVICE)

    rng = np.random.default_rng(0)
    if n_init is not None:
        u_init = np.repeat(n_init, K, axis=0).astype(np.float32)
        for ev in range(N):
            for k in range(1, K):
                row = ev * K + k
                pert = rng.normal(0, 0.5, size=3).astype(np.float32)
                u_init[row] = u_init[row] + pert
    else:
        u_init = rng.normal(0, 1, size=(NK, 3)).astype(np.float32)

    u = torch.tensor(u_init, device=DEVICE, requires_grad=True)

    opt = torch.optim.Adam(list(model.parameters()) + [u], lr=lr)

    last_L = {}
    for it in range(n_iters):
        opt.zero_grad()

        B_pred = model(t_t)

        L_data = ((B_pred - B_rep) ** 2).mean(dim=(1, 2))

        ones = torch.ones_like(B_pred[..., 0])
        dBdt = torch.zeros_like(B_pred)
        for j in range(3):
            g = torch.autograd.grad(B_pred[..., j], t_t,
                                    grad_outputs=ones,
                                    create_graph=True, retain_graph=True)[0]
            dBdt[..., j] = g[..., 0] * scale_dt

        d2 = torch.zeros_like(B_pred)
        for j in range(3):
            g2 = torch.autograd.grad(dBdt[..., j], t_t,
                                     grad_outputs=ones,
                                     create_graph=True, retain_graph=True)[0]
            d2[..., j] = g2[..., 0] * scale_dt
        L_smooth = (d2 ** 2).mean(dim=(1, 2))

        n = u / (u.norm(dim=-1, keepdim=True) + 1e-9)
        n_b = n.unsqueeze(1).expand(-1, T, -1)
        cross = torch.cross(n_b, dBdt, dim=-1)
        cross_n = cross / (cross.norm(dim=-1, keepdim=True) + 1e-9)
        cosang = (J_norm * cross_n).sum(dim=-1).abs()
        L_phys = (1.0 - cosang).mean(dim=1)

        if it < data_warmup_steps:
            loss = L_data.mean() + eta_smooth * L_smooth.mean()
        else:
            loss = (L_data + lambda_phys * L_phys + eta_smooth * L_smooth).mean()

        loss.backward()
        opt.step()

        if verbose and (it % 100 == 0 or it == n_iters - 1):
            print(f"  iter {it:4d}  L_data={L_data.mean().item():.4f} "
                  f"L_phys={L_phys.mean().item():.4f} L_smooth={L_smooth.mean().item():.4e}")

        last_L = {"L_data": L_data.detach(), "L_phys": L_phys.detach()}

    Lp = last_L["L_phys"].view(N, K)
    Ld = last_L["L_data"].view(N, K)
    best_k = Lp.argmin(dim=1)
    n_final = n.view(N, K, 3)[torch.arange(N), best_k]
    Lp_best = Lp.gather(1, best_k.unsqueeze(1)).squeeze(1)
    Ld_best = Ld.gather(1, best_k.unsqueeze(1)).squeeze(1)
    return (n_final.detach().cpu().numpy(),
            Lp_best.detach().cpu().numpy(),
            Ld_best.detach().cpu().numpy())


if __name__ == "__main__":
    ROOT     = Path(__file__).resolve().parent.parent
    NPZ_DATA = ROOT / "data"    / "lmn_dataset.npz"
    NPZ_MVA  = ROOT / "results" / "mva_results.npz"
    OUT      = ROOT / "results" / "phys_results.npz"

    SUBSET = 800
    BATCH  = 100

    d  = np.load(NPZ_DATA, allow_pickle=True)
    dm = np.load(NPZ_MVA)

    time   = d["time"]
    B_obs  = d["B_obs"]
    J_obs  = d["J_obs"]
    n_true = d["n_true"]
    regime = d["regime"]
    n_mva  = dm["n_mva"]

    rng = np.random.default_rng(2026)
    sel = []
    n_per = SUBSET // 3
    for r in ["hall", "force_free", "harris_guide"]:
        idxs = np.where(regime == r)[0]
        sel.extend(rng.choice(idxs, size=min(n_per, len(idxs)), replace=False).tolist())
    sel = np.array(sel)
    print(f"Selected {len(sel)} events: hall/ff/hg ratio = "
          f"{(regime[sel]=='hall').sum()}/{(regime[sel]=='force_free').sum()}/{(regime[sel]=='harris_guide').sum()}")

    n_pred = np.zeros((len(sel), 3), dtype=np.float32)
    Lp_arr = np.zeros(len(sel), dtype=np.float32)
    Ld_arr = np.zeros(len(sel), dtype=np.float32)

    n_batches = int(np.ceil(len(sel) / BATCH))
    for bi in range(n_batches):
        a = bi * BATCH
        b = min(a + BATCH, len(sel))
        idx_b = sel[a:b]
        npred, Lp, Ld = fit_physics_normal(
            B_obs[idx_b], J_obs[idx_b], time,
            n_starts=4, n_iters=500, hidden=32,
            lambda_phys=1.0, eta_smooth=1e-3,
            n_init=n_mva[idx_b],
            verbose=(bi == 0),
        )
        n_pred[a:b] = npred
        Lp_arr[a:b] = Lp
        Ld_arr[a:b] = Ld
        print(f"  batch {bi+1}/{n_batches}  L_phys median={np.median(Lp):.4f}  L_data median={np.median(Ld):.4f}")

    from mva import angular_error
    err_phys = angular_error(n_pred, n_true[sel])
    err_mva  = angular_error(n_mva[sel], n_true[sel])

    print()
    print(f"  MVA   dtheta deg: median={np.median(err_mva):6.2f}  p25={np.percentile(err_mva,25):.2f}  p75={np.percentile(err_mva,75):.2f}  p95={np.percentile(err_mva,95):.2f}")
    print(f"  Phys  dtheta deg: median={np.median(err_phys):6.2f}  p25={np.percentile(err_phys,25):.2f}  p75={np.percentile(err_phys,75):.2f}  p95={np.percentile(err_phys,95):.2f}")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez(OUT,
             event_idx=sel,
             n_phys=n_pred,
             L_phys=Lp_arr,
             L_data=Ld_arr,
             err_phys=err_phys,
             err_mva=err_mva)
    print(f"Saved {OUT}")
