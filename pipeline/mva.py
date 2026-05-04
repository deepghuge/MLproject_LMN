"""
Standard Minimum Variance Analysis (MVA) on B(t).

Given B observations of shape (T, 3), MVA computes:
  M_ij = <B_i B_j> - <B_i><B_j>
and returns the eigenvector associated with the smallest eigenvalue
as the estimated normal n_mva. Eigenvalue ratio lambda_int/lambda_min is
the standard reliability indicator.

Run from repo root:
    python pipeline/mva.py
"""
from pathlib import Path
import numpy as np


def mva_normal(B):
    """B : (T, 3). Returns (n_unit, eigvals, eigratio_mid_min)."""
    B = np.asarray(B, dtype=np.float64)
    Bm = B - B.mean(axis=0, keepdims=True)
    M  = (Bm.T @ Bm) / B.shape[0]
    w, V = np.linalg.eigh(M)
    n = V[:, 0]
    n = n / (np.linalg.norm(n) + 1e-12)
    eigratio = w[1] / max(w[0], 1e-18)
    return n, w, float(eigratio)


def mva_batch(B_obs):
    """B_obs : (N, T, 3). Returns n (N, 3), eigvals (N, 3), ratios (N,)."""
    N = B_obs.shape[0]
    n_arr = np.zeros((N, 3), dtype=np.float32)
    w_arr = np.zeros((N, 3), dtype=np.float32)
    r_arr = np.zeros(N,        dtype=np.float32)
    for i in range(N):
        n, w, r = mva_normal(B_obs[i])
        n_arr[i] = n
        w_arr[i] = w
        r_arr[i] = r
    return n_arr, w_arr, r_arr


def angular_error(n_pred, n_true):
    """Delta-theta = arccos(|n_pred . n_true|) in degrees."""
    n_pred = n_pred / (np.linalg.norm(n_pred, axis=-1, keepdims=True) + 1e-12)
    n_true = n_true / (np.linalg.norm(n_true, axis=-1, keepdims=True) + 1e-12)
    dot = np.abs(np.sum(n_pred * n_true, axis=-1))
    dot = np.clip(dot, 0.0, 1.0)
    return np.degrees(np.arccos(dot))


if __name__ == "__main__":
    ROOT = Path(__file__).resolve().parent.parent
    NPZ  = ROOT / "data"    / "lmn_dataset.npz"
    OUT  = ROOT / "results" / "mva_results.npz"

    d = np.load(NPZ, allow_pickle=True)
    B_obs  = d["B_obs"]
    n_true = d["n_true"]
    print(f"Running MVA on {B_obs.shape[0]} events...")
    n_mva, eigvals, eigratios = mva_batch(B_obs)
    err = angular_error(n_mva, n_true)
    print(f"MVA angular error: median={np.median(err):.2f} deg, "
          f"mean={np.mean(err):.2f} deg, p25={np.percentile(err,25):.2f} deg, "
          f"p75={np.percentile(err,75):.2f} deg, p95={np.percentile(err,95):.2f} deg")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez(OUT, n_mva=n_mva, eigvals=eigvals, eigratios=eigratios, err_deg=err)
    print(f"Saved {OUT}")
