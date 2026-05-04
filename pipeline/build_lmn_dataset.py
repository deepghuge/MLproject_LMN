"""
Build full LMN current-sheet dataset from existing BL surrogates.

Pipeline:
  1. Load BL_surr from existing NPZ + reconstruct u(x) per event.
  2. Build BM (Hall / force-free / Harris-with-guide) and BN (~constant) with
     bandlimited colored noise to match MMS-like variability.
  3. Compute J in LMN analytically via 1D Ampere:
        J_L = -dB_M/dt,   J_M = +dB_L/dt,   J_N = 0  (+ small noise)
  4. Sample R in SO(3) per event (uniform via scipy).
  5. Rotate: B_obs = R @ B_lmn, J_obs = R @ J_lmn. Save R and n_true = R[:,2].
  6. Save NPZ with everything required for ML training + benchmarking.

Run from repo root:
    python pipeline/build_lmn_dataset.py
"""

from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.signal import butter, filtfilt

ROOT    = Path(__file__).resolve().parent.parent
IN_NPZ  = ROOT / "data" / "surrogates_BL_JMabs_3000.npz"
OUT_NPZ = ROOT / "data" / "lmn_dataset.npz"

RNG_SEED = 2026
N_USE    = 3000          # use all 3000 surrogates

# Regime mix (per event, sampled iid)
REGIME_PROBS = {"hall": 0.6, "force_free": 0.2, "harris_guide": 0.2}

# Per-event random ranges (relative to BL std)
BG_RANGE      = (0.05, 0.45)
HALL_RANGE    = (0.05, 0.30)
BN0_RANGE     = (-0.05, 0.05)

LF_BETA_RANGE  = (2.0, 3.2)
LF_FMAX_HZ     = 2.5
LF_AMP_L       = (0.03, 0.08)
LF_AMP_M       = (0.04, 0.10)
LF_AMP_N       = (0.02, 0.06)

HF_NOISE_L     = 0.005
HF_NOISE_M     = 0.005
HF_NOISE_N     = 0.003

# Current noise (FPI/curlometer is noisier than FGM)
J_NOISE_FRAC   = (0.03, 0.08)

FS = 128.0


def colored_noise(n, fs, beta, fmin, fmax, rng):
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    amp = np.zeros_like(freqs)
    mask = (freqs >= fmin) & (freqs <= fmax)
    amp[mask] = np.power(freqs[mask], -0.5 * beta)
    z = (rng.normal(size=freqs.size) + 1j * rng.normal(size=freqs.size)) * amp
    z[0] = 0.0
    x = np.fft.irfft(z, n=n)
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    return x / (np.std(x) + 1e-12)


def lowpass(x, fs, cutoff_hz, order=4):
    b, a = butter(order, cutoff_hz / (0.5 * fs), btype="low")
    return filtfilt(b, a, x)


def hall_BM(amp, u, bg, hall_amp):
    return bg + hall_amp * np.tanh(u) * (1.0 / np.cosh(u))


def force_free_BM(amp, u, sign):
    return sign * amp * (1.0 / np.cosh(u))


def main():
    if not IN_NPZ.exists():
        raise FileNotFoundError(
            f"Input surrogate file not found at {IN_NPZ}\n"
            "Place the BL surrogate NPZ there before running."
        )

    rng = np.random.default_rng(RNG_SEED)
    d = np.load(IN_NPZ)

    time     = d["time"].astype(np.float64)
    BL_surr  = d["BL_surr"]
    t0_arr   = d["param_t0_frac"]
    slope_a  = d["param_slope"]
    c3_a     = d["param_c3"]
    c5_a     = d["param_c5"]
    sign_a   = d["param_sign"]

    N_total = BL_surr.shape[0]
    T_len   = BL_surr.shape[1]
    N = min(N_USE, N_total)
    print(f"Using {N} events, T={T_len} samples, fs={FS} Hz")

    T_dur = float(time[-1] - time[0])

    B_lmn  = np.zeros((N, T_len, 3), dtype=np.float32)
    J_lmn  = np.zeros((N, T_len, 3), dtype=np.float32)
    B_obs  = np.zeros((N, T_len, 3), dtype=np.float32)
    J_obs  = np.zeros((N, T_len, 3), dtype=np.float32)
    R_all  = np.zeros((N, 3, 3),     dtype=np.float32)
    n_true = np.zeros((N, 3),        dtype=np.float32)
    regime = np.empty(N, dtype="<U16")

    p_bg     = np.zeros(N, dtype=np.float32)
    p_hall   = np.zeros(N, dtype=np.float32)
    p_bn0    = np.zeros(N, dtype=np.float32)
    p_jnoise = np.zeros(N, dtype=np.float32)

    regime_keys = list(REGIME_PROBS.keys())
    regime_p    = np.array([REGIME_PROBS[k] for k in regime_keys])
    regime_p   /= regime_p.sum()

    for i in range(N):
        bl0  = BL_surr[i].astype(np.float64)
        amp  = float(np.std(bl0))
        if amp < 1e-6:
            amp = 1.0

        t0 = time[0] + t0_arr[i] * T_dur
        x  = (time - t0) / T_dur
        u  = slope_a[i] * x + c3_a[i] * (x ** 3) + c5_a[i] * (x ** 5)

        beta_l = rng.uniform(*LF_BETA_RANGE)
        a_lf_l = rng.uniform(*LF_AMP_L) * amp
        lf_l   = colored_noise(T_len, FS, beta_l, fmin=0.05, fmax=LF_FMAX_HZ, rng=rng)
        BL = bl0 + a_lf_l * lf_l + rng.normal(0.0, HF_NOISE_L * amp, size=T_len)

        regime_choice = rng.choice(regime_keys, p=regime_p)
        bm_sign = float(rng.choice([-1.0, 1.0]))

        if regime_choice == "hall":
            bg       = rng.uniform(*BG_RANGE) * amp * bm_sign
            hall_amp = rng.uniform(*HALL_RANGE) * amp * float(rng.choice([-1.0, 1.0]))
            BM_core  = hall_BM(amp, u, bg, hall_amp)
        elif regime_choice == "force_free":
            bg       = 0.0
            hall_amp = 0.0
            BM_core  = force_free_BM(amp, u, bm_sign)
        else:
            bg       = rng.uniform(*BG_RANGE) * amp * bm_sign
            hall_amp = 0.0
            BM_core  = np.full(T_len, bg, dtype=np.float64)

        beta_m = rng.uniform(*LF_BETA_RANGE)
        a_lf_m = rng.uniform(*LF_AMP_M) * amp
        lf_m   = colored_noise(T_len, FS, beta_m, fmin=0.05, fmax=LF_FMAX_HZ, rng=rng)
        BM = BM_core + a_lf_m * lf_m + rng.normal(0.0, HF_NOISE_M * amp, size=T_len)

        bn0    = rng.uniform(*BN0_RANGE) * amp
        beta_n = rng.uniform(*LF_BETA_RANGE)
        a_lf_n = rng.uniform(*LF_AMP_N) * amp
        lf_n   = colored_noise(T_len, FS, beta_n, fmin=0.05, fmax=LF_FMAX_HZ, rng=rng)
        BN = bn0 + a_lf_n * lf_n + rng.normal(0.0, HF_NOISE_N * amp, size=T_len)

        BL_s = lowpass(BL, FS, 30.0)
        BM_s = lowpass(BM, FS, 30.0)
        JL = -np.gradient(BM_s, time)
        JM = +np.gradient(BL_s, time)
        JN = np.zeros(T_len)

        j_std = max(np.std(JL), np.std(JM), 1e-9)
        jnoise_frac = float(rng.uniform(*J_NOISE_FRAC))
        JL = JL + rng.normal(0.0, jnoise_frac * j_std, size=T_len)
        JM = JM + rng.normal(0.0, jnoise_frac * j_std, size=T_len)
        JN = JN + rng.normal(0.0, jnoise_frac * j_std, size=T_len)

        B_lmn_i = np.stack([BL, BM, BN], axis=-1)
        J_lmn_i = np.stack([JL, JM, JN], axis=-1)

        R = Rotation.random(random_state=rng).as_matrix()
        B_obs_i = B_lmn_i @ R.T
        J_obs_i = J_lmn_i @ R.T
        n_true_i = R @ np.array([0.0, 0.0, 1.0])

        B_lmn[i]  = B_lmn_i.astype(np.float32)
        J_lmn[i]  = J_lmn_i.astype(np.float32)
        B_obs[i]  = B_obs_i.astype(np.float32)
        J_obs[i]  = J_obs_i.astype(np.float32)
        R_all[i]  = R.astype(np.float32)
        n_true[i] = n_true_i.astype(np.float32)
        regime[i] = regime_choice
        p_bg[i]   = bg
        p_hall[i] = hall_amp
        p_bn0[i]  = bn0
        p_jnoise[i] = jnoise_frac

        if (i + 1) % 500 == 0:
            print(f"  built {i+1}/{N}")

    OUT_NPZ.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUT_NPZ,
        time=time,
        fs=np.float32(FS),
        B_lmn=B_lmn, J_lmn=J_lmn,
        B_obs=B_obs, J_obs=J_obs,
        R_true=R_all, n_true=n_true,
        regime=regime,
        param_bg=p_bg, param_hall=p_hall, param_bn0=p_bn0,
        param_jnoise=p_jnoise,
    )
    print(f"Saved {OUT_NPZ}")
    print(f"Counts per regime: {dict(zip(*np.unique(regime, return_counts=True)))}")


if __name__ == "__main__":
    main()
