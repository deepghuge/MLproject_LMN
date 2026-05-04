# MLproject_LMN

Physics-Informed Inverse Estimation of Current-Sheet Normals.

A small pipeline that benchmarks **Minimum Variance Analysis (MVA)** against a
**physics-informed neural network (PINN)** for estimating the sheet-normal
direction `n̂` of synthetic current-sheet crossings. The PINN parameterises
the magnetic field with a tiny per-event MLP `B_θ(t)` and jointly trains
`n̂` under a direction-only Ampère alignment constraint
`J ∥ n̂ × Ḃ_θ`.

---

## Headline result

| Method | median | p75 | p90 | p95 |
|---|---|---|---|---|
| MVA | 7.61° | 20.4° | 38.3° | 48.5° |
| Inverse PINN | 7.83° | 16.2° | **29.5°** | **37.3°** |

PINN matches MVA at the median but cuts the p90 tail by ~23%, with the largest
gains on Hall and Harris-with-guide regimes where MVA's eigenvalue separation
is weak. MVA still wins on clean force-free events.

---

## Repository layout

```
MLproject_LMN/
├── pipeline/
│   ├── build_lmn_dataset.py          # generate synthetic dataset
│   ├── mva.py                        # MVA baseline
│   ├── physics_fit.py                # inverse-PINN fit
│   ├── verify_dataset.py             # sanity-check plot
│   ├── make_result_plots.py          # main result figures
│   ├── make_loss_curve_fig.py        # PINN training curves
│   ├── make_distribution_fig.py      # per-regime violin plot
│   ├── make_pinn_cartoon_simple.py   # PINN architecture diagram
│   ├── make_reconnection_fig.py      # reconnection / LMN cartoon
│   ├── make_pca_fig.py               # PCA bridge slide
│   ├── make_covariance_fig.py        # covariance illustration
│   ├── make_pinn_cartoon.py          # alternative PINN diagram
│   └── make_slide_figs.py            # MVA concept / failure slides
├── data/                             # input + generated NPZ files
├── results/                          # MVA + PINN outputs
├── figs/                             # all generated plots
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Installation

```bash
git clone https://github.com/deepghuge/MLproject_LMN.git
cd MLproject_LMN
pip install -r requirements.txt
```

GPU is optional but recommended for `physics_fit.py` (~10 seconds per batch
of 100 events on a single GPU; CPU-only takes a few minutes per batch).

---

## How to run

### 0. Provide the input surrogate file

Place the upstream `B_L` Monte-Carlo surrogate NPZ at
`data/surrogates_BL_JMabs_3000.npz`. The file is expected to contain:

```
time            (T,)              timestamps in seconds
BL_surr         (N, T)            BL surrogate signals
param_t0_frac   (N,)              crossing-center fraction in [0, 1]
param_slope     (N,)              tanh slope α
param_c3        (N,)              cubic warp coefficient
param_c5        (N,)              quintic warp coefficient
param_sign      (N,)              ±1 sign flip
```

### 1. Build the LMN dataset

```bash
python pipeline/build_lmn_dataset.py
```

Generates `data/lmn_dataset.npz` containing for each of N=3000 events:
LMN-frame `B`, `J`, the random rotation `R`, the rotated spacecraft-frame
observations `B_obs`, `J_obs`, and the ground-truth normal `n_true = R[:,2]`.

### 2. (Optional) Sanity-check the dataset

```bash
python pipeline/verify_dataset.py
```

Saves `figs/dataset_sanity.png` showing one event per regime in both LMN
and the rotated spacecraft frame.

### 3. Run the MVA baseline

```bash
python pipeline/mva.py
```

Generates `results/mva_results.npz` (estimated normals, eigenvalues,
eigratios, and angular errors).

### 4. Run the inverse-PINN fit

```bash
python pipeline/physics_fit.py
```

Generates `results/phys_results.npz` for a stratified subset of 798 events
(266 per regime). Each event is fit independently with a tiny MLP and a
trainable `n̂`, warm-started from MVA, with 4 multi-start replicas batched
on GPU.

### 5. Generate the result plots

```bash
python pipeline/make_result_plots.py
python pipeline/make_loss_curve_fig.py
python pipeline/make_distribution_fig.py
```

Saves figures to `figs/`:
- `error_histograms.png`, `scatter_mva_vs_phys.png`
- `per_regime_box.png`, `error_vs_eigratio.png`, `percentile_bars.png`
- `slide_loss_curves.png`, `slide_distribution_summary.png`

### 6. (Optional) Generate the conceptual slide cartoons

```bash
python pipeline/make_covariance_fig.py
python pipeline/make_pca_fig.py
python pipeline/make_reconnection_fig.py
python pipeline/make_pinn_cartoon_simple.py
python pipeline/make_slide_figs.py
```

---

## What the model is

For each event the inverse PINN trains:
- A tiny MLP `B_θ : ℝ → ℝ³`, three layers wide-32, tanh activations.
- A free unit vector `n̂ = u / ‖u‖`, `u ∈ ℝ³`, registered as `nn.Parameter`.

Loss:
```
L = ‖B_θ − B_obs‖²              (data fit)
  + λ · (1 − |Ĵ_obs · (n̂ × Ḃ_θ)^|)   (Ampère direction alignment)
  + η · ‖B̈_θ‖²                  (smoothness)
```

with `λ = 1.0`, `η = 1e-3`. Time derivatives are computed by autograd
through the MLP. Optimiser: Adam, lr 5e-3, 500 iterations, with the first
80 iterations being a data-only warmup before the physics term is enabled.
4 multi-start replicas per event (replica 0 warm-started from MVA, others
Gaussian-perturbed); the replica with the lowest final `L_phys` is kept.

After training, `B_θ` is discarded and only `n̂` is retained as the answer
for that event.

---

## Key references

- Sonnerup & Cahill 1967, *Magnetopause structure and attitude from Explorer 12*
- Sonnerup & Scheible 1998, *Minimum and Maximum Variance Analysis* (ISSI)
- Raissi, Perdikaris, Karniadakis 2019, *Physics-informed neural networks*
- Karniadakis et al. 2021, *Physics-informed machine learning* (Nat. Rev. Phys.)
- Burch et al. 2016, *Electron-scale measurements of magnetic reconnection*
- Stawarz et al. 2022 (reference event for the BL surrogate generator)

---

## License

MIT (see `LICENSE` file, if added).

## Citation

If you use this code, please cite:

```
@misc{ghuge2026_mlproject_lmn,
  title  = {Physics-Informed Inverse Estimation of Current-Sheet Normals},
  author = {Deep Ghuge},
  year   = {2026},
  url    = {https://github.com/deepghuge/MLproject_LMN}
}
```
