# DSIGPRO_Project_G5 — HT-GSP on METR-LA

MATLAB implementation for our DSIGPRO project on **Huber-Tikhonov Graph Signal Processing (HT-GSP)** for single-snapshot traffic speed reconstruction and impulse fault detection on the METR-LA road sensor network (`N = 207` sensors, 5-minute intervals).

## Requirements

- **MATLAB R2024b** (base MATLAB only — no extra toolboxes needed).
- **Python 3.12+** with `numpy`, `h5py`, and `scipy` (only needed if you want to rebuild `data/metr_la_ready.mat` from the raw `METR-LA.h5` file).

## Folder Layout

```text
DSIGPRO_Project_G5/
├── data/
│   ├── adj_METR-LA.pkl        # Raw directed DCRNN sensor adjacency matrix
│   └── metr_la_ready.mat      # Preprocessed first 2,000 snapshots (mph) + W_raw
├── figures/                   # Exported 300/400-DPI paper figures
├── results/
│   └── htgsp_results.mat      # Saved outputs from main_experiment.m
└── src/
    ├── convert_metr_la.py     # Converts raw METR-LA.h5 + adj_METR-LA.pkl -> .mat
    ├── main_experiment.m      # Tuning, test sweeps, bootstrap CIs, and plots
    └── make_demo_fig.m        # Row 527 qualitative snapshot demo figure
```

Note: `data/METR-LA.h5` (~54 MB) is excluded via `.gitignore`. Because `data/metr_la_ready.mat` is already included in `data/`, you can skip Step 1 below unless you want to convert the raw dataset from scratch.

## How to Reproduce the Results

### Step 1 (Optional): Rebuild `data/metr_la_ready.mat` from Raw METR-LA

If you want to start from the raw files instead of using the included `data/metr_la_ready.mat`:

1. Download `METR-LA.h5` from [Kaggle (METR-LA Dataset)](https://www.kaggle.com/datasets/annnnguyen/metr-la-dataset) (originally released with DCRNN by Li et al., 2018) and place it in `data/METR-LA.h5` (`data/adj_METR-LA.pkl` is already in this repo).
2. Run the conversion script from the repo root:

```powershell
py -3.12 src/convert_metr_la.py
```

(On macOS/Linux or if `python` points to Python 3.12+, run `python src/convert_metr_la.py`.)

This checks sensor ID alignment, extracts the first 2,000 snapshots (`2000 x 207`, raw mph) and `W_raw` (`207 x 207`), and saves `data/metr_la_ready.mat`.

### Step 2: Run the Main Experiment

From the repo root in PowerShell / terminal:

```powershell
matlab -batch "addpath('src'); main_experiment"
```

Or open `src/main_experiment.m` in MATLAB R2024b and click **Run**. Full execution takes about 7–10 minutes on a laptop CPU (tested on an Intel Core i5-13450HX, 16 GB RAM).

What this reproduces:
- Converts speeds from mph to m/s (`* 0.44704`), masks native zero outages, builds the symmetrized graph `W` and combinatorial Laplacian `L = D - W`.
- Tunes `lambda` and detection thresholds once on the frozen validation split (`1:150`, 148 valid snapshots, `p = 0.6`, `Delta = 10 m/s`, 5 seeds `[11, 22, 33, 44, 55]`).
- Evaluates Baseline 1 (`k`-NN + per-sensor `z`-score), Baseline 2 (Tikhonov + raw cutoff), Ablation (Tikhonov + MAD), and HT-GSP on the chronological test split (`151:2000`, 1,813 valid snapshots across 7 calendar days):
  - Observation share sweep `p in {0.2, 0.4, 0.6, 0.8, 1.0}`
  - Day-level block bootstrap 95% CIs (`B = 10,000` whole-day resamples) and per-day breakdown
  - True-speed regime diagnostic (`< 20 m/s` congested vs. `>= 20 m/s` free-flow)
  - Fault magnitude sweep `Delta in {4, 6, 8, 10, 12, 15}` m/s at `p = 0.6`
  - Analysis-only regularization sensitivity sweep over `lambda in {0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0}`
- Prints all tables to the MATLAB console, saves all arrays to `results/htgsp_results.mat`, and exports:
  - `figures/Fig2_GFT_Graph.png` (Paper Fig. 1)
  - `figures/Fig3_Error_vs_Obs.png` (Paper Fig. 3)
  - `figures/Fig4_Fault_Lambda.png` (Paper Fig. 4)
  - `figures/Fig5_Regime_Diag.png` (optional regime bar chart; reported as Table III in the paper)

### Step 3: Generate the Single-Snapshot Demo Figure

From the repo root:

```powershell
matlab -batch "addpath('src'); make_demo_fig"
```

Or open `src/make_demo_fig.m` in MATLAB and click **Run** (~25 seconds).

This sweeps the seed-11 test stream (`151:2000`, `p = 0.6`, `Delta = 10 m/s`), picks the snapshot whose HT-GSP unobserved MAE is closest to the per-snapshot mean (Row 527, Fri 19:50), prints its node counts and errors, and exports `figures/Fig6_Demo_Recon.png` (Paper Fig. 5).

### Paper Figure Mapping

- `figures/Fig2_GFT_Graph.png` -> Fig. 1 (graph topology and GFT cumulative energy)
- `figures/Fig1_Pipeline.png` -> Fig. 2 (HT-GSP pipeline block diagram)
- `figures/Fig3_Error_vs_Obs.png` -> Fig. 3 (metrics vs. observation share `p`)
- `figures/Fig4_Fault_Lambda.png` -> Fig. 4 (`Delta` and `lambda` sensitivity sweeps)
- `figures/Fig6_Demo_Recon.png` -> Fig. 5 (Row 527 reconstruction walkthrough)
- `figures/Fig5_Regime_Diag.png` -> Optional regime diagnostic plot (replaced by Table III in the paper)
