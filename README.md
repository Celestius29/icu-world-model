# icuwm: probabilistic latent dynamics for ICU trajectories (PhysioNet 2012)

Research codebase for forecasting ICU patient trajectories with a variational latent
dynamics model (RSSM-style "world model"). It is compared against LOCF, mean, GRU and
Transformer baselines on the PhysioNet/CinC Challenge 2012 data.

**Task.** Observe hours 0–24 of the ICU stay and forecast hours 25–48 for 36 variables
(the 37 time-varying variables minus MechVent, which is input-only). All metrics are
computed on **observed entries only**.

## Data

Put the challenge files in the repo root (or point `data_root` in `configs/data.yaml` at them):

```
set-a/*.txt  set-b/*.txt  Outcomes-a.txt  Outcomes-b.txt
```

`scripts/download_outcomes.py` fetches the two outcome files from PhysioNet. Raw data is git-ignored.

| Split | Source | Patients | Mortality |
|---|---|---|---|
| train | set A, 80% (stratified by in-hospital death, seed 42) | 3200 | 13.8% |
| val | set A, 20% | 800 | 13.9% |
| test | set B (held out, used only by final evaluation) | 4000 | 14.2% |

Preprocessing (see [docs/cleaning_rules.md](docs/cleaning_rules.md) and the generated
[docs/data_report.md](docs/data_report.md)):
- Hourly bins over 48h: `values [N,48,37]`, `mask [N,48,37]`, `delta` (hours since last observation).
- Readings are averaged within each hour, except Urine (summed) and MechVent (max).
- Invalid values become missing via the rules in `configs/cleaning.yaml`; values are never "fixed".
- Heavy-tailed labs are log1p-transformed. Every variable is z-scored with **train-only** statistics.
- Static features: Age, Gender, Height, Weight, one-hot ICUType and missing flags.

## Setup

```bash
# Python 3.10; install torch for your CUDA first (tested: torch 2.11.0+cu128)
pip install -r requirements.txt
pip install -e .
```

## Reproduce

Everything in one go (3 seeds; about 1.5 h on an RTX 5070 laptop GPU, dominated by the RSSM):

```bash
bash scripts/run_all.sh            # or: SEEDS="0" bash scripts/run_all.sh
```

Step by step:

```bash
python scripts/download_outcomes.py --data-root .
python scripts/preprocess.py --config configs/data.yaml        # -> data/processed/*.npz, docs/data_report.md
python -m pytest -q                                            # preprocessing + metric tests

# non-learned baselines (fit on train only)
python scripts/evaluate.py --config configs/baselines/mean.yaml --split test
python scripts/evaluate.py --config configs/baselines/locf.yaml --split test

# neural forecasters and the RSSM (repeat for --seed 1, 2)
python scripts/train.py    --config configs/baselines/gru.yaml         --seed 0
python scripts/evaluate.py --config configs/baselines/gru.yaml         --seed 0 --split test
python scripts/train.py    --config configs/baselines/transformer.yaml --seed 0
python scripts/evaluate.py --config configs/baselines/transformer.yaml --seed 0 --split test
python scripts/train.py    --config configs/rssm.yaml                  --seed 0
python scripts/evaluate.py --config configs/rssm.yaml                  --seed 0 --split test

# downstream mortality: RSSM latent probe vs end-to-end GRU
python scripts/train.py    --config configs/mortality_gru.yaml --seed 0
python scripts/mortality.py --rssm configs/rssm.yaml --gru configs/mortality_gru.yaml --seed 0

# tables and plots
python scripts/make_table.py --split test
python scripts/plot_forecasts.py --models rssm transformer gru locf --seed 0
```

Outputs:
- **Checkpoints and training logs:** `runs/<model>/seed<k>/{best.pt, train_log.csv, config.yaml}`.
- **Metrics and predictions:**
  - `results/metrics/<model>_seed<k>_<split>.csv` holds long-form metrics per variable, horizon and aggregate.
  - `results/preds/<model>_seed<k>_<split>.npz` holds predictive mean, variance and 5/25/50/75/95% quantiles.
- **Tables:**
  - `results/summary.csv` gives headline mean ± std across seeds, with macro (mean over 36 variables) and micro (all observed entries) averages.
  - `results/by_horizon.csv`, `results/by_variable.csv` and `results/mortality.csv` hold the breakdowns and the mortality results.
- **Plots:** `results/plots/<model>_seed0.png` shows 4 test patients × 6 variables with 50/90% bands.

## Models

| Model | Config | Description |
|---|---|---|
| Mean | `configs/baselines/mean.yaml` | Per-variable train mean and variance of the target window. |
| LOCF | `configs/baselines/locf.yaml` | Last context observation, falling back to the mean. Per-horizon residual variance, shrunk for sparse labs. |
| GRU | `configs/baselines/gru.yaml` | Mask-aware GRU over `[x·m, m, delta]`; static features set h₀. The direct 24-step Gaussian head is given each target's last value, flag and age (persistence skip). |
| Transformer | `configs/baselines/transformer.yaml` | Encoder over 24 hourly tokens plus a static token; decoder with 24 learned horizon queries. Same Gaussian head and persistence skip as the GRU. |
| RSSM | `configs/rssm.yaml` | Deterministic GRU path h_t, stochastic z_t, prior p(z_t\|h_t), posterior q(z_t\|h_t,e_t), Gaussian decoder with predicted variance. Static features set h₀. |

The RSSM is trained with two terms:
- a masked filtering ELBO over 48h, with KL balancing, free nats and β-warmup;
- an open-loop forecast mixture NLL: filter to hour 24, roll the prior out K times, and score hours 25–48.

Forecasts are 100-rollout Gaussian mixtures. `use_mechvent_action` adds MechVent as an action input; it is not yet evaluated.

## Metrics

All metrics are computed on observed target entries in hours 25–48, in normalised space
unless marked `_raw`:
- MAE and RMSE (plus per-variable MAE/RMSE in original units);
- Gaussian NLL (exact mixture NLL for the RSSM, plus `nll_gauss` for its moment-matched Gaussian);
- CRPS (closed form for Gaussians, sample-based for mixtures);
- empirical coverage of the central 50% and 90% intervals.

Mortality is reported as test AUROC and AUPRC with 1000× bootstrap 95% CIs.

## Repository layout

```
configs/            data, cleaning rules, model/training configs
src/icuwm/data      parse, clean, bin, split, normalise, dataset, report
src/icuwm/models    baselines, GRU, Transformer, RSSM, mortality GRU, registry
src/icuwm/train     training loop, losses, seeding/config utils
src/icuwm/eval      metrics, forecast evaluation, mortality, plots
scripts/            CLI entry points (see above)
tests/              preprocessing and metric unit tests
docs/               cleaning rules, generated data report
```

Determinism: seeds are fixed for python/numpy/torch, with deterministic cuDNN and DataLoader
generators. GPU results can still differ in the last digits across hardware and drivers.
