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

Everything in one go (3 seeds; about 4 h on an RTX 5070 laptop GPU, dominated by the two RSSM
variants: ~30–40 min training plus ~7 min test evaluation each, per seed):

```bash
bash scripts/run_all.sh            # or: SEEDS="0" bash scripts/run_all.sh
```

Step by step:

```bash
python scripts/download_outcomes.py --data-root .
python scripts/preprocess.py --config configs/data.yaml        # -> data/processed/*.npz, docs/data_report.md
python -m pytest -q                                            # preprocessing, metric and RSSM tests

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
python scripts/train.py    --config configs/rssm_latent.yaml           --seed 0   # ablation
python scripts/evaluate.py --config configs/rssm_latent.yaml           --seed 0 --split test

# downstream mortality: RSSM state probes vs end-to-end GRU
python scripts/train.py    --config configs/mortality_gru.yaml --seed 0
python scripts/mortality.py --rssm configs/rssm.yaml configs/rssm_latent.yaml --gru configs/mortality_gru.yaml --seed 0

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
| **RSSM** (main) | `configs/rssm.yaml` | State s_t = (h_t, z_t, l_t): deterministic GRU path h_t, stochastic z_t, and an observation memory l_t (see below). Prior p(z_t\|h_t), posterior q(z_t\|h_t,e_t), Gaussian decoder p(x_t\|h_t,z_t,l_{t-1}) with predicted variance. Static features set h₀. |
| RSSM latent-only (ablation) | `configs/rssm_latent.yaml` | Same model with `persist_state: false`: the decoder sees (h_t, z_t) only. |
| Mortality GRU | `configs/mortality_gru.yaml` | End-to-end GRU classifier on hours 0–24 (downstream baseline). |

**RSSM training** uses two terms:
- a masked filtering ELBO over 48h, with KL balancing, free nats and β-warmup;
- an open-loop forecast mixture NLL: filter to hour 24, roll the prior out K times, and score hours 25–48.

Forecasts are 100-rollout Gaussian mixtures.

**Observation memory l_t** (`persist_state: true`): per target variable, it holds the last observed value, a has-value flag and the age of that value.
- During filtering, l is updated deterministically *after* decoding each hour. The decoder for hour t therefore sees l_{t-1} and never x_t; `tests/test_rssm.py` checks this.
- During prior rollouts l is frozen and only its age grows.
- The decoder mean is last value + learned offset.

l is part of the Markov state, so the model remains a state-space world model. It also gets the same information the baselines' persistence skip provides.

`use_mechvent_action` adds MechVent as an action input; it is not yet evaluated.

## Metrics

All metrics are computed on observed target entries in hours 25–48, in normalised space
unless marked `_raw`:
- MAE and RMSE (plus per-variable MAE/RMSE in original units);
- Gaussian NLL (exact mixture NLL for the RSSM, plus `nll_gauss` for its moment-matched Gaussian);
- CRPS (closed form for Gaussians, sample-based for mixtures);
- empirical coverage of the central 50% and 90% intervals.

Mortality is reported as test AUROC and AUPRC with 1000× bootstrap 95% CIs. The RSSM probe is
an L2 logistic regression on [h_24, E_q z_24], with C selected on val.

## Current results

> **Status (2026-11-25): provisional.** The baselines have 3 seeds. The RSSM numbers are seed 0
> only, and the main RSSM is still being trained. `results/summary.csv` is the authoritative
> table; this section is updated whenever it changes.

Test set (set B), macro average over 36 variables, normalised units (lower is better except coverage):

| Model | Seeds | MAE | NLL | CRPS | Cov. 50% | Cov. 90% |
|---|---|---|---|---|---|---|
| Mean | – | 0.740 | 1.379 | 0.527 | 0.526 | 0.917 |
| LOCF | – | 0.528 | 1.040 | 0.396 | 0.605 | 0.907 |
| GRU | 3 | 0.506 ± 0.001 | 1.217 ± 0.029 | 0.374 ± 0.001 | 0.517 | 0.854 |
| Transformer | 3 | 0.489 ± 0.002 | 0.956 ± 0.001 | 0.360 ± 0.002 | 0.573 | 0.901 |
| RSSM latent-only | 1 | 0.631 | 1.155 | 0.453 | 0.520 | 0.907 |
| RSSM (main) | – | *training* | | | | |

What these show so far:
- The **latent-only RSSM** is the best model on dense vitals. Its MAE beats the Transformer on BP, Glucose, Urine and RespRate.
- It is 2–3× worse than LOCF on sparse labs (Creatinine, Platelets, BUN, liver panel), because its latent forgets values measured once, many hours earlier. That result motivated the observation memory l_t.
- Seed-0 validation forecast NLL (micro average): main RSSM **0.850** (training in progress), latent-only RSSM 0.960, Transformer 0.902, GRU 0.938, LOCF 1.043.

Mortality, seed 0 (from the latent-only RSSM; to be re-run): the GRU baseline has AUROC 0.822 and AUPRC 0.441. The RSSM latent probe has AUROC 0.797 and AUPRC 0.394.

## Design decisions and change log

| Date | Decision / change | Why |
|---|---|---|
| 2026-11-25 | MechVent is kept as an input channel and excluded from targets (36 scored variables). | It is always 1 when recorded; the information is in the mask. It is a natural future action input. |
| 2026-11-25 | Hourly bins use the mean; Urine is summed; MechVent takes the max. | Urine is a volume per interval; MechVent is an indicator. |
| 2026-11-25 | Validation is 20% of set A, stratified on mortality (seed 42). Set B is used only for final tests. | No leakage between patients or splits. |
| 2026-11-25 | Cleaning turns values into missing and never corrects them (e.g. pH 735 is dropped, not divided). | Avoids silent unit guesses. Every rule is logged with counts. |
| 2026-11-25 | Added a persistence skip to the GRU and Transformer heads (last value, flag and age; mean = last + offset). | Without it the GRU lost to LOCF on sparse labs (macro MAE 0.656 vs 0.528). |
| 2026-11-25 | LOCF per-horizon variances are shrunk toward a pooled per-variable variance (pseudo-count 30). | Rare labs gave near-zero variances, pushing test NLL to 4.40 (now 1.04). Point forecasts are unchanged. |
| 2026-11-25 | Added the RSSM observation memory l_t; the latent-only model is kept as an ablation. | The latent-only RSSM was 2–3× worse than LOCF on sparse labs. Chosen over a decoder skip because it keeps the model a Markov state-space model. |
| 2026-11-25 | The GRU encoder uses stacked single-layer GRUs with explicit dropout. | See the cuDNN known issue below. The semantics are identical. |

## Known issues and caveats

- **cuDNN multi-layer GRU dropout on Windows.** With torch 2.11 + cu128, `nn.GRU(num_layers>1, dropout>0)` makes the Python process exit with code 127 at shutdown, even though all work completes. This breaks `set -e` scripts. The GRU encoder therefore avoids that configuration.
- **Slow RSSM evaluation.** RSSM test evaluation takes about 7 minutes per run, because the 100-component mixture NLL, CRPS and quantiles are computed on the CPU.
- **Rare variables are noisy.** Cholesterol, TroponinI and TroponinT are observed in under 1% of forecast cells, so their per-variable metrics are noisy and dominate macro NLL differences. Micro averages are reported alongside.
- **Variable training-loss weighting.** The Gaussian NLL is averaged over observed entries, so dense vitals dominate training. Per-variable reweighting is a possible extension.

## Repository layout

```
configs/            data, cleaning rules, model/training configs
src/icuwm/data      parse, clean, bin, split, normalise, dataset, report
src/icuwm/models    baselines, GRU, Transformer, RSSM, mortality GRU, inputs, heads, registry
src/icuwm/train     training loop, losses, seeding/config utils
src/icuwm/eval      metrics, forecast evaluation, mortality, plots
scripts/            download_outcomes, preprocess, train, evaluate, mortality,
                    make_table, plot_forecasts, run_all.sh
tests/              test_preprocess.py (shapes, masks, binning, cleaning, splits),
                    test_metrics.py (CRPS, mixture NLL, coverage, masking),
                    test_rssm.py (observation memory: no leakage, age)
docs/               cleaning_rules.md, data_report.md (generated)
runs/, results/     generated (git-ignored): checkpoints, logs, metrics, predictions, plots
```

Determinism: seeds are fixed for python/numpy/torch, with deterministic cuDNN and DataLoader
generators. GPU results can still differ in the last digits across hardware and drivers.
