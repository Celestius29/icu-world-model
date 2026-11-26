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
python scripts/plot_forecasts.py --models rssm rssm_latent transformer gru locf --seed 0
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

## Paper

The paper draft is in `paper/`. `main.pdf` is the compiled version, `main.tex` the source, `references.bib` the bibliography, and `figures/` and `tables/` hold its exhibits. Every figure and table is generated from `results/`, so after new runs the paper updates with two commands:

```bash
python scripts/make_paper_assets.py --results results --out paper   # figures/*.pdf, tables/*.tex
cd paper && ../tools/tectonic/tectonic.exe -X compile main.tex       # -> paper/main.pdf
```

The LaTeX engine is [Tectonic](https://tectonic-typesetting.github.io) 0.17.0. It is a single binary in `tools/tectonic/` (git-ignored) and downloads the LaTeX packages it needs on the first build. To install it on another machine, unzip the `x86_64-pc-windows-msvc` release from GitHub into `tools/tectonic/`. Any other TeX distribution also works (`pdflatex main && bibtex main && pdflatex main && pdflatex main`). `run_all.sh` rebuilds the paper at the end when Tectonic is present.

Before submission:
- replace the placeholder author line in `main.tex`;
- verify every entry in `references.bib` (written from memory).

## Claude Code extensions

Two optional extensions are set up for working on this repo with Claude Code.

| Extension | Scope | What it does | Source |
|---|---|---|---|
| Karpathy guidelines (`andrej-karpathy-skills`) | user (all projects) | A markdown skill with four coding rules: think before coding, simplicity first, surgical changes, goal-driven execution. No code or hooks. | [multica-ai/andrej-karpathy-skills](https://github.com/multica-ai/andrej-karpathy-skills) (MIT, community project) |
| Graphify (`/graphify`) | this project | Builds a queryable knowledge graph of the codebase in `graphify-out/` (git-ignored). | [Graphify-Labs/graphify](https://github.com/Graphify-Labs/graphify), PyPI `graphifyy` (Apache-2.0) |

**Karpathy guidelines.** These are enabled in `~/.claude/settings.json` (`extraKnownMarketplaces` and `enabledPlugins`); Claude Code fetches them on its next start.

**Graphify.** The skill lives in `.claude/skills/graphify/` (committed). The CLI is a uv tool on its own Python 3.12, separate from the project's Python 3.10:

```bash
winget install astral-sh.uv               # once
uv tool install graphifyy --python 3.12   # puts `graphify` in ~/.local/bin
```

Then type `/graphify .` in Claude Code.
- **Data safety.** `.graphifyignore` excludes the patient data (`set-a/`, `set-b/`, outcomes), generated data, `runs/`, `results/` and `tools/`. Code is parsed locally with tree-sitter. Markdown docs and the paper go through a semantic pass in your Claude session.
- **No hooks.** `graphify install --project` also adds `PreToolUse` hooks and `CLAUDE.md` rules that push every Read/Grep through the graph. These were removed on purpose and only the skill is kept. Re-add them with `graphify claude install` if wanted, and remove everything with `graphify uninstall`.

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

Mortality is reported as test AUROC and AUPRC with 1000× bootstrap 95% CIs. Each RSSM probe
is an L2 logistic regression on frozen features, with C selected on val:
- `*_probe_hz` uses [h_24, E_q z_24];
- `*_probe_state` uses the full Markov state [h_24, E_q z_24, l_24] (main RSSM only).

## Current results

> **Status (2026-11-25): complete for seeds 0–2.** All learned models have 3 seeds (mean ± std
> across seeds); Mean and LOCF are deterministic. `results/summary.csv`,
> `results/by_variable.csv`, `results/by_horizon.csv` and `results/mortality.csv` are the
> authoritative tables; this section is updated whenever they change.

Test set (set B), macro average over 36 variables, normalised units (lower is better except coverage):

| Model | Seeds | MAE | NLL | CRPS | Cov. 50% | Cov. 90% |
|---|---|---|---|---|---|---|
| Mean | – | 0.740 | 1.379 | 0.527 | 0.526 | 0.917 |
| LOCF | – | 0.528 | 1.040 | 0.396 | 0.605 | 0.907 |
| GRU | 3 | 0.506 ± 0.001 | 1.217 ± 0.029 | 0.374 ± 0.001 | 0.517 | 0.854 |
| Transformer | 3 | 0.489 ± 0.002 | 0.956 ± 0.001 | 0.360 ± 0.002 | 0.573 | 0.901 |
| RSSM latent-only | 3 | 0.632 ± 0.003 | 1.155 ± 0.003 | 0.454 ± 0.002 | 0.522 | 0.907 |
| **RSSM (main)** | 3 | **0.469 ± 0.001** | **0.848 ± 0.010** | **0.343 ± 0.001** | 0.554 | 0.901 |

Micro averages (all observed entries) rank the models the same way:

| Model | MAE | NLL |
|---|---|---|
| LOCF | 0.582 | 1.073 |
| Transformer | 0.522 | 0.951 |
| **RSSM main** | **0.507** | **0.848** |

What these show:
- **The main RSSM is the best model on every headline metric across 3 seeds**, with calibrated 90% intervals (coverage 0.901). The gap to the Transformer is far larger than the seed-to-seed spread: MAE 0.469 ± 0.001 vs 0.489 ± 0.002, and NLL 0.848 ± 0.010 vs 0.956 ± 0.001.
- **Per variable (3-seed means)**, the RSSM's MAE is at or below the Transformer's on 35 of 36 variables. The exception is Cholesterol (0.588 vs 0.557), which is observed in under 1% of forecast cells.
- **The observation memory fixes the sparse-lab failure.** The latent-only ablation was 2–3× worse than LOCF on Creatinine, Platelets, BUN and the liver panel. The main RSSM matches or beats LOCF there: Creatinine 0.205 vs 0.206, Bilirubin 0.283 vs 0.342, Platelets 0.315 vs 0.359.
- On dense vitals the latent-only ablation is about equal to or slightly better than the main RSSM (e.g. RespRate 0.618 vs 0.622).

Mortality, test, 3 seeds (AUROC / AUPRC, mean ± std across seeds; per-seed 95% bootstrap CIs are in `results/mortality/seed*.csv`):

| Model | AUROC | AUPRC |
|---|---|---|
| Mortality GRU (end-to-end) | 0.826 ± 0.003 | 0.446 ± 0.007 |
| RSSM main, `probe_state` [h, z, l] | 0.800 ± 0.012 | 0.419 ± 0.016 |
| RSSM latent-only, `probe_hz` | 0.795 ± 0.002 | 0.400 ± 0.005 |
| RSSM main, `probe_hz` [h, z] | 0.701 ± 0.021 | 0.290 ± 0.015 |

Without any mortality training, a linear probe on the RSSM's full state gets within about 0.03 AUROC of the supervised GRU, which is trained for mortality alone. With the memory added, h and z carry less patient information, because the lab values now live in l. A probe should therefore use the full state.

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
| 2026-11-26 | Added Claude Code extensions: the Karpathy guidelines plugin (user scope) and the Graphify skill (project scope, skill only, with patient data excluded via `.graphifyignore`). | Coding-discipline rules and a code knowledge graph. Graphify's always-on hooks were not kept, and patient records never enter the graph. |
| 2026-11-26 | Added a paper draft (`paper/`). Its figures and tables are generated from `results/` by `scripts/make_paper_assets.py`, and it is compiled with Tectonic. | Keeps every number in the paper traceable to the result files and reproducible with one script. |
| 2026-11-25 | Mortality probes report both [h, z] and the full state [h, z, l]. | With the memory, a probe on [h, z] alone drops to AUROC 0.719, because the information has moved into l. The full Markov state is the fair representation. |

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
paper/              paper draft: main.tex, references.bib, figures/, tables/ (generated), main.pdf
runs/, results/     generated (git-ignored): checkpoints, logs, metrics, predictions, plots
```

Determinism: seeds are fixed for python/numpy/torch, with deterministic cuDNN and DataLoader
generators. GPU results can still differ in the last digits across hardware and drivers.
