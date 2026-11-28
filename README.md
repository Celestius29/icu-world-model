<div align="center">

# Remembering What Was Measured

### An observation-memory state-space world model for probabilistic forecasting of irregular ICU time series

[![tests](https://github.com/Celestius29/icu-world-model/actions/workflows/tests.yml/badge.svg)](https://github.com/Celestius29/icu-world-model/actions/workflows/tests.yml)
![python](https://img.shields.io/badge/python-3.10-blue)
![pytorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c)
![license](https://img.shields.io/badge/license-MIT-green)

**[Paper (PDF)](paper/main.pdf)** · [Method](#method) · [Results](#results) · [Reproduce](#reproduce) · [Design log](#design-decisions-and-change-log)

</div>

<p align="center">
  <img src="assets/forecasts_rssm.png" width="100%" alt="RSSM forecasts for four held-out ICU patients">
</p>
<p align="center"><sub><b>Probabilistic forecasts from the proposed model for four held-out ICU patients.</b> The model sees hours 0–24 (grey dots) and forecasts hours 25–48. It draws 100 sampled futures, shown as the median and 50%/90% intervals. Open circles are measurements it never saw. Note Creatinine: one lab value taken many hours earlier is remembered and carried forward with appropriate uncertainty.</sub></p>

---

## TL;DR

- **Problem.** ICU time series are irregular and mostly missing: about **80% of hourly cells are empty**, and many labs are measured once a day or less. We want *calibrated probabilistic forecasts* of a patient's next 24 hours from their first 24 hours.
- **Finding.** A standard recurrent state-space world model (RSSM, as in Dreamer/PlaNet) is the best model on dense vital signs. On sparse labs, however, it is **2–3× worse than simply carrying the last value forward**. Its compressed latent state *forgets* a value measured once, many hours earlier.
- **Fix.** Add a deterministic **observation memory** `l_t` to the Markov state. It holds each variable's last value, whether one exists, and its age. Observations update it during filtering, and it stays frozen during imagination. The model remains a proper state-space world model.
- **Result.** On the held-out PhysioNet 2012 set B (4,000 stays, 3 seeds), the model is **best on every headline metric**: MAE **0.469**, NLL **0.848**, CRPS **0.343**. That beats the Transformer (0.489 / 0.956 / 0.360), GRU and LOCF baselines, with **calibrated 90% intervals (coverage 0.901)**. Its MAE is at or below the Transformer's on **35 of 36 variables**.
- **Bonus.** A linear probe on the frozen 24-hour state predicts in-hospital mortality with **AUROC 0.800**, without any mortality training. A GRU trained end-to-end for that task alone reaches 0.826.

## Contents

1. [Motivation](#motivation)
2. [Data and task](#data-and-task)
3. [Method](#method)
4. [Baselines](#baselines)
5. [Evaluation protocol](#evaluation-protocol)
6. [Results](#results)
7. [Reproduce](#reproduce)
8. [Repository layout](#repository-layout)
9. [Design decisions and change log](#design-decisions-and-change-log)
10. [Limitations and future work](#limitations-and-future-work)
11. [Citation and acknowledgements](#citation-and-acknowledgements)

---

## Motivation

*World models* learn a compact latent state that filters observations, then **imagine** futures by rolling that state forward under a learned prior. Dreamer and PlaNet use this design for control, and it is a natural fit for clinical forecasting:

- **Uncertainty is part of the answer.** A clinician needs to know how likely a deterioration is, not only the most likely value. Sampling many imagined futures gives a full predictive distribution.
- **The state is reusable.** The same filtered state that forecasts vitals can be probed for downstream risk (here: mortality). Later it can be conditioned on interventions (actions such as mechanical ventilation).

ICU data breaks a key assumption of these models: **observations are not dense**. A heart rate is recorded almost every hour. Creatinine may be measured once in 24 hours, and Cholesterol in under 1% of hours. This project studies what happens to an RSSM in that regime and proposes a minimal, principled fix.

## Data and task

**Dataset.** [PhysioNet/Computing in Cardiology Challenge 2012](https://physionet.org/content/challenge-2012/1.0.0/). It has 8,000 adult ICU stays (sets A and B) with 37 time-varying variables (vitals, labs, urine output, ventilation) and 5 static descriptors (age, gender, height, weight, ICU type) over the first 48 hours. Raw data is **not** included in this repo (see [Reproduce](#reproduce)).

<p align="center"><img src="assets/pipeline.png" width="100%" alt="Data pipeline"></p>

**Task.** Observe hours 0–24 and forecast hours 25–48 for **36 target variables**. MechVent is input-only because it is always 1 when recorded. All metrics are computed **only on entries that were actually observed**, so we never score against imputed values.

<p align="center"><img src="assets/missingness.png" width="100%" alt="Observation rate per variable"></p>
<p align="center"><sub>Only 20% of (patient, hour, variable) cells are observed. Twelve variables are "dense" (blue); the rest are labs seen in 0.2–16% of hours. Note the log scale.</sub></p>

**Preprocessing** (`src/icuwm/data`, fully configurable). The rationale for each step is in [docs/cleaning_rules.md](docs/cleaning_rules.md), and the generated statistics are in [docs/data_report.md](docs/data_report.md).

| Step | What happens | Why |
|---|---|---|
| Parse | The first 00:00 row of each static parameter becomes a static feature. Everything else, including later Weight rows, is time-varying. | Weight is also charted over time (~255k rows). |
| Clean | Physiologically impossible values become **missing**: pH 735, Temp −17.8 °C, HR = 0, and others. Each rule is logged with counts. | No silent unit "fixes". Every removal is auditable. |
| Bin | Readings are averaged into 48 hourly bins. Urine is summed and MechVent takes the max. The outputs are `values`, `mask` and `Δt` (hours since last observation), each of shape `[N, 48, 37]`. | Urine is a volume per interval. Δt follows GRU-D. |
| Split | Set A is split 80/20 into train/val, stratified on mortality (seed 42). **Set B is the test set** and is touched only by final evaluation. | No patient leakage. A unit test asserts that the splits are disjoint. |
| Normalise | Heavy-tailed labs are log1p-transformed, then every variable is z-scored with **training statistics only**. | No test-set leakage. Metrics are comparable across variables. |

| Split | Source | Patients | Mortality |
|---|---|---|---|
| train | set A, 80% | 3,200 | 13.8% |
| val | set A, 20% | 800 | 13.9% |
| test | set B | 4,000 | 14.2% |

## Method

<p align="center"><img src="assets/architecture.png" width="100%" alt="RSSM with observation memory"></p>
<p align="center"><sub><b>RSSM with observation memory.</b> Left: during hours 1–24, each observation is encoded and the posterior q(z|h,e) is inferred. The memory l is updated <i>after</i> decoding, so the decoder never sees the value it predicts. Right: during hours 25–48, the prior p(z|h) is rolled out open-loop. The memory is frozen and only its age grows. 100 sampled rollouts form a Gaussian-mixture forecast.</sub></p>

### State-space model

The Markov state at hour *t* is **s<sub>t</sub> = (h<sub>t</sub>, z<sub>t</sub>, l<sub>t</sub>)**:

| Component | Definition | Size |
|---|---|---|
| Deterministic path | h<sub>t</sub> = GRU(h<sub>t−1</sub>, [z<sub>t−1</sub>, a<sub>t−1</sub>]). h<sub>0</sub> comes from an MLP over static features and their missing flags. | 128 |
| Stochastic latent | Prior p(z<sub>t</sub> \| h<sub>t</sub>) and posterior q(z<sub>t</sub> \| h<sub>t</sub>, e<sub>t</sub>), both diagonal Gaussians. e<sub>t</sub> = MLP([x<sub>t</sub>·m<sub>t</sub>, m<sub>t</sub>, Δt<sub>t</sub>]). | 32 |
| **Observation memory** | For each target variable: last observed value, has-value flag, age of that value. | 3 × 36 |
| Decoder | p(x<sub>t</sub> \| h<sub>t</sub>, z<sub>t</sub>, l<sub>t−1</sub>) is a Gaussian with predicted variance. Its **mean = last value + learned offset**. | – |
| Action slot | a<sub>t</sub> is zero by default. The `use_mechvent_action` flag feeds in ventilation. | – |

**Why a memory, and why in the state?** The latent-only RSSM must squeeze every variable into z and h. A lab measured once at hour 3 decays from that representation long before hour 40. LOCF is optimal-ish for such slowly varying labs, and it beats the RSSM by 2–3× there. We considered two fixes:
1. A decoder skip connection that reads the raw context. This breaks the Markov/world-model property, because imagination would need the full history.
2. **Augmenting the state** with a deterministic memory (chosen). Imagination stays a pure function of s<sub>24</sub>.

`tests/test_rssm.py` checks that the decoder at hour *t* never sees x<sub>t</sub> through the memory, and that ages advance correctly during rollouts.

### Training objective

The total loss is a **masked filtering ELBO** over all 48 hours plus an **open-loop forecast likelihood** that matches the evaluation task.

$$
\mathcal{L} = \underbrace{\sum_{t=1}^{48}\Big[\sum_{d} m_{t,d}\,\log p(x_{t,d}\mid h_t,z_t,l_{t-1}) - \beta\,\mathrm{KL}_{\text{bal}}\big(q(z_t)\,\|\,p(z_t)\big)\Big]}_{\text{filtering ELBO (observed entries only)}} \;+\; \lambda\,\underbrace{\log \frac{1}{K}\sum_{k=1}^{K}\prod_{t=25}^{48}\prod_d p\big(x_{t,d}\mid s^{(k)}_t\big)^{m_{t,d}}}_{\text{open-loop mixture likelihood}}
$$

- **KL balancing** (α = 0.8, as in DreamerV2) trains the prior faster than it regularises the posterior. **Free nats** (1 per step) and a 10-epoch **β warm-up** prevent posterior collapse.
- **Open-loop term.** Filter to hour 24, sample K = 4 prior rollouts, and score hours 25–48 as a mixture. Without this term the prior is trained only one step ahead, but evaluation is 24 steps open-loop.
- **Optimisation.** AdamW (lr 1e-3, wd 1e-4), batch 64, gradient clip 10, and early stopping on validation open-loop NLL (K = 16, patience 15).
- **Forecast.** 100 rollouts give a Gaussian mixture, from which we report the mean, quantiles, exact mixture NLL and sample CRPS.

## Baselines

Every model implements the same interface, `predict(batch) → mean, var` (plus samples for mixtures), so evaluation code is identical across models.

| Model | Description |
|---|---|
| **Mean** | Per-variable training mean and variance. |
| **LOCF** | Last observation carried forward from the context, falling back to the mean. The per-horizon residual variance is shrunk toward a pooled variance (pseudo-count 30) so that rare labs get sane uncertainty. |
| **GRU** | Mask-aware GRU over [x·m, m, Δt], with static features setting h<sub>0</sub>. A direct 24-step Gaussian head with a **persistence skip** (last value, flag, age). |
| **Transformer** | Encoder over 24 hourly tokens plus a static token; decoder with 24 learned horizon queries using cross-attention. Same head and persistence skip. |
| **RSSM latent-only** | The proposed model without the memory (`persist_state: false`), as an ablation. |
| **Mortality GRU** | End-to-end GRU classifier on hours 0–24, as the downstream reference. |

The neural baselines get the **same last-value information** as the memory (persistence skip). The comparison isolates the *state-space* modelling, not access to the last value.

## Evaluation protocol

All metrics are computed on observed target entries in hours 25–48, in normalised units, per variable, per horizon, and aggregated:

- **MAE / RMSE.** Also reported per variable in original clinical units.
- **NLL.** Exact mixture NLL for the RSSM, and Gaussian NLL for everything else.
- **CRPS.** Closed form for Gaussians, sample-based for mixtures. A proper scoring rule for the whole distribution.
- **Coverage** of central 50% and 90% intervals, as a calibration check.
- **Macro** (mean over 36 variables, each variable counts equally) and **micro** (all observed entries) averages.
- **Mortality.** Test AUROC/AUPRC with 1,000× bootstrap 95% CIs. Each probe is an L2 logistic regression on frozen RSSM features, with C tuned on validation.

Learned models use 3 seeds (0, 1, 2) with deterministic cuDNN. Results are reported as mean ± std across seeds.

## Results

### Headline forecasting results (test set B, 4,000 stays)

<p align="center"><img src="assets/headline_results.png" width="100%" alt="Headline results"></p>

| Model | Seeds | MAE ↓ | NLL ↓ | CRPS ↓ | Cov. 50% | Cov. 90% |
|---|---|---|---|---|---|---|
| Mean | – | 0.740 | 1.379 | 0.527 | 0.526 | 0.917 |
| LOCF | – | 0.528 | 1.040 | 0.396 | 0.605 | 0.907 |
| GRU | 3 | 0.506 ± 0.001 | 1.217 ± 0.029 | 0.374 ± 0.001 | 0.517 | 0.854 |
| Transformer | 3 | 0.489 ± 0.002 | 0.956 ± 0.001 | 0.360 ± 0.002 | 0.573 | 0.901 |
| RSSM latent-only (ablation) | 3 | 0.632 ± 0.003 | 1.155 ± 0.003 | 0.454 ± 0.002 | 0.522 | 0.907 |
| **RSSM + memory (ours)** | 3 | **0.469 ± 0.001** | **0.848 ± 0.010** | **0.343 ± 0.001** | 0.554 | 0.901 |

Macro average over 36 variables, in normalised units. Micro averages rank the models the same way: MAE / NLL of 0.507 / 0.848 for ours, 0.522 / 0.951 for the Transformer, and 0.582 / 1.073 for LOCF. The gaps to the Transformer are about 10× the seed-to-seed spread.

### The memory fixes sparse labs without hurting dense vitals

<table>
<tr>
<td width="50%"><img src="assets/per_variable.png" alt="Per-variable MAE"></td>
<td width="50%"><img src="assets/mae_by_horizon.png" alt="MAE by horizon"><br><img src="assets/calibration.png" alt="Calibration"></td>
</tr>
<tr>
<td><sub><b>Per-variable MAE.</b> Hollow: latent-only RSSM. Blue: with memory. Bar: LOCF. On sparse labs the latent-only model is 2–3× worse than LOCF, while the memory model matches or beats it: Creatinine 0.205 vs 0.206, Bilirubin 0.283 vs 0.342, Platelets 0.315 vs 0.359. On dense vitals both RSSMs beat LOCF clearly.</sub></td>
<td><sub><b>Top: MAE by forecast horizon</b> (bands = ±1 std over seeds); the model is best from hour 2 onward; at hour 1 the GRU is marginally ahead (0.400 vs 0.406). <b>Bottom: interval coverage</b> vs nominal 50%/90% (dashed). The proposed model's 90% intervals are calibrated (0.901).</sub></td>
</tr>
</table>

Per-variable results for all 36 variables, in both normalised and clinical units, are in the [paper](paper/main.pdf) (Table 3) and `results/by_variable.csv`. The only variable where the Transformer is better is Cholesterol (0.557 vs 0.588), which is observed in under 1% of forecast cells.

### Qualitative comparison: what the memory changes

| RSSM + memory (ours) | RSSM latent-only (ablation) |
|---|---|
| ![](assets/forecasts_rssm.png) | ![](assets/forecasts_rssm_latent.png) |

Same four test patients. Look at the right-most column (Creatinine). Without the memory, the forecast drifts toward the population mean and ignores the patient's own measured level.

<details>
<summary>Transformer baseline forecasts for the same patients</summary>

![](assets/forecasts_transformer.png)

</details>

### Downstream: in-hospital mortality from the world-model state

<p align="center"><img src="assets/mortality.png" width="90%" alt="Mortality AUROC and AUPRC"></p>

| Features from hours 0–24 | AUROC | AUPRC |
|---|---|---|
| GRU classifier (supervised, end-to-end) | 0.826 ± 0.003 | 0.446 ± 0.007 |
| **RSSM + memory, linear probe on [h, z, l]** | 0.800 ± 0.012 | 0.419 ± 0.016 |
| RSSM latent-only, linear probe on [h, z] | 0.795 ± 0.002 | 0.400 ± 0.005 |
| RSSM + memory, linear probe on [h, z] only | 0.701 ± 0.021 | 0.290 ± 0.015 |

The world model is trained only to forecast physiology. A *linear* probe on its frozen state still comes within ~0.03 AUROC of a model trained for mortality alone. A side effect is also visible: once the memory exists, patient-level lab information moves out of (h, z) and into l. A fair probe therefore uses the full Markov state.

## Reproduce

### Setup

```bash
git clone https://github.com/Celestius29/icu-world-model.git && cd icu-world-model
# Python 3.10. Install PyTorch for your CUDA first (tested: torch 2.11.0+cu128), then:
pip install -r requirements.txt
pip install -e .
python -m pytest -q          # 13 unit tests: preprocessing, metrics, RSSM memory (no data needed)
```

### Data

Download sets A and B from [PhysioNet Challenge 2012](https://physionet.org/content/challenge-2012/1.0.0/) (open access) and unzip them into the repo root:

```
set-a/*.txt   set-b/*.txt
```

`scripts/download_outcomes.py` fetches `Outcomes-a.txt` / `Outcomes-b.txt` and validates them. All raw and processed data is git-ignored.

### Run everything

```bash
bash scripts/run_all.sh            # 3 seeds, ~4 h on an RTX 5070 laptop GPU
SEEDS="0" bash scripts/run_all.sh  # single seed
```

<details>
<summary>Step by step</summary>

```bash
python scripts/download_outcomes.py --data-root .
python scripts/preprocess.py --config configs/data.yaml        # -> data/processed/*.npz, docs/data_report.md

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

# tables, plots, README figures, paper
python scripts/make_table.py --split test
python scripts/plot_forecasts.py --models rssm rssm_latent transformer gru locf --seed 0
python scripts/make_readme_figures.py      # -> assets/*.png
python scripts/make_paper_assets.py --results results --out paper
cd paper && tectonic -X compile main.tex   # or pdflatex + bibtex
```

</details>

**Outputs.**
- `runs/<model>/seed<k>/` holds `best.pt`, `train_log.csv` and the resolved `config.yaml`.
- `results/metrics/` holds long-form metrics per variable, horizon and aggregate.
- `results/preds/` holds predictive means, variances and quantiles.
- `results/summary.csv`, `by_variable.csv`, `by_horizon.csv` and `mortality.csv` are the source of every number in this README and the paper.

**Determinism.** Python, NumPy and torch seeds are fixed, with deterministic cuDNN and seeded DataLoader generators. GPU results may still differ in the last digits across hardware.

## Repository layout

```
configs/            data, cleaning rules, model/training configs (YAML)
src/icuwm/
  data/             parse, clean, bin, split, normalise, dataset, report
  models/           baselines, GRU, Transformer, RSSM (+ memory), mortality GRU, heads, registry
  train/            training loop, losses (masked NLL, ELBO, mixture NLL), seeding/config utils
  eval/             metrics (MAE/RMSE/NLL/CRPS/coverage), forecast eval, mortality probes, plots
scripts/            download_outcomes, preprocess, train, evaluate, mortality, make_table,
                    plot_forecasts, make_paper_assets, make_readme_figures, run_all.sh
tests/              test_preprocess.py, test_metrics.py, test_rssm.py
docs/               cleaning_rules.md, data_report.md (generated)
paper/              main.tex, references.bib, figures/, tables/ (generated), main.pdf
assets/             README figures (generated by scripts/make_readme_figures.py)
runs/, results/     generated, git-ignored
```

## Design decisions and change log

| Date | Decision / change | Why |
|---|---|---|
| 2026-11-25 | MechVent kept as an input channel, excluded from targets (36 scored variables). | It is always 1 when recorded, so its information is in the mask. It is a natural future action input. |
| 2026-11-25 | Hourly mean binning; Urine summed; MechVent max. | Urine is a volume per interval; MechVent is an indicator. |
| 2026-11-25 | Val = 20% of set A, stratified on mortality (seed 42). Set B used only for final tests. | No leakage between patients or splits. |
| 2026-11-25 | Cleaning turns values into missing, never corrects them (e.g. pH 735 is dropped, not divided). | Avoids silent unit guesses. Every rule is logged with counts. |
| 2026-11-25 | Persistence skip added to the GRU and Transformer heads. | Without it the GRU lost to LOCF on sparse labs (macro MAE 0.656 vs 0.528). It also makes the baselines a fair comparison. |
| 2026-11-25 | LOCF per-horizon variances shrunk toward a pooled variance (pseudo-count 30). | Rare labs gave near-zero variances, pushing test NLL to 4.40 (now 1.04). Point forecasts are unchanged. |
| 2026-11-25 | **RSSM observation memory l<sub>t</sub>**; latent-only model kept as an ablation. | The latent-only RSSM was 2–3× worse than LOCF on sparse labs. The memory was chosen over a decoder skip because it keeps the model a Markov state-space model. |
| 2026-11-25 | GRU encoder uses stacked single-layer GRUs with explicit dropout. | See the cuDNN issue below. The semantics are identical. |
| 2026-11-25 | Mortality probes report both [h, z] and the full state [h, z, l]. | With the memory, a probe on [h, z] alone drops in AUROC, because the information moved into l. |
| 2026-11-26 | Paper draft in `paper/`; figures and tables generated from `results/`. | Every number in the paper traces to a result file. |
| 2026-11-26 | Claude Code extensions (see below). | Development tooling only. |
| 2026-11-29 | Public GitHub release: README figures (`scripts/make_readme_figures.py`, `assets/`), CI, license, citation file. | Make the project readable and reproducible for others. |

## Limitations and future work

- **Single dataset, 48-hour horizon.** Validation on MIMIC-IV / eICU and on longer horizons is the obvious next step.
- **Training weight is dominated by dense vitals.** The NLL is averaged over observed entries. Per-variable reweighting or a missingness-aware objective could help rare labs further.
- **The memory is frozen in imagination.** It carries values forward but does not extrapolate trends. A learned, decaying or trend-aware memory is a natural extension.
- **Actions are not yet used.** Conditioning on interventions (`use_mechvent_action`, then drugs and fluids) would turn the model into an interventional world model for "what-if" questions. That requires careful causal treatment.
- **Rare variables are noisy.** Cholesterol and troponins are observed in under 1% of forecast cells, so their per-variable metrics have high variance. Micro averages are reported alongside.
- **Engineering notes.**
  - RSSM test evaluation takes ~7 min per run, because the 100-component mixture metrics are computed on the CPU.
  - On Windows with torch 2.11 + cu128, `nn.GRU(num_layers>1, dropout>0)` makes Python exit with code 127 at shutdown. The encoder avoids that configuration.

## Citation and acknowledgements

```bibtex
@misc{icuworldmodel2026,
  title  = {Remembering What Was Measured: An Observation-Memory State-Space World Model
            for Probabilistic Forecasting of Irregular ICU Time Series},
  author = {Celestius29},
  year   = {2026},
  url    = {https://github.com/Celestius29/icu-world-model}
}
```

**Data.** Silva, I., Moody, G., Scott, D. J., Celi, L. A., & Mark, R. G. (2012). *Predicting in-hospital mortality of ICU patients: The PhysioNet/Computing in Cardiology Challenge 2012.* Computing in Cardiology, 39, 245–248. Also: Goldberger, A. L., et al. (2000). *PhysioBank, PhysioToolkit, and PhysioNet.* Circulation, 101(23), e215–e220. The data is not redistributed here.

**Related work** this builds on: PlaNet / RSSM (Hafner et al., 2019), DreamerV2 KL balancing (Hafner et al., 2021), GRU-D (Che et al., 2018), and proper scoring rules (Gneiting & Raftery, 2007). Full references are in the [paper](paper/main.pdf).

<details>
<summary>Development tooling (Claude Code extensions)</summary>

Two optional Claude Code extensions were used while developing this repo:

- **Karpathy guidelines** ([multica-ai/andrej-karpathy-skills](https://github.com/multica-ai/andrej-karpathy-skills), user scope). Four coding-discipline rules.
- **Graphify** (`.claude/skills/graphify/`, [Graphify-Labs/graphify](https://github.com/Graphify-Labs/graphify)). A code knowledge graph. Install the CLI with `uv tool install graphifyy --python 3.12`, then run `/graphify .` in Claude Code. `.graphifyignore` excludes all patient data, generated data, `runs/` and `results/`. Graphify's always-on hooks were deliberately not installed.

</details>

## License

Code: [MIT](LICENSE). The PhysioNet 2012 data is subject to its own [PhysioNet license](https://physionet.org/content/challenge-2012/1.0.0/) and is not included.
