<div align="center">

# Remembering What Was Measured

### An observation-memory state-space world model for probabilistic forecasting of irregular ICU time series

[![tests](https://github.com/Celestius29/icu-world-model/actions/workflows/tests.yml/badge.svg)](https://github.com/Celestius29/icu-world-model/actions/workflows/tests.yml)
![python](https://img.shields.io/badge/python-3.10-blue)
![pytorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c)
![license](https://img.shields.io/badge/license-MIT-green)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25523427.svg)](https://doi.org/10.5281/zenodo.25523427)

**[Paper (PDF)](paper/main.pdf)** · [Method](#method) · [Results](#results) · [Reproduce](#reproduce)

</div>

<p align="center">
  <img src="assets/forecasts_rssm.png" width="100%" alt="RSSM forecasts for four held-out ICU patients">
</p>
<p align="center"><sub><b>Probabilistic forecasts from the proposed model for four held-out ICU patients.</b> The model sees hours 0–24 (grey dots) and forecasts hours 25–48. It draws 100 sampled futures, shown as the median and 50%/90% intervals. Open circles are measurements it never saw. Note Creatinine: one lab value taken many hours earlier is remembered and carried forward with appropriate uncertainty.</sub></p>

---

## TL;DR

- **Problem.** ICU time series are irregular and mostly missing: about **80% of hourly cells are empty**, and many labs are measured once a day or less. We want *calibrated probabilistic forecasts* of a patient's next 24 hours from their first 24 hours.
- **Finding.** A standard recurrent state-space world model (RSSM, as in Dreamer/PlaNet) forecasts dense vital signs well. On sparse labs, however, it is **2–3× worse than simply carrying the last value forward**. Its compressed latent state *forgets* a value measured once, many hours earlier.
- **Fix.** Add a deterministic **observation memory** `l_t` to the Markov state. It holds each variable's last value, whether one exists, and its age. Observations update it during filtering, and it stays frozen during imagination. The model remains a proper state-space world model.
- **Result.** On the held-out PhysioNet 2012 set B (4,000 stays, 5 seeds), the model has the lowest macro MAE **0.468**, NLL **0.844** and CRPS **0.342** of all models compared, including GRU-D, mTAN-style, DeepAR-style and 5-member deep ensembles. The strongest baseline, a Transformer ensemble, reaches 0.479 / 0.885 / 0.354; the margins are small, but patient-level bootstrap intervals of the paired differences exclude zero. The 90% intervals are calibrated (coverage 0.900).
- **Not solved.** The memory stores a level. Like every baseline, the model forecasts nearly flat trajectories for individual patients whose vitals keep rising.
- **Representation probe.** A linear probe on the frozen 24-hour state (including the memory) predicts in-hospital mortality with **AUROC 0.802**, without any mortality training; on the latent components alone it reaches only 0.713. A GRU trained end-to-end for mortality reaches 0.825.

## Contents

1. [Motivation](#motivation)
2. [Data and task](#data-and-task)
3. [Method](#method)
4. [Baselines](#baselines)
5. [Evaluation protocol](#evaluation-protocol)
6. [Results](#results)
7. [Reproduce](#reproduce)
8. [Repository layout](#repository-layout)
9. [Limitations and future work](#limitations-and-future-work)
10. [Citation and acknowledgements](#citation-and-acknowledgements)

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
| **GRU-D** | GRU-D cell (Che et al., 2018): learned input decay toward the training mean and hidden-state decay, both driven by Δt. Same head, persistence skip and training settings as the GRU, so the comparison isolates the decay mechanism. |
| **mTAN** | mTAN-style encoder-decoder (Shukla & Marlin, 2021): per-variable masked multi-time attention onto 24 reference times, a bidirectional GRU, and time attention to each forecast hour. Same head and persistence skip. |
| **DeepAR-style AR GRU** | Autoregressive GRU (Salinas et al., 2020) trained one step ahead. Missing inputs are filled with the model's own samples (mask flag 0), and forecasts are 100 sampled rollouts scored as a mixture, like the RSSM. Same persistence skip. |
| **Deep ensembles** | Equal-weight mixtures of 5 independently trained GRUs or Transformers (Lakshminarayanan et al., 2017), built from saved predictions. |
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

Learned models use 5 seeds (0–4) with deterministic cuDNN. Results are reported as mean ± std across seeds. `scripts/paper_analysis.py` adds 95% patient-level bootstrap intervals (1,000 resamples of the test patients) for every model and for the paired differences against the memory RSSM, plus error by context-window trend.

## Results

### Headline forecasting results (test set B, 4,000 stays)

<p align="center"><img src="assets/headline_results.png" width="100%" alt="Headline results"></p>

| Model | Seeds | MAE ↓ | NLL ↓ | CRPS ↓ | Cov. 50% | Cov. 90% |
|---|---|---|---|---|---|---|
| Mean | – | 0.740 | 1.379 | 0.527 | 0.526 | 0.916 |
| LOCF | – | 0.528 | 1.040 | 0.396 | 0.605 | 0.907 |
| GRU | 5 | 0.505 ± 0.001 | 1.174 ± 0.062 | 0.374 ± 0.001 | 0.523 | 0.859 |
| GRU-D | 5 | 0.507 ± 0.001 | 1.217 ± 0.033 | 0.375 ± 0.001 | 0.512 | 0.850 |
| Transformer | 5 | 0.488 ± 0.002 | 0.955 ± 0.002 | 0.359 ± 0.002 | 0.571 | 0.900 |
| mTAN-style | 5 | 0.482 ± 0.003 | 0.947 ± 0.009 | 0.354 ± 0.002 | 0.566 | 0.898 |
| DeepAR-style AR GRU | 5 | 0.492 ± 0.002 | 0.947 ± 0.011 | 0.363 ± 0.003 | 0.591 | 0.917 |
| GRU ensemble (5) | – | 0.495 | 0.994 | 0.366 | 0.541 | 0.880 |
| Transformer ensemble (5) | – | 0.479 | 0.885 | 0.354 | 0.583 | 0.911 |
| RSSM latent-only (ablation) | 5 | 0.632 ± 0.002 | 1.154 ± 0.003 | 0.454 ± 0.002 | 0.524 | 0.908 |
| **RSSM + memory (ours)** | 5 | **0.468 ± 0.002** | **0.844 ± 0.009** | **0.342 ± 0.002** | 0.548 | 0.900 |

Macro average over 36 variables, in normalised units, from `results/summary.csv`. Micro averages rank the models the same way on MAE: 0.506 for ours, 0.514 for the Transformer ensemble and 0.582 for LOCF. Paired bootstrap differences against the Transformer ensemble (ours minus it): MAE −0.012 [−0.014, −0.009], NLL −0.041 [−0.053, −0.028], CRPS −0.011 [−0.013, −0.010] (`results/analysis/paper_analysis.json`).

<p align="center"><img src="assets/paired_differences.png" width="100%" alt="Paired bootstrap differences against every model"></p>

### The memory fixes sparse labs without hurting dense vitals

<table>
<tr>
<td width="50%"><img src="assets/per_variable.png" alt="Per-variable MAE"></td>
<td width="50%"><img src="assets/mae_by_horizon.png" alt="MAE by horizon"><br><img src="assets/calibration.png" alt="Calibration"></td>
</tr>
<tr>
<td><sub><b>Per-variable MAE.</b> Hollow: latent-only RSSM. Blue: with memory. Bar: LOCF. On sparse labs the latent-only model is 2–3× worse than LOCF, while the memory model matches or beats it: Creatinine 0.205 vs 0.206, Bilirubin 0.284 vs 0.342, Platelets 0.316 vs 0.359 (5-seed means). On dense vitals both RSSMs beat LOCF clearly.</sub></td>
<td><sub><b>Top: MAE by forecast horizon</b> (bands = ±1 std over seeds); the model has the lowest micro MAE at 22 of 24 forecast hours; at hours 1–2 the DeepAR-style model is ahead (hour 1: 0.378 vs 0.407). <b>Bottom: interval coverage</b> vs nominal 50%/90% (dashed). The proposed model's 90% intervals are calibrated (0.900 macro).</sub></td>
</tr>
</table>

Per-variable results for all 36 variables, with the number of observed test cells behind each, are in the [paper](paper/main.pdf) (Appendix A) and `results/by_variable.csv`. The Transformer ensemble has lower MAE than ours on 4 variables: BUN, Creatinine, Platelets and Cholesterol (the last has only 45 observed test cells).

### Trends in the context window

Grouping (patient, variable) pairs by the slope of their first-24-hour observations shows that short-term trends partly *reverse* on average (rising: −0.173, falling: +0.150 from the last value, normalised units). The learned models anticipate this, and the memory RSSM has the lowest MAE in the falling, stable and rising groups, but every model is worse on trending than on stable patients, and none continues the trend for individual patients whose vitals keep rising (bottom row of the paper's Figure 3).

### Ablations (3 seeds each, test set)

| Variant | MAE | NLL | Sparse-lab MAE | Selected epochs |
|---|---|---|---|---|
| RSSM + memory (main model, seeds 0–2) | 0.469 | 0.848 | 0.319 | 19, 54, 55 |
| No open-loop loss (λ = 0) | 0.507 | 1.251 | 0.346 | 1, 1, 1 |
| Memory as decoder input only (no `last +` anchor) | 0.488 | 0.890 | 0.369 | 53, 35, 66 |
| No memory (latent only) | 0.632 | 1.155 | 0.728 | 63, 85, 51 |

Without the open-loop loss, the validation forecast NLL rises from 1.70 to 6.35 as the ELBO trains, so early stopping keeps epoch 1 for every seed: the prior is never trained to produce useful rollouts. Feeding the memory to the decoder without anchoring the mean at the remembered value keeps most of the gain over the latent-only model but loses its edge over persistence on sparse labs (0.369 vs LOCF's 0.360). All paired bootstrap differences exclude zero (`results/analysis/ablations.json`, `scripts/ablation_analysis.py`). The age/flag components and the rollout count K were not ablated.

<p align="center"><img src="assets/ablations.png" width="100%" alt="Ablation differences with bootstrap intervals"></p>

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

| Features from hours 0–24 (5 seeds) | AUROC | AUPRC |
|---|---|---|
| GRU classifier (supervised, end-to-end) | 0.825 ± 0.003 | 0.446 ± 0.005 |
| **RSSM + memory, linear probe on [h, z, l]** | 0.802 ± 0.010 | 0.421 ± 0.014 |
| RSSM latent-only, linear probe on [h, z] | 0.798 ± 0.006 | 0.401 ± 0.007 |
| RSSM + memory, linear probe on [h, z] only | 0.713 ± 0.025 | 0.296 ± 0.019 |

The world model is trained only to forecast physiology. A *linear* probe on its frozen state comes within ~0.02 AUROC of a model trained for mortality alone. Once the memory exists, patient-level lab information moves out of (h, z) and into l, so a fair probe uses the full state. This is a representation probe, not a clinical mortality model.

## Reproduce

### Setup

```bash
git clone https://github.com/Celestius29/icu-world-model.git && cd icu-world-model
# Python 3.10. Install PyTorch for your CUDA first (tested: torch 2.11.0+cu128), then:
pip install -r requirements.txt
pip install -e .
python -m pytest -q          # unit tests: preprocessing, metrics, RSSM memory, infrastructure, baselines (no data needed)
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

`run_all.sh` covers the original models. The full set reported above (all baselines, 5 seeds, ensembles, 5-seed mortality) is run by the queues `configs/queues/phase0.yaml`, `phase1.yaml`, `phase2.yaml`, `mortality5.yaml` and `phase3a.yaml` (ablations).

**Crash-safe runs.** Long runs go through a resumable queue. Each job is a subprocess.
Re-running the queue skips finished jobs (done markers: `summary.json` for training,
`results/metrics/<tag>.json` for evaluation), and interrupted training resumes from `last.pt`.
GPU and RAM failures are classified, retried (OOM retries halve the inference chunk) and
logged to `logs/queue/events.jsonl` with `nvidia-smi`, RAM and Windows WHEA/driver snapshots.

```bash
python scripts/run_queue.py configs/queues/phase0.yaml --dry-run   # show done / todo
python scripts/run_queue.py configs/queues/phase0.yaml             # run (resumable)
```

**Verify on another machine (no GPU).** Every metric is recomputed from the saved
predictions, and then the tables and paper assets are rebuilt:

```bash
python scripts/verify.py                 # or: make verify   -> results/verify_report.json (~20 min, CPU)
python scripts/verify.py --no-bootstrap  # skip re-running the patient bootstrap
```

`verify.py` also rebuilds `results/analysis/data_facts.json` (dataset counts, cleaning facts, parameter counts) and `results/analysis/paper_analysis.json` (bootstrap intervals, paired differences, per-variable cell counts, trend strata). `scripts/make_paper_assets.py` turns these into `paper/tables/*.tex`, including `numbers.tex`, which defines a LaTeX macro for every number quoted in the paper text.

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
cd .. && python scripts/make_arxiv.py      # -> paper/arxiv_submission.zip (tex + bbl + figures) and abstract.txt
cd paper/cmpb && tectonic -X compile main.tex && tectonic -X compile supplementary.tex && cd ../..   # journal version (CMPB)
python scripts/check_cmpb.py               # abstract, keyword, highlight and reference limits
```

</details>

**Outputs.**
- `runs/<model>/seed<k>/` holds `best.pt`, `last.pt` (resume state), `train_log.csv`, `summary.json` and the resolved `config.yaml`.
- `results/store/<model>_seed<k>_<split>.npz` is the prediction store. It holds the predictive mean and variance (float32) and quantiles (float16) on the full grid, and the targets and (for the RSSM) all 100 mixture components (float16) on observed cells. Every metric is computed from it.
- `results/metrics/<tag>.json` (and `.csv`) holds long-form metrics per variable, horizon and aggregate.
- `results/summary.csv`, `by_variable.csv`, `by_horizon.csv` and `mortality.csv` are the source of every number in this README and the paper.

**Determinism.** Python, NumPy and torch seeds are fixed, with deterministic cuDNN and seeded DataLoader generators. GPU results may still differ in the last digits across hardware. Retraining the main model from scratch on the original machine reproduced it bit for bit; see [docs/audit.md](docs/audit.md), which also documents which design decisions were made while test numbers were visible and re-checks each on validation data.

## Repository layout

```
configs/            data, cleaning rules, model/training configs (YAML)
src/icuwm/
  data/             parse, clean, bin, split, normalise, dataset, report
  models/           baselines, GRU, GRU-D, Transformer, mTAN, DeepAR, ensembles, RSSM (+ memory),
                    mortality GRU, heads, registry
  train/            training loop, losses (masked NLL, ELBO, mixture NLL), seeding/config utils
  eval/             metrics (MAE/RMSE/NLL/CRPS/coverage), prediction store, flat scoring, patient bootstrap,
                    mortality probes, plots
  utils/            atomic (crash-safe) file writes
scripts/            download_outcomes, preprocess, train, evaluate, run_queue, verify, mortality,
                    make_table, summary_report, data_facts, paper_analysis, ablation_analysis,
                    keep_awake, plot_forecasts,
                    make_paper_assets, make_readme_figures, make_arxiv, check_cmpb, run_all.sh
configs/queues/     job lists for scripts/run_queue.py
tests/              test_preprocess.py, test_metrics.py, test_rssm.py, test_infra.py, test_baselines.py
docs/               cleaning_rules.md, data_report.md (generated), audit.md, audit_tables.md (generated)
paper/              main.tex, references.bib, figures/, tables/ (generated), main.pdf (arXiv preprint)
paper/cmpb/         journal version for Computer Methods and Programs in Biomedicine: main.tex (elsarticle,
                    shares tables/, figures/ and references with the preprint), supplementary.tex/.pdf
                    (per-variable results, bootstrap intervals, hyperparameters, test-exposure history,
                    trend analysis, implementation details); main text kept under CMPB's 3,500 words
                    highlights.txt, main.pdf
assets/             README figures (generated by scripts/make_readme_figures.py)
runs/, results/     generated; only the aggregate metrics in results/ (summary, by_variable, by_horizon,
                    mortality, metrics_long CSVs and analysis/*.json) are published, prediction stores stay local
```

## Limitations and future work

- **Scope.** One dataset and a 48-hour window. MIMIC-IV / eICU and longer horizons are next.
- **Rare labs.** Dense vitals dominate the training loss, and labs seen in under 1% of cells have noisy metrics.
- **Frozen memory.** It carries a level forward; any trend must come from the latent dynamics, which miss patients whose trends continue.
- **Baselines.** CSDI, TimeGrad and GRU-ODE-Bayes were not run (compute); baselines were not tuned.
- **Ablations.** The open-loop loss and the anchored decoder were ablated (3 seeds); the memory's age/flag parts and the rollout count K were not.
- **Test-set exposure.** Early in development, test scores were visible when three design decisions were made (persistence skip, LOCF variance shrinkage, the observation memory). All three were re-checked on validation only and hold by wide margins; all later selection used validation only. Details: [docs/audit.md](docs/audit.md).
- **No actions yet.** Conditioning on interventions (ventilation, drugs) would enable "what-if" forecasts.

## Citation and acknowledgements

**Authors:** Nilanjan Mitra ([nilanjanm29@gmail.com](mailto:nilanjanm29@gmail.com)) and Sunita Dhavale (supervisor), Defence Institute of Advanced Technology (DIAT), Pune, India

```bibtex
@misc{icuworldmodel2026,
  title  = {Remembering What Was Measured: An Observation-Memory State-Space World Model
            for Probabilistic Forecasting of Irregular ICU Time Series},
  author = {Mitra, Nilanjan and Dhavale, Sunita},
  year   = {2026},
  url    = {https://github.com/Celestius29/icu-world-model},
  doi    = {10.5281/zenodo.25523427}
}
```

**Data.** Silva, I., Moody, G., Scott, D. J., Celi, L. A., & Mark, R. G. (2012). *Predicting in-hospital mortality of ICU patients: The PhysioNet/Computing in Cardiology Challenge 2012.* Computing in Cardiology, 39, 245–248. Also: Goldberger, A. L., et al. (2000). *PhysioBank, PhysioToolkit, and PhysioNet.* Circulation, 101(23), e215–e220. The data is not redistributed here.

**Related work** this builds on: PlaNet / RSSM (Hafner et al., 2019), DreamerV2 KL balancing (Hafner et al., 2021), GRU-D (Che et al., 2018), and proper scoring rules (Gneiting & Raftery, 2007). Full references are in the [paper](paper/main.pdf).

<details>
<summary>Development tooling (Claude Code extensions)</summary>

Three optional Claude Code extensions were used while developing this repo:

- **Karpathy guidelines** ([multica-ai/andrej-karpathy-skills](https://github.com/multica-ai/andrej-karpathy-skills), user scope). Four coding-discipline rules.
- **Humanizer** ([blader/humanizer](https://github.com/blader/humanizer), user scope, MIT). Editing rules for removing AI writing patterns from prose; run with `/humanizer`.
- **Graphify** (`.claude/skills/graphify/`, [Graphify-Labs/graphify](https://github.com/Graphify-Labs/graphify)). A code knowledge graph. Install the CLI with `uv tool install graphifyy --python 3.12`, then run `/graphify .` in Claude Code. `.graphifyignore` excludes all patient data, generated data, `runs/` and `results/`. Graphify's always-on hooks were deliberately not installed.

</details>

## License

Code: [MIT](LICENSE). The PhysioNet 2012 data is subject to its own [PhysioNet license](https://physionet.org/content/challenge-2012/1.0.0/) and is not included.
