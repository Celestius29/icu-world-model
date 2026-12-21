# Results log

One entry per phase of the TMLR revision (see PLAN.md). Numbers are not typed here by
hand: each entry points to the generated file that holds them.

## Phase 0: Infrastructure and audit (2026-12-09)

Added
- Prediction store (`results/store/*.npz`) and flat scoring from it. Every metric is now computed from saved predictions.
- Resumable training (`last.pt`), atomic writes, a resumable queue (`scripts/run_queue.py`) with GPU/RAM error logging, and `scripts/verify.py` / `make verify`.
- `docs/audit.md`: code audit, test-exposure history, reproduction and determinism.

Runs (queue `configs/queues/phase0.yaml`, two passes; 0 job failures. No GPU-driver or WHEA events during the runs. The queue-start check found 2 unexpected-shutdown events (Kernel-Power 41) in the preceding 24 h, from earlier crashes; see `logs/queue/events.jsonl`)
- Re-evaluated all 18 existing checkpoints plus Mean and LOCF on val and test.
- Retrained RSSM + memory seed 0 from scratch (`runs_repro/`).
- Val-only audit variants: GRU and Transformer without the persistence skip (3 seeds each), LOCF without variance shrinkage.

Findings (numbers in `docs/audit_tables.md` and `results/audit/phase0.json`)
- The headline test 3-seed means reproduce. 19 of 20 legacy metric files reproduce: MAE is identical, NLL is within float16 storage error, CRPS/coverage within Monte Carlo error. One legacy val file (`rssm_latent_seed0_val`, never used) does not reproduce; see audit Section 3.
- Training is bit-for-bit deterministic on this machine (same val curve, best epoch and test metrics).
- Three design decisions had been made with test numbers visible: persistence skip, LOCF shrinkage, observation memory. All three also win clearly on val.
- `python scripts/verify.py`: 35 stores checked, 0 problems. The regenerated paper tables are byte-identical to the committed ones.

## Phase 1: Baselines (2026-12-11)

Added
- GRU-D (`models/grud.py`): a GRU-D cell inside the GRU baseline (same head, persistence skip and training settings), so the comparison isolates the decay mechanism.
- DeepAR-style AR GRU (`models/deepar.py`): one-step-ahead training; missing inputs are filled with the model's own samples (mask 0); 100-rollout mixture forecasts scored like the RSSM; early stopping on the open-loop val NLL.
- mTAN-style encoder-decoder (`models/mtan.py`). It was optional; one step obviously fits in 8 GB on 24 hourly bins, so it is included.
- Deep ensembles of GRU and Transformer (`models/ensemble.py`): 5 seeds each, built from the prediction stores without a GPU. CRPS/coverage use 80 draws per member (400 total, as for the RSSM).
- `tests/test_baselines.py`: shapes, values at masked entries ignored, no leakage from hours 24-47, GRU-D decay gradients, ensemble mixture moments.
- No new config was tuned: all use the GRU/Transformer training settings.

Runs (queue `configs/queues/phase1.yaml`, 61 jobs, 0 failures)
- GRU-D, mTAN, DeepAR: 5 seeds each, val and test.
- GRU and Transformer seeds 3-4 (needed as ensemble members; moved here from Phase 2).
- The queue was paused once at your request (DeepAR seed 1, epoch 14) and resumed from `last.pt`.

Findings (numbers in `docs/summary_tables.md` as of commit 484ad00, `results/summary/summary_{val,test}.csv`; regenerate with `scripts/summary_report.py`)
- RSSM + memory (3 seeds so far) is still best on macro MAE, NLL and CRPS on val and on test against every new baseline. The Transformer ensemble comes closest on NLL; mTAN comes closest among single models on MAE/CRPS.
- GRU-D is no better than the GRU: with the shared persistence skip, input/hidden decay adds nothing measurable here.
- The DeepAR-style AR GRU has 90% coverage close to nominal and sparse-lab MAE on a par with the Transformer ensemble, but its overall macro MAE is behind mTAN, the Transformer and the RSSM.
- `make_table.py` now averages all available seeds, so the GRU/Transformer rows of the regenerated paper tables are 5-seed means. The paper prose still quotes the 3-seed numbers; Phase 8 regenerates the text.

## Phase 2: Seeds 0-4 (2026-12-11)

Runs (queue `configs/queues/phase2.yaml`, 12 jobs, 0 failures): seeds 3-4 of RSSM + memory and RSSM latent-only, val and test. Every model now has 5 seeds; ensembles have 5 members.

Changed
- `scripts/phase1_report.py` -> `scripts/summary_report.py` (writes `docs/summary_tables.md`, `results/summary/`). `verify.py` now also rebuilds these tables.

Findings (numbers in `docs/summary_tables.md`)
- With 5 seeds, RSSM + memory is still best on macro MAE, NLL, CRPS and sparse-lab MAE on val and on test. The test-set headline moves only slightly from the 3-seed means.
- The seed spread of RSSM + memory is small next to its gaps to the nearest baselines on MAE and NLL. Formal paired tests and bootstrap CIs come in Phase 5.
- `python scripts/verify.py`: 85 stores checked, 0 problems.

## Paper revision after external review (2026-12-21)

Requested outside the phase plan: apply an external reviewer's comments on the preprint. Not a phase; Phases 3-8 are unchanged.

Runs (queue `configs/queues/mortality5.yaml`, 0 failures)
- Mortality GRU seeds 3-4 and the mortality probes for seeds 3-4, so `results/mortality.csv` is now 5 seeds.

Added
- `src/icuwm/eval/bootstrap.py`: patient-level bootstrap of seed-averaged macro metrics from the prediction stores (same replicates for every model, so paired differences are valid).
- `scripts/paper_analysis.py` -> `results/analysis/paper_analysis.json`: 95% bootstrap intervals (1,000 replicates) for MAE / NLL / CRPS / sparse-lab MAE; paired differences vs the memory RSSM; per-variable observed test-cell counts; error by context-window trend (falling / stable / rising, tertiles of the validation slopes).
- `scripts/data_facts.py` -> `results/analysis/data_facts.json`: dataset counts, missingness, pH and temperature cleaning facts, parameter counts, RSSM epoch time.
- `scripts/make_paper_assets.py`: new tables (paired, bootstrap, trends, baseline hyperparameters), observed-cell counts in the per-variable table, all 11 models in the main table, and `paper/tables/numbers.tex`, a macro for every number quoted in the paper text. Negative numbers are typeset with a real minus sign.
- `scripts/verify.py` also re-runs `data_facts.py` and `paper_analysis.py` (`--no-bootstrap` to skip the ~15-min bootstrap).

Paper (`paper/main.tex`)
- Every number in the prose is now a generated macro; no hand-typed results remain.
- Rewritten abstract, introduction and contributions; related-work gap paragraph; design rationale (deterministic memory, 24/24 h, K = 4/16/100) and a scoped Markov statement; ELBO vs open-loop explanation; data access and pH note; probe details; expanded limitations; scoped discussion and conclusion; version line.
- Removed the incorrect claim that set B was used "only for the final evaluation" (see `docs/audit.md`). The test-exposure disclosure itself is still waiting for the user's decision.

Findings
- Memory RSSM vs the best baseline on val (Transformer ensemble), test, paired bootstrap: MAE -0.012 [-0.014, -0.009], NLL -0.041 [-0.053, -0.028], CRPS -0.011 [-0.013, -0.010]. All paired intervals against every baseline exclude 0.
- Per variable, the Transformer ensemble beats the memory RSSM on BUN, Creatinine, Platelets and Cholesterol (45 test cells). The old "35 of 36 variables" claim (vs the single Transformer, 3 seeds) no longer holds against the ensemble.
- Trends: short-term context trends partly reverse on average (rising -0.173, falling +0.150 from the last value). The learned models anticipate this (memory RSSM mean residual -0.012 rising, +0.046 falling) and the memory RSSM has the lowest MAE in all three groups. The earlier draft claim that trends continue and models undershoot was wrong at the population level and was not used.
- Mortality, 5 seeds: full-state probe 0.802 +/- 0.010, latent-only RSSM 0.798, memory RSSM latent components 0.713, supervised GRU 0.825.
- At forecast hours 1-2 the DeepAR-style model has the lowest micro MAE; the memory RSSM is lowest at the other 22.

## Phase 3a: Two ablations, 3 seeds (2026-12-22)

Reduced from the planned Phase 3 with the user's agreement: only the two ablations a reviewer is most likely to ask for, 3 seeds each. Age/flag ablations and K in {1, 16} are deferred.

Added
- `rssm.py`: `mem_offset` flag (default true = main model). With `mem_offset: false` the memory is a decoder input only, without the `last +` anchor. With `lambda_open: 0` the open-loop term is still computed and logged, without gradients.
- `configs/ablations/{no_open,input_only}.yaml`, queue `configs/queues/phase3a.yaml` (18 jobs, 0 failures).
- `scripts/ablation_analysis.py` -> `results/analysis/ablations.json` (seeds 0-2 for every variant, including the main model; per-seed macro metrics; paired patient-bootstrap differences on test; validation curves). Run by `verify.py` unless `--no-bootstrap`.
- `make_paper_assets.py`: `paper/tables/ablations.tex` and `\Abl...` macros. Paper: ablation paragraph and table in Results; method, discussion and limitations updated.
- `tests/test_rssm.py::test_ablation_flags`; `scripts/keep_awake.py` (copied from the scratchpad so it survives cleanups).

Findings (test, seeds 0-2, variant minus main model, 95% bootstrap CI)
- No open-loop loss: the validation forecast NLL rises from 1.70 (epoch 1) to 6.35 (epoch 16), so early stopping selects epoch 1 for all seeds. MAE +0.039 [+0.036, +0.041], NLL +0.403 [+0.378, +0.427]. The ELBO alone does not train the prior to forecast.
- Memory as decoder input only: MAE +0.019 [+0.014, +0.024], NLL +0.042 [+0.027, +0.058], sparse-lab MAE +0.051 [+0.044, +0.058]. It keeps most of the gain over latent-only (sparse-lab 0.369 vs 0.728) but is slightly worse than LOCF on sparse labs (0.360).
