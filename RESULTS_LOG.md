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
