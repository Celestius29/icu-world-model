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
