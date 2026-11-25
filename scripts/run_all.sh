#!/usr/bin/env bash
# Full reproduction: data -> baselines -> RSSM -> evaluation -> tables/plots.
# Usage: bash scripts/run_all.sh            (seeds 0 1 2)
#        SEEDS="0" bash scripts/run_all.sh  (single seed)
set -euo pipefail
SEEDS=${SEEDS:-"0 1 2"}

python scripts/download_outcomes.py --data-root .
python scripts/preprocess.py --config configs/data.yaml
python -m pytest -q

for m in mean locf; do
  python scripts/evaluate.py --config configs/baselines/$m.yaml --split test
done

for s in $SEEDS; do
  for cfg in configs/baselines/gru.yaml configs/baselines/transformer.yaml configs/rssm.yaml configs/rssm_latent.yaml; do
    python scripts/train.py --config $cfg --seed $s
    python scripts/evaluate.py --config $cfg --seed $s --split test
  done
  python scripts/train.py --config configs/mortality_gru.yaml --seed $s
  python scripts/mortality.py --rssm configs/rssm.yaml configs/rssm_latent.yaml --gru configs/mortality_gru.yaml --seed $s
done

python scripts/make_table.py --split test
python scripts/plot_forecasts.py --models rssm rssm_latent transformer gru locf --seed 0

# paper: figures/tables from results/, then compile (needs Tectonic in tools/tectonic/, see README)
python scripts/make_paper_assets.py --results results --out paper
if [ -x tools/tectonic/tectonic.exe ] || command -v tectonic >/dev/null; then
  (cd paper && { ../tools/tectonic/tectonic.exe -X compile main.tex 2>/dev/null || tectonic -X compile main.tex; })
fi
