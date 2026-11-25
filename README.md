# icuwm: probabilistic latent dynamics for ICU trajectories (PhysioNet 2012)

Research codebase for forecasting ICU patient trajectories with a variational
latent dynamics model (RSSM-style "world model"), compared against LOCF / mean /
GRU / Transformer baselines on the PhysioNet/CinC Challenge 2012 data.

**Task.** Observe hours 0-24 of the stay, forecast hours 25-48 for 36 variables;
metrics are computed on observed entries only.

## Setup

```bash
pip install -r requirements.txt
pip install -e .
```

Reproduction commands are documented below as the pipeline is built.
