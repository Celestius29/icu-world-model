"""Phase-0 report: reproduction of the legacy results, training determinism, and val
re-checks of decisions made while test numbers were visible.

Usage:  python scripts/phase0_report.py
Reads   results/legacy_v1/{metrics/*.csv, summary.csv}, results/metrics/*.json,
        results_repro/metrics/*.json, runs*/<model>/seed*/train_log.csv
Writes  results/audit/phase0.json and docs/audit_tables.md (generated; do not edit).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from icuwm.utils.io import atomic_write_json, atomic_write_text

ROOT = Path(__file__).resolve().parents[1]
RES, LEG, REP = ROOT / "results", ROOT / "results" / "legacy_v1", ROOT / "results_repro"
HEAD = ["mae", "rmse", "nll", "crps", "cover50", "cover90"]
# the labs named in the original decision (README decision log, commit 03064f7)
SPARSE = ["Creatinine", "Platelets", "BUN", "ALP", "ALT", "AST", "Bilirubin", "Albumin"]


def rows_json(path: Path) -> pd.DataFrame:
    d = pd.DataFrame(json.load(open(path))["rows"])
    d["horizon"] = d["horizon"].astype(str)
    return d


def headline(df: pd.DataFrame, avg="all_macro") -> dict:
    d = df[(df.variable == avg) & (df.horizon.astype(str) == "all")]
    return d.set_index("metric")["value"].to_dict()


def per_var(df: pd.DataFrame, metric: str) -> pd.Series:
    d = df[(df.horizon.astype(str) == "all") & (df.metric == metric)
           & ~df.variable.str.startswith("all_")]
    return d.set_index("variable")["value"]


def reproduction() -> tuple[list, dict]:
    out = []
    for f in sorted((LEG / "metrics").glob("*.csv")):
        new = RES / "metrics" / f"{f.stem}.json"
        if not new.exists():
            out.append({"tag": f.stem, "status": "missing"})
            continue
        old_df = pd.read_csv(f, dtype={"horizon": str})
        new_df = rows_json(new)
        for avg in ("all_macro", "all_micro"):
            o, n = headline(old_df, avg), headline(new_df, avg)
            out.append({"tag": f.stem, "average": avg,
                        **{f"{m}_old": o.get(m) for m in HEAD}, **{f"{m}_new": n.get(m) for m in HEAD},
                        **{f"{m}_absdiff": abs(o[m] - n[m]) for m in HEAD if m in o and m in n}})
        key = ["variable", "horizon", "metric"]
        j = old_df.merge(new_df, on=key, suffixes=("_old", "_new"))
        j["d"] = (j.value_old - j.value_new).abs()
        out[-1]["max_absdiff_any_row"] = j.groupby("metric").d.max().to_dict()
    # 3-seed means against the legacy summary (the paper's headline numbers)
    leg = pd.read_csv(LEG / "summary.csv")
    seeds = {}
    for model in ["gru", "transformer", "rssm_latent", "rssm"]:
        fs = [RES / "metrics" / f"{model}_seed{s}_test.json" for s in range(3)]
        if not all(f.exists() for f in fs):
            continue
        hs = [headline(rows_json(f)) for f in fs]
        lrow = leg[(leg.model == model) & (leg.average == "all_macro")].iloc[0]
        seeds[model] = {m: {"legacy_mean": float(lrow[f"{m}_mean"]),
                            "new_mean": float(np.mean([h[m] for h in hs])),
                            "new_std": float(np.std([h[m] for h in hs], ddof=1))} for m in HEAD}
    return out, seeds


def determinism() -> dict:
    out = {}
    for split in ("val", "test"):
        a, b = RES / "metrics" / f"rssm_seed0_{split}.json", REP / "metrics" / f"rssm_seed0_{split}.json"
        if a.exists() and b.exists():
            ha, hb = headline(rows_json(a)), headline(rows_json(b))
            out[split] = {m: {"original": ha[m], "retrained": hb[m], "absdiff": abs(ha[m] - hb[m])} for m in HEAD}
    la, lb = ROOT / "runs/rssm/seed0/train_log.csv", ROOT / "runs_repro/rssm/seed0/train_log.csv"
    if la.exists() and lb.exists():
        a, b = pd.read_csv(la), pd.read_csv(lb)
        n = min(len(a), len(b))
        out["train_log"] = {"epochs_original": len(a), "epochs_retrained": len(b),
                            "best_epoch_original": int(a.val_score.idxmin() + 1),
                            "best_epoch_retrained": int(b.val_score.idxmin() + 1),
                            "max_abs_val_score_diff_common_epochs":
                                float((a.val_score[:n] - b.val_score[:n]).abs().max())}
    return out


def val_mean(model: str, seeds, metric: str, avg="all_macro"):
    fs = [RES / "metrics" / f"{model}_seed{s}_val.json" for s in seeds]
    if not all(f.exists() for f in fs):
        return None
    v = [headline(rows_json(f), avg)[metric] for f in fs]
    return {"mean": float(np.mean(v)), "per_seed": v}


def val_rechecks() -> dict:
    s3 = [0, 1, 2]
    out = {}
    out["locf_shrinkage"] = {m: {"shrink30": val_mean("locf", [0], m), "no_shrink": val_mean("audit_locf_noshrink", [0], m)}
                             for m in ("nll", "crps", "mae")}
    for base in ("gru", "transformer"):
        out[f"{base}_persistence_skip"] = {m: {"skip": val_mean(base, s3, m), "no_skip": val_mean(f"audit_{base}_noskip", s3, m)}
                                           for m in ("mae", "nll", "crps")}
    out["rssm_memory"] = {m: {"memory": val_mean("rssm", s3, m), "latent_only": val_mean("rssm_latent", s3, m),
                              "locf": val_mean("locf", [0], m), "transformer": val_mean("transformer", s3, m)}
                          for m in ("mae", "nll", "crps")}
    # sparse labs: per-variable val MAE ratio to LOCF, averaged over seeds
    locf_f = RES / "metrics" / "locf_seed0_val.json"
    if locf_f.exists():
        locf = per_var(rows_json(locf_f), "mae")
        ratios = {}
        for model in ("rssm", "rssm_latent"):
            fs = [RES / "metrics" / f"{model}_seed{s}_val.json" for s in s3]
            if all(f.exists() for f in fs):
                pv = pd.concat([per_var(rows_json(f), "mae") for f in fs], axis=1).mean(1)
                ratios[model] = (pv[SPARSE] / locf[SPARSE]).round(4).to_dict()
        out["sparse_lab_mae_ratio_to_locf"] = ratios
    return out


def fmt(x, nd=3):
    return "–" if x is None else f"{x:.{nd}f}"


def markdown(rep, seeds, det, chk) -> str:
    L = ["<!-- generated by scripts/phase0_report.py from results/; do not edit -->", "",
         "### A. Reproduction of the legacy results (test, macro over 36 variables)", "",
         "| Model | MAE legacy | MAE new | NLL legacy | NLL new | CRPS legacy | CRPS new |", "|---|---|---|---|---|---|---|"]
    for m, d in seeds.items():
        L.append(f"| {m} (3-seed mean) | " + " | ".join(f"{fmt(d[k]['legacy_mean'])} | {fmt(d[k]['new_mean'])}"
                                                    for k in ("mae", "nll", "crps")) + " |")
    # a run reproduces if its deterministic metric (MAE, macro and micro) agrees to 1e-6;
    # NLL then differs only by float16 storage, CRPS/coverage by Monte Carlo draws
    bad = sorted({r["tag"] for r in rep if r.get("mae_absdiff", 0.0) > 1e-6})
    ok = [r for r in rep if "mae_absdiff" in r and r["tag"] not in bad]
    L += ["", f"Runs re-evaluated: {len({r['tag'] for r in rep if 'mae_absdiff' in r})}; "
          f"MAE identical (to 1e-6): {len({r['tag'] for r in ok})}. "
          "Largest absolute difference per metric over those runs (macro and micro rows):", ""]
    mx = {k: max(r[f"{k}_absdiff"] for r in ok) for k in HEAD}
    L.append("| " + " | ".join(HEAD) + " |")
    L.append("|" + "---|" * len(HEAD))
    L.append("| " + " | ".join(f"{mx[k]:.2e}" for k in HEAD) + " |")
    for t in bad:
        rr = [r for r in rep if r["tag"] == t and r.get("average") == "all_macro"][0]
        L += ["", f"Does not reproduce: `{t}` (macro MAE legacy {rr['mae_old']:.4f} vs new {rr['mae_new']:.4f}, "
              f"macro NLL {rr['nll_old']:.4f} vs {rr['nll_new']:.4f}). See docs/audit.md, Section 3."]
    missing = [r["tag"] for r in rep if r.get("status") == "missing"]
    if missing:
        L += ["", f"Not re-evaluated: {', '.join(missing)}"]
    L += ["", "### B. Training determinism (RSSM + memory, seed 0, retrained from scratch)", ""]
    if "train_log" in det:
        t = det["train_log"]
        L.append(f"Epochs run: original {t['epochs_original']}, retrained {t['epochs_retrained']}; best epoch "
                 f"{t['best_epoch_original']} vs {t['best_epoch_retrained']}; largest val-score difference over common "
                 f"epochs {t['max_abs_val_score_diff_common_epochs']:.2e}.")
    for split in ("val", "test"):
        if split in det:
            L.append(f"- {split}: " + ", ".join(f"{m} {fmt(v['original'], 4)} vs {fmt(v['retrained'], 4)}"
                                               for m, v in det[split].items()))
    L += ["", "### C. Val re-checks of decisions made with test numbers visible (macro, val = 20% of set A)", "",
          "| Decision | Metric | Chosen | Alternative |", "|---|---|---|---|"]
    for m, v in chk["locf_shrinkage"].items():
        L.append(f"| LOCF variance shrinkage (k=30 vs none) | {m} | {fmt((v['shrink30'] or {}).get('mean'))} | "
                 f"{fmt((v['no_shrink'] or {}).get('mean'))} |")
    for base in ("gru", "transformer"):
        for m, v in chk[f"{base}_persistence_skip"].items():
            L.append(f"| {base} persistence skip (3 seeds) | {m} | {fmt((v['skip'] or {}).get('mean'))} | "
                     f"{fmt((v['no_skip'] or {}).get('mean'))} |")
    for m, v in chk["rssm_memory"].items():
        L.append(f"| RSSM observation memory vs latent-only (3 seeds) | {m} | {fmt((v['memory'] or {}).get('mean'))} | "
                 f"{fmt((v['latent_only'] or {}).get('mean'))} |")
    r = chk.get("sparse_lab_mae_ratio_to_locf", {})
    if r:
        L += ["", "Val MAE relative to LOCF on the sparse labs named in the original decision (3-seed mean; < 1 is better than LOCF):", "",
              "| Variable | RSSM + memory | RSSM latent-only |", "|---|---|---|"]
        for v in SPARSE:
            L.append(f"| {v} | {fmt(r.get('rssm', {}).get(v), 2)} | {fmt(r.get('rssm_latent', {}).get(v), 2)} |")
    return "\n".join(L) + "\n"


def main():
    rep, seeds = reproduction()
    det, chk = determinism(), val_rechecks()
    atomic_write_json(RES / "audit" / "phase0.json",
                      {"reproduction": rep, "three_seed_means": seeds, "determinism": det, "val_rechecks": chk})
    atomic_write_text(ROOT / "docs" / "audit_tables.md", markdown(rep, seeds, det, chk))
    print((ROOT / "docs" / "audit_tables.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
