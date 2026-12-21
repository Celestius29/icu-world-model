"""Build the paper's figures and LaTeX tables from results/ (run after make_table.py).

Usage:  python scripts/make_paper_assets.py --results results --out paper [--data configs/data.yaml]
Writes paper/figures/*.pdf and paper/tables/*.tex. Figures are drawn at their printed size
for a 5.5in text width, so fonts in the PDF match the paper (6-7.5 pt).
The forecast figure also needs data/processed/test.npz (see --data).
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ACCENT, INK, INK2, MUTED, GRID = "#2a78d6", "#0b0b0b", "#52514e", "#8a8984", "#e4e3df"
NAMES = {"mean": "Mean", "locf": "LOCF", "gru": "GRU", "grud": "GRU-D", "transformer": "Transformer",
         "mtan": "mTAN", "deepar": "DeepAR-style AR GRU", "gru_ens": "GRU ensemble (5)",
         "transformer_ens": "Transformer ensemble (5)", "rssm_latent": "RSSM (latent only)",
         "rssm": "RSSM + memory (ours)"}
ORDER = list(NAMES)
GROUP_BREAKS = {"gru", "gru_ens", "rssm_latent"}   # \midrule before these rows
SPARSE = ["Creatinine", "BUN", "Platelets", "Bilirubin", "ALT", "Na"]
DENSE = ["HR", "MAP", "RespRate", "Urine", "Temp", "Glucose"]
HALF = 2.65   # inches: one panel of a two-panel row at 5.5in text width

plt.rcParams.update({"font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7,
                     "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5,
                     "axes.edgecolor": MUTED, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                     "xtick.major.size": 2.5, "ytick.major.size": 2.5, "pdf.fonttype": 42})


# ------------------------------------------------------------------ tables
def pm(m, s, bold=False):
    """Mean with a small +- std; bold mean if best."""
    t = f"{m:.3f}"
    t = f"\\textbf{{{t}}}" if bold else t
    return t if s == 0 else f"{t}\\,{{\\scriptsize$\\pm$\\,{s:.3f}}}"


def main_table(summary: pd.DataFrame, out: Path):
    s = summary[summary.average == "all_macro"].set_index("model")
    mi = summary[summary.average == "all_micro"].set_index("model")
    s, mi = s.loc[ORDER], mi.loc[ORDER]   # bold = best among the models shown
    best = {"mae": s.mae_mean.idxmin(), "nll": s.nll_mean.idxmin(), "crps": s.crps_mean.idxmin()}
    rows = []
    for m in ORDER:
        r, q = s.loc[m], mi.loc[m]
        cells = [NAMES[m]] + [pm(r[f"{k}_mean"], r[f"{k}_std"], best[k] == m) for k in ["mae", "nll", "crps"]]
        cells += [f"{r.cover50_mean:.2f}", f"{r.cover90_mean:.2f}", f"{q.mae_mean:.3f}", f"{q.nll_mean:.3f}"]
        if m in GROUP_BREAKS:
            rows.append("\\midrule")
        rows.append(" & ".join(cells) + r" \\")
    (out / "main_results.tex").write_text(
        "\\begin{tabular}{@{}lccccc@{\\hspace{10pt}}cc@{}}\n\\toprule\n"
        " & \\multicolumn{5}{c}{Macro average (36 variables)} & \\multicolumn{2}{c@{}}{Micro average} \\\\\n"
        "\\cmidrule(lr){2-6}\\cmidrule(l){7-8}\n"
        "Model & MAE\\,$\\downarrow$ & NLL\\,$\\downarrow$ & CRPS\\,$\\downarrow$ & Cov.\\,50 & Cov.\\,90 & MAE & NLL \\\\\n"
        "\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n", encoding="utf-8")


def mortality_table(mort: pd.DataFrame, out: Path):
    label = {"mortality_gru": "GRU classifier, trained end-to-end for mortality",
             "rssm_latent_probe_hz": "RSSM (latent only): linear probe on $[\\bm{h}, \\bm{\\mu}_z]$",
             "rssm_probe_hz": "RSSM + memory: linear probe on $[\\bm{h}, \\bm{\\mu}_z]$",
             "rssm_probe_state": "RSSM + memory: linear probe on $[\\bm{h}, \\bm{\\mu}_z, \\bm{l}]$"}
    rows = []
    for k, name in label.items():
        r = mort.set_index("model").loc[k]
        rows.append(f"{name} & {r.auroc:.3f}\\,{{\\scriptsize$\\pm$\\,{r.auroc_sd:.3f}}} & "
                    f"{r.auprc:.3f}\\,{{\\scriptsize$\\pm$\\,{r.auprc_sd:.3f}}} \\\\")
    rows.insert(1, "\\midrule")
    (out / "mortality.tex").write_text(
        "\\begin{tabular}{@{}lcc@{}}\n\\toprule\nFeatures from hours 0--24 & AUROC & AUPRC \\\\\n\\midrule\n"
        + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n", encoding="utf-8")


def per_variable_table(byvar: pd.DataFrame, counts: dict, out: Path):
    mae = byvar[byvar.metric == "mae"].pivot_table(index="variable", columns="model", values="mean")
    raw = byvar[byvar.metric == "mae_raw"].pivot_table(index="variable", columns="model", values="mean")
    cols = ["locf", "transformer_ens", "mtan", "rssm_latent", "rssm"]
    rows = []
    for v in sorted(mae.index, key=str.lower):
        best = mae.loc[v, cols].idxmin()
        cells = [v] + [f"\\textbf{{{mae.loc[v, c]:.3f}}}" if c == best else f"{mae.loc[v, c]:.3f}" for c in cols]
        cells += [f"{counts[v]['n_obs_cells']:,}".replace(",", "{,}"), f"{raw.loc[v, 'rssm']:.3g}"]
        rows.append(" & ".join(cells) + r" \\")
    (out / "per_variable.tex").write_text(
        "\\begin{tabular}{@{}lccccc@{\\hspace{10pt}}rr@{}}\n\\toprule\n"
        " & \\multicolumn{5}{c}{MAE, normalised units} & Test & Ours, raw \\\\\n"
        "\\cmidrule(lr){2-6}\n"
        "Variable & LOCF & Transf.\\ ens. & mTAN & RSSM (latent) & RSSM + mem. & cells & units \\\\\n\\midrule\n"
        + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n", encoding="utf-8")


def _ci(r, nd=3):
    return f"{r['point']:.{nd}f} {{\\scriptsize[{r['ci95'][0]:.{nd}f}, {r['ci95'][1]:.{nd}f}]}}"


def bootstrap_tables(an: dict, out: Path):
    b = an["bootstrap"]
    rows = []
    for m in ORDER:
        if m not in b["models"]:
            continue
        r = b["models"][m]
        if m in GROUP_BREAKS:
            rows.append("\\midrule")
        rows.append(" & ".join([NAMES[m]] + [_ci(r[k]) for k in ("mae", "nll", "crps", "sparse_mae")]) + r" \\")
    (out / "bootstrap.tex").write_text(
        "\\begin{tabular}{@{}lcccc@{}}\n\\toprule\n"
        "Model & MAE & NLL & CRPS & Sparse-lab MAE \\\\\n\\midrule\n"
        + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n", encoding="utf-8")
    rows = []
    for m in ["locf", "gru", "grud", "transformer", "mtan", "deepar", "gru_ens", "transformer_ens", "rssm_latent"]:
        r = b["paired_vs_rssm"][m]
        cells = [NAMES[m]]
        for k in ("mae", "nll", "crps", "sparse_mae"):
            d = r[k]
            cells.append(f"{d['diff']:+.3f} {{\\scriptsize[{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}]}}")
        rows.append(" & ".join(cells) + r" \\")
    (out / "paired.tex").write_text(
        "\\begin{tabular}{@{}lcccc@{}}\n\\toprule\n"
        "RSSM + memory minus & MAE & NLL & CRPS & Sparse-lab MAE \\\\\n\\midrule\n"
        + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n", encoding="utf-8")


def trend_table(an: dict, out: Path):
    t = an["trends"]
    ms = ["locf", "transformer_ens", "mtan", "deepar", "rssm"]
    rows = []
    for g in ("falling", "stable", "rising"):
        r = t["groups"][g]
        cells = [g, f"{r['n_patient_variable_pairs']:,}".replace(",", "{,}"), f"{r['future_change_from_last']:+.3f}"]
        cells += [f"{r['models'][m]['mae']:.3f}" for m in ms]
        cells += [f"{r['models'][m]['mean_residual']:+.3f}" for m in ("transformer_ens", "rssm")]
        rows.append(" & ".join(cells) + r" \\")
    (out / "trends.tex").write_text(
        "\\begin{tabular}{@{}lrc ccccc cc@{}}\n\\toprule\n"
        " & & & \\multicolumn{5}{c}{MAE} & \\multicolumn{2}{c@{}}{Mean residual $y-\\hat y$} \\\\\n"
        "\\cmidrule(lr){4-8}\\cmidrule(l){9-10}\n"
        "Context trend & Pairs & $\\overline{y - v}$ & LOCF & Tr.\\ ens. & mTAN & DeepAR & Ours & Tr.\\ ens. & Ours \\\\\n\\midrule\n"
        + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n", encoding="utf-8")


def baseline_hparams_table(out: Path, params: dict):
    import yaml
    cfgs = [("GRU", "configs/baselines/gru.yaml", "gru"), ("GRU-D", "configs/baselines/grud.yaml", "grud"),
            ("Transformer", "configs/baselines/transformer.yaml", "transformer"),
            ("mTAN", "configs/baselines/mtan.yaml", "mtan"), ("DeepAR-style", "configs/baselines/deepar.yaml", "deepar"),
            ("RSSM", "configs/rssm.yaml", "rssm")]
    arch = {
        "gru": lambda a: f"{a['layers']}-layer GRU, {a['hidden']} units; head MLP {a['head_hidden']}",
        "grud": lambda a: f"GRU-D cell, {a['hidden']} units; head MLP {a['head_hidden']}",
        "transformer": lambda a: (f"$d$={a['d_model']}, {a['heads']} heads, {a['enc_layers']}+{a['dec_layers']} layers, "
                                  f"FF {a['ff']}; head MLP {a['head_hidden']}"),
        "mtan": lambda a: (f"{a['n_ref']} ref.\\ times, {a['heads']} heads, $d_t$={a['d_time']}, "
                           f"bi-GRU {a['hidden']}; head MLP {a['head_hidden']}"),
        "deepar": lambda a: f"GRU cell {a['hidden']}; head MLP {a['head_hidden']}; {a['n_samples']} rollouts",
        "rssm": lambda a: f"$h$ {a['deter']}, $z$ {a['stoch']}, MLPs {a['hidden']}; {a['n_samples']} rollouts",
    }
    rows = []
    for name, path, key in cfgs:
        c = yaml.safe_load(open(path))
        a, t = c["model_args"], c["train"]
        drop = a.get("dropout", "--")
        rows.append(f"{name} & {arch[key](a)} & {drop} & {t['lr']:g} & {t['batch_size']} & "
                    f"{t['grad_clip']:g} & {t['patience']} / {t['epochs']} & {params[key] / 1000:.0f}k \\\\")
    (out / "hparams_baselines.tex").write_text(
        "\\begin{tabular}{@{}llcccccr@{}}\n\\toprule\n"
        "Model & Architecture & Dropout & LR & Batch & Clip & Patience / max ep. & Params \\\\\n\\midrule\n"
        + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n", encoding="utf-8")


ABL_NAMES = {"rssm": "RSSM + memory (main model)", "abl_no_open": "No open-loop loss ($\\lambda=0$)",
             "abl_input_only": "Memory as decoder input only", "rssm_latent": "No memory (latent only)"}


def ablation_table(abl: dict, out: Path):
    """Ablations, test split, seeds 0-2: mean +- std over seeds, and paired bootstrap
    differences (variant minus main model) for MAE and NLL."""
    rows = []
    for m in ["rssm", "abl_no_open", "abl_input_only", "rssm_latent"]:
        t = abl["variants"][m]["test"]
        cells = [ABL_NAMES[m]] + [pm(t[k]["mean"], t[k]["std"]) for k in ("mae", "nll", "crps", "sparse_mae")]
        if m == "rssm":
            cells += ["--", "--"]
        else:
            d = abl["paired_vs_rssm_test"][m]
            cells += [f"{d[k]['diff']:+.3f} {{\\scriptsize[{d[k]['ci95'][0]:+.3f}, {d[k]['ci95'][1]:+.3f}]}}"
                      for k in ("mae", "nll")]
        rows.append(" & ".join(cells) + r" \\")
        if m == "rssm":
            rows.append("\\midrule")
    (out / "ablations.tex").write_text(
        "\\begin{tabular}{@{}lcccc@{\\hspace{8pt}}cc@{}}\n\\toprule\n"
        " & \\multicolumn{4}{c}{Test, macro (mean $\\pm$ std, 3 seeds)} & \\multicolumn{2}{c@{}}{Difference to main model} \\\\\n"
        "\\cmidrule(lr){2-5}\\cmidrule(l){6-7}\n"
        "Variant & MAE & NLL & CRPS & Sparse-lab MAE & MAE & NLL \\\\\n\\midrule\n"
        + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n", encoding="utf-8")


def _camel(*parts) -> str:
    return "".join(str(p).replace("_", " ").title().replace(" ", "") for p in parts)


def numbers(summary, byh, byvar, mort, an, facts, audit, params, epoch_sec, out: Path, abl=None):
    """paper/tables/numbers.tex: every number quoted in the prose, as a macro."""
    N = {}
    f3 = lambda x: f"{x:.3f}"
    pct = lambda x: f"{100 * x:.1f}"
    # data facts
    for k in ("n_stays", "n_train", "n_val", "n_test"):
        N[_camel(k)] = f"{facts[k]:,}".replace(",", "{,}")
    N["MortalityPct"] = f"{100 * facts['mortality_rate']:.0f}"
    N["MissingAllPct"] = pct(facts["missing_frac_all"])
    N["MissingHrPct"] = pct(facts["missing_frac"]["HR"])
    N["MissingCholPct"] = pct(facts["missing_frac"]["Cholesterol"])
    N["PhRawMax"] = f"{facts['ph_raw_max']:g}"
    N["PhAboveFourteen"] = str(facts["ph_n_above_14"])
    N["PhRemoved"] = str(facts["ph_removed_out_of_range"])
    N["TempRawMin"] = f"{facts['temp_raw_min']:g}"
    N["TempRemoved"] = str(facts["temp_removed_out_of_range"])
    # main results (test)
    mac = summary[summary.average == "all_macro"].set_index("model")
    mic = summary[summary.average == "all_micro"].set_index("model")
    for m in mac.index:
        r, q = mac.loc[m], mic.loc[m]
        for k in ("mae", "nll", "crps"):
            N[_camel("res", m, k)] = f3(r[f"{k}_mean"])
            N[_camel("res", m, k, "sd")] = f3(r[f"{k}_std"])
            N[_camel("res", m, "micro", k)] = f3(q[f"{k}_mean"])
        N[_camel("res", m, "cov fifty")] = f3(r.cover50_mean)
        N[_camel("res", m, "cov ninety")] = f3(r.cover90_mean)
        N[_camel("res", m, "micro cov fifty")] = f3(q.cover50_mean)
        N[_camel("res", m, "micro cov ninety")] = f3(q.cover90_mean)
        if not np.isnan(r.get("nll_gauss_mean", np.nan)):
            N[_camel("res", m, "nll gauss")] = f3(r.nll_gauss_mean)
        N[_camel("res", m, "seeds")] = str(int(r.n_seeds))
    shown = [m for m in ORDER if m in mac.index]
    N["CovFiftyMicroMin"] = f"{mic.loc[shown, 'cover50_mean'].min():.2f}"
    N["CovFiftyMicroMax"] = f"{mic.loc[shown, 'cover50_mean'].max():.2f}"
    N["CovFiftyMacroMin"] = f"{mac.loc[shown, 'cover50_mean'].min():.2f}"
    N["CovFiftyMacroMax"] = f"{mac.loc[shown, 'cover50_mean'].max():.2f}"
    b = an["bootstrap"]
    best = b["best_baseline_on_val"]
    for k in ("mae", "nll", "crps"):
        N[_camel("best", k, "name")] = NAMES[best[k]]
    bm = best["mae"]
    N["RelMaeVsBest"] = f"{100 * (1 - mac.loc['rssm', 'mae_mean'] / mac.loc[bm, 'mae_mean']):.0f}"
    N["RelMaeVsLocf"] = f"{100 * (1 - mac.loc['rssm', 'mae_mean'] / mac.loc['locf', 'mae_mean']):.0f}"
    N["NBoot"] = f"{b['n_boot']:,}".replace(",", "{,}")
    for m, r in b["models"].items():
        for k, v in r.items():
            N[_camel("bs", m, k)] = f3(v["point"])
            N[_camel("bs", m, k, "lo")] = f3(v["ci95"][0])
            N[_camel("bs", m, k, "hi")] = f3(v["ci95"][1])
    for m, r in b["paired_vs_rssm"].items():
        for k, v in r.items():
            N[_camel("pd", m, k)] = f"{v['diff']:+.3f}"
            N[_camel("pd", m, k, "lo")] = f"{v['ci95'][0]:+.3f}"
            N[_camel("pd", m, k, "hi")] = f"{v['ci95'][1]:+.3f}"
            N[_camel("pd", m, k, "frac")] = f"{v['frac_rssm_better']:.3f}"
    # horizon
    hz = byh[(byh.metric == "mae") & byh.model.isin(shown)].pivot_table(index="horizon", columns="model", values="mean")
    best_h = hz.idxmin(axis=1)
    N["HzRssmBestHours"] = str(int((best_h == "rssm").sum()))
    N["HzNHours"] = str(len(hz))
    N["HzHourOneBestName"] = NAMES[best_h.iloc[0]]
    N["HzHourOneBest"] = f3(hz.iloc[0].min())
    N["HzHourOneRssm"] = f3(hz.iloc[0]["rssm"])
    notbest = [int(h) for h in hz.index[best_h != "rssm"]]
    N["HzRssmNotBestHours"] = ", ".join(map(str, notbest)) if notbest else "none"
    # per variable
    mae = byvar[byvar.metric == "mae"].pivot_table(index="variable", columns="model", values="mean")
    for v in ("Creatinine", "Platelets", "Bilirubin", "BUN"):
        for m in ("rssm_latent", "locf", "rssm"):
            N[_camel("pv", v, m)] = f3(mae.loc[v, m])
    dense_diff = (mae.loc[DENSE, "rssm"] - mae.loc[DENSE, "rssm_latent"])
    N["DenseMaxWorse"] = f3(max(dense_diff.max(), 0.0))
    N["DenseMaxWorseVar"] = str(dense_diff.idxmax())
    N["TempGain"] = f3(-dense_diff["Temp"])
    N["GlucoseGain"] = f3(-dense_diff["Glucose"])
    beat = mae["rssm"] <= mae[bm]
    N["NVarsBeatBest"] = str(int(beat.sum()))
    exc = list(mae.index[~beat])
    cnt = b and an["bootstrap"]["counts"]
    N["ExceptVars"] = ", ".join(f"{v} ({cnt[v]['n_obs_cells']:,} cells)".replace(",", "{,}") for v in exc) or "none"
    N["NExceptVars"] = str(len(exc))
    for v in ("Cholesterol", "TroponinI", "TroponinT"):
        N[_camel("cells", v)] = f"{cnt[v]['n_obs_cells']:,}".replace(",", "{,}")
        N[_camel("patients", v)] = f"{cnt[v]['n_patients']:,}".replace(",", "{,}")
    # mortality
    mo = mort.set_index("model")
    for k, tag in [("mortality_gru", "gru"), ("rssm_latent_probe_hz", "latent"), ("rssm_probe_hz", "hz"),
                   ("rssm_probe_state", "state")]:
        N[_camel("mort", tag, "auroc")] = f3(mo.loc[k, "auroc"])
        N[_camel("mort", tag, "auroc sd")] = f3(mo.loc[k, "auroc_sd"])
        N[_camel("mort", tag, "auprc")] = f3(mo.loc[k, "auprc"])
    N["MortSeeds"] = str(int(mo["n_seeds"].min()))
    N["MortGap"] = f"{mo.loc['mortality_gru', 'auroc'] - mo.loc['rssm_probe_state', 'auroc']:.3f}"
    N["MortPrevalencePct"] = f"{100 * mo['prevalence'].iloc[0]:.1f}"
    # audit (validation re-checks)
    ch = audit["val_rechecks"]
    N["AuditGruSkipMae"] = f3(ch["gru_persistence_skip"]["mae"]["skip"]["mean"])
    N["AuditGruNoSkipMae"] = f3(ch["gru_persistence_skip"]["mae"]["no_skip"]["mean"])
    N["AuditLocfValMae"] = f3(ch["rssm_memory"]["mae"]["locf"]["mean"])
    N["AuditLocfShrinkNll"] = f3(ch["locf_shrinkage"]["nll"]["shrink30"]["mean"])
    N["AuditLocfNoShrinkNll"] = f3(ch["locf_shrinkage"]["nll"]["no_shrink"]["mean"])
    N["AuditMemValMae"] = f3(ch["rssm_memory"]["mae"]["memory"]["mean"])
    N["AuditLatentValMae"] = f3(ch["rssm_memory"]["mae"]["latent_only"]["mean"])
    # trends
    t = an["trends"]
    N["TrendNVars"] = str(len(t["variables"]))
    N["TrendVars"] = ", ".join(t["variables"])
    for g in ("falling", "stable", "rising"):
        r = t["groups"][g]
        N[_camel("tr", g, "chg")] = f"{r['future_change_from_last']:+.3f}"
        for m in ("locf", "transformer_ens", "mtan", "deepar", "rssm"):
            N[_camel("tr", g, m, "mae")] = f3(r["models"][m]["mae"])
            N[_camel("tr", g, m, "res")] = f"{r['models'][m]['mean_residual']:+.3f}"
    # ablations (seeds 0-2)
    if abl is not None:
        short = {"rssm": "main", "abl_no_open": "no open", "abl_input_only": "input only", "rssm_latent": "latent"}
        for m, tag in short.items():
            v = abl["variants"][m]
            for split in ("val", "test"):
                for k in ("mae", "nll", "crps", "sparse_mae"):
                    N[_camel("abl", tag, split, k)] = f3(v[split][k]["mean"])
            N[_camel("abl", tag, "best epochs")] = ", ".join(map(str, v["best_epoch"]))
            if "val_curve" in v:
                vc = v["val_curve"]
                N[_camel("abl", tag, "curve first")] = f"{np.mean([c['first'] for c in vc]):.2f}"
                N[_camel("abl", tag, "curve last")] = f"{np.mean([c['last'] for c in vc]):.2f}"
                N[_camel("abl", tag, "curve epochs")] = f"{min(c['n_epochs'] for c in vc)}"
            if m != "rssm":
                for k, d in abl["paired_vs_rssm_test"][m].items():
                    N[_camel("abl", tag, "diff", k)] = f"{d['diff']:+.3f}"
                    N[_camel("abl", tag, "diff", k, "lo")] = f"{d['ci95'][0]:+.3f}"
                    N[_camel("abl", tag, "diff", k, "hi")] = f"{d['ci95'][1]:+.3f}"
        N["AblSeeds"] = str(len(abl["seeds"]))
    # model sizes and timing
    for k, v in params.items():
        N[_camel("params", k)] = f"{v / 1000:.0f}k"
    N["RssmEpochSec"] = f"{epoch_sec:.0f}"
    lines = ["% generated by scripts/make_paper_assets.py from results/; do not edit"]
    lines += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in sorted(N.items())]
    (out / "numbers.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return N


# ------------------------------------------------------------------ figures
def fig_horizon(byh: pd.DataFrame, out: Path, ext="pdf", **kw):
    d = byh[byh.metric == "mae"]
    fig, ax = plt.subplots(figsize=(HALF, 2.05))
    for m, c, lw, a in [("locf", INK2, 1.0, 1.0), ("gru", MUTED, 1.0, 0.9), ("transformer_ens", MUTED, 1.0, 0.55),
                        ("rssm_latent", MUTED, 1.0, 0.3), ("rssm", ACCENT, 1.8, 1.0)]:
        r = d[d.model == m].sort_values("horizon")
        ls = (0, (3, 1.5)) if m == "gru" else "-"
        ax.plot(r.horizon, r["mean"], color=c, lw=lw, alpha=a, ls=ls, label=NAMES[m])
        ax.fill_between(r.horizon, r["mean"] - r["std"], r["mean"] + r["std"], color=c, alpha=0.15 * a, lw=0)
    ax.set_xlabel("forecast hour (after the 24-h context)")
    ax.set_ylabel("MAE (normalised, micro)")
    ax.set_xticks([1, 6, 12, 18, 24])
    ax.set_xlim(1, 24)
    ax.grid(True, color=GRID, lw=0.4)
    ax.legend(frameon=False, loc="upper left", handlelength=1.6, borderaxespad=0.1, fontsize=5.8, labelspacing=0.25)
    ax.set_ylim(top=ax.get_ylim()[1] + 0.06)
    fig.tight_layout(pad=0.3)
    fig.savefig(out / f"mae_by_horizon.{ext}", **kw)
    plt.close(fig)


def fig_per_variable(byvar: pd.DataFrame, out: Path, ext="pdf", **kw):
    mae = byvar[byvar.metric == "mae"].pivot_table(index="variable", columns="model", values="mean")
    vs = SPARSE + DENSE
    fig, ax = plt.subplots(figsize=(HALF, 4.1))
    ys = list(range(len(vs)))[::-1]
    ys = [y + (0.7 if i < len(SPARSE) else 0) for i, y in enumerate(ys)]
    for v, y in zip(vs, ys):
        a, b, l = mae.loc[v, "rssm_latent"], mae.loc[v, "rssm"], mae.loc[v, "locf"]
        ax.plot([a, b], [y, y], color=ACCENT if b < a - 0.02 else MUTED, lw=0.9)
        ax.plot(a, y, "o", ms=3.8, mfc="white", mec=MUTED, mew=0.9)
        ax.plot(b, y, "o", ms=3.8, color=ACCENT)
        ax.plot([l, l], [y - 0.32, y + 0.32], color=INK, lw=1.2)
    ax.set_yticks(ys)
    ax.set_yticklabels(vs)
    ax.set_xlim(0, 0.85)
    ax.set_ylim(min(ys) - 0.7, max(ys) + 1.1)
    ax.set_xlabel("MAE (normalised, 5-seed mean)")
    ax.grid(True, axis="x", color=GRID, lw=0.4)
    ax.text(0.84, ys[0] + 0.55, "sparse labs", ha="right", fontsize=6.5, color=INK2, fontweight="bold")
    ax.text(0.84, ys[len(SPARSE)] + 0.55, "dense vitals", ha="right", fontsize=6.5, color=INK2, fontweight="bold")
    h = [plt.Line2D([], [], marker="o", ls="", ms=3.8, mfc="white", mec=MUTED, label="latent only"),
         plt.Line2D([], [], marker="o", ls="", ms=3.8, color=ACCENT, label="+ memory"),
         plt.Line2D([], [], marker="|", ls="", color=INK, ms=6, label="LOCF")]
    ax.legend(handles=h, frameon=False, loc="upper center", ncol=3, bbox_to_anchor=(0.42, -0.17),
              handletextpad=0.1, columnspacing=0.9)
    fig.tight_layout(pad=0.3)
    fig.savefig(out / f"per_variable.{ext}", bbox_inches="tight", **kw)
    plt.close(fig)


def fig_calibration(summary: pd.DataFrame, out: Path, ext="pdf", **kw):
    s = summary[summary.average == "all_micro"].set_index("model")
    fig, ax = plt.subplots(figsize=(HALF, 2.5))
    for i, m in enumerate(ORDER[::-1]):
        c = ACCENT if m == "rssm" else MUTED
        ax.plot([s.loc[m, "cover50_mean"], s.loc[m, "cover90_mean"]], [i, i], color=GRID, lw=0.9)
        ax.plot([s.loc[m, "cover50_mean"], s.loc[m, "cover90_mean"]], [i, i], "o", ms=3.8, color=c)
    for x in (0.5, 0.9):
        ax.axvline(x, color=INK2, lw=0.7, ls=(0, (3, 2)))
    ax.set_yticks(range(len(ORDER)))
    ax.set_yticklabels([NAMES[m] for m in ORDER[::-1]])
    ax.set_xlim(0.45, 0.97)
    ax.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9])
    ax.set_xlabel("empirical coverage")
    fig.tight_layout(pad=0.3)
    fig.savefig(out / f"calibration.{ext}", **kw)
    plt.close(fig)


def fig_forecasts(res: Path, data_cfg: str, out: Path):
    """3 test patients x 4 variables: memory-RSSM bands, latent-only median dashed."""
    import yaml

    from icuwm.data.dataset import load_normalizer, load_split
    from icuwm.data.variables import TARGET_VARS, VAR_INDEX
    from icuwm.eval.forecast import to_raw_units

    dcfg = yaml.safe_load(open(data_cfg))
    c = dcfg["context_hours"]
    d, norm = load_split(dcfg["out_dir"], "test"), load_normalizer(dcfg["out_dir"])
    rids = [150885, 152454, 152833]
    vars_ = [("HR", "HR (bpm)"), ("MAP", "MAP (mmHg)"), ("Temp", "Temp (°C)"), ("Creatinine", "Creatinine (mg/dL)")]
    pats = [int(np.where(d["record_id"] == r)[0][0]) for r in rids]
    vidx = [VAR_INDEX[v] for v, _ in vars_]
    tidx = [TARGET_VARS.index(v) for v, _ in vars_]
    q = {}
    for m in ["rssm", "rssm_latent"]:
        pr = np.load(res / "store" / f"{m}_seed0_test.npz")
        assert (pr["record_id"] == d["record_id"]).all()
        q[m] = to_raw_units(pr["q"][:, pats].astype(np.float64), norm)[..., tidx]      # [5, P, H, V]
    x, mk = d["values_raw"][pats][..., vidx], d["mask"][pats][..., vidx]
    hrs = np.arange(48) + 0.5
    fh = hrs[c:]
    fig, axes = plt.subplots(len(pats), len(vars_), figsize=(5.5, 3.8), sharex=True, squeeze=False)
    for p in range(len(pats)):
        for v in range(len(vars_)):
            ax = axes[p, v]
            qm, ql = q["rssm"][:, p, :, v], q["rssm_latent"][:, p, :, v]
            ax.fill_between(fh, qm[0], qm[4], color=ACCENT, alpha=0.14, lw=0)
            ax.fill_between(fh, qm[1], qm[3], color=ACCENT, alpha=0.32, lw=0)
            ax.plot(fh, ql[2], color=INK2, lw=0.9, ls=(0, (2.5, 1.5)))
            ax.plot(fh, qm[2], color=ACCENT, lw=1.3)
            m = mk[p, :, v] > 0
            ctx, fut = m.copy(), m.copy()
            ctx[c:], fut[:c] = False, False
            ax.plot(hrs[ctx], x[p, ctx, v], "o", ms=1.9, color=INK2, mew=0)
            ax.plot(hrs[fut], x[p, fut, v], "o", ms=2.3, mfc="white", mec=INK, mew=0.6)
            ax.axvline(c, color=MUTED, lw=0.6, ls=(0, (3, 2)))
            ax.grid(True, color=GRID, lw=0.35)
            ax.set_axisbelow(True)
            ax.tick_params(labelsize=5.8, length=1.8, pad=1.5)
            if p == 0:
                ax.set_title(vars_[v][1], fontsize=7, color=INK, pad=3)
            if v == 0:
                ax.set_ylabel(f"patient {p + 1}", fontsize=6.5, color=INK2)
            if p == len(pats) - 1:
                ax.set_xticks([0, 12, 24, 36, 48])
                ax.set_xlabel("hour", fontsize=6.5, labelpad=1)
    h = [plt.Rectangle((0, 0), 1, 1, color=ACCENT, alpha=0.14, label="90% interval"),
         plt.Rectangle((0, 0), 1, 1, color=ACCENT, alpha=0.32, label="50% interval"),
         plt.Line2D([], [], color=ACCENT, lw=1.3, label="median, RSSM + memory"),
         plt.Line2D([], [], color=INK2, lw=0.9, ls=(0, (2.5, 1.5)), label="median, latent only"),
         plt.Line2D([], [], marker="o", ls="", ms=1.9, color=INK2, label="observed (context)"),
         plt.Line2D([], [], marker="o", ls="", ms=2.3, mfc="white", mec=INK, mew=0.6, label="observed (held out)")]
    fig.legend(handles=h, loc="lower center", ncol=3, frameon=False, fontsize=5.8,
               bbox_to_anchor=(0.5, -0.005), handlelength=1.4, handletextpad=0.4, columnspacing=1.0)
    fig.tight_layout(pad=0.25, h_pad=0.5, w_pad=0.6, rect=(0, 0.075, 1, 1))
    fig.savefig(out / "forecasts.pdf")
    plt.close(fig)


def typeset_minus(table_dir: Path):
    """Print negative numbers with a real minus sign instead of a hyphen.

    Only a '-' that starts a number in running text is changed: one preceded by
    a letter, digit or brace (e.g. 1e-3, 10^{-4}) is left alone.
    """
    import re

    pat = re.compile(r"(?<![\w}^-])(?<!\^\{)-(?=\d)")
    for f in table_dir.glob("*.tex"):
        txt = f.read_text(encoding="utf-8")
        new = pat.sub(r"\\textminus{}", txt)
        if new != txt:
            f.write_text(new, encoding="utf-8")


def main():
    import json

    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="paper")
    ap.add_argument("--data", default="configs/data.yaml")
    args = ap.parse_args()
    res, out = Path(args.results), Path(args.out)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    (out / "tables").mkdir(parents=True, exist_ok=True)
    summary = pd.read_csv(res / "summary.csv")
    byh = pd.read_csv(res / "by_horizon.csv")
    byvar = pd.read_csv(res / "by_variable.csv")
    mort = pd.read_csv(res / "mortality.csv")
    an = json.load(open(res / "analysis" / "paper_analysis.json"))
    facts = json.load(open(res / "analysis" / "data_facts.json"))
    audit = json.load(open(res / "audit" / "phase0.json"))
    params, epoch_sec = facts["params"], facts["rssm_epoch_sec"]
    abl_path = res / "analysis" / "ablations.json"
    abl = json.load(open(abl_path)) if abl_path.exists() else None
    if abl is not None:
        ablation_table(abl, out / "tables")
    main_table(summary, out / "tables")
    mortality_table(mort, out / "tables")
    per_variable_table(byvar, an["bootstrap"]["counts"], out / "tables")
    bootstrap_tables(an, out / "tables")
    trend_table(an, out / "tables")
    baseline_hparams_table(out / "tables", params)
    numbers(summary, byh, byvar, mort, an, facts, audit, params, epoch_sec, out / "tables", abl)
    fig_horizon(byh, out / "figures")
    fig_per_variable(byvar, out / "figures")
    fig_calibration(summary, out / "figures")
    fig_forecasts(res, args.data, out / "figures")
    typeset_minus(out / "tables")
    print(f"wrote figures and tables to {out}")


if __name__ == "__main__":
    main()
