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
NAMES = {"mean": "Mean", "locf": "LOCF", "gru": "GRU", "transformer": "Transformer",
         "rssm_latent": "RSSM (latent only)", "rssm": "RSSM + memory (ours)"}
ORDER = list(NAMES)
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
        if m == "rssm":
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


def per_variable_table(byvar: pd.DataFrame, out: Path):
    mae = byvar[byvar.metric == "mae"].pivot_table(index="variable", columns="model", values="mean")
    raw = byvar[byvar.metric == "mae_raw"].pivot_table(index="variable", columns="model", values="mean")
    cols = ["locf", "gru", "transformer", "rssm_latent", "rssm"]
    rows = []
    for v in sorted(mae.index, key=str.lower):
        best = mae.loc[v, cols].idxmin()
        cells = [v] + [f"\\textbf{{{mae.loc[v, c]:.3f}}}" if c == best else f"{mae.loc[v, c]:.3f}" for c in cols]
        cells.append(f"{raw.loc[v, 'rssm']:.3g}")
        rows.append(" & ".join(cells) + r" \\")
    (out / "per_variable.tex").write_text(
        "\\begin{tabular}{@{}lccccc@{\\hspace{12pt}}r@{}}\n\\toprule\n"
        " & \\multicolumn{5}{c}{MAE, normalised units} & Ours, raw \\\\\n"
        "\\cmidrule(lr){2-6}\n"
        "Variable & LOCF & GRU & Transf. & RSSM (latent) & RSSM + mem. & units \\\\\n\\midrule\n"
        + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n", encoding="utf-8")


# ------------------------------------------------------------------ figures
def fig_horizon(byh: pd.DataFrame, out: Path, ext="pdf", **kw):
    d = byh[byh.metric == "mae"]
    fig, ax = plt.subplots(figsize=(HALF, 2.05))
    for m, c, lw, a in [("locf", INK2, 1.0, 1.0), ("gru", MUTED, 1.0, 0.9), ("transformer", MUTED, 1.0, 0.55),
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
    ax.set_xlabel("MAE (normalised, 3-seed mean)")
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
    fig, ax = plt.subplots(figsize=(HALF, 1.75))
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


def main():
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
    main_table(summary, out / "tables")
    mortality_table(mort, out / "tables")
    per_variable_table(byvar, out / "tables")
    fig_horizon(byh, out / "figures")
    fig_per_variable(byvar, out / "figures")
    fig_calibration(summary, out / "figures")
    fig_forecasts(res, args.data, out / "figures")
    print(f"wrote figures and tables to {out}")


if __name__ == "__main__":
    main()
