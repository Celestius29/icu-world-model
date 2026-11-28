"""Build the paper's figures and LaTeX tables from results/ (run after make_table.py).

Usage:  python scripts/make_paper_assets.py --results results --out paper
Writes paper/figures/*.pdf|png and paper/tables/*.tex.
"""
import argparse
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ACCENT, INK, INK2, MUTED, GRID = "#2a78d6", "#0b0b0b", "#52514e", "#8a8984", "#e4e3df"
NAMES = {"mean": "Mean", "locf": "LOCF", "gru": "GRU", "transformer": "Transformer",
         "rssm_latent": "RSSM (latent only)", "rssm": "RSSM + memory (ours)"}
ORDER = list(NAMES)
SPARSE = ["Creatinine", "BUN", "Platelets", "Bilirubin", "ALT", "Na"]
DENSE = ["HR", "MAP", "RespRate", "Urine", "Temp", "Glucose"]

plt.rcParams.update({"font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
                     "axes.spines.right": False, "pdf.fonttype": 42})


def fmt(m, s, bold=False, digits=3):
    t = f"{m:.{digits}f}" if s == 0 else f"{m:.{digits}f} $\\pm$ {s:.{digits}f}"
    return f"\\textbf{{{t}}}" if bold else t


def main_table(summary: pd.DataFrame, out: Path):
    rows = []
    s = summary[summary.average == "all_macro"].set_index("model")
    mi = summary[summary.average == "all_micro"].set_index("model")
    best = {"mae": s.mae_mean.idxmin(), "nll": s.nll_mean.idxmin(), "crps": s.crps_mean.idxmin()}
    for m in ORDER:
        r, q = s.loc[m], mi.loc[m]
        cells = [NAMES[m], "--" if m in ("mean", "locf") else str(int(r.n_seeds))]
        for k in ["mae", "nll", "crps"]:
            cells.append(fmt(r[f"{k}_mean"], r[f"{k}_std"], best[k] == m))
        cells += [f"{r.cover50_mean:.3f}", f"{r.cover90_mean:.3f}", f"{q.mae_mean:.3f}", f"{q.nll_mean:.3f}"]
        rows.append(" & ".join(cells) + r" \\")
    body = "\n".join(rows)
    (out / "main_results.tex").write_text(
        "\\begin{tabular}{lcccccc|cc}\n\\toprule\n"
        " & & \\multicolumn{5}{c|}{Macro average over 36 variables} & \\multicolumn{2}{c}{Micro average} \\\\\n"
        "Model & Seeds & MAE $\\downarrow$ & NLL $\\downarrow$ & CRPS $\\downarrow$ & Cov.\\,50\\% & Cov.\\,90\\% & MAE & NLL \\\\\n"
        "\\midrule\n" + body + "\n\\bottomrule\n\\end{tabular}\n", encoding="utf-8")


def mortality_table(mort: pd.DataFrame, out: Path):
    label = {"mortality_gru": "GRU classifier (supervised, end-to-end)",
             "rssm_probe_state": "RSSM + memory, probe on $[h, \\mu_z, l]$",
             "rssm_latent_probe_hz": "RSSM (latent only), probe on $[h, \\mu_z]$",
             "rssm_probe_hz": "RSSM + memory, probe on $[h, \\mu_z]$ only"}
    rows = []
    for k, name in label.items():
        r = mort.set_index("model").loc[k]
        rows.append(f"{name} & {r.auroc:.3f} $\\pm$ {r.auroc_sd:.3f} & {r.auprc:.3f} $\\pm$ {r.auprc_sd:.3f} \\\\")
    (out / "mortality.tex").write_text(
        "\\begin{tabular}{lcc}\n\\toprule\nModel (features from hours 0--24) & AUROC & AUPRC \\\\\n\\midrule\n"
        + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n", encoding="utf-8")


def per_variable_table(byvar: pd.DataFrame, out: Path):
    mae = byvar[byvar.metric == "mae"].pivot_table(index="variable", columns="model", values="mean")
    raw = byvar[byvar.metric == "mae_raw"].pivot_table(index="variable", columns="model", values="mean")
    cols = ["locf", "transformer", "rssm_latent", "rssm"]
    rows = []
    for v in sorted(mae.index, key=str.lower):
        best = mae.loc[v, cols].idxmin()
        cells = [v] + [f"\\textbf{{{mae.loc[v, c]:.3f}}}" if c == best else f"{mae.loc[v, c]:.3f}" for c in cols]
        cells.append(f"{raw.loc[v, 'rssm']:.3g}")
        rows.append(" & ".join(cells) + r" \\")
    (out / "per_variable.tex").write_text(
        "\\begin{tabular}{lcccc|c}\n\\toprule\n"
        "Variable & LOCF & Transformer & RSSM (latent) & RSSM + memory & RSSM MAE (raw units) \\\\\n\\midrule\n"
        + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n", encoding="utf-8")


def fig_horizon(byh: pd.DataFrame, out: Path, ext="pdf", **kw):
    d = byh[byh.metric == "mae"]
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    for m, c, lw, a in [("locf", MUTED, 1.2, 1.0), ("transformer", MUTED, 1.2, 0.6),
                        ("rssm_latent", MUTED, 1.2, 0.35), ("rssm", ACCENT, 2.0, 1.0)]:
        r = d[d.model == m].sort_values("horizon")
        ax.plot(r.horizon, r["mean"], color=c, lw=lw, alpha=a, label=NAMES[m])
        ax.fill_between(r.horizon, r["mean"] - r["std"], r["mean"] + r["std"], color=c, alpha=0.15 * a, lw=0)
    ax.set_xlabel("hours after the 24-h context")
    ax.set_ylabel("MAE (normalised, micro avg.)")
    ax.set_xticks([1, 6, 12, 18, 24])
    ax.grid(True, color=GRID, lw=0.5)
    ax.legend(frameon=False, fontsize=6.5, loc="upper left")
    fig.tight_layout()
    fig.savefig(out / f"mae_by_horizon.{ext}", **kw)
    plt.close(fig)


def fig_per_variable(byvar: pd.DataFrame, out: Path, ext="pdf", **kw):
    mae = byvar[byvar.metric == "mae"].pivot_table(index="variable", columns="model", values="mean")
    vs = SPARSE + DENSE
    fig, ax = plt.subplots(figsize=(3.4, 3.4))
    ys = list(range(len(vs)))[::-1]
    ys = [y + (0.6 if i < len(SPARSE) else 0) for i, y in enumerate(ys)]
    for v, y in zip(vs, ys):
        a, b, l = mae.loc[v, "rssm_latent"], mae.loc[v, "rssm"], mae.loc[v, "locf"]
        ax.plot([a, b], [y, y], color=ACCENT if b < a - 0.02 else MUTED, lw=1)
        ax.plot(a, y, "o", ms=4.5, mfc="white", mec=MUTED, mew=1)
        ax.plot(b, y, "o", ms=4.5, color=ACCENT)
        ax.plot([l, l], [y - 0.3, y + 0.3], color=INK, lw=1.4)
    ax.set_yticks(ys)
    ax.set_yticklabels(vs)
    ax.set_xlim(0, 0.85)
    ax.set_xlabel("MAE (normalised, 3-seed mean)")
    ax.grid(True, axis="x", color=GRID, lw=0.5)
    ax.text(0.01, ys[0] + 0.75, "sparse labs", ha="left", fontsize=7, color=INK2, fontweight="bold")
    ax.text(0.01, ys[len(SPARSE)] + 0.75, "dense vitals", ha="left", fontsize=7, color=INK2, fontweight="bold")
    h = [plt.Line2D([], [], marker="o", ls="", mfc="white", mec=MUTED, label="RSSM (latent only)"),
         plt.Line2D([], [], marker="o", ls="", color=ACCENT, label="RSSM + memory"),
         plt.Line2D([], [], marker="|", ls="", color=INK, ms=8, label="LOCF")]
    ax.legend(handles=h, frameon=False, fontsize=6.5, loc="upper center", ncol=3,
              bbox_to_anchor=(0.45, -0.16), handletextpad=0.2, columnspacing=0.8)
    fig.tight_layout()
    fig.savefig(out / f"per_variable.{ext}", bbox_inches="tight", **kw)
    plt.close(fig)


def fig_calibration(summary: pd.DataFrame, out: Path, ext="pdf", **kw):
    s = summary[summary.average == "all_micro"].set_index("model")
    fig, ax = plt.subplots(figsize=(3.4, 2.0))
    for i, m in enumerate(ORDER[::-1]):
        c = ACCENT if m == "rssm" else MUTED
        ax.plot([s.loc[m, "cover50_mean"], s.loc[m, "cover90_mean"]], [i, i], color=GRID, lw=1)
        ax.plot([s.loc[m, "cover50_mean"], s.loc[m, "cover90_mean"]], [i, i], "o", ms=4.5, color=c)
    for x in (0.5, 0.9):
        ax.axvline(x, color=INK2, lw=0.8, ls=(0, (3, 3)))
    ax.set_yticks(range(len(ORDER)))
    ax.set_yticklabels([NAMES[m] for m in ORDER[::-1]])
    ax.set_xlim(0.45, 0.97)
    ax.set_xlabel("coverage of 50% and 90% intervals")
    fig.tight_layout()
    fig.savefig(out / f"calibration.{ext}", **kw)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="paper")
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
    shutil.copy(res / "plots" / "rssm_seed0.png", out / "figures" / "forecasts_rssm.png")
    print(f"wrote figures and tables to {out}")


if __name__ == "__main__":
    main()
