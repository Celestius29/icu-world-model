"""Build the README figures in assets/ (diagrams + result charts as PNG).

Usage:  python scripts/make_readme_figures.py --results results --data data/processed --out assets
Needs results/ (after make_table.py and mortality.py) and data/processed/train.npz.
Only aggregate statistics are plotted from the data (observation rates); the example
forecast panels are copied from results/plots/.
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.ticker  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import make_paper_assets as mpa  # noqa: E402
from icuwm.data.variables import TARGET_VARS, VAR_INDEX  # noqa: E402

ACCENT, INK, INK2, MUTED, GRID = mpa.ACCENT, mpa.INK, mpa.INK2, mpa.MUTED, mpa.GRID
ACCENT_SOFT, MEM, MEM_SOFT, BG = "#dbe8f8", "#c2620e", "#f8e6d4", "#ffffff"
DPI = 200


# ---------------------------------------------------------------- diagram helpers
def box(ax, x, y, w, h, text, fc="#f4f4f2", ec=MUTED, color=INK, size=9, bold=False, lw=1.0):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=fc, ec=ec, lw=lw))
    ax.text(x, y, text, ha="center", va="center", fontsize=size, color=color,
            fontweight="bold" if bold else "normal", linespacing=1.3)


def arrow(ax, p, q, color=INK2, lw=1.1, ls="-", rad=0.0, style="-|>"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=9, color=color, lw=lw,
                                 linestyle=ls, connectionstyle=f"arc3,rad={rad}", shrinkA=2, shrinkB=2))


def canvas(w, h, xlim, ylim):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.axis("off")
    fig.patch.set_facecolor(BG)
    return fig, ax


# ---------------------------------------------------------------- figures
def fig_architecture(out: Path):
    """RSSM + observation memory unrolled: filtering on hours 1-24, imagination on 25-48."""
    fig, ax = canvas(12, 5.6, (0, 12), (0, 5.6))
    ax.add_patch(FancyBboxPatch((0.25, 0.6), 6.05, 4.7, boxstyle="round,pad=0,rounding_size=0.1",
                                fc="#fafaf8", ec=GRID, lw=1))
    ax.add_patch(FancyBboxPatch((6.55, 0.6), 5.2, 4.7, boxstyle="round,pad=0,rounding_size=0.1",
                                fc="#f5f9fe", ec=GRID, lw=1))
    ax.text(0.45, 5.05, "Filtering  (hours 1-24, observations available)", fontsize=10, color=INK, fontweight="bold")
    ax.text(6.75, 5.05, "Imagination  (hours 25-48, open-loop prior rollouts)", fontsize=10, color=INK,
            fontweight="bold")

    yx, ye, yz, yh, yl, yd = 1.05, 1.95, 2.85, 3.75, 4.5, 1.95
    cols = [2.0, 4.75]
    # static init
    box(ax, 0.72, yh, 0.6, 0.55, "static\ns$_0$", fc="#eeeeea", size=8)
    for i, c in enumerate(cols):
        t = "t-1" if i == 0 else "t"
        box(ax, c, yx, 1.25, 0.5, f"x$_{{{t}}}$, m$_{{{t}}}$, δ$_{{{t}}}$", fc="#eeeeea", size=8.5)
        box(ax, c, ye, 1.25, 0.5, "encoder e", fc="#eeeeea", size=8.5)
        box(ax, c, yz, 1.25, 0.55, f"z$_{{{t}}}$ ~ q(z | h, e)", fc=ACCENT_SOFT, ec=ACCENT, size=8.5)
        box(ax, c, yh, 1.25, 0.55, f"h$_{{{t}}}$  (GRU)", fc="#ffffff", ec=INK2, size=8.5, bold=True)
        box(ax, c, yl, 1.25, 0.42, f"memory l$_{{{t}}}$", fc=MEM_SOFT, ec=MEM, size=8.5)
        arrow(ax, (c, yx + 0.25), (c, ye - 0.25))
        arrow(ax, (c + 0.35, yz - 0.28), (c + 0.85, yd + 0.38), color=INK2)
        arrow(ax, (c, ye + 0.25), (c, yz - 0.28))
        arrow(ax, (c, yh - 0.28), (c, yz + 0.28), color=ACCENT)
        box(ax, c + 1.05, yd, 0.8, 0.7, "decoder\np(x$_t$|h,z,l$_{t-1}$)", fc="#ffffff", ec=MUTED, size=7)
    arrow(ax, (0.72 + 0.31, yh), (cols[0] - 0.63, yh))
    arrow(ax, (cols[0] + 0.63, yh), (cols[1] - 0.63, yh), color=INK, lw=1.6)
    arrow(ax, (cols[0] + 0.63, yz + 0.1), (cols[1] - 0.63, yh - 0.12), color=ACCENT, rad=0.0)
    arrow(ax, (cols[0] + 0.63, yl), (cols[1] - 0.63, yl), color=MEM, lw=1.4)
    arrow(ax, (cols[1] + 0.63, yh), (6.25, yh), color=INK, lw=1.6)
    arrow(ax, (cols[1] + 0.63, yl), (6.25, yl), color=MEM, lw=1.4)
    # observation updates memory (after decoding)
    arrow(ax, (cols[1] - 0.63, yx + 0.1), (cols[1] - 0.63, yl - 0.21), color=MEM, ls=(0, (3, 2)), rad=-0.35)
    ax.text(cols[1] - 1.45, yx, "x$_t$ updates l\nafter decoding", fontsize=7, color=MEM, ha="center", va="center")

    # imagination
    ic = [7.6, 9.4, 11.0]
    labels = ["25", "26", "48"]
    for c, t in zip(ic, labels):
        box(ax, c, yh, 1.1, 0.55, f"h$_{{{t}}}$", fc="#ffffff", ec=INK2, size=8.5, bold=True)
        box(ax, c, yz, 1.1, 0.55, f"z$_{{{t}}}$ ~ p(z | h)", fc=ACCENT_SOFT, ec=ACCENT, size=8.5)
        box(ax, c, yl, 1.1, 0.42, "l frozen, age+1", fc=MEM_SOFT, ec=MEM, size=7.5)
        box(ax, c, 1.55, 1.1, 0.6, f"x̂$_{{{t}}}$  mean, σ²", fc="#ffffff", ec=ACCENT, size=8.5)
        arrow(ax, (c, yh - 0.28), (c, yz + 0.28), color=ACCENT)
        arrow(ax, (c, yz - 0.28), (c, 1.55 + 0.3))
    arrow(ax, (6.25, yh), (ic[0] - 0.56, yh), color=INK, lw=1.6)
    arrow(ax, (6.25, yl), (ic[0] - 0.56, yl), color=MEM, lw=1.4)
    for a, b in [(ic[0], ic[1])]:
        arrow(ax, (a + 0.56, yh), (b - 0.56, yh), color=INK, lw=1.6)
        arrow(ax, (a + 0.56, yz + 0.1), (b - 0.56, yh - 0.12), color=ACCENT)
        arrow(ax, (a + 0.56, yl), (b - 0.56, yl), color=MEM, lw=1.4)
    for y in (yh, yl):
        ax.text((ic[1] + ic[2]) / 2, y, "···", ha="center", va="center", fontsize=14, color=INK2)
    ax.text(9.15, 0.32, "×100 sampled rollouts  →  Gaussian-mixture forecast (mean, intervals, CRPS, NLL)",
            ha="center", fontsize=8, color=INK2, style="italic")
    ax.text(3.25, 0.32, "loss: masked ELBO  Σ log p(x|h,z,l) − β·KL(q‖p)  +  open-loop forecast NLL",
            ha="center", fontsize=8, color=INK2, style="italic")
    fig.savefig(out / "architecture.png", dpi=DPI, bbox_inches="tight", facecolor=BG)
    plt.close(fig)


def fig_pipeline(out: Path):
    fig, ax = canvas(12, 2.2, (0, 12), (0.35, 2.6))
    steps = [("Raw records", "8,000 ICU stays\n(time, param, value)"),
             ("Clean", "out-of-range → missing\n(logged, never 'fixed')"),
             ("Hourly bins", "values, mask, Δt\n[N, 48, 37]"),
             ("Split + normalise", "A → train/val (80/20)\nB → test · train-only z"),
             ("Models", "LOCF · Mean · GRU\nTransformer · RSSM"),
             ("Evaluate", "MAE · NLL · CRPS\ncoverage · mortality")]
    xs = np.linspace(1.0, 11.0, len(steps))
    for i, (x, (t, d)) in enumerate(zip(xs, steps)):
        hi = i == 4
        box(ax, x, 1.55, 1.7, 0.6, t, fc=ACCENT_SOFT if hi else "#f4f4f2", ec=ACCENT if hi else MUTED,
            size=9.5, bold=True)
        ax.text(x, 0.85, d, ha="center", va="center", fontsize=7.8, color=INK2, linespacing=1.35)
        if i:
            arrow(ax, (xs[i - 1] + 0.86, 1.55), (x - 0.86, 1.55), lw=1.3)
    ax.text(6.0, 2.35, "observe hours 0-24  →  forecast hours 25-48 for 36 variables, scored on observed entries only",
            ha="center", fontsize=9, color=INK)
    fig.savefig(out / "pipeline.png", dpi=DPI, bbox_inches="tight", facecolor=BG)
    plt.close(fig)


def fig_missingness(data: Path, out: Path):
    mask = np.load(data / "train.npz")["mask"]
    idx = [VAR_INDEX[v] for v in TARGET_VARS]
    rate = mask[:, :, idx].mean(axis=(0, 1))
    order = np.argsort(rate)[::-1]
    names = [TARGET_VARS[i] for i in order]
    r = rate[order] * 100
    fig, ax = plt.subplots(figsize=(10, 3.2))
    ax.bar(range(len(r)), r, color=[ACCENT if v >= 20 else MUTED for v in r], width=0.75)
    ax.set_xticks(range(len(r)))
    ax.set_xticklabels(names, rotation=70, fontsize=7.5)
    ax.set_ylabel("% of hourly cells observed")
    ax.set_yscale("log")
    ax.set_yticks([0.1, 1, 10, 100])
    ax.set_yticklabels(["0.1", "1", "10", "100"])
    ax.grid(True, axis="y", color=GRID, lw=0.5)
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=ACCENT, label="dense (>= 20% of hours)"),
                       plt.Rectangle((0, 0), 1, 1, color=MUTED, label="sparse labs")],
              frameon=False, fontsize=8, loc="upper right")
    ax.set_title(f"Observation rate per variable (train, 48 h): {mask[:, :, idx].mean() * 100:.1f}% of cells observed "
                 "overall", fontsize=9, color=INK, loc="left")
    fig.tight_layout()
    fig.savefig(out / "missingness.png", dpi=DPI)
    plt.close(fig)


def fig_headline(summary: pd.DataFrame, out: Path):
    s = summary[summary.average == "all_macro"].set_index("model")
    models = mpa.ORDER
    fig, axes = plt.subplots(1, 3, figsize=(11, 2.9))
    for ax, k, lab in zip(axes, ["mae", "nll", "crps"], ["MAE", "NLL", "CRPS"]):
        m, e = s.loc[models, f"{k}_mean"], s.loc[models, f"{k}_std"]
        y = np.arange(len(models))[::-1]
        ax.barh(y, m, xerr=e, color=[ACCENT if x == "rssm" else "#c9c8c3" for x in models], height=0.65,
                error_kw={"lw": 0.8, "capsize": 2})
        for yi, v, sd in zip(y, m, e):
            ax.text(v + sd + 0.02 * m.max(), yi, f"{v:.3f}", va="center", fontsize=7.5, color=INK2)
        ax.set_yticks(y)
        ax.set_yticklabels([mpa.NAMES[x] for x in models] if ax is axes[0] else [])
        ax.set_title(f"{lab}  (lower is better)", fontsize=9, color=INK, loc="left")
        ax.set_xlim(0, m.max() * 1.2)
        ax.grid(True, axis="x", color=GRID, lw=0.5)
    fig.suptitle(f"Test set (PhysioNet set B, 4,000 stays), macro average over 36 variables, mean ± std over {int(s.loc['rssm', 'n_seeds'])} seeds",
                 fontsize=9, color=INK2, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out / "headline_results.png", dpi=DPI)
    plt.close(fig)


def fig_mortality(mort: pd.DataFrame, out: Path):
    label = {"mortality_gru": "GRU classifier (supervised)", "rssm_probe_state": "RSSM + memory: probe [h, z, l]",
             "rssm_latent_probe_hz": "RSSM latent-only: probe [h, z]", "rssm_probe_hz": "RSSM + memory: probe [h, z]"}
    m = mort.set_index("model").loc[list(label)]
    fig, axes = plt.subplots(1, 2, figsize=(9, 2.3))
    for ax, k in zip(axes, ["auroc", "auprc"]):
        y = np.arange(len(m))[::-1]
        ax.barh(y, m[k], xerr=m[f"{k}_sd"], height=0.6, error_kw={"lw": 0.8, "capsize": 2},
                color=[MUTED, ACCENT, "#9cc0ea", "#c9c8c3"])
        for yi, v, sd in zip(y, m[k], m[f"{k}_sd"]):
            ax.text(v + sd + 0.006, yi, f"{v:.3f}", va="center", fontsize=7.5, color=INK2)
        ax.set_yticks(y)
        ax.set_yticklabels(list(label.values()) if ax is axes[0] else [])
        lo = 0.5 if k == "auroc" else 0.0
        ax.set_xlim(lo, m[k].max() * 1.12)
        ax.set_title(k.upper() + ("  (chance 0.5)" if k == "auroc" else "  (prevalence 0.14)"), fontsize=9,
                     color=INK, loc="left")
        ax.grid(True, axis="x", color=GRID, lw=0.5)
    fig.tight_layout()
    fig.savefig(out / "mortality.png", dpi=DPI)
    plt.close(fig)


def _forest(ax, rows, title, ref_label):
    """rows: list of (label, diff, lo, hi, highlight). Horizontal interval plot around zero."""
    y = np.arange(len(rows))[::-1]
    for yi, (lab, d, lo, hi, hl) in zip(y, rows):
        c = ACCENT if hl else INK2
        ax.plot([lo, hi], [yi, yi], color=c, lw=1.6, solid_capstyle="butt")
        ax.plot([d], [yi], "o", ms=4, color=c)
    ax.axvline(0, color=MUTED, lw=0.8, ls="--")
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows])
    ax.set_title(title, fontsize=9, color=INK, loc="left")
    ax.grid(True, axis="x", color=GRID, lw=0.5)
    ax.tick_params(labelsize=7.5)
    ax.set_xlabel(ref_label, fontsize=7.5, color=INK2)
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5))


def fig_paired(analysis: dict, out: Path):
    """Paired test differences, memory RSSM minus each model, with 95% patient-bootstrap intervals."""
    pv = analysis["bootstrap"]["paired_vs_rssm"]
    models = [m for m in mpa.ORDER if m in pv]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.1))
    for ax, k, lab in zip(axes, ["mae", "nll", "crps"], ["MAE", "NLL", "CRPS"]):
        rows = [(mpa.NAMES[m], pv[m][k]["diff"], *pv[m][k]["ci95"], m == "transformer_ens") for m in models]
        _forest(ax, rows, f"{lab}: memory RSSM minus model", "negative favours the memory RSSM")
        if ax is not axes[0]:
            ax.set_yticklabels([])
    fig.suptitle(f"Paired differences on the test set, 95% patient-bootstrap intervals "
                 f"({analysis['bootstrap']['n_boot']} replicates)", fontsize=9, color=INK2, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out / "paired_differences.png", dpi=DPI)
    plt.close(fig)


def fig_ablations(abl: dict, out: Path):
    """Ablations: variant minus main model on test, with 95% patient-bootstrap intervals."""
    names = {"abl_no_open": "No open-loop loss", "abl_input_only": "Memory as decoder input only"}
    pv = abl["paired_vs_rssm_test"]
    fig, axes = plt.subplots(1, 3, figsize=(11, 1.9))
    for ax, k, lab in zip(axes, ["mae", "nll", "sparse_mae"], ["MAE", "NLL", "Sparse-lab MAE"]):
        rows = [(names[v], pv[v][k]["diff"], *pv[v][k]["ci95"], False) for v in names]
        _forest(ax, rows, f"{lab}: variant minus main model", "positive = removing the component hurts")
        ax.set_xlim(left=min(0, ax.get_xlim()[0]))
        if ax is not axes[0]:
            ax.set_yticklabels([])
    fig.suptitle(f"Ablations on the test set (seeds {', '.join(map(str, abl['seeds']))}), "
                 f"95% patient-bootstrap intervals", fontsize=9, color=INK2, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out / "ablations.png", dpi=DPI)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--out", default="assets")
    args = ap.parse_args()
    res, out = Path(args.results), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    summary = pd.read_csv(res / "summary.csv")
    byh = pd.read_csv(res / "by_horizon.csv")
    byvar = pd.read_csv(res / "by_variable.csv")
    mort = pd.read_csv(res / "mortality.csv")

    fig_architecture(out)
    fig_pipeline(out)
    fig_missingness(Path(args.data), out)
    fig_headline(summary, out)
    fig_mortality(mort, out)
    ana, abl = res / "analysis" / "paper_analysis.json", res / "analysis" / "ablations.json"
    if ana.exists():
        fig_paired(json.loads(ana.read_text()), out)
    if abl.exists():
        fig_ablations(json.loads(abl.read_text()), out)
    mpa.fig_horizon(byh, out, ext="png", dpi=DPI)
    mpa.fig_per_variable(byvar, out, ext="png", dpi=DPI)
    mpa.fig_calibration(summary, out, ext="png", dpi=DPI)
    for m in ["rssm", "rssm_latent", "transformer"]:
        shutil.copy(res / "plots" / f"{m}_seed0.png", out / f"forecasts_{m}.png")
    print(f"wrote README figures to {out}")


if __name__ == "__main__":
    main()
