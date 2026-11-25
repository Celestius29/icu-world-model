"""Forecast plots with uncertainty bands (original units)."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# reference palette (light): forecast = categorical slot 1; observations in text inks
FORECAST = "#2a78d6"
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#8a8984"
GRID = "#e4e3df"
SURFACE = "#fcfcfb"

UNITS = {"HR": "bpm", "MAP": "mmHg", "SysABP": "mmHg", "NIMAP": "mmHg", "Temp": "°C",
         "Urine": "mL/h", "GCS": "", "RespRate": "/min", "Glucose": "mg/dL",
         "Creatinine": "mg/dL", "FiO2": "", "Lactate": "mmol/L"}


def plot_patients(record_ids, var_names, values_raw, mask, q_raw, qs, context_hours, title, path):
    """values_raw/mask: [P, 48, V] for the chosen variables; q_raw: [Q, P, H, V]."""
    qs = list(np.round(qs, 3))
    i05, i25, i50, i75, i95 = (qs.index(q) for q in (0.05, 0.25, 0.5, 0.75, 0.95))
    n_p, n_v = len(record_ids), len(var_names)
    fig, axes = plt.subplots(n_p, n_v, figsize=(2.6 * n_v, 1.9 * n_p), sharex=True,
                             facecolor=SURFACE, squeeze=False)
    hrs = np.arange(values_raw.shape[1]) + 0.5
    fh = hrs[context_hours:]
    for p in range(n_p):
        for v in range(n_v):
            ax = axes[p, v]
            ax.set_facecolor(SURFACE)
            ax.fill_between(fh, q_raw[i05, p, :, v], q_raw[i95, p, :, v], color=FORECAST,
                            alpha=0.15, lw=0, label="90% interval")
            ax.fill_between(fh, q_raw[i25, p, :, v], q_raw[i75, p, :, v], color=FORECAST,
                            alpha=0.35, lw=0, label="50% interval")
            ax.plot(fh, q_raw[i50, p, :, v], color=FORECAST, lw=2, label="forecast median")
            m = mask[p, :, v] > 0
            ctx, fut = m.copy(), m.copy()
            ctx[context_hours:] = False
            fut[:context_hours] = False
            ax.plot(hrs[ctx], values_raw[p, ctx, v], "o", ms=3.5, color=INK_2, mfc=INK_2,
                    mec=SURFACE, mew=0.6, label="observed (context)")
            ax.plot(hrs[fut], values_raw[p, fut, v], "o", ms=3.5, color=INK, mfc=SURFACE,
                    mew=1.2, label="observed (held out)")
            ax.axvline(context_hours, color=MUTED, lw=1, ls=(0, (3, 3)))
            ax.grid(True, color=GRID, lw=0.6)
            ax.set_axisbelow(True)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            for s in ("left", "bottom"):
                ax.spines[s].set_color(MUTED)
            ax.tick_params(colors=INK_2, labelsize=7, length=2)
            if p == 0:
                unit = UNITS.get(var_names[v], "")
                ax.set_title(var_names[v] + (f" ({unit})" if unit else ""), fontsize=9, color=INK)
            if v == 0:
                ax.set_ylabel(f"patient {record_ids[p]}", fontsize=8, color=INK_2)
            if p == n_p - 1:
                ax.set_xlabel("hours since ICU admission", fontsize=7, color=INK_2)
                ax.set_xticks([0, 12, 24, 36, 48])
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, frameon=False, fontsize=8,
               bbox_to_anchor=(0.5, 1.0), labelcolor=INK_2)
    fig.suptitle(title, fontsize=11, color=INK, y=1.04)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
