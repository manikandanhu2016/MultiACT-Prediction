"""MultiACT ablation figure from runs/abl/ablation_table.csv (tools/ablation_table.py of the ablation study).

(a) change of minFDE@6 and brier-minFDE@6 relative to the full model on the same seed, with 95 %
    paired-bootstrap intervals; the grey band is the seed-to-seed spread (+-1 s.d.) of the full model.
(b) calibration of each variant: mode ECE and endpoint calibration error.

Usage: python tools/figures/ablation_figure.py runs/abl/ablation_table.csv out.png
"""

import csv
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D

NAMES = {
    "full": "Full model",
    "map_free": "No map (agent only)",
    "no_refine": "No refinement stage",
    "no_goal": "No goal stage",
    "no_interaction": "No agent–agent interaction",
    "frame_scene": "Scene-centric frame",
    "no_uncertainty": "No uncertainty head",
    "single_stream": "Single shared encoder",
    "frame_translation": "Translation-only frames",
    "loss_brier": "Brier score loss",
}
C_FDE, C_BR, WORSE, BETTER = "#1f5fa8", "#c0392b", "#c0392b", "#2e7d32"


def main(src, out):
    have = {f.name for f in font_manager.fontManager.ttflist}
    plt.rcParams.update({"font.family": "Times New Roman" if "Times New Roman" in have else "Liberation Serif",
                         "mathtext.fontset": "stix", "font.size": 7.5, "axes.linewidth": 0.6,
                         "xtick.major.width": 0.6, "ytick.major.width": 0.6})
    rows = {r["variant"]: r for r in csv.DictReader(open(src))}
    full = rows["full"]
    var = sorted([v for v in rows if v != "full"], key=lambda v: -float(rows[v]["d_brier-minFDE"]))
    f = lambda r, k: float(r[k])

    MM = 1 / 25.4
    fig, (a, b) = plt.subplots(1, 2, figsize=(183 * MM, 72 * MM), gridspec_kw={"width_ratios": [1.45, 1]})
    y = list(range(len(var)))[::-1]
    sd = f(full, "brier-minFDE_sd")
    a.axvspan(-sd, sd, color="0.88", zorder=0, lw=0)
    a.axvline(0, color="0.35", lw=0.7, zorder=1)
    for yi, v in zip(y, var):
        r = rows[v]
        for k, col, dy, mk in (("minFDE", C_FDE, 0.15, "o"), ("brier-minFDE", C_BR, -0.15, "s")):
            m, lo, hi = f(r, f"d_{k}"), f(r, f"d_{k}_lo"), f(r, f"d_{k}_hi")
            a.plot([lo, hi], [yi + dy] * 2, color=col, lw=1.1, zorder=3)
            a.plot(m, yi + dy, mk, color=col, ms=3.6, zorder=4, mec="white", mew=0.4)
        d = f(r, "d_brier-minFDE")
        a.text(1.02, yi, f"{d:+.3f}".replace("-", "\u2212"), va="center", ha="left", fontsize=6.8,
               color=WORSE if d > 0 else BETTER, transform=a.get_yaxis_transform(), clip_on=False)
    a.set_yticks(y)
    a.set_yticklabels([NAMES[v] for v in var])
    a.set_xlim(-0.12, 0.47)
    a.set_ylim(-0.7, len(var) - 0.3)
    a.set_xlabel("Change relative to the full model (m); positive = worse")
    a.spines[["top", "right"]].set_visible(False)
    a.text(1.02, len(var) - 0.45, "Δ brier", ha="left", fontsize=6.8, fontweight="bold",
           transform=a.get_yaxis_transform(), clip_on=False)
    a.legend(handles=[Line2D([], [], color=C_FDE, marker="o", ms=3.6, lw=1.1, label="Δ minFDE@6"),
                      Line2D([], [], color=C_BR, marker="s", ms=3.6, lw=1.1, label="Δ brier-minFDE@6"),
                      plt.Rectangle((0, 0), 1, 1, fc="0.88", label="Seed spread of full model (±1 s.d.)")],
             loc="lower right", frameon=False, fontsize=6.6, bbox_to_anchor=(1.0, 0.08))
    a.set_title("(a) Accuracy", loc="left", fontweight="bold", fontsize=8)

    allv = ["full"] + var
    yb = list(range(len(allv)))[::-1]
    h = 0.36
    b.barh([v + h / 2 for v in yb], [f(rows[v], "mode_ECE_FDE2") for v in allv], height=h, color="#7b5ea7",
           label="Mode ECE", zorder=3)
    b.barh([v - h / 2 for v in yb], [f(rows[v], "endpoint_calibration_error") for v in allv], height=h,
           color="#e39b2d", label="Endpoint calibration error", zorder=3)
    b.set_yticks(yb)
    b.set_yticklabels([NAMES[v] for v in allv])
    b.get_yticklabels()[0].set_fontweight("bold")
    b.set_xlabel("Calibration error (lower is better)")
    b.set_ylim(-0.7, len(allv) - 0.3)
    b.grid(axis="x", color="0.9", lw=0.5, zorder=0)
    b.spines[["top", "right"]].set_visible(False)
    b.legend(loc="upper center", bbox_to_anchor=(0.32, -0.17), ncol=2, frameon=False, fontsize=6.6)
    b.set_title("(b) Calibration", loc="left", fontweight="bold", fontsize=8)

    fig.tight_layout(w_pad=3.0)
    fig.savefig(out, dpi=600)
    print("saved", out)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
