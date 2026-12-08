"""MultiACT calibration figure (Argoverse 1.1 validation, focal agents).

Inputs: predictions_val.npz (pred, gt, logp, seq_ids written by evaluate.py) and metrics_val.json
(coverage of the predicted uncertainty regions). Usage:
    python tools/figures/calibration_figure.py predictions_val.npz metrics_val.json out.png
"""
import json
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from scipy.optimize import minimize_scalar

pred_f, metr_f, out = sys.argv[1:4]
z = np.load(pred_f)
pred, gt, logits = z["pred"].astype(np.float64), z["gt"].astype(np.float64), z["logp"].astype(np.float64)
fde = np.linalg.norm(pred[:, :, -1] - gt[:, None, -1], axis=-1)
N = len(fde); r = np.arange(N); best = fde.argmin(1)
fold = np.zeros(N, int); fold[np.random.default_rng(2026).permutation(N)[N // 2:]] = 1     # same split as the paper


def softmax_T(L, T):
    s = L / T; s = s - s.max(1, keepdims=True); e = np.exp(s); return e / e.sum(1, keepdims=True)


def fit_T(sel, objective):
    L, b, rr = logits[sel], best[sel], np.arange(sel.sum())
    def f(logT):
        p = softmax_T(L, np.exp(logT))
        return -np.log(np.clip(p[rr, b], 1e-12, 1)).mean() if objective == "ce" else ((1 - p[rr, b]) ** 2).mean()
    return float(np.exp(minimize_scalar(f, bounds=(np.log(0.05), np.log(5)), method="bounded").x))


def ece(conf, hit, n_bins=15):
    edges = np.quantile(conf, np.linspace(0, 1, n_bins + 1)); edges[0], edges[-1] = 0, 1
    idx = np.clip(np.searchsorted(edges, conf, side="right") - 1, 0, n_bins - 1)
    return sum((idx == b).mean() * abs(conf[idx == b].mean() - hit[idx == b].mean()) for b in range(n_bins) if (idx == b).any())


def binned(conf, hit, n_bins=15):
    edges = np.quantile(conf, np.linspace(0, 1, n_bins + 1)); edges[0], edges[-1] = 0, 1
    idx = np.clip(np.searchsorted(edges, conf, side="right") - 1, 0, n_bins - 1)
    keep = [b for b in range(n_bins) if (idx == b).any()]
    return np.array([conf[idx == b].mean() for b in keep]), np.array([hit[idx == b].mean() for b in keep])


p_raw = softmax_T(logits, 1.0)
p_br = np.empty_like(p_raw)
for k in (0, 1):
    p_br[fold != k] = softmax_T(logits[fold != k], fit_T(fold == k, "brier"))
top_raw, top_br = p_raw.argmax(1), p_br.argmax(1)
conf_a, hit_a = p_raw[r, top_raw], (top_raw == best).astype(float)                # top mode is the best mode
conf_b, hit_b = p_raw[r, top_raw], (fde[r, top_raw] <= 2.0).astype(float)          # top mode ends within 2 m
conf_c, hit_c = p_br[r, top_br], (fde[r, top_br] <= 2.0).astype(float)
met = json.load(open(metr_f))["full_val_raw"]
lv = [10, 20, 30, 40, 50, 60, 70, 80, 90, 95]

serif = "Times New Roman" if any(f.name == "Times New Roman" for f in font_manager.fontManager.ttflist) else "Liberation Serif"
plt.rcParams.update({"font.family": serif, "mathtext.fontset": "stix", "font.size": 9, "axes.titlesize": 9,
                     "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
                     "axes.spines.top": False, "axes.spines.right": False, "xtick.direction": "out", "ytick.direction": "out"})
BLUE, GREY, ACC = "#1f5fa8", "#8a8a8a", "#d9822b"
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.7), constrained_layout=True)

ax = axs[0]
x, y = binned(conf_a, hit_a)
ax.plot([0.1, 0.45], [0.1, 0.45], ls="--", lw=0.8, color=GREY)
ax.plot(x, y, "o-", color=BLUE, ms=3.5, lw=1.2)
ax.set(xlim=(0.1, 0.45), ylim=(0.1, 0.45), xlabel="Top-mode probability", ylabel="Frequency: top mode is best")
ax.text(0.12, 0.42, f"ECE = {ece(conf_a, hit_a):.3f}", color=BLUE)

ax = axs[1]
ax.plot([0, 1], [0, 1], ls="--", lw=0.8, color=GREY)
x, y = binned(conf_b, hit_b)
ax.plot(x, y, "o-", color=BLUE, ms=3.5, lw=1.2)
ax.text(x[-1] + 0.04, y[-1] + 0.02, f"raw\nECE = {ece(conf_b, hit_b):.2f}", color=BLUE, va="bottom")
x, y = binned(conf_c, hit_c)
ax.plot(x, y, "s-", color=ACC, ms=3.5, lw=1.2)
ax.text(0.53, 0.20, f"temperature fitted\non brier-minFDE\nECE = {ece(conf_c, hit_c):.2f}", color=ACC)
ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Top-mode probability", ylabel="Frequency: top mode within 2 m")

ax = axs[2]
ax.plot([0, 1], [0, 1], ls="--", lw=0.8, color=GREY)
ax.plot([l / 100 for l in lv], [met[f"endpoint_coverage_{l}"] for l in lv], "o-", color=BLUE, ms=3.5, lw=1.2, label="Endpoint")
ax.plot([l / 100 for l in lv], [met[f"trajectory_coverage_{l}"] for l in lv], "s--", color=BLUE, mfc="white", ms=3.5, lw=1.0,
        label="Full trajectory")
ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Nominal coverage", ylabel="Observed coverage")
ax.legend(loc="upper left", frameon=False, handlelength=1.8)

for a, l in zip(axs, "abc"):
    a.set_aspect("equal"); a.margins(0.04)
    a.text(-0.32, 1.02, f"({l})", transform=a.transAxes, fontweight="bold", fontsize=10, va="bottom")
fig.savefig(out, dpi=600)
print("ECE a %.4f  b %.4f  c %.4f" % (ece(conf_a, hit_a), ece(conf_b, hit_b), ece(conf_c, hit_c)))
