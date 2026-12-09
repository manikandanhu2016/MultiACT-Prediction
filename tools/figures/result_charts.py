"""Result charts of the paper: ablation metrics (Fig. 5), percentage change of the ablated variants (Fig. 6)
and calibration of the trained model (Fig. 7).

Usage:
    python tools/figures/result_charts.py --ablation-csv runs/abl/ablation_table.csv \
        --predictions runs/eval/predictions_val.npz --metrics runs/eval/metrics_val.json --out-dir docs/figures
"""
import argparse, csv, json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from scipy.optimize import minimize_scalar

serif = "Times New Roman" if any(f.name == "Times New Roman" for f in font_manager.fontManager.ttflist) else "Liberation Serif"
plt.rcParams.update({"font.family": serif, "mathtext.fontset": "stix", "font.size": 9, "axes.labelsize": 9,
                     "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8, "axes.linewidth": 0.8,
                     "xtick.direction": "in", "ytick.direction": "in", "xtick.top": False, "ytick.right": False,
                     "legend.frameon": True, "legend.edgecolor": "black", "legend.fancybox": False})

ap = argparse.ArgumentParser()
ap.add_argument("--ablation-csv", required=True)
ap.add_argument("--predictions", required=True)
ap.add_argument("--metrics", required=True)
ap.add_argument("--out-dir", default=".")
args = ap.parse_args()
os.makedirs(args.out_dir, exist_ok=True)
out = lambda n: os.path.join(args.out_dir, n)
rows = {r["variant"]: r for r in csv.DictReader(open(args.ablation_csv))}
order = [("full", "Full"), ("single_stream", "Single stream"), ("map_free", "Map-free"), ("no_refine", "No refinement"),
         ("no_goal", "No goal stage"), ("no_interaction", "No interaction"), ("frame_scene", "Scene-centric"),
         ("frame_translation", "Translation-only"), ("no_uncertainty", "No uncert. training"), ("loss_brier", "Brier loss")]
order = [(k, n) for k, n in order if k in rows]
metrics = [("minADE", "minADE@6 (m)"), ("minFDE", "minFDE@6 (m)"), ("MR", "MR2@6"), ("brier-minFDE", "Brier-minFDE@6")]
colors = ["#1f3f7a"] + ["#8faadc"] * (len(order) - 1)

# ---------------- Fig. 5: metric values of every variant
fig, axs = plt.subplots(2, 2, figsize=(7.0, 5.0))
for ax, (m, lab), tag in zip(axs.ravel(), metrics, "abcd"):
    v = np.array([float(rows[k][m]) for k, _ in order])
    sd = np.array([float(rows[k][m + "_sd"]) if rows[k].get(m + "_sd") else 0.0 for k, _ in order])
    x = np.arange(len(order))
    ax.bar(x, v, color=colors, edgecolor="black", linewidth=0.5, width=0.7,
           yerr=np.where(sd > 0, sd, np.nan), capsize=2.5, error_kw=dict(lw=0.8))
    ax.axhline(v[0], ls="--", lw=0.8, color="#c00000")
    lo = min(v) * 0.85
    ax.set_ylim(lo, max(v + sd) * 1.06)
    ax.set_xticks(x); ax.set_xticklabels([n for _, n in order], rotation=50, ha="right", fontsize=7.5)
    ax.set_ylabel(lab)
    ax.text(0.5, -0.62, f"({tag})", transform=ax.transAxes, ha="center", fontsize=9)
fig.tight_layout(h_pad=2.2)
fig.savefig(out("ablation_metrics.png"), dpi=600)
plt.close(fig)

# ---------------- Fig. 6: percentage change relative to the full model
fig, ax = plt.subplots(figsize=(7.0, 3.0))
abl = order[1:]
x = np.arange(len(abl)); w = 0.2
mcol = ["#4472c4", "#ed7d31", "#a5a5a5", "#ffc000"]
for j, (m, lab) in enumerate(metrics):
    base = float(rows["full"][m])
    pct = [100 * (float(rows[k][m]) - base) / base for k, _ in abl]
    ax.bar(x + (j - 1.5) * w, pct, w, color=mcol[j], edgecolor="black", linewidth=0.4, label=lab.replace(" (m)", ""))
ax.axhline(0, color="black", lw=0.8)
ax.set_xticks(x); ax.set_xticklabels([n for _, n in abl], rotation=25, ha="right", fontsize=8)
ax.set_ylabel("Change relative to full model (%)")
ax.legend(ncol=4, loc="upper right")
ax.set_ylim(-15, 70)
fig.tight_layout()
fig.savefig(out("ablation_change.png"), dpi=600)
plt.close(fig)

# ---------------- Fig. 7: calibration
z = np.load(args.predictions)
pred, gt, logits = z["pred"].astype(np.float64), z["gt"].astype(np.float64), z["logp"].astype(np.float64)
fde = np.linalg.norm(pred[:, :, -1] - gt[:, None, -1], axis=-1)
N = len(fde); r = np.arange(N); best = fde.argmin(1)
fold = np.zeros(N, int); fold[np.random.default_rng(2026).permutation(N)[N // 2:]] = 1

def softmax_T(L, T):
    s = L / T; s = s - s.max(1, keepdims=True); e = np.exp(s); return e / e.sum(1, keepdims=True)

def fit_T(sel):
    L, b, rr = logits[sel], best[sel], np.arange(sel.sum())
    f = lambda lt: ((1 - softmax_T(L, np.exp(lt))[rr, b]) ** 2).mean()
    return float(np.exp(minimize_scalar(f, bounds=(np.log(0.05), np.log(5)), method="bounded").x))

def binned(conf, hit, n=15):
    e = np.quantile(conf, np.linspace(0, 1, n + 1)); e[0], e[-1] = 0, 1
    idx = np.clip(np.searchsorted(e, conf, side="right") - 1, 0, n - 1)
    k = [b for b in range(n) if (idx == b).any()]
    c = np.array([conf[idx == b].mean() for b in k]); h = np.array([hit[idx == b].mean() for b in k])
    w = np.array([(idx == b).mean() for b in k])
    return c, h, float((w * abs(c - h)).sum())

p_raw = softmax_T(logits, 1.0); p_br = np.empty_like(p_raw)
for k in (0, 1):
    p_br[fold != k] = softmax_T(logits[fold != k], fit_T(fold == k))
t_raw, t_br = p_raw.argmax(1), p_br.argmax(1)
met = json.load(open(args.metrics))["full_val_raw"]
lv = [10, 20, 30, 40, 50, 60, 70, 80, 90, 95]

fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.55))
ax = axs[0]
c, h, e = binned(p_raw[r, t_raw], (t_raw == best).astype(float))
ax.plot([0.1, 0.45], [0.1, 0.45], ls="--", lw=0.8, color="black", label="Perfect calibration")
ax.plot(c, h, "o-", color="#1f3f7a", ms=3.5, lw=1.1, label=f"MultiACT (ECE = {e:.3f})")
ax.set(xlim=(0.1, 0.45), ylim=(0.1, 0.45), xlabel="Top-mode probability", ylabel="Frequency: top mode is best")
ax.legend(loc="upper left", fontsize=6.8)
ax = axs[1]
ax.plot([0, 1], [0, 1], ls="--", lw=0.8, color="black", label="Perfect calibration")
c, h, e = binned(p_raw[r, t_raw], (fde[r, t_raw] <= 2).astype(float))
ax.plot(c, h, "o-", color="#1f3f7a", ms=3.5, lw=1.1, label=f"Raw (ECE = {e:.2f})")
c, h, e = binned(p_br[r, t_br], (fde[r, t_br] <= 2).astype(float))
ax.plot(c, h, "s-", color="#c55a11", ms=3.5, lw=1.1, label=f"Temperature (ECE = {e:.2f})")
ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Top-mode probability", ylabel="Frequency: top mode within 2 m")
ax.legend(loc="lower right", fontsize=6.8)
ax = axs[2]
ax.plot([0, 1], [0, 1], ls="--", lw=0.8, color="black", label="Perfect calibration")
ax.plot([l / 100 for l in lv], [met[f"endpoint_coverage_{l}"] for l in lv], "o-", color="#1f3f7a", ms=3.5, lw=1.1, label="Endpoint")
ax.plot([l / 100 for l in lv], [met[f"trajectory_coverage_{l}"] for l in lv], "s-", color="#548235", ms=3.5, lw=1.1, label="Trajectory")
ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Nominal coverage", ylabel="Observed coverage")
ax.legend(loc="upper left", fontsize=6.8)
for a, t in zip(axs, "abc"):
    a.set_aspect("equal")
fig.tight_layout(w_pad=1.2)
for a, t in zip(axs, "abc"):
    a.text(0.5, -0.36, f"({t})", transform=a.transAxes, ha="center", fontsize=9)
fig.savefig(out("calibration.png"), dpi=600, bbox_inches="tight")
print("done")
