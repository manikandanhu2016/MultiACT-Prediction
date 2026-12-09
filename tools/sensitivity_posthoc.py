"""Post-hoc sensitivity analysis of MultiACT on the Argoverse 1.1 validation set (no GPU needed).

Reads predictions_val.npz written by evaluate.py (focal agents: pred [N,6,30,2] m, gt [N,30,2] m,
logp [N,6]) and reports how the probability-dependent results change with
    1. the probability temperature T (Brier-minFDE@6, cross-entropy, ECEs, mean probability of the best mode),
    2. the event used for the calibration error (top mode is the best mode / ends within 1-3 m),
    3. the binning of the calibration error (equal-width and equal-count, 10/15/20 bins),
    4. the miss-rate threshold (MR@6 and MR@1 at 1.0-3.0 m).
minADE@6, minFDE@6 and MR@6 do not depend on the probabilities, so they are unchanged by T.

Usage:
    python tools/sensitivity_posthoc.py runs/multiact/predictions_val.npz --out-dir runs/sensitivity
"""
import argparse
import csv
import json
import os

import numpy as np


def softmax_T(logits, T):
    s = logits / T
    s = s - s.max(1, keepdims=True)
    e = np.exp(s)
    return e / e.sum(1, keepdims=True)


def ece(conf, hit, n_bins=15, scheme="width"):
    if scheme == "width":
        edges = np.linspace(0, 1, n_bins + 1)
    else:
        edges = np.quantile(conf, np.linspace(0, 1, n_bins + 1))
        edges[0], edges[-1] = 0.0, 1.0
    idx = np.clip(np.searchsorted(edges, conf, side="right") - 1, 0, n_bins - 1)
    out = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            out += m.mean() * abs(conf[m].mean() - hit[m].mean())
    return float(out)


def boot_ci(x, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n, len(x)))
    m = x[idx].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("predictions")
    ap.add_argument("--out-dir", default="runs/sensitivity")
    args = ap.parse_args(argv)
    os.makedirs(args.out_dir, exist_ok=True)

    z = np.load(args.predictions)
    pred, gt, logits = z["pred"].astype(np.float64), z["gt"].astype(np.float64), z["logp"].astype(np.float64)
    N = len(pred)
    r = np.arange(N)
    disp = np.linalg.norm(pred - gt[:, None], axis=-1)            # [N,6,30]
    fde = disp[..., -1]
    best = fde.argmin(1)
    minfde = fde[r, best]
    res = {"num_focal_sequences": N}

    # 1. temperature
    rows_T = []
    for T in (0.2, 0.25, 0.3, 0.4, 0.5, 0.7, 1.0, 1.5, 2.0):
        p = softmax_T(logits, T)
        top = p.argmax(1)
        conf = p[r, top]
        brier = minfde + (1 - p[r, best]) ** 2
        rows_T.append(dict(
            T=T, brier_minFDE6=float(brier.mean()), cross_entropy=float(-np.log(np.clip(p[r, best], 1e-12, 1)).mean()),
            mean_p_best=float(p[r, best].mean()), mean_top_prob=float(conf.mean()),
            ECE_best_eqcount15=ece(conf, (top == best).astype(float), 15, "count"),
            ECE_within2m_width10=ece(conf, (fde[r, top] <= 2.0).astype(float), 10, "width")))
    res["temperature"] = rows_T

    p = softmax_T(logits, 1.0)
    top = p.argmax(1)
    conf = p[r, top]
    # 2. event
    ev = {"top mode is best": (top == best).astype(float)}
    for d in (1.0, 1.5, 2.0, 3.0):
        ev[f"top mode within {d:g} m"] = (fde[r, top] <= d).astype(float)
    res["event"] = [dict(event=k, frequency=float(v.mean()), mean_confidence=float(conf.mean()),
                         ECE_width15=ece(conf, v, 15, "width"), ECE_count15=ece(conf, v, 15, "count")) for k, v in ev.items()]
    # 3. binning (event: top mode is best)
    hit = ev["top mode is best"]
    res["binning"] = [dict(scheme=s, bins=b, ECE=ece(conf, hit, b, s)) for s in ("width", "count") for b in (10, 15, 20)]
    # 4. miss threshold
    fde1 = fde[r, top]
    res["miss_threshold"] = []
    for d in (1.0, 1.5, 2.0, 2.5, 3.0):
        m6, m1 = (minfde > d).astype(float), (fde1 > d).astype(float)
        res["miss_threshold"].append(dict(threshold_m=d, MR6=float(m6.mean()), MR6_ci=boot_ci(m6),
                                          MR1=float(m1.mean()), MR1_ci=boot_ci(m1)))

    with open(os.path.join(args.out_dir, "sensitivity_posthoc.json"), "w") as f:
        json.dump(res, f, indent=2)
    for key in ("temperature", "event", "binning", "miss_threshold"):
        with open(os.path.join(args.out_dir, f"sensitivity_{key}.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(res[key][0].keys()))
            w.writeheader()
            w.writerows(res[key])
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
