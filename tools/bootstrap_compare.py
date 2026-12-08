"""
MultiACT - evaluation tool

Description
-----------
Paired bootstrap comparison of two models evaluated on the same validation scenes
(evaluate.py writes predictions_val.npz next to its metrics). Scenes are
matched by sequence id; per-scene focal-agent metrics follow the official Argoverse
definitions (top-6 by probability, FDE-best mode, MR at 2 m, brier = (1-p)^2 + FDE).

Usage:
  python tools/bootstrap_compare.py A/predictions_val.npz B/predictions_val.npz [--resamples 10000]
Prints mean A, mean B, difference B - A and its 95 % interval; '*' = interval excludes 0.
"""

import argparse
import json

import numpy as np


def per_scene(npz, K=6, miss=2.0):
    d = np.load(npz)
    pred, gt, logp, ids = d["pred"].astype(np.float64), d["gt"].astype(np.float64), d["logp"], d["seq_ids"]
    prob = np.exp(logp - logp.max(-1, keepdims=True))
    prob /= prob.sum(-1, keepdims=True)
    order = np.argsort(-prob, axis=-1, kind="stable")[:, :K]
    rows = np.arange(len(ids))[:, None]
    p = prob[rows, order]
    p /= p.sum(-1, keepdims=True)
    tr = pred[rows, order]                                    # [N,K,T,2]
    disp = np.linalg.norm(tr - gt[:, None], axis=-1)          # [N,K,T]
    best = np.argmin(disp[..., -1], axis=-1)
    r = np.arange(len(ids))
    fde, ade, pb = disp[r, best, -1], disp.mean(-1)[r, best], p[r, best]
    return ids, {"minADE": ade, "minFDE": fde, "MR": (fde > miss).astype(float), "brier-minFDE": (1 - pb) ** 2 + fde}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("a"); ap.add_argument("b")
    ap.add_argument("--resamples", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    ia, ma = per_scene(args.a)
    ib, mb = per_scene(args.b)
    common, xa, xb = np.intersect1d(ia, ib, return_indices=True)
    if len(common) == 0:
        raise SystemExit("no common scenes")
    rng = np.random.default_rng(args.seed)
    idx = rng.integers(0, len(common), size=(args.resamples, len(common)))
    print(f"paired bootstrap over {len(common)} common scenes, {args.resamples} resamples (difference = B - A)")
    out = {"num_scenes": int(len(common))}
    for k in ("minADE", "minFDE", "MR", "brier-minFDE"):
        a, b = ma[k][xa], mb[k][xb]
        diff = b - a
        boots = diff[idx].mean(1)
        lo, hi = np.percentile(boots, [2.5, 97.5])
        sig = lo > 0 or hi < 0
        print(f"  {k:13s} A {a.mean():.4f}  B {b.mean():.4f}  diff {diff.mean():+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]"
              f"{'  *' if sig else ''}")
        out[k] = {"A": float(a.mean()), "B": float(b.mean()), "diff": float(diff.mean()),
                  "ci95": [float(lo), float(hi)], "significant": bool(sig)}
    print(json.dumps(out))
    return out


if __name__ == "__main__":
    main()
