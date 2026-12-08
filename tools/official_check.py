"""
MultiACT - evaluation tool

Description
-----------
Independent check of the focal-agent metrics with the OFFICIAL Argoverse 1.1 evaluation
code (argoverse-api: argoverse.evaluation.eval_forecasting.get_displacement_errors_and_miss_rate).
It reads predictions_val.npz written by evaluate.py (raw, uncalibrated
probabilities) and recomputes minADE / minFDE / MR / brier-minFDE at K=6 and K=1.
It also recomputes the same numbers with this repository's own per-scene code
(tools/bootstrap_compare.py) and prints both side by side, so any disagreement shows.

Usage:
  python tools/official_check.py runs/eval/predictions_val.npz
Requires: argoverse-api importable in the active environment.
"""

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("npz")
    ap.add_argument("--miss", type=float, default=2.0)
    args = ap.parse_args()
    try:
        from argoverse.evaluation.eval_forecasting import get_displacement_errors_and_miss_rate
    except ImportError as e:
        sys.exit(f"argoverse-api is not importable in this environment ({e}). Activate the env that has it.")
    from bootstrap_compare import per_scene

    d = np.load(args.npz)
    pred, gt, logp, ids = d["pred"].astype(np.float64), d["gt"].astype(np.float64), d["logp"], d["seq_ids"]
    if len(np.unique(ids)) != len(ids):
        sys.exit("duplicate seq_ids in the npz")
    prob = np.exp(logp - logp.max(-1, keepdims=True))
    prob /= prob.sum(-1, keepdims=True)
    horizon = gt.shape[1]
    fc = {int(s): [pred[i, k] for k in range(pred.shape[1])] for i, s in enumerate(ids)}
    fp = {int(s): [float(prob[i, k]) for k in range(pred.shape[1])] for i, s in enumerate(ids)}
    gts = {int(s): gt[i] for i, s in enumerate(ids)}

    print(f"scenes: {len(ids)}   modes in file: {pred.shape[1]}   horizon: {horizon}")
    _, ours = per_scene(args.npz, K=6, miss=args.miss)
    rows = []
    for K in (6, 1):
        off = get_displacement_errors_and_miss_rate(fc, gts, K, horizon, args.miss, fp)
        for name in ("minADE", "minFDE", "MR", "brier-minFDE"):
            rows.append((f"{name}@{K}", off[name], ours.get(name).mean() if K == 6 and name in ours else None))
    print(f"{'metric':<16}{'official argoverse-api':>24}{'repo code':>14}")
    worst = 0.0
    for n, o, r in rows:
        rs = f"{r:.4f}" if r is not None else "-"
        if r is not None:
            worst = max(worst, abs(o - r))
        print(f"{n:<16}{o:>24.4f}{rs:>14}")
    print(f"max |official - repo| = {worst:.2e}  ->  {'MATCH' if worst < 1e-4 else 'MISMATCH, investigate'}")


if __name__ == "__main__":
    main()
