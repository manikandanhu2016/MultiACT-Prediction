"""
MultiACT - paired comparison with constant velocity on the real-world log (the paper's Table 4).

Reads realworld_per_target.csv written by tools/realworld_eval.py and reports, for moving and
near-stationary road users of each group, the mean difference MultiACT - constant velocity of
  * minFDE@6 vs the constant-velocity FDE, and
  * the FDE of the most probable mode vs the constant-velocity FDE,
with 95 % percentile intervals from 2,000 bootstrap resamples over tracks (seed 1). Negative
means MultiACT is better.

Usage
-----
python tools/realworld_paired.py runs/realworld/realworld_per_target.csv
"""

import argparse
import os

import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("per_target_csv")
    ap.add_argument("--out", default=None, help="default: realworld_vs_cv_paired.csv next to the input")
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()

    m = pd.read_csv(args.per_target_csv)
    rng = np.random.default_rng(args.seed)
    rows = []
    for moving in (True, False):
        for grp in ("vehicle", "BICYCLE", "PEDESTRIAN", "all"):
            s = m[(m.moving == moving) & ((m.group == grp) if grp != "all" else True)]
            by = {t: g.index.values for t, g in s.groupby("track")}
            tr = np.array(list(by))
            d6 = (s.minFDE6 - s.CV_FDE).values
            d1 = (s.FDE1 - s.CV_FDE).values
            pos = {i: k for k, i in enumerate(s.index)}
            b6, b1 = [], []
            for _ in range(args.bootstrap):
                idx = np.concatenate([[pos[i] for i in by[t]] for t in rng.choice(tr, len(tr))])
                b6.append(d6[idx].mean())
                b1.append(d1[idx].mean())
            rows.append({"subset": "moving" if moving else "near-stationary", "group": grp,
                         "targets": len(s), "tracks": len(tr),
                         "minFDE6": s.minFDE6.mean(), "FDE1": s.FDE1.mean(), "CV_FDE": s.CV_FDE.mean(),
                         "d_minFDE6_vs_CV": d6.mean(), "lo6": np.percentile(b6, 2.5), "hi6": np.percentile(b6, 97.5),
                         "d_FDE1_vs_CV": d1.mean(), "lo1": np.percentile(b1, 2.5), "hi1": np.percentile(b1, 97.5)})
    out = pd.DataFrame(rows)
    print(out.round(3).to_string(index=False))
    path = args.out or os.path.join(os.path.dirname(os.path.abspath(args.per_target_csv)), "realworld_vs_cv_paired.csv")
    out.to_csv(path, index=False)
    print("Saved:", path)


if __name__ == "__main__":
    main()
