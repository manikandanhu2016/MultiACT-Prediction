"""
MultiACT - real-world (Autoware tracking) evaluation

Evaluates a trained MultiACT checkpoint on an Autoware object-tracking log
(tracking_output.csv: timestamp, track_id, class, x, y, vx, vy, yaw, ...),
with no HD map. The tracker's own future positions are the ground truth.

Protocol
--------
* The log is resampled onto a 10 Hz frame grid (the log is 10 Hz).
* Anchor frames every --stride frames (default 10 = 1 s). At anchor t the
  history is frames t-19..t (2 s) and the future t+1..t+30 (3 s), exactly the
  Argoverse 1.1 horizons the model was trained on.
* Evaluated (target) agents: tracks observed at all 50 frames of the window.
* For every target a separate scene is built with that target in slot 0 (the
  frame of reference) and up to max_agents-1 nearest tracks observed at frame t
  as OTHERS (partial histories allowed, as in Argoverse). No lanes (no map).
* --target-role others (default): the target also carries the OTHERS role.
  In Argoverse the AGENT role marks one hand-picked, moving "interesting" track
  per sequence; on a vehicle every tracked road user is an "other", so OTHERS
  is the deployment role. --target-role agent reproduces the AGENT role (the
  model then predicts motion even for parked objects - a dataset prior).
* Metrics per target (metres): minADE@6, minFDE@6, MR@6 (2 m), brier-minFDE@6,
  minADE@1, minFDE@1 (top-probability mode), plus a constant-velocity baseline
  (mean velocity of the last 1 s of history, extrapolated 3 s).
* Groups: vehicle (CAR, TRUCK, BUS, TRAILER), BICYCLE, PEDESTRIAN; moving
  (path length over the 2 s history >= 1 m) vs. near-stationary.
* 95 % intervals: bootstrap over tracks (windows of one track are correlated).

Outputs (--out-dir): realworld_per_target.csv, realworld_summary.csv,
realworld_predictions.npz (for figures/videos).

Usage
-----
python tools/realworld_eval.py --csv tracking_output.csv \
    --ckpt checkpoints/multiact_argoverse1.pt --config configs/multiact.yaml \
    --out-dir runs/realworld
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from multiact.config import load_config                                       # noqa: E402
from multiact.data import ArgoverseDataset, collate_fn, to_device  # noqa: E402
from multiact.scene import empty_scene                                 # noqa: E402
from multiact.utils import load_model as build_model             # noqa: E402

VEHICLE = {"CAR", "TRUCK", "BUS", "TRAILER"}
GROUP_ORDER = ["vehicle", "BICYCLE", "PEDESTRIAN", "all"]


def class_group(c):
    return "vehicle" if c in VEHICLE else c


def load_log(path, fps=10):
    df = pd.read_csv(path)
    df["f"] = np.rint((df["timestamp"] - df["timestamp"].min()) * fps).astype(int)
    df = df.sort_values(["track_id", "f"]).drop_duplicates(["track_id", "f"], keep="last")
    nf = int(df["f"].max()) + 1
    tids = df["track_id"].unique()
    tix = {t: i for i, t in enumerate(tids)}
    xy = np.zeros((len(tids), nf, 2), np.float64)
    valid = np.zeros((len(tids), nf), bool)
    r = df["track_id"].map(tix).values
    xy[r, df["f"].values] = df[["x", "y"]].values
    valid[r, df["f"].values] = True
    cls = df.groupby("track_id")["class"].agg(lambda s: s.mode().iloc[0]).reindex(tids).values
    return xy, valid, cls, tids


def make_scenes(xy, valid, cls, anchors, obs, pred, max_agents, target_role=2):
    T = obs + pred
    scenes, meta = [], []
    for t in anchors:
        lo, hi = t - obs + 1, t + pred + 1
        if lo < 0 or hi > xy.shape[1]:
            continue
        win_v = valid[:, lo:hi]
        targets = np.where(win_v.all(1))[0]
        present = np.where(valid[:, t])[0]
        for a in targets:
            org = xy[a, t].copy()
            d = np.linalg.norm(xy[present, t] - org, axis=1)
            nb = [i for i in present[np.argsort(d)] if i != a][:max_agents - 1]
            s = empty_scene(max_agents, T, 1, 2)
            ids = [a] + nb
            s["agents_xy"][:len(ids)] = (xy[ids, lo:hi] - org).astype(np.float32)
            s["agents_valid"][:len(ids)] = win_v[ids]
            s["agents_xy"][:len(ids)] *= s["agents_valid"][:len(ids), :, None]
            s["agents_type"][:len(ids)] = 2
            s["agents_type"][0] = target_role
            s["num_agents"] = len(ids)
            s["lanes_xy"] = np.zeros((0, 2, 2), np.float32)
            s["lanes_flags"] = np.zeros((0, 4), np.int8)
            s["num_lanes"] = 0
            s["origin"] = org
            s["has_future"] = True
            s["seq_id"] = len(meta)
            scenes.append(s)
            hist = xy[a, lo:t + 1]
            meta.append({"anchor": int(t), "track": int(a), "cls": cls[a], "group": class_group(cls[a]),
                         "hist_path_m": float(np.linalg.norm(np.diff(hist, axis=0), axis=1).sum()),
                         "n_neighbours": len(nb)})
    return scenes, pd.DataFrame(meta)


def constant_velocity(xy_rel, obs, pred):
    """xy_rel [N,T,2] metres relative to the current position; mean velocity of the last 1 s."""
    v = (xy_rel[:, obs - 1] - xy_rel[:, obs - 11]) / 10.0
    return xy_rel[:, obs - 1][:, None] + v[:, None] * np.arange(1, pred + 1)[None, :, None]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--config", default="configs/multiact.yaml")
    ap.add_argument("--out-dir", default="runs/realworld")
    ap.add_argument("--stride", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--target-role", choices=["others", "agent"], default="others")
    args = ap.parse_args(argv)
    os.makedirs(args.out_dir, exist_ok=True)

    cfg = load_config(args.config)
    device = torch.device(args.device)
    model, mcfg = build_model(cfg, args.ckpt, device)
    obs, pred = int(mcfg.data["obs_len"]), int(mcfg.data["pred_len"])
    max_agents = int(cfg.data["max_agents"])

    xy, valid, cls, tids = load_log(args.csv)
    anchors = range(obs - 1, xy.shape[1] - pred, args.stride)
    scenes, meta = make_scenes(xy, valid, cls, anchors, obs, pred, max_agents,
                               target_role=2 if args.target_role == "others" else 0)
    print(f"target role: {args.target_role.upper()}")
    print(f"log: {len(tids)} tracks, {xy.shape[1]} frames; {len(scenes)} target windows "
          f"from {meta.track.nunique()} tracks")

    ds = ArgoverseDataset.__new__(ArgoverseDataset)      # reuse the exact training transform
    ds.obs_len, ds.max_agents, ds.scale = obs, max_agents, float(mcfg.data["coordinate_scale"])
    preds, logps, gts = [], [], []
    with torch.no_grad():
        for i in range(0, len(scenes), args.batch_size):
            items = [ds._transform(s) for s in scenes[i:i + args.batch_size]]
            batch = to_device(collate_fn(items), device)
            out = model(batch)
            sc = batch["scale"].view(-1, 1, 1, 1).float()
            preds.append((out["traj"][:, 0].float() * sc).cpu().numpy())                       # [B,K,T,2] focal frame, m
            logps.append(out["conf_logp"][:, 0].float().cpu().numpy())
            gts.append((batch["fut_trajs"][:, 0].float() * sc[:, :, 0]).cpu().numpy())        # [B,T,2]
    P, LP, G = np.concatenate(preds), np.concatenate(logps), np.concatenate(gts)

    # constant velocity in the same focal frame (from the model inputs, metres)
    past = np.stack([ds._transform(s)["past_trajs"][0, :, :2].numpy() for s in scenes]) * ds.scale
    CV = constant_velocity(past, obs, pred)

    ade = np.linalg.norm(P - G[:, None], axis=-1).mean(-1)
    fde = np.linalg.norm(P[:, :, -1] - G[:, None, -1], axis=-1)
    best = fde.argmin(1)
    r = np.arange(len(P))
    prob = np.exp(LP)
    top = prob.argmax(1)
    meta["minADE6"], meta["minFDE6"] = ade[r, best], fde[r, best]
    meta["MR6"] = (fde[r, best] > 2.0).astype(float)
    meta["brier_minFDE6"] = fde[r, best] + (1 - prob[r, best]) ** 2
    meta["ADE1"], meta["FDE1"] = ade[r, top], fde[r, top]
    meta["CV_ADE"] = np.linalg.norm(CV - G, axis=-1).mean(-1)
    meta["CV_FDE"] = np.linalg.norm(CV[:, -1] - G[:, -1], axis=-1)
    meta["moving"] = meta.hist_path_m >= 1.0
    meta.to_csv(os.path.join(args.out_dir, "realworld_per_target.csv"), index=False)
    np.savez_compressed(os.path.join(args.out_dir, "realworld_predictions.npz"), pred=P.astype(np.float32),
                        logp=LP.astype(np.float32), gt=G.astype(np.float32), cv=CV.astype(np.float32),
                        anchor=meta.anchor.values, track=meta.track.values)

    cols = ["minADE6", "minFDE6", "MR6", "brier_minFDE6", "ADE1", "FDE1", "CV_ADE", "CV_FDE"]
    rng = np.random.default_rng(0)
    rows = []
    for moving in (True, False, None):
        for grp in GROUP_ORDER:
            m = meta if grp == "all" else meta[meta.group == grp]
            if moving is not None:
                m = m[m.moving == moving]
            if len(m) == 0:
                continue
            row = {"subset": {True: "moving", False: "near-stationary", None: "all"}[moving], "group": grp,
                   "targets": len(m), "tracks": m.track.nunique()}
            tracks = m.track.unique()
            by_t = {t: g.index.values for t, g in m.groupby("track")}
            boot = []
            for _ in range(args.bootstrap):
                idx = np.concatenate([by_t[t] for t in rng.choice(tracks, len(tracks))])
                boot.append(meta.loc[idx, ["minADE6", "minFDE6", "MR6", "FDE1", "CV_FDE"]].mean().values)
            boot = np.array(boot)
            for c in cols:
                row[c] = m[c].mean()
            for j, c in enumerate(["minADE6", "minFDE6", "MR6", "FDE1", "CV_FDE"]):
                row[c + "_lo"], row[c + "_hi"] = np.percentile(boot[:, j], [2.5, 97.5])
            rows.append(row)
    summ = pd.DataFrame(rows)
    summ.to_csv(os.path.join(args.out_dir, "realworld_summary.csv"), index=False)
    pd.set_option("display.width", 220)
    show = summ[["subset", "group", "targets", "tracks", "minADE6", "minFDE6", "MR6", "brier_minFDE6",
                 "ADE1", "FDE1", "CV_ADE", "CV_FDE"]]
    print(show.round(3).to_string(index=False))
    print(f"\nSaved: {args.out_dir}/realworld_summary.csv, realworld_per_target.csv, realworld_predictions.npz")


if __name__ == "__main__":
    main()
