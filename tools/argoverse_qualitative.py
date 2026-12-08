"""
MultiACT - qualitative figure on the Argoverse 1.1 validation set

Draws a 3 x 4 grid (the paper's Argoverse figure): HD-map
lanes (grey), the focal agent's 2 s history (blue), its 3 s ground truth
(purple), the three most probable of the six predicted modes (red dashed,
thicker = more probable) and, along each shown mode, the predicted 90 %
uncertainty region every 0.5 s, coloured by its size:
    low    : sqrt(sigma_along * sigma_across) <  0.5 m   (green)
    medium : 0.5 m to 1.5 m                              (orange)
    high   : >= 1.5 m                                    (red)
Other agents' histories are drawn in light grey.

Scene groups (moving focal agents, ground-truth path >= 10 m):
  * Lane change: the agent starts on a straight lane and ends on a neighbouring parallel lane
    with the same direction (2.5-6 m apart, from the HD map), has moved 2.5-6 m sideways and
    its heading changes by < 15 deg.
  * Straight: heading change < 10 deg and no lane change.
  * Turn: heading change >= 45 deg.
Each group's minFDE@6 percentiles are written to <out>_groups.csv.

Three steps (the full pass over the validation set runs once and is saved):
  1. python tools/argoverse_qualitative.py --ckpt CKPT --candidates 6
       -> <out>_pass.csv (every validation scene) and <out>_cand_<group>.png: for each group and
          each percentile (P25, P50, P75, P90), 6 scenes: the one closest to that percentile, then
          those within +-3 percentile points with the smoothest ground truth.
  2. Pick one scene per panel from the candidate sheets (any order, 12 seq ids, row by row).
  3. python tools/argoverse_qualitative.py --ckpt CKPT --seqs 6076 10152 ...
       -> the 3 x 4 figure. Each panel title gives the scene's group, its real percentile of
          minFDE@6 within the group, its seq id and minFDE@6, so the choice stays transparent.
Without --seqs or --candidates the scene closest to each percentile is drawn.

Usage (on the PC that has the Argoverse cache)
-----
python tools/argoverse_qualitative.py --config configs/multiact.yaml \
    --ckpt checkpoints/multiact_argoverse1.pt --out argoverse_qualitative.png --candidates 6
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse, Patch
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from multiact.config import load_config                                                   # noqa: E402
from multiact.data import ArgoverseDataset, collate_fn, local_to_world, to_device  # noqa: E402
from multiact.utils import load_model as build_model             # noqa: E402

GROUPS = [("straight", "Straight"), ("lane_change", "Lane change"), ("turn", "Turn")]
PCTS = [25, 50, 75, 90]
LC_OFFSET_M, LC_MAX_HEADING = 2.5, 15.0
PCT_WINDOW = 3.0     # candidates: scenes within +-3 percentile points of the target
PAST, GT, LANE, OTHER = "#3A6FD8", "#7B1FA2", "#C8C8C8", "#A0A0A0"
LEVELS = [(0.5, "#4CAF50", "Low uncertainty (< 0.5 m)"), (1.5, "#FF9800", "Medium (0.5-1.5 m)"),
          (np.inf, "#E53935", "High uncertainty (>= 1.5 m)")]
CHI2_90 = np.sqrt(4.605)


def serif():
    have = {f.name for f in font_manager.fontManager.ttflist}
    return "Times New Roman" if "Times New Roman" in have else "Liberation Serif"


def level_color(s):
    for lim, col, _ in LEVELS:
        if s < lim:
            return col
    return LEVELS[-1][1]


def _dist_to_polyline(p, pts):
    """Distance of point p [2] to polyline pts [P,2] extended 40 m at both ends."""
    d0, d1 = pts[1] - pts[0], pts[-1] - pts[-2]
    ext = np.vstack([pts[0] - 40 * d0 / max(np.linalg.norm(d0), 1e-6), pts,
                     pts[-1] + 40 * d1 / max(np.linalg.norm(d1), 1e-6)])
    a, b = ext[:-1], ext[1:]
    ab = b - a
    t = np.clip(((p - a) * ab).sum(1) / np.maximum((ab * ab).sum(1), 1e-9), 0, 1)
    return np.linalg.norm(a + t[:, None] * ab - p, axis=1).min()


def _nearest_aligned(p, heading, lanes, valid, max_dist):
    """Index of the lane nearest to p whose local direction is within 30 deg of heading."""
    best, bi = max_dist, -1
    for li in np.flatnonzero(valid):
        pts = lanes[li]
        seg = np.argmin(np.linalg.norm(0.5 * (pts[1:] + pts[:-1]) - p, axis=1))
        d = pts[seg + 1] - pts[seg]
        n = np.linalg.norm(d)
        if n < 1e-3 or (d / n) @ heading < np.cos(np.radians(30)):
            continue
        dist = _dist_to_polyline(p, pts[max(seg - 1, 0):seg + 3])
        if dist < best:
            best, bi = dist, li
    return bi, best


def _straight(pts, max_deg=20.0):
    d = np.diff(pts, axis=0)
    d = d[np.linalg.norm(d, axis=1) > 1e-3]
    if len(d) < 2:
        return False
    ang = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
    return np.degrees(ang.max() - ang.min()) < max_deg


def lane_change_offset(gt, lanes, valid):
    """Sideways shift (m) of a lane change, else 0. gt [T,2] and lanes [L,P,2] in the focal frame
    (focal agent at the origin, heading +x). A lane change needs all of:
      * the agent starts on a straight lane L0 (within 1.5 m, same direction) and ends on a
        different straight lane L1 (within 1.5 m, same direction);
      * L1 is a neighbouring parallel lane: the start point is 2.5-6 m from L1's line and the end
        point is 2.5-6 m from L0's line (a successor of L0 on the same line gives ~0 m);
      * the agent itself moved 2.5-6 m sideways relative to its initial heading."""
    lat = abs(gt[-1, 1])
    if not (LC_OFFSET_M <= lat <= 6.0):
        return 0.0
    hd = gt[-1] - gt[-6]
    if np.linalg.norm(hd) < 1e-3:
        return 0.0
    hd = hd / np.linalg.norm(hd)
    l0, d0 = _nearest_aligned(np.zeros(2), np.array([1.0, 0.0]), lanes, valid, 2.0)
    l1, d1 = _nearest_aligned(gt[-1], hd, lanes, valid, 2.0)
    if l0 < 0 or l1 < 0 or l0 == l1 or not (_straight(lanes[l0]) and _straight(lanes[l1])):
        return 0.0
    a = _dist_to_polyline(gt[-1], lanes[l0])
    b = _dist_to_polyline(np.zeros(2), lanes[l1])
    return float(lat) if (LC_OFFSET_M <= a <= 6.0 and LC_OFFSET_M <= b <= 6.0) else 0.0


@torch.no_grad()
def full_pass(model, ds, device, batch_size, workers):
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=workers,
                        collate_fn=collate_fn)
    rows, pos = [], 0
    for batch in tqdm(loader, desc="val pass", ncols=100, mininterval=5.0):
        batch = to_device(batch, device)
        out = model(batch)
        sc = batch["scale"].view(-1, 1, 1).float()
        pred = (out["traj"][:, 0].float() * sc[:, None]).cpu().numpy()          # [B,K,T,2] metres, focal frame
        gt = (batch["fut_trajs"][:, 0].float() * sc).cpu().numpy()              # [B,T,2]
        fde = np.linalg.norm(pred[:, :, -1] - gt[:, None, -1], axis=-1)
        ade = np.linalg.norm(pred - gt[:, None], axis=-1).mean(-1)
        end = gt[:, -1] - gt[:, -6]
        dth = np.degrees(np.abs(np.arctan2(end[:, 1], end[:, 0])))           # heading change vs t = 0 (+x)
        path = np.linalg.norm(np.diff(np.concatenate([np.zeros_like(gt[:, :1]), gt], 1), axis=1), axis=-1).sum(1)
        ls = batch["lane_segs"].float()
        lanes = (torch.cat([ls[..., 0:2], ls[..., -1:, 2:4]], dim=2) * sc[:, None]).cpu().numpy()   # [B,L,P,2] m
        lvalid = batch["lane_masks"].bool().cpu().numpy()
        jit = np.linalg.norm(np.diff(gt, n=2, axis=1), axis=-1).max(1)                 # [B] metres
        for r in range(len(gt)):
            lc = lane_change_offset(gt[r], lanes[r], lvalid[r]) if dth[r] < LC_MAX_HEADING else 0.0
            rows.append({"index": pos + r, "seq_id": int(batch["seq_id"][r]), "minADE6": ade[r].min(),
                         "minFDE6": fde[r].min(), "heading_change_deg": dth[r], "gt_path_m": path[r],
                         "lane_change_offset_m": lc, "gt_jitter_m": jit[r]})
        pos += len(gt)
    return pd.DataFrame(rows)


def group_of(df):
    g = pd.Series("", index=df.index)
    mov = df.gt_path_m >= 10.0
    lc = mov & (df.lane_change_offset_m >= LC_OFFSET_M) & (df.heading_change_deg < LC_MAX_HEADING)
    g[mov & (df.heading_change_deg < 10.0) & ~lc] = "Straight"
    g[lc] = "Lane change"
    g[mov & (df.heading_change_deg >= 45.0)] = "Turn"
    return g


def add_percentiles(df):
    df = df.copy()
    df["group"] = group_of(df)
    df["pct_in_group"] = np.nan
    for _, name in GROUPS:
        m = df.group == name
        df.loc[m, "pct_in_group"] = 100.0 * df.loc[m, "minFDE6"].rank(pct=True)
    return df


def select(df, n=1):
    picks, stats = [], []
    for _, name in GROUPS:
        g = df[df.group == name]
        st = {"group": name, "scenes": len(g)}
        for q in PCTS:
            v = np.percentile(g.minFDE6, q) if len(g) else np.nan
            st[f"minFDE6_p{q}"] = v
            if len(g):
                # candidates: scenes within +-PCT_WINDOW percentile points of the target, smoothest
                # ground truth first (tracking noise makes a figure hard to read); the nearest scene
                # is always included
                win = g[(g.pct_in_group - q).abs() <= PCT_WINDOW]
                nearest = g.iloc[[int(np.argmin(np.abs(g.minFDE6.values - v)))]]
                rest = win.drop(nearest.index, errors="ignore").sort_values("gt_jitter_m")
                near = pd.concat([nearest, rest]).iloc[:n] if n > 1 else nearest
                for rank, (_, row) in enumerate(near.iterrows()):
                    row = row.to_dict()
                    row.update({"percentile": q, "rank": rank})
                    picks.append(row)
        stats.append(st)
    return pd.DataFrame(picks), pd.DataFrame(stats)


def style_panel(ax, title):
    ax.set_title(title, pad=2)
    for sp in ax.spines.values():
        sp.set_linewidth(0.5)


@torch.no_grad()
def draw(ax, model, ds, idx, device, n_modes):
    item = ds[idx]
    out = model(to_device(collate_fn([item]), device))
    npar, sc = item["norm_params"], item["norm_params"]["scale"]
    yaw = np.degrees(np.arctan2(npar["sin"], npar["cos"]))
    for lane in item["lane_segs"].numpy():
        pts = local_to_world(np.concatenate([lane[:, 0:2], lane[-1:, 2:4]]), npar)
        ax.plot(pts[:, 0], pts[:, 1], color=LANE, lw=0.5, zorder=0)
    am = item["agent_masks"].numpy()
    for a in np.flatnonzero(am)[1:]:
        h = item["past_trajs"][a].numpy()
        v = h[:, 4] > 0.5
        if v.sum() > 1:
            w = local_to_world(h[v, :2], npar)
            ax.plot(w[:, 0], w[:, 1], color=OTHER, lw=0.6, zorder=1)
    past = local_to_world(item["past_trajs"][0, :, :2].numpy(), npar)
    gt = local_to_world(item["fut_trajs"][0].numpy(), npar)
    modes = local_to_world(out["traj"][0, 0].float().cpu().numpy(), npar)          # [K,T,2]
    p = out["conf_logp"][0, 0].float().exp().cpu().numpy()
    sd = np.exp(0.5 * out["traj_logvar"][0, 0].float().cpu().numpy()) * sc           # [K,T,2] along/across
    order = np.argsort(-p)[:n_modes]
    for k in order[::-1]:
        for t in range(4, modes.shape[1], 5):                                        # every 0.5 s
            s = float(np.sqrt(sd[k, t, 0] * sd[k, t, 1]))
            ax.add_patch(Ellipse(modes[k, t], 2 * CHI2_90 * sd[k, t, 0], 2 * CHI2_90 * sd[k, t, 1], angle=yaw,
                                 fc=level_color(s), ec="none", alpha=0.30, zorder=2))
    ax.plot(past[:, 0], past[:, 1], "-", color=PAST, lw=1.3, zorder=5)
    ax.plot(gt[:, 0], gt[:, 1], "-", color=GT, lw=1.3, zorder=6)
    for k in np.argsort(-p)[n_modes:]:                                              # the other modes, faint
        ax.plot(modes[k, :, 0], modes[k, :, 1], "--", color="#E8A0A0", lw=0.6, zorder=3)
    for k in order:
        ax.plot(modes[k, :, 0], modes[k, :, 1], "--", color="#C62828", lw=0.5 + 1.5 * p[k] / p.max(), zorder=7)
    P = np.vstack([past, gt, modes[order].reshape(-1, 2)])
    c = 0.5 * (P.min(0) + P.max(0))
    r = max(0.6 * (P.max(0) - P.min(0)).max(), 15.0)
    ax.set_xlim(c[0] - r, c[0] + r)
    ax.set_ylim(c[1] - r, c[1] + r)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    return item["seq_id"]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/multiact.yaml")
    ap.add_argument("--override", nargs="*", default=[])
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", default="argoverse_qualitative.png")
    ap.add_argument("--modes", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-scenes", type=int, default=None, help="debug only; the figure uses the full set")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--candidates", type=int, default=0, help="draw N candidate scenes per panel instead")
    ap.add_argument("--seqs", type=int, nargs=12, default=None, help="12 seq ids, row by row")
    args = ap.parse_args(argv)

    cfg = load_config(args.config, args.override)
    device = torch.device(args.device)
    model, mcfg = build_model(cfg, args.ckpt, device)
    ds = ArgoverseDataset(mcfg, split="val", max_scenes=args.max_scenes)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    base = os.path.splitext(args.out)[0]
    pass_csv = base + "_pass.csv"
    if os.path.exists(pass_csv):
        df = pd.read_csv(pass_csv)
        print(f"read {pass_csv} ({len(df)} scenes); delete it to redo the pass")
    else:
        df = full_pass(model, ds, device, args.batch_size, args.workers)
        df.to_csv(pass_csv, index=False)
    df = add_percentiles(df)
    picks, stats = select(df, max(args.candidates, 1))
    stats.to_csv(base + "_groups.csv", index=False)
    print(stats.to_string(index=False))
    plt.rcParams.update({"font.family": serif(), "mathtext.fontset": "stix", "font.size": 7, "axes.titlesize": 7})
    MM = 1 / 25.4
    fig, axes = plt.subplots(3, 4, figsize=(183 * MM, 150 * MM))
    for ax in axes.flat:
        ax.axis("off")
    if args.candidates:
        plt.close(fig)
        N = args.candidates
        for key, name in GROUPS:
            fig, axes = plt.subplots(len(PCTS), N, figsize=(N * 45 * MM, len(PCTS) * 50 * MM), squeeze=False)
            for ax in axes.flat:
                ax.axis("off")
            for pi, q in enumerate(PCTS):
                sel = picks[(picks.group == name) & (picks.percentile == q)]
                for j, (_, row) in enumerate(sel.iterrows()):
                    ax = axes[pi, j]
                    ax.axis("on")
                    seq = draw(ax, model, ds, int(row["index"]), device, args.modes)
                    style_panel(ax, f"{name}, P{row['pct_in_group']:.0f}\nseq {seq}, "
                                    f"minFDE@6 = {row['minFDE6']:.2f} m")
            fig.tight_layout(h_pad=1.5, w_pad=0.3)
            fig.savefig(f"{base}_cand_{key}.png", dpi=200)
            plt.close(fig)
            print(f"saved {base}_cand_{key}.png")
        picks.to_csv(base + "_candidates.csv", index=False)
        return
    if args.seqs:
        by_seq = df.set_index("seq_id")
        chosen = []
        for s_ in args.seqs:
            if s_ not in by_seq.index:
                raise SystemExit(f"seq {s_} is not in the validation pass")
            row = by_seq.loc[s_].to_dict()
            row["seq_id"] = s_
            chosen.append(row)
        picks = pd.DataFrame(chosen)
    else:
        picks = picks[picks["rank"] == 0].reset_index(drop=True)
    for n, (ax, (_, row)) in enumerate(zip(axes.flat, picks.iterrows())):
        ax.axis("on")
        seq = draw(ax, model, ds, int(row["index"]), device, args.modes)
        grp = row["group"] if isinstance(row["group"], str) and row["group"] else "Other"
        style_panel(ax, f"({chr(97 + n)}) {grp}, P{row['pct_in_group']:.0f}\n"
                        f"seq {seq}, minFDE@6 = {row['minFDE6']:.2f} m")
    handles = [Line2D([], [], color=PAST, lw=1.3, label="Past trajectory (2 s)"),
               Line2D([], [], color=GT, lw=1.3, label="Ground truth (3 s)"),
               Line2D([], [], color="#C62828", lw=1.2, ls="--", label="Top-3 modes (with uncertainty)"),
               Line2D([], [], color="#E8A0A0", lw=0.8, ls="--", label="Other 3 modes"),
               Line2D([], [], color=LANE, lw=1.0, label="Lane centerlines"),
               Line2D([], [], color=OTHER, lw=1.0, label="Other agents")] + \
              [Patch(fc=c, alpha=0.45, label=l) for _, c, l in LEVELS]
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, fontsize=6.5,
               handletextpad=0.4, columnspacing=1.2)
    fig.tight_layout(rect=(0, 0.07, 1, 1), h_pad=1.8, w_pad=0.3)
    fig.savefig(args.out, dpi=600)
    plt.close(fig)
    picks.to_csv(base + "_scenes.csv", index=False)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
