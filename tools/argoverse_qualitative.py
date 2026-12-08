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

Scenes are chosen by a fixed rule, not by eye (so the figure can be defended):
  1. One full pass over the validation set (focal agent, K = 6).
  2. Each moving scene (ground-truth path >= 10 m) is put in one of three
     manoeuvre groups by the heading change between t = 0 and the end of the
     ground truth: straight (< 10 deg), curve / lane change (10-45 deg),
     turn (>= 45 deg).
  3. In each group, the scenes at the 25th, 50th, 75th and 95th percentile of
     minFDE@6 are drawn (one row per group, columns = percentile), so the
     figure shows typical cases and one hard case per group, not best cases.
Outputs: the PNG, <out>_scenes.csv (the 12 scenes and their errors) and
<out>_groups.csv (group sizes and error percentiles).

Usage (on the PC that has the Argoverse cache)
-----
python tools/argoverse_qualitative.py --config configs/multiact.yaml \
    --ckpt checkpoints/multiact_argoverse1.pt --out argoverse_qualitative.png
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

GROUPS = [("straight", "Straight", 0.0, 10.0), ("curve", "Curve / lane change", 10.0, 45.0),
          ("turn", "Turn", 45.0, 181.0)]
PCTS = [25, 50, 75, 95]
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
        for r in range(len(gt)):
            rows.append({"index": pos + r, "seq_id": int(batch["seq_id"][r]), "minADE6": ade[r].min(),
                         "minFDE6": fde[r].min(), "heading_change_deg": dth[r], "gt_path_m": path[r]})
        pos += len(gt)
    return pd.DataFrame(rows)


def select(df):
    mov = df[df.gt_path_m >= 10.0]
    picks, stats = [], []
    for key, name, lo, hi in GROUPS:
        g = mov[(mov.heading_change_deg >= lo) & (mov.heading_change_deg < hi)].sort_values("minFDE6")
        st = {"group": name, "scenes": len(g)}
        for q in PCTS:
            v = np.percentile(g.minFDE6, q) if len(g) else np.nan
            st[f"minFDE6_p{q}"] = v
            if len(g):
                row = g.iloc[int(np.argmin(np.abs(g.minFDE6.values - v)))].to_dict()
                row.update({"group": name, "percentile": q})
                picks.append(row)
        stats.append(st)
    return pd.DataFrame(picks), pd.DataFrame(stats)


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
    args = ap.parse_args(argv)

    cfg = load_config(args.config, args.override)
    device = torch.device(args.device)
    model, mcfg = build_model(cfg, args.ckpt, device)
    ds = ArgoverseDataset(mcfg, split="val", max_scenes=args.max_scenes)
    df = full_pass(model, ds, device, args.batch_size, args.workers)
    picks, stats = select(df)
    base = os.path.splitext(args.out)[0]
    stats.to_csv(base + "_groups.csv", index=False)
    print(stats.to_string(index=False))

    plt.rcParams.update({"font.family": serif(), "mathtext.fontset": "stix", "font.size": 7, "axes.titlesize": 7})
    MM = 1 / 25.4
    fig, axes = plt.subplots(3, 4, figsize=(183 * MM, 150 * MM))
    for ax in axes.flat:
        ax.axis("off")
    n = 0
    for gi, (key, name, _, _) in enumerate(GROUPS):
        for pi, q in enumerate(PCTS):
            ax = axes[gi, pi]
            sel = picks[(picks.group == name) & (picks.percentile == q)]
            if sel.empty:
                continue
            row = sel.iloc[0]
            ax.axis("on")
            seq = draw(ax, model, ds, int(row["index"]), device, args.modes)
            ax.set_title(f"({chr(97 + n)}) {name}, P{q}\nseq {seq}, minFDE@6 = {row['minFDE6']:.2f} m", pad=2)
            for sp in ax.spines.values():
                sp.set_linewidth(0.5)
            n += 1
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
