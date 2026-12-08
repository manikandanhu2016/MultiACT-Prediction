"""
MultiACT - real-world qualitative figure (Autoware tracking log, no HD map)

Draws a 3 x 4 grid of frames (the paper's real-world figure):
every moving road user at frame t gets its 2 s history (blue), its tracked 3 s
future (purple), a box at its last observed pose (coloured by class), the three
most probable of the six predicted modes (red dashed, darker = more probable)
and the 90 % uncertainty ellipse at each shown mode's endpoint.

Exactly the evaluation protocol of tools/realworld_eval.py: each road user is
predicted in a scene of its own, with itself in slot 0 under the OTHERS role and
its nearest tracks as neighbours. Moving = moved >= 1 m over the 2 s history and
mean speed >= 0.3 m/s (the original figure's filter). Modes are NOT filtered by
direction: the three most probable modes are shown, whatever they are.

Usage
-----
python tools/realworld_figure.py --csv tracking_output.csv \
    --ckpt checkpoints/multiact_argoverse1.pt --config configs/multiact.yaml \
    --out realworld_frames.png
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
from matplotlib.patches import Ellipse, Polygon

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from multiact.config import load_config                                                   # noqa: E402
from multiact.data import ArgoverseDataset, collate_fn, local_to_world, to_device  # noqa: E402
from multiact.utils import load_model as build_model             # noqa: E402
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from realworld_eval import load_log, make_scenes                                     # noqa: E402

# frames shown in the paper's real-world figure
DEFAULT_FRAMES = [2534, 2950, 3017, 3107, 3178, 3228, 3292, 3378, 3391, 3812, 3911, 4055]
VEHICLE = {"CAR", "TRUCK", "BUS", "TRAILER"}
CLASS_COLOR = {"vehicle": "#1F3FBF", "BICYCLE": "#00B5C8", "PEDESTRIAN": "#E07B00"}
PAST, GT = "#3A6FD8", "#7B1FA2"
CHI2_90 = np.sqrt(4.605)          # radius of the 90 % region of a 2-D Gaussian, in standard deviations


def serif():
    have = {f.name for f in font_manager.fontManager.ttflist}
    return "Times New Roman" if "Times New Roman" in have else "Liberation Serif"


def group(c):
    return "vehicle" if c in VEHICLE else c


def box(ax, x, y, L, W, yaw, color, z=8):
    c, s = np.cos(yaw), np.sin(yaw)
    p = np.array([[-L / 2, -W / 2], [L / 2, -W / 2], [L / 2, W / 2], [-L / 2, W / 2]]) @ np.array([[c, s], [-s, c]])
    ax.add_patch(Polygon(p + [x, y], closed=True, fill=False, ec=color, lw=1.1, zorder=z))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--config", default="configs/multiact.yaml")
    ap.add_argument("--frames", type=int, nargs="*", default=DEFAULT_FRAMES,
                    help="frame t: history t-20..t-1, future t..t+29 (original figure's convention)")
    ap.add_argument("--modes", type=int, default=3, help="most probable modes drawn per road user")
    ap.add_argument("--out", default="realworld_frames.png")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    device = torch.device(args.device)
    model, mcfg = build_model(cfg, args.ckpt, device)
    obs, pred = int(mcfg.data["obs_len"]), int(mcfg.data["pred_len"])
    max_agents = int(cfg.data["max_agents"])
    ds = ArgoverseDataset.__new__(ArgoverseDataset)
    ds.obs_len, ds.max_agents, ds.scale = obs, max_agents, float(mcfg.data["coordinate_scale"])

    xy, valid, cls, tids = load_log(args.csv)
    raw = pd.read_csv(args.csv)
    raw["f"] = np.rint((raw["timestamp"] - raw["timestamp"].min()) * 10).astype(int)
    pose = raw.drop_duplicates(["track_id", "f"], keep="last").set_index(["track_id", "f"])

    plt.rcParams.update({"font.family": serif(), "mathtext.fontset": "stix", "font.size": 7,
                         "axes.titlesize": 7.5, "axes.labelsize": 7, "xtick.labelsize": 6, "ytick.labelsize": 6})
    MM = 1 / 25.4
    fig, axes = plt.subplots(4, 3, figsize=(183 * MM, 228 * MM))
    rows = []
    for n, (t, ax) in enumerate(zip(args.frames, axes.flat)):
        a = t - 1                                                       # last observed frame
        scenes, meta = make_scenes(xy, valid, cls, [a], obs, pred, max_agents, target_role=2)
        keep = []
        for s, (_, m) in zip(scenes, meta.iterrows()):
            h = xy[m.track, a - obs + 1:a + 1]
            disp = np.linalg.norm(h[-1] - h[0])
            speed = np.linalg.norm(np.diff(h, axis=0), axis=1).mean() * 10
            if disp >= 1.0 and speed >= 0.3:
                keep.append((s, m))
        pts = []
        if keep:
            items = [ds._transform(s) for s, _ in keep]
            with torch.no_grad():
                out = model(to_device(collate_fn(items), device))
            traj = out["traj"][:, 0].float().cpu().numpy()                 # [N,K,T,2] normalised focal frame
            logp = out["conf_logp"][:, 0].float().cpu().numpy()
            lv = out["traj_logvar"][:, 0, :, -1].float().cpu().numpy()     # [N,K,2] endpoint, focal axes
            for i, (it, (s, m)) in enumerate(zip(items, keep)):
                npar, sc = it["norm_params"], it["norm_params"]["scale"]
                past = xy[m.track, a - obs + 1:a + 1]
                fut = xy[m.track, a + 1:a + pred + 1]
                modes = local_to_world(traj[i], npar)
                p = np.exp(logp[i])
                g = group(m.cls)
                ax.plot(past[:, 0], past[:, 1], "-o", color=PAST, lw=1.3, ms=1.2, zorder=5)
                ax.plot(fut[:, 0], fut[:, 1], "-", color=GT, lw=1.3, zorder=6)
                key = (tids[m.track], a)
                if key in pose.index:
                    r = pose.loc[key]
                    box(ax, past[-1, 0], past[-1, 1], float(r["length"]), float(r["width"]), float(r["yaw"]),
                        CLASS_COLOR.get(g, "0.4"))
                yaw = np.arctan2(npar["sin"], npar["cos"])
                for k in np.argsort(-p)[:args.modes]:
                    inten = 0.35 + 0.65 * p[k] / p.max()
                    col = (0.85, 0.10 + 0.75 * (1 - inten), 0.10 + 0.75 * (1 - inten))
                    ax.plot(modes[k, :, 0], modes[k, :, 1], "--", color=col, lw=0.6 + 1.4 * p[k], zorder=4)
                    sd = np.exp(0.5 * lv[i, k]) * sc
                    rmax = CHI2_90 * float(np.max(sd))
                    pts.append(modes[k, -1] + np.array([[rmax, rmax], [-rmax, -rmax]]))   # keep ellipses in view
                    ax.add_patch(Ellipse(modes[k, -1], 2 * CHI2_90 * sd[0], 2 * CHI2_90 * sd[1],
                                         angle=np.degrees(yaw), fill=False, ec=col, lw=0.5, ls=(0, (2, 1.2)),
                                         zorder=4))
                pts += [past, fut, modes[np.argsort(-p)[:args.modes]].reshape(-1, 2)]
                fde = np.linalg.norm(modes[:, -1] - fut[-1], axis=-1)
                rows.append({"frame": t, "track": tids[m.track], "class": m.cls, "minFDE6": fde.min(),
                             "p_top": p.max(), "n_shown_modes": args.modes})
        if pts:
            P = np.vstack(pts)
            c = 0.5 * (P.min(0) + P.max(0))                            # centre of everything drawn
            rad = max(0.5 * (P.max(0) - P.min(0)).max() + 2.0, 15.0)   # whole tracks + ellipses fit
            ax.set_xlim(c[0] - rad, c[0] + rad)
            ax.set_ylim(c[1] - rad, c[1] + rad)
        ax.set_aspect("equal")
        ax.grid(True, alpha=0.3, lw=0.4)
        ax.set_title(f"Frame {t}  ({len(keep)} moving road users)")
        ax.set_xlabel("X position (m)")
        ax.set_ylabel("Y position (m)")
        ax.text(0.03, 0.96, f"({chr(97 + n)})", transform=ax.transAxes, fontweight="bold", va="top", fontsize=8)
        for sp in ax.spines.values():
            sp.set_linewidth(0.6)
    for ax in axes.flat[len(args.frames):]:
        ax.axis("off")

    handles = [Line2D([], [], marker="s", ls="", mfc="none", mec=CLASS_COLOR["PEDESTRIAN"], ms=6, label="Pedestrian"),
               Line2D([], [], marker="s", ls="", mfc="none", mec=CLASS_COLOR["BICYCLE"], ms=6, label="Two-wheeler"),
               Line2D([], [], marker="s", ls="", mfc="none", mec=CLASS_COLOR["vehicle"], ms=6, label="Vehicle"),
               Line2D([], [], color=PAST, lw=1.3, marker="o", ms=1.5, label="Past trajectory (2 s)"),
               Line2D([], [], color=GT, lw=1.3, label="Tracked future (3 s)"),
               Line2D([], [], color=(0.85, 0.1, 0.1), lw=1.2, ls="--", label="Predicted modes (top 3)"),
               Line2D([], [], color=(0.85, 0.1, 0.1), lw=0.6, ls=(0, (2, 1.2)), marker="o", mfc="none", ms=5,
                      label="90 % endpoint region")]
    fig.legend(handles=handles, loc="lower center", ncol=7, frameon=False, fontsize=6.5,
               handletextpad=0.4, columnspacing=1.0, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.025, 1, 1), h_pad=0.6, w_pad=0.4)
    fig.savefig(args.out, dpi=600)
    plt.close(fig)
    pd.DataFrame(rows).to_csv(os.path.splitext(args.out)[0] + "_targets.csv", index=False)
    print(f"saved {args.out}: {len(rows)} road users in {len(args.frames)} frames")


if __name__ == "__main__":
    main()
