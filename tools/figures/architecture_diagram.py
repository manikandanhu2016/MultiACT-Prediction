"""MultiACT architecture diagram (183 mm wide). Usage: python tools/figures/architecture_diagram.py out.png"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from diagram_kit import (C, setup, canvas, panel, card, block, stacked, tokens, tensor, arrow, elbow, glow,  # noqa
                         plus, car, trail, frame_axes, ellipse, bezier, mix)
from matplotlib.patches import Polygon, Circle, FancyBboxPatch, Rectangle

MODE = ["#2563eb", "#16a34a", "#ea580c", "#9333ea", "#0891b2", "#db2777"]


def sub(ax, x, y, w, h, c, title):
    card(ax, x, y, w, h, "#ffffff", z=1.5, r=1.4, top=0.0, bottom=0.0, ec=mix(c, f=0.3), lw=0.7)
    ax.text(x + 1.6, y + h - 2.2, title, ha="left", va="center", fontsize=6.6, fontweight="bold", color=c,
            zorder=3)


def scene(ax, x0, y0, w, h):
    """Top-down intersection with lanes, three cars with fading histories and two token frames."""
    clip = FancyBboxPatch((x0, y0), w, h, boxstyle="round,pad=0,rounding_size=1.2", fc="#f8fafc",
                          ec="#94a3b8", lw=0.6, zorder=2)
    ax.add_patch(clip)
    roads = [Rectangle((x0, y0 + 0.36 * h), w, 0.30 * h), Rectangle((x0 + 0.46 * w, y0), 0.26 * w, h)]
    for r in roads:
        r.set(fc=C["road"], ec="none", zorder=2.1)
        ax.add_patch(r)
        r.set_clip_path(clip)
    ym, xm = y0 + 0.51 * h, x0 + 0.59 * w
    for xs, ys in (([x0, x0 + 0.46 * w], [ym, ym]), ([x0 + 0.72 * w, x0 + w], [ym, ym]),
                   ([xm, xm], [y0, y0 + 0.36 * h]), ([xm, xm], [y0 + 0.66 * h, y0 + h])):
        ax.plot(xs, ys, color="white", lw=0.9, ls=(0, (3, 2)), zorder=2.2)
    lanes = []                                                      # lane centrelines
    for yy in (y0 + 0.435 * h, y0 + 0.585 * h):
        lanes.append(([x0 + 0.5, x0 + w - 0.5], [yy, yy]))
    for xx in (x0 + 0.525 * w, x0 + 0.655 * w):
        lanes.append(([xx, xx], [y0 + 0.5, y0 + h - 0.5]))
    for xs, ys in lanes:
        ax.plot(xs, ys, color=C["lane"], lw=0.55, ls=(0, (1.2, 1.2)), alpha=0.8, zorder=2.3)
        ax.scatter(np.linspace(xs[0], xs[1], 6), np.linspace(ys[0], ys[1], 6), s=1.2, color=C["lane"],
                   zorder=2.35, lw=0)
    yl = y0 + 0.435 * h
    trail(ax, [(x0 + 1.5 + 1.0 * i, yl) for i in range(9)], C["focal"])
    car(ax, x0 + 12.2, yl, 0, C["focal"], L=3.6, W=1.7)
    frame_axes(ax, x0 + 12.2, yl, 0, s=3.4, c="#0b2a6b", labels=("x_i", "y_i"), z=12)
    xa = x0 + 0.655 * w
    trail(ax, [(xa, y0 + 1.0 + 0.95 * i) for i in range(8)], C["other"])
    car(ax, xa, y0 + 9.4, 90, C["other"], L=3.6, W=1.7)
    ya = y0 + 0.585 * h
    trail(ax, [(x0 + w - 1.2 - 0.9 * i, ya) for i in range(8)], C["av"])
    car(ax, x0 + w - 9.0, ya, 180, C["av"], L=3.6, W=1.7)
    xl = x0 + 0.525 * w
    frame_axes(ax, xl, y0 + h - 13.0, 90, s=3.2, c=C["lane"], labels=("", "y_j"), z=12)
    ax.text(xl + 1.6, y0 + h - 9.0, "$x_j$", fontsize=5.5, color=C["lane"], zorder=12, va="center")
    ax.text(x0 + 1.2, y0 + h - 1.6, "scene (top view)", ha="left", va="top", fontsize=5.4, style="italic",
            color=C["grey"], zorder=9)


def proposals_pic(ax, x0, y0, w, h, refined=False):
    """Intersection seen from the agent: straight on, or turn left / right. Stage 1: six dashed
    proposals with goal stars; stage 2: the same modes snapped to the lanes, with growing uncertainty."""
    clip = FancyBboxPatch((x0, y0), w, h, boxstyle="round,pad=0,rounding_size=1.2", fc="#f8fafc",
                          ec="#94a3b8", lw=0.6, zorder=2)
    ax.add_patch(clip)
    cx, yi = x0 + w * 0.5, y0 + h * 0.62
    for r in (Rectangle((cx - 2.4, y0), 4.8, h), Rectangle((x0, yi - 2.4), w, 4.8)):
        r.set(fc=C["road"], ec="none", zorder=2.1)
        ax.add_patch(r)
        r.set_clip_path(clip)
    ax.plot([cx, cx], [y0 + 0.8, y0 + h - 0.8], color=C["lane"], lw=0.5, ls=(0, (1.2, 1.2)), zorder=2.3)
    ax.plot([x0 + 0.8, x0 + w - 0.8], [yi, yi], color=C["lane"], lw=0.5, ls=(0, (1.2, 1.2)), zorder=2.3)
    s0 = np.array([cx, y0 + 5.2])
    car(ax, cx, y0 + 3.6, 90, C["focal"], L=3.0, W=1.4, z=8)
    probs = [0.34, 0.24, 0.17, 0.11, 0.09, 0.05]
    if not refined:     # proposals: roughly right, not yet on the lanes
        ends = [(cx + 0.7, y0 + h - 2.0), (x0 + 1.6, yi + 1.0), (x0 + w - 1.6, yi - 0.9),
                (cx - 0.9, y0 + h - 5.5), (x0 + 3.2, yi - 1.3), (x0 + w - 3.0, yi + 1.4)]
        ctrl = [(cx + 0.4, yi), (cx - 0.6, yi + 0.6), (cx + 0.5, yi - 0.5), (cx - 0.6, yi), (cx - 0.3, yi - 1.0),
                (cx + 0.6, yi + 1.2)]
        for k in range(6):
            pts = bezier(s0, ctrl[k], ends[k])
            ax.plot(pts[:, 0], pts[:, 1], color=MODE[k], lw=0.75, ls=(0, (2.0, 1.1)), zorder=6)
            ax.plot(*pts[-1], marker="*", color=MODE[k], ms=3.6, zorder=7, mec="white", mew=0.3)
    else:               # refined: on the lane centrelines, uncertainty grows with time
        ends = [(cx, y0 + h - 1.6), (x0 + 1.4, yi), (x0 + w - 1.4, yi)]
        for k, (e, p) in enumerate(zip(ends, probs[:3])):
            pts = bezier(s0, (cx, yi), e)
            for t, sc in ((10, 0.9), (20, 1.5), (30, 2.1), (39, 2.8)):
                d = pts[min(t + 1, 39)] - pts[t - 1]
                ang = np.degrees(np.arctan2(d[1], d[0]))
                ellipse(ax, pts[t, 0], pts[t, 1], sc * 1.4, sc * 0.75, ang, MODE[k], z=4, a=0.18)
            glow(ax, pts[:, 0], pts[:, 1], MODE[k], lw=0.6 + 3.0 * p, z=6)


def main(out):
    setup()
    W, H = 183, 114
    fig, ax = canvas(W, H)

    # ------------------------------------------------------------------ columns
    panel(ax, 1.5, 16, 37, 97, C["teal"], "INPUT", "instance-centric tokens")
    panel(ax, 40, 16, 46.5, 97, C["green"], "DUAL-STREAM ENCODER", "agent motion and lane context")
    panel(ax, 88, 16, 35, 97, C["blue"], "RELATIVE-POSE FUSION", "symmetric k-NN interaction")
    panel(ax, 124.5, 16, 57, 97, C["purple"], "TWO-STAGE DECODER", "propose, then refine on the lanes")

    # ------------------------------------------------------------------ input
    scene(ax, 3.5, 58, 33, 44)
    card(ax, 3.5, 40.5, 33, 15.5, "#ffffff", z=1.5, r=1.2, top=0, bottom=0, ec=mix(C["teal"], f=0.3))
    ax.text(5, 54.2, "Agent histories", fontsize=6.4, fontweight="bold", va="center", zorder=3)
    tensor(ax, 5.2, 43.2, 8.5, 6.5, 1.8, C["focal"], "$A\\!\\times\\!20\\!\\times\\!5$", fs=5.2)
    ax.text(17.2, 48.0, "per step: position,\ndisplacement, valid\nin the agent's frame", fontsize=5.4,
            va="center", zorder=3, linespacing=1.1)
    card(ax, 3.5, 23.0, 33, 15.5, "#ffffff", z=1.5, r=1.2, top=0, bottom=0, ec=mix(C["teal"], f=0.3))
    ax.text(5, 36.7, "Lane polylines", fontsize=6.4, fontweight="bold", va="center", zorder=3)
    xs = np.linspace(5.5, 14.5, 10)
    ys = 29.0 + 2.2 * np.sin((xs - 5.5) / 9 * np.pi * 0.9)
    ax.plot(xs, ys, color=C["lane"], lw=1.0, zorder=3)
    ax.scatter(xs, ys, s=2.5, color=C["lane"], zorder=3.1, lw=0)
    ax.text(10, 25.3, "$L\\!\\times\\!9\\!\\times\\!11$", fontsize=5.4, ha="center", zorder=3)
    ax.text(17.2, 30.3, "9 segments with 4\nlane flags, in the\nlane's own frame", fontsize=5.4, va="center",
            zorder=3, linespacing=1.1)
    for i, (lab, cc) in enumerate((("AGENT", C["focal"]), ("AV", C["av"]), ("OTHERS", C["other"]))):
        xx = 8 + i * 11
        car(ax, xx, 20.0, 0, cc, L=3.2, W=1.5, z=4)
        ax.text(xx, 17.4, lab, ha="center", fontsize=5.2, zorder=4)

    # ------------------------------------------------------------------ encoder, stream 1
    sub(ax, 42, 61, 42.5, 41, C["green"], "Stream 1 \u00b7 temporal agent encoder")
    tensor(ax, 43.8, 81.5, 6.0, 5.5, 1.4, C["focal"], "$20\\!\\times\\!5$", fs=5.0)
    arrow(ax, (51.6, 84.3), (53.6, 84.3))
    block(ax, 53.8, 80.8, 8.6, 7.0, C["mlp"], "MLP\n5\u2192128", fs=5.6)
    plus(ax, 65.0, 84.3, r=1.0)
    arrow(ax, (62.4, 84.3), (64.0, 84.3))
    ax.plot([61.0, 84.5], [70.2, 70.2], color=C["agent"], lw=0.9, zorder=5)
    block(ax, 60.6, 92.0, 9.0, 4.4, C["emb"], "time emb.", fs=5.3)
    arrow(ax, (65.0, 92.0), (65.0, 85.3))
    arrow(ax, (66.0, 84.3), (67.4, 84.3))
    stacked(ax, 67.6, 79.0, 12.6, 10.6, C["attn"], "Temporal\nTransformer\n4 heads", n=2, d=(1.0, 1.0),
            tag="\u00d72", fs=5.6)
    elbow(ax, [(74.0, 79.0), (74.0, 76.6)])
    block(ax, 64.2, 72.0, 19.0, 4.6, C["emb"], "last step + role emb.", fs=5.5)
    elbow(ax, [(64.2, 74.3), (60.0, 74.3), (60.0, 71.4)])
    tokens(ax, 44.5, 69.4, 5, C["agent"], label=None)
    ax.text(44.5, 66.4, "agent tokens $\\mathbf{a}_i$ ($A\\!\\times\\!128$)", fontsize=5.6, zorder=4)

    # ------------------------------------------------------------------ encoder, stream 2
    sub(ax, 42, 18, 42.5, 41, C["green"], "Stream 2 \u00b7 lane polyline encoder")
    xs = np.linspace(44.0, 50.5, 6)
    ys = 37.0 + 1.4 * np.sin((xs - 44) / 6.5 * np.pi)
    ax.plot(xs, ys, color=C["lane"], lw=0.9, zorder=3)
    ax.scatter(xs, ys, s=2.2, color=C["lane"], zorder=3.1, lw=0)
    ax.text(47.2, 33.5, "$9\\!\\times\\!11$", fontsize=5.2, ha="center", zorder=3)
    arrow(ax, (51.4, 37.6), (53.3, 37.6))
    block(ax, 53.5, 33.8, 9.6, 7.6, C["mlp"], "Linear\n11\u2192128\nLN, ReLU", fs=5.1)
    arrow(ax, (63.1, 37.6), (64.8, 37.6))
    stacked(ax, 65.0, 32.6, 10.4, 9.0, C["pool"], "Point-\nAggregate\nblock", n=2, d=(1.0, 1.0), tag="\u00d72",
            fs=5.3)
    arrow(ax, (75.4, 37.1), (77.0, 37.1))
    ax.add_patch(Polygon([(77.2, 41.2), (82.6, 39.0), (82.6, 35.2), (77.2, 33.0)], closed=True,
                         fc=mix(C["pool"], f=0.15), ec=mix(C["pool"], f=0.0), lw=0.5, zorder=4))
    ax.text(79.9, 37.1, "max", ha="center", va="center", fontsize=5.0, zorder=5)
    elbow(ax, [(79.9, 33.0), (79.9, 27.6), (60.0, 27.6), (60.0, 24.1)])
    tokens(ax, 44.5, 22.3, 5, C["lane"])
    ax.plot([61.0, 84.5], [23.1, 23.1], color=C['lane'], lw=0.9, zorder=5)
    ax.text(44.5, 19.6, "lane tokens $\\mathbf{l}_j$ ($L\\!\\times\\!128$)", fontsize=5.6, zorder=4)
    ax.text(83.0, 19.6, "+ token-type emb.", ha="right", fontsize=5.0, style="italic", color=C["grey"],
            zorder=4)

    # ------------------------------------------------------------------ fusion
    card(ax, 90, 71.5, 31, 31.0, "#ffffff", z=1.5, r=1.2, top=0, bottom=0, ec=mix(C["blue"], f=0.3))
    cx, cy = 105.5, 86.0
    ax.add_patch(Circle((cx, cy), 10.3, fc=mix(C["blue"], f=0.93), ec=C["grey"], lw=0.5, ls=(0, (2, 1.5)),
                        zorder=2))
    rng = np.random.default_rng(3)
    nb = []
    for k, ang in enumerate(np.linspace(0, 2 * np.pi, 9, endpoint=False) + 0.3):
        r = 6.0 + 3.0 * rng.random()
        nb.append((cx + r * np.cos(ang), cy + r * np.sin(ang), k % 3 == 2))
    for x, y, is_lane in nb:
        col = C["lane"] if is_lane else C["agent"]
        glow(ax, [x, cx], [y, cy], col, lw=0.5, z=3, alpha=0.8)
    for x, y, is_lane in nb:
        if is_lane:
            ax.plot([x - 1.6, x + 1.6], [y - 0.6, y + 0.6], color=C["lane"], lw=1.2, zorder=4,
                    solid_capstyle="round")
            ax.scatter([x - 1.6, x, x + 1.6], [y - 0.6, y, y + 0.6], s=2, color=C["lane"], zorder=4.1, lw=0)
        else:
            car(ax, x, y, rng.uniform(-30, 30), C["agent"], L=2.6, W=1.2, z=4)
    for rr, a in ((3.0, 0.10), (2.2, 0.18), (1.5, 0.3)):
        ax.add_patch(Circle((cx, cy), rr, fc=C["blue"], ec="none", alpha=a, zorder=5))
    car(ax, cx, cy, 10, C["focal"], L=3.0, W=1.4, z=6)
    ax.text(cx, cy - 2.6, "$i$", ha="center", va="top", fontsize=6, zorder=7, color=C["blue"])
    ax.text(106, 99.8, "every token $i$ attends to its", ha="center", fontsize=5.4, zorder=4)
    ax.text(106, 72.6, "16 nearest agents + 32 nearest lanes", ha="center", fontsize=5.4, zorder=4)
    block(ax, 90, 58.5, 31, 10.5, C["data"], "relative pose of $j$ in the frame of $i$\n"
          "$\\mathbf{r}_{ij}=[\\Delta x,\\Delta y,\\|\\Delta\\mathbf{p}\\|,\\cos\\Delta\\theta,\\sin\\Delta\\theta]$",
          fs=5.5)
    arrow(ax, (105.5, 71.5), (105.5, 69.0))
    arrow(ax, (105.5, 58.5), (105.5, 56.0))
    block(ax, 96, 50.8, 19, 5.2, C["mlp"], "edge MLP 5\u219264", fs=5.6)
    arrow(ax, (105.5, 50.8), (105.5, 47.4))
    stacked(ax, 90.4, 31.0, 27.5, 16.2, C["attn"], "Fusion layer\nmessage MLP$([\\mathbf{e}_{ij};\\mathbf{x}_j;"
            "\\mathbf{x}_i])$\nMHA (8 heads) + FFN\nedge update (layers 1\u20133)", n=4, d=(0.8, 0.8),
            tag="\u00d74", fs=5.5)
    arrow(ax, (104.2, 31.0), (104.2, 28.4))
    tokens(ax, 90.6, 24.8, 3, C["agent"], s=1.5, gap=0.4)
    ax.text(102.8, 25.6, "$\\mathbf{h}_i$", fontsize=6.2, va="center", zorder=4)
    tokens(ax, 90.6, 19.4, 3, C["lane"], s=1.5, gap=0.4)
    ax.text(102.8, 20.2, "$\\mathbf{l}^{\\prime}_j$", fontsize=6.2, va="center", zorder=4)
    ax.text(113.5, 22.9, "fused tokens", ha="center", va="center", fontsize=5.0, color=C["grey"], zorder=4)
    # encoder -> fusion
    elbow(ax, [(84.5, 70.2), (86.6, 70.2), (86.6, 41.0), (90.4, 41.0)], c=C["agent"], lw=0.9)
    elbow(ax, [(84.5, 23.1), (87.6, 23.1), (87.6, 35.5), (90.4, 35.5)], c=C["lane"], lw=0.9)

    # ------------------------------------------------------------------ decoder, stage 1
    sub(ax, 126.5, 62.6, 53, 39.4, C["purple"], "Stage 1 \u00b7 scene-aware proposal")
    block(ax, 128.0, 84.6, 15.0, 12.2, C["emb"], "", fs=5.5)
    ax.text(135.5, 94.7, "$K=6$ mode queries", ha="center", fontsize=5.4, zorder=5)
    for k in range(6):
        ax.add_patch(Circle((129.9 + k * 2.25, 90.6), 0.8, fc=MODE[k], ec="white", lw=0.3, zorder=5))
    ax.text(135.5, 86.4, "$\\mathbf{q}_k=\\mathrm{MLP}(\\mathbf{h}_i+\\mathbf{m}_k)$", ha="center", fontsize=5.3,
            zorder=5)
    arrow(ax, (143.0, 92.0), (145.2, 92.0))
    stacked(ax, 145.4, 82.0, 15.4, 13.2, C["attn"], "cross-attention\nto 48 neighbours\n+ mode\nself-attention",
            n=2, d=(0.9, 0.9), tag="\u00d72", fs=5.2)
    block(ax, 148.2, 66.2, 13.2, 10.6, C["mlp"], "goal head\n+ goal emb.\n(after\nlayer 1)", fs=4.9)
    arrow(ax, (152.0, 82.0), (152.0, 76.8))
    arrow(ax, (157.4, 76.8), (157.4, 82.0))
    elbow(ax, [(161.8, 89.4), (163.6, 89.4)])
    proposals_pic(ax, 163.8, 66.2, 14.6, 28.6, refined=False)
    ax.text(171.1, 96.6, "proposals", ha="center", fontsize=5.6, fontweight="bold", zorder=5)
    ax.text(171.1, 65.4, "CV prior + 10 m\u00b7res.", ha="center", va="top", fontsize=4.8, zorder=5)
    block(ax, 128.0, 65.0, 15.0, 15.4, C["data"], "", fs=5)
    ax.text(135.5, 78.4, "memory", ha="center", fontsize=5.5, fontweight="bold", zorder=5)
    ax.text(135.5, 71.8, "48 neighbour\ntokens + their\nedges $\\mathbf{e}_{ij}$", ha="center", va="center",
            fontsize=5.1, zorder=5)
    elbow(ax, [(143.0, 72.6), (146.4, 72.6), (146.4, 82.0)], lw=0.7)
    # fusion -> decoder
    elbow(ax, [(106.0, 25.6), (122.6, 25.6), (122.6, 93.0), (128.0, 93.0)], c=C["agent"], lw=0.9)
    elbow(ax, [(122.6, 72.6), (128.0, 72.6)], c=C["agent"], lw=0.9)

    # ------------------------------------------------------------------ decoder, stage 2
    sub(ax, 126.5, 18, 53, 40.0, C["red"], "Stage 2 \u00b7 lane-conditioned refinement")
    block(ax, 129.4, 41.4, 13.6, 11.0, C["mlp"], "trajectory emb.\n60\u2192128\n+ mode features", fs=5.2)
    block(ax, 129.4, 24.5, 13.6, 13.0, C["data"], "8 nearest lanes\nat $t$ = 1, 2, 3 s\n(24 keys per\nmode)",
          fs=5.1)
    elbow(ax, [(163.8, 70.0), (162.6, 70.0), (162.6, 60.3), (127.4, 60.3), (127.4, 47.0), (129.4, 47.0)], c=C["purple"], lw=0.9, ms=4.5)
    ax.text(149.0, 60.7, "proposals (stop-grad)", ha="center", va="bottom", fontsize=4.9, style="italic",
            color=C["purple"], zorder=6)
    elbow(ax, [(106.0, 20.2), (124.2, 20.2), (124.2, 30.9), (129.4, 30.9)], c=C["lane"], lw=0.9)
    arrow(ax, (143.0, 47.1), (145.2, 43.5))
    arrow(ax, (143.0, 31.0), (145.2, 36.0))
    block(ax, 145.4, 34.0, 15.4, 13.0, C["attn"], "cross-attention\nmode \u2192 lanes\n+ mode\nself-attention",
          fs=5.2)
    arrow(ax, (153.1, 34.0), (153.1, 31.2))
    block(ax, 145.4, 20.8, 15.4, 10.4, C["mlp"], "heads\nresidual (2 m),\n$\\sigma^{\\parallel},\\sigma^{\\perp}$, score $s_k$",
          fs=5.0)
    elbow(ax, [(160.8, 26.1), (163.6, 26.1)])
    proposals_pic(ax, 163.8, 28.4, 14.6, 23.0, refined=True)
    ax.text(171.1, 52.6, "refined + $\\sigma$", ha="center", fontsize=5.6, fontweight="bold", zorder=5)
    probs = [0.34, 0.24, 0.17, 0.11, 0.09, 0.05]
    for k, p in enumerate(probs):
        ax.add_patch(Rectangle((164.6 + k * 2.2, 20.0), 1.6, 6.2 * p / 0.34, fc=MODE[k], ec="none", zorder=4,
                               alpha=0.9))
    ax.plot([164.2, 178.0], [20.0, 20.0], color=C["ink"], lw=0.4, zorder=4)
    ax.text(176.6, 25.4, "$p_k$", fontsize=5.4, va="center", zorder=4)

    # ------------------------------------------------------------------ legend + objective
    card(ax, 1.5, 1.5, 85.0, 12.5, "#ffffff", z=1, r=1.4, top=0, bottom=0, ec="#94a3b8")
    items = [(C["mlp"], "MLP / linear"), (C["attn"], "attention"), (C["emb"], "embedding"),
             (C["pool"], "pooling"), (C["data"], "data / memory")]
    for i, (cc, lab) in enumerate(items):
        x = 3.5 + (i % 3) * 27.5
        y = 9.0 if i < 3 else 3.8
        card(ax, x, y, 4.2, 2.8, cc, z=2, r=0.5, top=0.05, bottom=0.45, sh=False,
             ec=mix(cc, f=0.0) if cc != C["data"] else "#94a3b8")
        ax.text(x + 5.4, y + 1.4, lab, va="center", fontsize=5.8, zorder=3)
    x = 3.5 + 2 * 27.5
    tokens(ax, x, 3.9, 1, C["agent"], s=1.6, dots=False, z=3)
    tokens(ax, x + 2.1, 3.9, 1, C["lane"], s=1.6, dots=False, z=3)
    ax.text(x + 5.4, 4.7, "agent / lane token", va="center", fontsize=5.8, zorder=3)

    card(ax, 88.0, 1.5, 93.5, 12.5, "#fff7e0", z=1, r=1.4, top=0.3, bottom=0.6, ec="#d6a72c")
    ax.text(134.75, 9.6, "$\\mathcal{L}=\\lambda_{prop}(\\mathcal{L}_{reg}^{prop}+\\mathcal{L}_{end}^{prop})"
            "+\\lambda_{goal}\\mathcal{L}_{goal}+\\lambda_{reg}\\mathcal{L}_{reg}+\\lambda_{end}\\mathcal{L}_{end}"
            "+\\lambda_{cls}\\mathcal{L}_{cls}+\\lambda_{nll}\\mathcal{L}_{nll}$", ha="center", va="center",
            fontsize=6.6, zorder=3)
    ax.text(134.75, 4.4, "winner-takes-all on the FDE-best mode;  all $\\lambda=1$,  $\\lambda_{nll}=0.1$ "
            "(trains only $\\sigma$)", ha="center", va="center", fontsize=5.6, color="#5b4a12", zorder=3)

    fig.savefig(out, dpi=600)
    print("saved", out)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "architecture.png")
