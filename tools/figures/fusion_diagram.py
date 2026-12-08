"""MultiACT relative-pose fusion layer diagram (183 mm wide). Usage: python tools/figures/fusion_diagram.py out.png"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from diagram_kit import (C, setup, canvas, panel, card, block, stacked, tokens, arrow, elbow, glow, plus,  # noqa
                         car, frame_axes, mix)
from matplotlib.patches import Circle, FancyBboxPatch, Arc, Polygon

EDGE = "#ea7a1a"


def sub(ax, x, y, w, h, c, title):
    card(ax, x, y, w, h, "#ffffff", z=1.5, r=1.4, top=0.0, bottom=0.0, ec=mix(c, f=0.3), lw=0.7)
    if title:
        ax.text(x + 1.6, y + h - 2.2, title, ha="left", va="center", fontsize=6.6, fontweight="bold", color=c,
                zorder=3)


def main(out):
    setup()
    W, H = 183, 98
    fig, ax = canvas(W, H)

    # =========================================================== (a) neighbourhood and relative pose
    panel(ax, 1.5, 17, 62, 79.5, C["teal"], "(a) NEIGHBOURHOOD AND RELATIVE POSE",
          "every token is a query; the pose of j is measured in the frame of i")
    clip = FancyBboxPatch((3.5, 31.5), 58, 54.5, boxstyle="round,pad=0,rounding_size=1.2", fc="#f8fafc",
                          ec="#94a3b8", lw=0.6, zorder=1.5)
    ax.add_patch(clip)
    ci = np.array([22.0, 53.0])
    yaw_i = 18.0
    th = np.radians(yaw_i)
    ex, ey = np.array([np.cos(th), np.sin(th)]), np.array([-np.sin(th), np.cos(th)])
    ring = Circle(ci, 18.0, fc=mix(C["blue"], f=0.92), ec=C["grey"], lw=0.6, ls=(0, (2.2, 1.6)), zorder=1.8)
    ax.add_patch(ring)
    ring.set_clip_path(clip)
    # lanes (purple polylines with vertices)
    for p0, p1 in (((6, 72), (34, 80)), ((33, 33), (58, 46)), ((5, 36), (22, 33))):
        xs, ys = np.linspace(p0[0], p1[0], 7), np.linspace(p0[1], p1[1], 7)
        ax.plot(xs, ys, color=C["lane"], lw=1.1, zorder=3, solid_capstyle="round")
        ax.scatter(xs, ys, s=2.4, color=C["lane"], zorder=3.1, lw=0)
    # other neighbours with glowing edges to i
    nbs = [((8.5, 62.0), -10, "agent"), ((12.5, 43.0), 30, "agent"), ((30.0, 41.0), 70, "agent"),
           ((20.0, 75.9), 0, "lane"), ((38.8, 36.0), 0, "lane"), ((12.0, 34.8), 0, "lane")]
    for (x, y), yaw, kind in nbs:
        glow(ax, [x, ci[0]], [y, ci[1]], C["agent"] if kind == "agent" else C["lane"], lw=0.45, z=2.5, alpha=0.7)
        if kind == "agent":
            car(ax, x, y, yaw, C["agent"], L=3.6, W=1.7, z=6)
    # token j and its relative pose in the frame of i
    rel = np.array([15.0, 9.0])                                   # (dx, dy) in the frame of i
    cj = ci + rel[0] * ex + rel[1] * ey
    yaw_j = 58.0
    foot = ci + rel[0] * ex
    ax.plot(*np.c_[ci - 4 * ex, ci + 25 * ex], color=C["blue"], lw=0.6, ls=(0, (3, 1.6)), zorder=4)  # x_i line
    ax.plot(*np.c_[ci, cj], color=C["ink"], lw=1.0, zorder=5)                                       # |dp|
    ax.annotate("", xy=tuple(ci - 1.3 * ey), xytext=tuple(foot - 1.3 * ey),
                arrowprops=dict(arrowstyle="<->", color=EDGE, lw=0.7, shrinkA=0, shrinkB=0), zorder=7)
    m = (ci + foot) / 2 - 2.9 * ey
    ax.text(*m, "$\\Delta x$", color=EDGE, fontsize=7, ha="center", va="center", zorder=8)
    ax.plot(*np.c_[foot, cj], color=EDGE, lw=0.9, ls=(0, (1.6, 1.0)), zorder=7)                        # dy
    q = foot + 1.2 * ey
    ax.plot(*np.c_[foot - 1.2 * ex, foot - 1.2 * ex + 1.2 * ey, q], color=EDGE, lw=0.6, zorder=7)
    ax.text(*(foot + 0.5 * rel[1] * ey + 1.8 * ex), "$\\Delta y$", color=EDGE, fontsize=7, ha="center",
            va="center", zorder=8)
    ax.text(*((ci + cj) / 2 - 2.0 * ex + 2.2 * ey), "$\\|\\Delta\\mathbf{p}\\|$", fontsize=7, ha="center",
            va="center", zorder=8)
    # heading of j and the angle to x_i
    tj = np.radians(yaw_j)
    hj = np.array([np.cos(tj), np.sin(tj)])
    arrow(ax, tuple(cj), tuple(cj + 7.5 * hj), c=C["agent"], lw=1.0, z=9, ms=5.5)
    ax.plot(*np.c_[cj, cj + 7.5 * ex], color=C["grey"], lw=0.6, ls=(0, (2, 1.3)), zorder=8)
    ax.add_patch(Arc(tuple(cj), 9.0, 9.0, theta1=yaw_i, theta2=yaw_j, color=EDGE, lw=0.9, zorder=9))
    ax.text(*(cj + 5.9 * np.array([np.cos(np.radians(37)), np.sin(np.radians(37))])), "$\\Delta\\theta$",
            color=EDGE, fontsize=7, ha="center", va="center", zorder=9)
    for rr, a in ((3.4, 0.10), (2.5, 0.17), (1.7, 0.28)):
        ax.add_patch(Circle(tuple(cj), rr, fc=C["agent"], ec="none", alpha=a, zorder=5.5))
        ax.add_patch(Circle(tuple(ci), rr, fc=C["blue"], ec="none", alpha=a, zorder=5.5))
    car(ax, cj[0], cj[1], yaw_j, C["agent"], L=3.8, W=1.8, z=10)
    car(ax, ci[0], ci[1], yaw_i, C["focal"], L=3.8, W=1.8, z=10)
    frame_axes(ax, ci[0], ci[1], yaw_i, s=4.0, c="#0b2a6b", labels=("", "y_i"), z=12)
    ax.text(*(ci + 25.8 * ex + 1.2 * ey), "$x_i$", fontsize=6.5, color=C["blue"], ha="left", va="center", zorder=12)
    ax.text(*(cj + np.array([-2.6, -1.2])), "token $j$", fontsize=6.2, ha="right", va="center", color=C["green"], zorder=12)
    ax.text(*(ci + np.array([-2.4, -3.0])), "token $i$", fontsize=6.2, ha="right", color=C["blue"], zorder=12)
    ax.text(59.5, 84.6, "dashed circle: the 48 nearest\ntokens $\\mathcal{N}(i)$ (16 agents + 32 lanes)",
            ha="right", va="top", fontsize=5.4, style="italic", color=C["grey"], zorder=12)
    # notes
    sub(ax, 3.5, 19.0, 58, 11.0, C["teal"], None)
    for k, t in enumerate(("query: every token $i$ (agent or lane) with its pose $(\\mathbf{p}_i,\\theta_i)$",
                           "keys: its 16 nearest agents + 32 nearest lanes (48 edges)",
                           "invariant to translating and rotating the whole scene")):
        ax.text(5.2, 27.6 - 3.3 * k, "\u2022  " + t, fontsize=5.9, va="center", zorder=3)

    # =========================================================== (b) edge encoding
    panel(ax, 65.5, 17, 28.5, 79.5, C["blue"], "(b) EDGE ENCODING", "computed once per edge")
    sub(ax, 67.3, 52.5, 25, 33.5, C["blue"], None)
    ax.text(79.8, 83.0, "relative-pose vector", ha="center", fontsize=6.3, fontweight="bold", zorder=3)
    ax.text(79.8, 79.6, "$\\mathbf{r}_{ij}\\in\\mathbb{R}^5$", ha="center", fontsize=6.5, zorder=3)
    cells = ["$\\Delta x\\,/\\,10$ m", "$\\Delta y\\,/\\,10$ m", "$\\|\\Delta\\mathbf{p}\\|\\,/\\,10$ m",
             "$\\cos\\Delta\\theta$", "$\\sin\\Delta\\theta$"]
    for k, t in enumerate(cells):
        cc = EDGE if k < 3 else "#e3b341"
        card(ax, 70.3, 72.4 - 4.0 * k, 19.0, 3.4, cc, z=3, r=0.5, top=0.72, bottom=0.88, sh=False, lw=0.5)
        ax.text(79.8, 74.1 - 4.0 * k, t, ha="center", va="center", fontsize=6.0, zorder=4)
    arrow(ax, (79.8, 52.5), (79.8, 49.6))
    block(ax, 68.5, 38.0, 22.6, 11.4, C["mlp"], "edge MLP\nLinear 5\u219264, LN, ReLU\nLinear 64\u219264", fs=5.6)
    arrow(ax, (79.8, 38.0), (79.8, 35.0))
    sub(ax, 67.3, 19.0, 25, 15.8, C["blue"], None)
    ax.text(79.8, 31.6, "edge feature $\\mathbf{e}_{ij}\\in\\mathbb{R}^{64}$", ha="center", fontsize=6.0,
            zorder=3)
    tokens(ax, 69.4, 26.0, 6, EDGE, s=1.7, gap=0.5)
    ax.text(79.8, 22.0, "$N\\times48$ edges \u2192 layer 1", ha="center", fontsize=5.6, color=C["grey"],
            zorder=3)

    # =========================================================== (c) fusion layer
    panel(ax, 96, 17, 85.5, 79.5, C["purple"], "(c) FUSION LAYER  \u2113 = 1 \u2026 4",
          "message construction, attention update, edge update")
    ax.add_patch(FancyBboxPatch((97.6, 18.6), 82.3, 68.8, boxstyle="round,pad=0,rounding_size=1.6", fc="none",
                                ec=C["purple"], lw=0.8, ls=(0, (3, 2)), zorder=1.2))
    ax.text(179.0, 86.0, "\u00d74", ha="right", va="top", fontsize=7.2, fontweight="bold", color=C["purple"],
            zorder=3)
    # --- message construction
    sub(ax, 99.2, 20.2, 40.0, 62.5, C["purple"], "Message construction")
    for k, (lab, dim, cc) in enumerate((("$\\mathbf{e}_{ij}$", "48 \u00d7 64", EDGE),
                                        ("$\\mathbf{x}_j,\\ j\\in\\mathcal{N}(i)$", "48 \u00d7 128", C["agent"]),
                                        ("$\\mathbf{x}_i$ (query)", "128", C["blue"]))):
        x = 100.8 + k * 12.6
        card(ax, x, 68.8, 11.6, 9.0, "#ffffff", z=3, r=0.9, top=0, bottom=0, ec=cc, lw=1.0)
        ax.text(x + 5.8, 75.2, lab, ha="center", va="center", fontsize=6.0, zorder=4)
        ax.text(x + 5.8, 71.4, dim, ha="center", va="center", fontsize=5.6, zorder=4)
        arrow(ax, (x + 5.8, 68.8), (x + 5.8, 65.8))
    block(ax, 100.8, 60.6, 36.8, 5.2, C["data"], "concat $[\\,\\mathbf{e}_{ij};\\ \\mathbf{x}_j;\\ \\mathbf{x}_i\\,]$"
          "   48 \u00d7 320", fs=6.0)
    arrow(ax, (119.2, 60.6), (119.2, 57.4))
    block(ax, 106.0, 49.8, 26.4, 7.6, C["mlp"], "message MLP\nLinear 320\u2192128, LN, ReLU", fs=5.8)
    arrow(ax, (119.2, 49.8), (119.2, 46.6))
    tokens(ax, 108.0, 43.6, 6, C["purple"], s=1.7, gap=0.5)
    ax.text(120.4, 40.6, "messages $\\mathbf{m}_{ij}$ (48 \u00d7 128) = keys and values", ha="center",
            fontsize=5.4, zorder=4)
    # edge update
    ax.text(120.0, 36.2, "edge update (layers 1\u20133)", ha="center", fontsize=6.0, fontweight="bold",
            color=EDGE, zorder=4)
    elbow(ax, [(108.0, 44.4), (103.6, 44.4), (103.6, 31.2)], lw=0.7)
    block(ax, 101.0, 23.4, 17.6, 7.8, C["mlp"], "Linear 128\u219264\nLN, ReLU", fs=5.6)
    arrow(ax, (118.6, 27.3), (121.0, 27.3))
    plus(ax, 122.2, 27.3)
    arrow(ax, (123.3, 27.3), (125.4, 27.3))
    block(ax, 125.6, 24.6, 6.4, 5.4, C["pool"], "LN", fs=5.8)
    arrow(ax, (132.0, 27.3), (137.4, 27.3), c=EDGE)
    ax.text(134.8, 23.2, "$\\mathbf{e}_{ij}^{(\\ell+1)}$", ha="center", fontsize=6.2, color=EDGE, zorder=4)
    elbow(ax, [(102.0, 68.8), (102.0, 66.4), (99.9, 66.4), (99.9, 21.6), (122.2, 21.6), (122.2, 26.2)],
          c=EDGE, lw=0.7, ms=4.5)
    # --- attention update
    sub(ax, 141.0, 20.2, 37.4, 62.5, C["purple"], "Attention update")
    block(ax, 143.2, 63.0, 30.2, 13.0, C["attn"], "multi-head attention (8 heads)\n"
          "$Q=\\mathbf{x}_i$,  $K=V=\\mathbf{m}_{ij}$\nkey-padding mask on\nmissing neighbours", fs=5.6)
    elbow(ax, [(126.3, 77.8), (126.3, 84.4), (168.0, 84.4), (168.0, 76.0)], c=C["blue"], lw=0.8)
    ax.text(169.0, 77.6, "Q", fontsize=6.2, color=C["blue"], fontweight="bold", zorder=4)
    elbow(ax, [(126.3, 44.4), (139.8, 44.4), (139.8, 69.5), (143.2, 69.5)], c=C["purple"], lw=0.8)
    ax.text(140.6, 71.2, "K, V", fontsize=6.0, color=C["purple"], fontweight="bold", zorder=4)
    arrow(ax, (158.3, 63.0), (158.3, 59.4))
    plus(ax, 158.3, 58.2)
    elbow(ax, [(168.0, 84.4), (176.0, 84.4), (176.0, 58.2), (159.4, 58.2)], c=C["grey"], lw=0.6, ms=4.5)
    ax.add_patch(Circle((168.0, 84.4), 0.45, fc=C["blue"], ec="none", zorder=7))
    arrow(ax, (158.3, 57.1), (158.3, 55.0))
    block(ax, 150.8, 50.0, 15.0, 5.0, C["pool"], "LayerNorm", fs=5.8)
    arrow(ax, (158.3, 50.0), (158.3, 47.0))
    block(ax, 145.0, 38.6, 26.6, 8.4, C["mlp"], "FFN: Linear 128\u2192256, ReLU\nLinear 256\u2192128", fs=5.6)
    arrow(ax, (158.3, 38.6), (158.3, 35.6))
    plus(ax, 158.3, 34.4)
    elbow(ax, [(166.0, 52.5), (176.0, 52.5), (176.0, 34.4), (159.4, 34.4)], c=C["grey"], lw=0.6, ms=4.5)
    ax.text(174.4, 46.0, "residual", rotation=90, fontsize=5.4, color=C["grey"], va="center", zorder=4)
    arrow(ax, (158.3, 33.3), (158.3, 31.2))
    block(ax, 150.8, 26.2, 15.0, 5.0, C["pool"], "LayerNorm", fs=5.8)
    arrow(ax, (150.8, 28.7), (144.0, 28.7), c=C["blue"])
    ax.text(147.2, 24.2, "$\\mathbf{x}_i^{(\\ell+1)}$", ha="center", fontsize=6.4, color=C["blue"], zorder=4)

    # =========================================================== notation / update / legend
    card(ax, 1.5, 1.5, 62, 13.8, "#ffffff", z=1, r=1.4, top=0, bottom=0, ec="#94a3b8")
    for k, t in enumerate(("$N=A+L$ agent and lane tokens;  $\\mathcal{N}(i)$: the 48 neighbours of $i$",
                           "$\\mathbf{x}_i\\in\\mathbb{R}^{128}$ token feature;  $\\mathbf{e}_{ij}\\in"
                           "\\mathbb{R}^{64}$ edge feature",
                           "offsets in units of 10 m;  $\\Delta\\theta=\\theta_j-\\theta_i$")):
        ax.text(3.2, 12.0 - 4.0 * k, t, fontsize=5.9, va="center", zorder=3)
    card(ax, 65.5, 1.5, 70.5, 13.8, "#fff7e0", z=1, r=1.4, top=0.3, bottom=0.6, ec="#d6a72c")
    for k, t in enumerate(("$\\mathbf{m}_{ij}=\\mathrm{MLP}([\\mathbf{e}_{ij};\\mathbf{x}_j;\\mathbf{x}_i])$",
                           "$\\mathbf{x}_i\\leftarrow\\mathrm{LN}(\\mathbf{x}_i+\\mathrm{MHA}(\\mathbf{x}_i,"
                           "\\mathbf{m}_{i\\cdot}))$,  then FFN with residual and LN",
                           "$\\mathbf{e}_{ij}\\leftarrow\\mathrm{LN}(\\mathbf{e}_{ij}+\\mathrm{MLP}"
                           "(\\mathbf{m}_{ij}))$,  layers 1\u20133")):
        ax.text(100.75, 12.0 - 4.0 * k, t, fontsize=6.0, ha="center", va="center", zorder=3)
    card(ax, 138.0, 1.5, 43.5, 13.8, "#ffffff", z=1, r=1.4, top=0, bottom=0, ec="#94a3b8")
    items = [(C["mlp"], "MLP / linear"), (C["attn"], "attention"), (C["pool"], "normalisation"),
             (C["data"], "data")]
    for i, (cc, lab) in enumerate(items):
        x, y = 140.0 + (i % 2) * 20.5, 9.6 - (i // 2) * 5.0
        card(ax, x, y, 4.0, 2.7, cc, z=2, r=0.5, top=0.05, bottom=0.45, sh=False,
             ec=mix(cc, f=0.0) if cc != C["data"] else "#94a3b8")
        ax.text(x + 5.2, y + 1.35, lab, va="center", fontsize=5.8, zorder=3)

    fig.savefig(out, dpi=600)
    print("saved", out)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "fusion_layer.png")
