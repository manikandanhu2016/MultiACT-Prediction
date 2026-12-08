"""Shared drawing style and helpers of the MultiACT diagrams (executed by fusion_diagram.py)."""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, Ellipse, Polygon, FancyArrowPatch, Rectangle
from matplotlib.path import Path

from matplotlib import font_manager as _fm
_SERIF = "Times New Roman" if any(f.name == "Times New Roman" for f in _fm.fontManager.ttflist) else "Liberation Serif"
plt.rcParams.update({"font.family": _SERIF, "mathtext.fontset": "stix",
                     "savefig.bbox": "standard", "savefig.pad_inches": 0})
MM = 1 / 25.4
W, H = 183.0, 100.0
FS, FSS, FSH = 6.2, 5.5, 7.4        # box text, small notes, header

# ---- palette: one strong hue per stage, block fills by block type ----
SEC = {"in": ("#0B7A99", "#E3F2F7"), "enc": ("#2E7D32", "#E8F4E8"), "fus": ("#1D5AA6", "#E6EEF9"),
       "dec": ("#5E3592", "#EFE8F7"), "s2": ("#D2691E", "#FCEFE2"), "out": ("#B3261E", "#FBE9E8")}
BLK = {"mlp": ("#A9D8EE", "#1B6F93"), "att": ("#FFD27A", "#A86E00"), "pool": ("#8DB5E6", "#244F8F"),
       "emb": ("#D5BEEF", "#5E3592"), "data": ("#FFFFFF", "#5F6368")}
TOK = {"agent": "#3E9B47", "lane": "#8E3FB0", "fused": "#1E6FD9", "mode": "#7A4DB3"}
INK, ARROW, GREY = "#1A1A1A", "#2F3337", "#5F6368"

fig = plt.figure(figsize=(W * MM, H * MM))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.set_aspect("equal"); ax.axis("off")


def rbox(x, y, w, h, fc, ec, lw=0.7, r=0.9, z=2, shadow=True, ls="-"):
    if shadow:
        ax.add_patch(FancyBboxPatch((x + 0.35, y - 0.35), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                    fc="#000000", ec="none", alpha=0.16, zorder=z - 0.5))
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw, ls=ls, zorder=z))
    return (x, y, w, h)


def block(x, y, w, h, text, kind, fs=FS, bold=False):
    fc, ec = BLK[kind]
    b = rbox(x, y, w, h, fc, ec)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=INK, zorder=4,
            linespacing=1.12, fontweight="bold" if bold else "normal")
    return b


def column(x, w, key, title, sub, tfs=None):
    hc, tint = SEC[key]
    y0, y1 = 24.0, 110.5
    rbox(x, y0, w, y1 - y0, tint, hc, lw=1.0, r=1.6, z=0.5, shadow=False)
    ax.add_patch(FancyBboxPatch((x, y1 - 8.2), w, 8.2, boxstyle="round,pad=0,rounding_size=1.6", fc=hc, ec=hc, lw=1.0, zorder=0.6))
    ax.add_patch(Rectangle((x, y1 - 8.2), w, 2.0, fc=hc, ec="none", zorder=0.61))
    ax.text(x + w / 2, y1 - 2.9, title, ha="center", va="center", fontsize=tfs or FSH, color="white", fontweight="bold", zorder=5)
    ax.text(x + w / 2, y1 - 6.1, sub, ha="center", va="center", fontsize=FSS, color="white", zorder=5)


def card(x, y, w, h, ec, title=None, sub=None):
    rbox(x, y, w, h, "#FFFFFF", ec, lw=0.7, r=1.0, z=1, shadow=True)
    if title: ax.text(x + w / 2, y + h - 2.0, title, ha="center", va="center", fontsize=FS, fontweight="bold", color=INK, zorder=4)
    if sub: ax.text(x + w / 2, y + h - 4.5, sub, ha="center", va="center", fontsize=FSS, color=INK, zorder=4)


def tag(x, y, w, text, color):
    ax.add_patch(FancyBboxPatch((x, y), w, 4.0, boxstyle="round,pad=0,rounding_size=0.8", fc=color, ec=color, zorder=3))
    ax.text(x + w / 2, y + 2.0, text, ha="center", va="center", fontsize=FS, color="white", fontweight="bold", zorder=4)


def arr(pts, color=ARROW, lw=0.75, ls="-", style="-|>"):
    p = Path(pts, [Path.MOVETO] + [Path.LINETO] * (len(pts) - 1))
    ax.add_patch(FancyArrowPatch(path=p, arrowstyle=style, mutation_scale=5, color=color, lw=lw, ls=ls, zorder=6,
                                 shrinkA=0, shrinkB=0, joinstyle="miter"))


def oplus(x, y, r=1.35):
    ax.add_patch(Circle((x, y), r, fc="white", ec=ARROW, lw=0.75, zorder=6))
    ax.plot([x - 0.65 * r, x + 0.65 * r], [y, y], color=ARROW, lw=0.75, zorder=7)
    ax.plot([x, x], [y - 0.65 * r, y + 0.65 * r], color=ARROW, lw=0.75, zorder=7)


def tokens(x, y, color, n=4, s=1.9, gap=0.75, dots=True):
    for i in range(n):
        ax.add_patch(Rectangle((x + i * (s + gap), y), s, s, fc=color, ec="white", lw=0.4, zorder=5))
    if dots:
        ax.text(x + n * (s + gap) + 0.4, y + s / 2, "···", fontsize=FS, va="center", ha="left", color=INK, zorder=5)
        ax.add_patch(Rectangle((x + n * (s + gap) + 3.4, y), s, s, fc=color, ec="white", lw=0.4, zorder=5))
    return x + n * (s + gap) + 3.4 + s


def car(x, y, ang, fc, L=3.6, Wd=1.75, ec=None, z=6):
    c, s = np.cos(ang), np.sin(ang)
    P = np.array([[-L / 2, -Wd / 2], [L / 2 - 0.5, -Wd / 2], [L / 2, -Wd / 4], [L / 2, Wd / 4], [L / 2 - 0.5, Wd / 2], [-L / 2, Wd / 2]])
    P = P @ np.array([[c, -s], [s, c]]).T + [x, y]
    ax.add_patch(Polygon(P, closed=True, fc=fc, ec=ec or "#222222", lw=0.5, zorder=z))
    w = np.array([[L * 0.08, -Wd * 0.32], [L * 0.30, -Wd * 0.32], [L * 0.30, Wd * 0.32], [L * 0.08, Wd * 0.32]])
    ax.add_patch(Polygon(w @ np.array([[c, -s], [s, c]]).T + [x, y], closed=True, fc="#DDEEFF", ec="none", alpha=0.9, zorder=z + 0.1))


def polyline(xs, ys, color, ms=1.1, lw=0.9, z=5):
    ax.plot(xs, ys, color=color, lw=lw, zorder=z, solid_capstyle="round")
    ax.scatter(xs, ys, s=ms * 2.2, color=color, zorder=z + 0.1, linewidths=0)


def axes_icon(x, y, ang, color, L=4.2, lab=("x", "y")):
    c, s = np.cos(ang), np.sin(ang)
    for (dx, dy), t in (((c, s), lab[0]), ((-s, c), lab[1])):
        ax.add_patch(FancyArrowPatch((x, y), (x + L * dx, y + L * dy), arrowstyle="-|>", mutation_scale=4, color=color, lw=0.7, zorder=7, shrinkA=0, shrinkB=0))
        ax.text(x + (L + 1.1) * dx, y + (L + 1.1) * dy, t, fontsize=FSS, color=color, ha="center", va="center", style="italic", zorder=7)


def rc(b, side, f=0.5):
    x, y, w, h = b
    return {"l": (x, y + h * f), "r": (x + w, y + h * f), "t": (x + w * f, y + h), "b": (x + w * f, y)}[side]


