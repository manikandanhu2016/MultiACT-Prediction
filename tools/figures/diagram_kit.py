"""Drawing helpers for the MultiACT diagrams: gradient cards with soft shadows, translucent stacked
layers, token rows, tensors, car icons, glowing paths and arrows. Coordinates are in millimetres."""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Polygon, Circle, Ellipse
from matplotlib.transforms import Affine2D

MM = 1 / 25.4
C = dict(
    teal="#0e7490", green="#2f855a", blue="#1d4ed8", purple="#6d28d9", red="#c2410c",
    mlp="#bfdbfe", attn="#fcd581", emb="#ddd0f7", pool="#a5c4f0", data="#ffffff",
    agent="#2f855a", lane="#7c3aed", focal="#2563eb", av="#dc2626", other="#16a34a",
    ink="#1f2937", grey="#6b7280", road="#e5e7eb", roadedge="#cbd5e1",
)


def setup():
    have = {f.name for f in font_manager.fontManager.ttflist}
    plt.rcParams.update({"font.family": "Times New Roman" if "Times New Roman" in have else "Liberation Serif",
                         "mathtext.fontset": "stix", "font.size": 6.5})


def canvas(w, h):
    fig = plt.figure(figsize=(w * MM, h * MM))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.set_aspect("equal")
    ax.axis("off")
    return fig, ax


def mix(c, w=1.0, f=0.0):
    """Blend colour c toward white by f (0 = c, 1 = white)."""
    r = np.array(to_rgb(c))
    return tuple(r + (np.ones(3) - r) * f)


def shadow(ax, x, y, w, h, r, z, strength=1.0):
    for k, a in ((0.9, 0.05), (0.6, 0.07), (0.3, 0.09)):
        ax.add_patch(FancyBboxPatch((x + k * 0.5, y - k), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                    fc="black", ec="none", alpha=a * strength, zorder=z - 0.5))


def card(ax, x, y, w, h, c, z=2, r=1.2, top=0.15, bottom=0.55, ec=None, lw=0.6, sh=True, alpha=1.0, ls="-"):
    """Rounded card with a vertical gradient (darker at the top) and a soft drop shadow."""
    if sh:
        shadow(ax, x, y, w, h, r, z)
    p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc="none",
                       ec=ec or mix(c, f=0.0), lw=lw, zorder=z + 0.2, ls=ls)
    ax.add_patch(p)
    cmap = LinearSegmentedColormap.from_list("g", [mix(c, f=bottom), mix(c, f=top)])
    im = ax.imshow(np.linspace(0, 1, 64)[:, None], extent=(x, x + w, y, y + h), origin="lower", cmap=cmap,
                   aspect="auto", zorder=z, alpha=alpha, interpolation="bicubic")
    im.set_clip_path(p)
    return p


def panel(ax, x, y, w, h, c, title, sub=None):
    """Column panel: translucent tinted body + gradient header tab."""
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=2.2", fc=mix(c, f=0.94),
                                ec=mix(c, f=0.35), lw=0.9, zorder=0.5))
    card(ax, x, y + h - 8.2, w, 8.2, c, z=1, r=2.2, top=0.0, bottom=0.25, sh=False, ec=mix(c, f=0.1))
    ax.text(x + w / 2, y + h - 3.0, title, ha="center", va="center", color="white", fontsize=7.6,
            fontweight="bold", zorder=5)
    if sub:
        ax.text(x + w / 2, y + h - 6.3, sub, ha="center", va="center", color="white", fontsize=5.6,
                style="italic", zorder=5, alpha=0.95)


def block(ax, x, y, w, h, c, text, fs=6.0, z=3, bold=False, tc=None, r=1.0):
    card(ax, x, y, w, h, c, z=z, r=r, top=0.05, bottom=0.45, ec=mix(c, f=0.0) if c != C["data"] else "#94a3b8")
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, zorder=z + 1, color=tc or C["ink"],
            fontweight="bold" if bold else "normal", linespacing=1.15)


def stacked(ax, x, y, w, h, c, text, n=3, d=(0.9, 0.9), fs=6.0, tag=None, z=3):
    """n translucent copies offset in depth, the front one labelled: a repeated layer."""
    for i in reversed(range(1, n)):
        ax.add_patch(FancyBboxPatch((x + i * d[0], y + i * d[1]), w, h, boxstyle="round,pad=0,rounding_size=1.0",
                                    fc=mix(c, f=0.35 + 0.15 * i), ec=mix(c, f=0.0), lw=0.4, alpha=0.75,
                                    zorder=z - 0.1 * i))
    block(ax, x, y, w, h, c, text, fs=fs, z=z)
    if tag:
        ax.text(x + w + (n - 1) * d[0] - 0.3, y + h + (n - 1) * d[1] + 0.5, tag, ha="right", va="bottom",
                fontsize=6.2, fontweight="bold", color=C["ink"], zorder=z + 1)


def tokens(ax, x, y, n, c, s=1.7, gap=0.55, dots=True, z=4, label=None, fs=5.8):
    for i in range(n):
        card(ax, x + i * (s + gap), y, s, s, c, z=z, r=0.35, top=0.0, bottom=0.35, sh=False, lw=0.4)
    xe = x + n * (s + gap)
    if dots:
        ax.text(xe + 0.2, y + s / 2, "…", ha="left", va="center", fontsize=6, zorder=z)
        card(ax, xe + 3.0, y, s, s, c, z=z, r=0.35, top=0.0, bottom=0.35, sh=False, lw=0.4)
        xe += 3.0 + s
    if label:
        ax.text((x + xe) / 2, y - 0.9, label, ha="center", va="top", fontsize=fs, zorder=z, color=C["ink"])
    return xe


def tensor(ax, x, y, w, h, d, c, label=None, z=4, fs=5.8):
    """Isometric box (a data tensor)."""
    front = Polygon([(x, y), (x + w, y), (x + w, y + h), (x, y + h)], closed=True, fc=mix(c, f=0.55),
                    ec=mix(c, f=0.0), lw=0.5, zorder=z)
    top = Polygon([(x, y + h), (x + d, y + h + d * 0.6), (x + w + d, y + h + d * 0.6), (x + w, y + h)],
                  closed=True, fc=mix(c, f=0.3), ec=mix(c, f=0.0), lw=0.5, zorder=z)
    side = Polygon([(x + w, y), (x + w + d, y + d * 0.6), (x + w + d, y + h + d * 0.6), (x + w, y + h)],
                   closed=True, fc=mix(c, f=0.15), ec=mix(c, f=0.0), lw=0.5, zorder=z)
    for p in (front, top, side):
        ax.add_patch(p)
    for i in range(1, 4):                                 # grid lines suggest the elements
        xx = x + w * i / 4
        ax.plot([xx, xx], [y, y + h], color=mix(c, f=0.0), lw=0.25, alpha=0.6, zorder=z + 0.1)
    if label:
        ax.text(x + w / 2, y + h / 2, label, ha="center", va="center", fontsize=fs, zorder=z + 0.2, color=C["ink"])


def arrow(ax, p, q, c=None, lw=0.8, rad=0.0, z=6, ms=6, ls="-", alpha=1.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=ms, lw=lw, color=c or C["ink"],
                                 connectionstyle=f"arc3,rad={rad}", zorder=z, shrinkA=0, shrinkB=0,
                                 linestyle=ls, alpha=alpha))


def elbow(ax, pts, c=None, lw=0.8, z=6, ms=6, alpha=1.0):
    """Polyline with an arrow head on the last segment."""
    pts = np.asarray(pts, float)
    ax.plot(pts[:-1, 0], pts[:-1, 1], color=c or C["ink"], lw=lw, zorder=z, solid_capstyle="round", alpha=alpha)
    ax.plot(pts[-2:, 0], pts[-2:, 1], color=c or C["ink"], lw=lw, zorder=z, alpha=alpha)
    arrow(ax, pts[-2], pts[-1], c=c, lw=lw, z=z, ms=ms, alpha=alpha)


def glow(ax, xs, ys, c, lw=1.2, z=5, ls="-", alpha=1.0):
    for k, a in ((5.0, 0.06), (3.2, 0.10), (2.0, 0.16)):
        ax.plot(xs, ys, color=c, lw=lw * k, alpha=a * alpha, zorder=z - 0.2, solid_capstyle="round")
    ax.plot(xs, ys, color=c, lw=lw, zorder=z, ls=ls, alpha=alpha, solid_capstyle="round")


def plus(ax, x, y, r=1.1, z=7):
    ax.add_patch(Circle((x, y), r, fc="white", ec=C["ink"], lw=0.6, zorder=z))
    ax.plot([x - r * 0.6, x + r * 0.6], [y, y], color=C["ink"], lw=0.6, zorder=z + 0.1)
    ax.plot([x, x], [y - r * 0.6, y + r * 0.6], color=C["ink"], lw=0.6, zorder=z + 0.1)


def car(ax, x, y, yaw_deg, c, L=4.2, W=2.0, z=8):
    """Top-down car: body with gradient-ish shading, windscreen and a light outline."""
    tr = Affine2D().rotate_deg(yaw_deg).translate(x, y) + ax.transData
    body = FancyBboxPatch((-L / 2, -W / 2), L, W, boxstyle="round,pad=0,rounding_size=0.6", fc=c,
                          ec=mix(c, f=0.0), lw=0.4, zorder=z, transform=tr)
    hl = FancyBboxPatch((-L / 2 + 0.3, 0.05), L - 0.6, W / 2 - 0.25, boxstyle="round,pad=0,rounding_size=0.4",
                        fc="white", ec="none", alpha=0.22, zorder=z + 0.1, transform=tr)
    ws = FancyBboxPatch((L * 0.08, -W / 2 + 0.3), L * 0.2, W - 0.6, boxstyle="round,pad=0,rounding_size=0.25",
                        fc=mix("#0f172a", f=0.35), ec="none", alpha=0.85, zorder=z + 0.2, transform=tr)
    rw = FancyBboxPatch((-L * 0.38, -W / 2 + 0.35), L * 0.13, W - 0.7, boxstyle="round,pad=0,rounding_size=0.2",
                        fc=mix("#0f172a", f=0.45), ec="none", alpha=0.7, zorder=z + 0.2, transform=tr)
    sh = FancyBboxPatch((-L / 2 + 0.25, -W / 2 - 0.3), L, W, boxstyle="round,pad=0,rounding_size=0.6", fc="black",
                        ec="none", alpha=0.15, zorder=z - 0.1, transform=tr)
    for p in (sh, body, hl, ws, rw):
        ax.add_patch(p)


def trail(ax, pts, c, z=6, ms=1.0):
    """History with fading opacity (older = lighter)."""
    pts = np.asarray(pts)
    n = len(pts)
    for i in range(n - 1):
        a = 0.15 + 0.85 * (i + 1) / n
        ax.plot(pts[i:i + 2, 0], pts[i:i + 2, 1], color=c, lw=1.1, alpha=a, zorder=z, solid_capstyle="round")
    ax.scatter(pts[:, 0], pts[:, 1], s=ms, color=c, alpha=np.linspace(0.15, 1, n), zorder=z + 0.1, lw=0)


def frame_axes(ax, x, y, yaw_deg, s=3.0, c=None, z=9, labels=("x", "y"), fs=5.5):
    c = c or C["ink"]
    th = np.radians(yaw_deg)
    ex, ey = np.array([np.cos(th), np.sin(th)]), np.array([-np.sin(th), np.cos(th)])
    for e, lab in ((ex, labels[0]), (ey, labels[1])):
        arrow(ax, (x, y), (x + s * e[0], y + s * e[1]), c=c, lw=0.7, z=z, ms=4.5)
        if lab:
            ax.text(x + (s + 0.9) * e[0], y + (s + 0.9) * e[1], f"${lab}$", ha="center", va="center",
                    fontsize=fs, color=c, zorder=z)


def ellipse(ax, x, y, w, h, ang, c, z=5, a=0.25):
    ax.add_patch(Ellipse((x, y), w, h, angle=ang, fc=c, ec=mix(c, f=0.0), lw=0.3, alpha=a, zorder=z))


def bezier(p0, p1, p2, n=40):
    t = np.linspace(0, 1, n)[:, None]
    p0, p1, p2 = map(np.asarray, (p0, p1, p2))
    return (1 - t) ** 2 * p0 + 2 * (1 - t) * t * p1 + t ** 2 * p2
