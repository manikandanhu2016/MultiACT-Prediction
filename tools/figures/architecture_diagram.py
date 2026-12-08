"""MultiACT architecture diagram (183 mm wide). Usage: python tools/figures/architecture_diagram.py out.png"""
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
W, H = 183.0, 112.0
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


# =========================== COLUMNS ===========================
X = {"in": (1.5, 27.0), "enc": (30.0, 46.5), "fus": (78.0, 28.5), "dec": (108.0, 50.5), "out": (160.0, 21.5)}
column(*X["in"], "in", "INPUT", "instance-centric representation")
column(*X["enc"], "enc", "DUAL-STREAM ENCODER", "agent motion and lane context")
column(*X["fus"], "fus", "RELATIVE-POSE FUSION", "symmetric k-NN interaction", tfs=6.6)
column(*X["dec"], "dec", "TWO-STAGE DECODER", "scene-aware propose-then-refine")
column(*X["out"], "out", "OUTPUT", "multimodal prediction")

# ---------------- INPUT ----------------
x0, w0 = 3.0, 24.0
card(x0, 85.0, w0, 15.5, SEC["in"][0], "Agent histories", r"$A\times20\times5$")
for k, (col, dy) in enumerate((("#1E6FD9", 0.0), ("#3E9B47", -2.6), ("#E07B00", -5.2))):
    xs = np.linspace(x0 + 2.5, x0 + 18.5, 8); ys = 93.0 + dy + 0.5 * np.sin(np.linspace(0, 2.4, 8) + k)
    polyline(xs, ys, col)
    ax.text(x0 + 20.2, 93.0 + dy, "···", fontsize=FS, va="center", color=INK)
card(x0, 68.5, w0, 14.5, SEC["in"][0], "Agent roles", "(Argoverse labels)")
for i, (lab, col) in enumerate((("AGENT", "#D93025"), ("AV", "#9AA0A6"), ("OTHERS", "#1E6FD9"))):
    cx = x0 + 4.2 + i * 7.8
    car(cx, 74.4, 0.0, col)
    ax.text(cx, 70.6, lab, fontsize=FSS, ha="center", va="center", color=INK)
card(x0, 53.0, w0, 13.5, SEC["in"][0], "Lane polylines", r"$L\times9$ segments $\times\,11$")
xs = np.linspace(x0 + 2.5, x0 + 19.5, 10); polyline(xs, 56.2 + 1.4 * np.sin(np.linspace(0, 3.0, 10)), TOK["lane"])
ax.text(x0 + 20.8, 56.5, "···", fontsize=FS, va="center", color=INK)
card(x0, 26.0, w0, 25.0, SEC["in"][0], "Per-token frames", r"pose $(\mathbf{p}_i,\theta_i)$ of every token")
car(x0 + 6.0, 34.5, 0.35, "#1E6FD9"); axes_icon(x0 + 6.0, 34.5, 0.35, "#0B3D91", L=4.0)
xs = np.linspace(x0 + 13.5, x0 + 22.0, 6); ys = 32.5 + 0.10 * (xs - xs[0]) ** 2
polyline(xs, ys, TOK["lane"], ms=0.8); axes_icon(xs.mean(), ys.mean() + 0.3, 0.55, "#5A1F7A", L=3.6)
ax.text(x0 + 6.0, 28.3, "agent $i$", fontsize=FSS, ha="center", color=INK)
ax.text(x0 + 17.8, 28.3, "lane $j$", fontsize=FSS, ha="center", color=INK)

# ---------------- ENCODER ----------------
ex = 31.5
card(ex, 66.5, 43.5, 34.0, SEC["enc"][0])
ax.text(ex + 21.75, 98.2, "Stream 1: Temporal agent encoder", fontsize=FS, fontweight="bold", ha="center", va="center", color=SEC["enc"][0], zorder=4)
i0 = block(ex + 1.2, 80.0, 8.6, 10.0, "$[\\mathbf{p},\\Delta\\mathbf{p},v]$\n$20\\times5$", "data", fs=FSS)
l1 = block(ex + 11.8, 81.0, 8.0, 8.0, "Linear\n5→128", "mlp")
oplus(ex + 23.0, 85.0)
te = block(ex + 18.2, 90.2, 9.6, 5.6, "Time emb.\n$20\\times128$", "emb", fs=FSS)
tt = block(ex + 26.6, 79.0, 15.6, 10.0, "Temporal\nTransformer\n×2, 4 heads", "att")
re = block(ex + 26.6, 69.0, 15.6, 7.0, "last step\n+ role emb.", "emb", fs=FSS)
arr([rc(i0, "r"), rc(l1, "l")]); arr([rc(l1, "r"), (ex + 21.65, 85.0)]); arr([rc(te, "b"), (ex + 23.0, 86.35)])
arr([(ex + 24.35, 85.0), rc(tt, "l", 0.6)]); arr([rc(tt, "b"), rc(re, "t")])
tend = tokens(ex + 2.0, 70.5, TOK["agent"], n=4)
ax.text(ex + 11.5, 74.6, "agent tokens $\\mathbf{a}_i$  $(A\\times128)$", fontsize=FSS, ha="center", color=INK, zorder=5)
arr([rc(re, "l"), (tend + 0.8, 72.45)])

card(ex, 26.0, 43.5, 38.0, SEC["enc"][0])
ax.text(ex + 21.75, 61.7, "Stream 2: Lane polyline encoder", fontsize=FS, fontweight="bold", ha="center", va="center", color=SEC["enc"][0], zorder=4)
j0 = block(ex + 1.2, 45.0, 8.6, 10.0, "segment\nfeatures\n$9\\times11$", "data", fs=FSS)
m1 = block(ex + 11.8, 45.5, 9.4, 9.0, "Linear\n11→128\nLN, ReLU", "mlp", fs=FSS)
m2 = block(ex + 23.2, 45.5, 9.8, 9.0, "Point-\nAggregate\nblock ×2", "pool", fs=FSS)
m3 = block(ex + 35.0, 45.5, 7.2, 9.0, "max-\npool", "pool", fs=FSS)
for a_, b_ in ((j0, m1), (m1, m2), (m2, m3)):
    arr([rc(a_, "r"), rc(b_, "l")])
ax.text(ex + 17.0, 41.6, "concat [segment ; lane max]", fontsize=FSS, ha="center", color=GREY, zorder=5)
lend = tokens(ex + 2.0, 31.0, TOK["lane"], n=4)
ax.text(ex + 11.5, 35.1, "lane tokens $\\mathbf{l}_j$  $(L\\times128)$", fontsize=FSS, ha="center", color=INK, zorder=5)
arr([rc(m3, "b"), (ex + 38.6, 31.95), (lend + 0.8, 31.95)])
ax.text(ex + 33.0, 28.0, "+ token-type embedding", fontsize=FSS, ha="center", color=GREY, style="italic", zorder=5)

# ---------------- FUSION ----------------
fx, fw = 79.5, 25.5
card(fx, 78.5, fw, 22.0, SEC["fus"][0], "k-NN neighbourhood", r"$k_{\mathrm{agents}}=16,\ k_{\mathrm{lanes}}=32$")
cx, cy = fx + fw / 2, 86.0
ax.add_patch(Circle((cx, cy), 6.6, fc="none", ec=GREY, lw=0.6, ls=(0, (2, 1.5)), zorder=4))
polyline(np.linspace(cx - 9.5, cx - 2.5, 5), cy + 4.5 + np.linspace(0, 1.2, 5), TOK["lane"], ms=0.7, lw=0.8)
polyline(np.linspace(cx + 2.5, cx + 9.5, 5), cy - 5.0 + np.linspace(0, 1.5, 5), TOK["lane"], ms=0.7, lw=0.8)
car(cx, cy, 0.0, "#1E6FD9")
for (dx, dy, a) in ((-6.8, -2.6, 0.3), (6.0, 3.2, -0.2), (-3.0, -5.6, 0.0), (8.6, -1.4, 0.4)):
    car(cx + dx, cy + dy, a, "#3E9B47", L=2.9, Wd=1.4)
    ax.plot([cx, cx + dx], [cy, cy + dy], color=GREY, lw=0.4, ls=(0, (1, 1)), zorder=5)
rp = block(fx, 66.0, fw, 11.0, "Relative-pose encoding\n$\\mathbf{r}_{ij}=[\\Delta x,\\Delta y,\\|\\Delta\\mathbf{p}\\|,$\n$\\cos\\Delta\\theta,\\sin\\Delta\\theta]$ in the frame of $i$", "data", fs=FSS)
em = block(fx + 3.0, 59.0, fw - 6.0, 5.6, "Edge MLP  5 → 64", "mlp")
rbox(fx - 0.6, 40.0, fw + 1.2, 16.6, "none", SEC["fus"][0], lw=0.7, r=1.2, z=1.5, shadow=False, ls=(0, (3, 2)))
ax.text(fx + fw - 0.2, 55.3, "×4", fontsize=FS, ha="right", va="center", color=SEC["fus"][0], fontweight="bold", zorder=5)
ft = block(fx + 1.0, 41.5, fw - 2.0, 11.6, "Fusion layer\nmessage MLP$([\\mathbf{e}_{ij};\\mathbf{x}_j;\\mathbf{x}_i])$\nMHA (8 heads) + FFN\nedge update (layers 1–3)", "att", fs=FSS)
arr([rc(rp, "b"), rc(em, "t")]); arr([rc(em, "b"), (fx + fw / 2, 53.1)])
fe = tokens(fx + 3.0, 33.4, TOK["fused"], n=4)
ax.text(fx + fw / 2, 37.4, "fused agent tokens $\\mathbf{h}_i$", fontsize=FSS, ha="center", color=INK, zorder=5)
le = tokens(fx + 3.0, 27.0, TOK["lane"], n=4)
ax.text(fx + fw / 2, 31.0, "fused lane tokens $\\mathbf{l}_j$", fontsize=FSS, ha="center", color=INK, zorder=5)
arr([rc(ft, "b"), (fx + fw / 2, 39.0)])
# encoder tokens into fusion
arr([rc(re, "r"), (77.0, 72.5), (77.0, 49.5), (fx + 1.0, 49.5)], color=TOK["agent"])
arr([rc(m3, "r"), (76.0, 50.0), (76.0, 44.5), (fx + 1.0, 44.5)], color=TOK["lane"])

# ---------------- DECODER ----------------
dx0, dw = 109.5, 47.5
card(dx0, 66.0, dw, 34.5, SEC["dec"][0])
tag(dx0 + 1.2, 95.3, 33.0, "Stage 1: Scene-aware proposal", SEC["dec"][0])
mq = block(dx0 + 1.2, 70.0, 10.0, 21.5, "K mode\nqueries\n$\\mathbf{q}_k=$\nMLP$(\\mathbf{h}_i$\n$+\\,\\mathbf{m}_k)$\n$K=6$", "emb", fs=FSS)
rbox(dx0 + 13.0, 69.0, 21.5, 24.5, "none", SEC["dec"][0], lw=0.7, r=1.0, z=1.5, shadow=False, ls=(0, (3, 2)))
ax.text(dx0 + 33.8, 91.9, "×2", fontsize=FS, ha="right", va="center", color=SEC["dec"][0], fontweight="bold", zorder=5)
ca = block(dx0 + 14.2, 80.5, 9.6, 10.0, "Cross-\nattention\nmode ↔\n48 neighb.", "att", fs=FSS)
sa = block(dx0 + 24.2, 80.5, 9.6, 10.0, "Mode\nself-\nattention", "att", fs=FSS)
gp = block(dx0 + 14.2, 70.5, 9.6, 6.6, "Goal head\nlayer 1", "mlp", fs=FSS)
ge = block(dx0 + 24.2, 70.5, 9.6, 6.6, "Goal\nembedding", "emb", fs=FSS)
arr([rc(mq, "r", 0.72), rc(ca, "l")]); arr([rc(gp, "r"), rc(ge, "l")])
arr([(dx0 + 19.0, 80.5), (dx0 + 19.0, 77.1)])
oplus(dx0 + 29.0, 78.8, r=1.1)
arr([(dx0 + 29.0, 77.1), (dx0 + 29.0, 77.7)]); arr([(dx0 + 29.0, 79.9), (dx0 + 29.0, 80.5)])
pr = card(dx0 + 36.0, 68.5, 10.3, 25.0, SEC["dec"][0], None)
ax.text(dx0 + 41.15, 91.2, "Proposals", fontsize=FSS, ha="center", fontweight="bold", zorder=4)
ax.text(dx0 + 41.15, 88.0, "$\\tilde{\\mathbf{Y}}_k$", fontsize=FS, ha="center", zorder=4)
ax.text(dx0 + 41.15, 85.4, "$K{\\times}30{\\times}2$", fontsize=FSS, ha="center", zorder=4)
for k, col in enumerate(("#1E6FD9", "#3E9B47", "#E07B00")):
    xs = np.linspace(dx0 + 37.3, dx0 + 44.2, 5); polyline(xs, 81.6 - 3.2 * k + 0.5 * np.sin(np.linspace(0, 2, 5) + k), col, ms=0.7, lw=0.8)
ax.text(dx0 + 41.15, 71.2, "CV prior\n+ residual", fontsize=FSS, ha="center", va="center", color=GREY, zorder=4)
arr([rc(sa, "r"), (dx0 + 36.0, 85.5)])
arr([(fe + 2.6, 34.35), (107.0, 34.35), (107.0, 92.4), (dx0 + 19.0, 92.4), rc(ca, "t")], color=TOK["fused"])
arr([(107.0, 80.8), (dx0 + 1.2, 80.8)], color=TOK["fused"])

card(dx0, 26.0, dw, 37.5, SEC["s2"][0])
tag(dx0 + 9.0, 58.3, 37.3, "Stage 2: Lane-conditioned refinement", SEC["s2"][0])
yd = block(dx0 + 1.2, 44.5, 9.0, 8.5, "$\\tilde{\\mathbf{Y}}_k$\n(stop-grad)", "data", fs=FSS)
tj = block(dx0 + 1.2, 33.5, 9.0, 8.5, "Trajectory\nemb.\n60→128", "mlp", fs=FSS)
arr([rc(yd, "b"), rc(tj, "t")])
oplus(dx0 + 13.0, 37.75)
arr([rc(tj, "r"), (dx0 + 11.65, 37.75)])
arr([(dx0 + 15.0, 69.0), (dx0 + 15.0, 67.6), (108.8, 67.6), (108.8, 30.6), (dx0 + 13.0, 30.6), (dx0 + 13.0, 36.4)], color=SEC["dec"][0])
ax.text(dx0 + 1.6, 28.7, "mode features", fontsize=FSS, ha="left", va="center", color=SEC["dec"][0], zorder=5)
arr([(dx0 + 46.3, 68.5), (dx0 + 46.3, 66.0), (dx0 + 46.3, 64.6), (dx0 + 5.7, 64.6), (dx0 + 5.7, 53.0)], color=SEC["dec"][0])
rbox(dx0 + 16.0, 28.0, 30.3, 28.5, "none", SEC["s2"][0], lw=0.7, r=1.0, z=1.5, shadow=False, ls=(0, (3, 2)))
ax.text(dx0 + 31.15, 54.6, "Lane-conditioned decoder", fontsize=FSS, ha="center", fontweight="bold", color=SEC["s2"][0], zorder=5)
an = block(dx0 + 17.2, 43.5, 13.6, 8.8, "Anchors on $\\tilde{\\mathbf{Y}}_k$\n$t$ = 1, 2, 3 s", "data", fs=FSS)
nl = block(dx0 + 32.0, 43.5, 13.2, 8.8, "8 nearest\nlanes / anchor\n(24 keys)", "data", fs=FSS)
c2 = block(dx0 + 17.2, 30.0, 13.6, 9.6, "Cross-attention\nmode ↔ lanes", "att", fs=FSS)
s2 = block(dx0 + 32.0, 30.0, 13.2, 9.6, "Mode\nself-attention", "att", fs=FSS)
arr([rc(an, "r"), rc(nl, "l")]); arr([rc(nl, "b"), (dx0 + 38.6, 41.6), (dx0 + 24.0, 41.6), rc(c2, "t")])
arr([(dx0 + 14.35, 37.75), (dx0 + 17.2, 37.75)]); arr([rc(c2, "r"), rc(s2, "l")])
arr([(le + 2.6, 27.95), (107.6, 27.95), (107.6, 25.0), (157.8, 25.0), (157.8, 47.9), rc(nl, "r")], color=TOK["lane"])

# ---------------- OUTPUT ----------------
ox, ow = 161.5, 18.5
card(ox, 78.5, ow, 22.0, SEC["out"][0], "Trajectories", "$\\hat{\\mathbf{Y}}_k=\\tilde{\\mathbf{Y}}_k+2\\,\\mathrm{m}\\cdot\\Delta_k$")
for k, col in enumerate(("#1E6FD9", "#3E9B47", "#E07B00")):
    xs = np.linspace(ox + 2.0, ox + 15.0, 7); polyline(xs, 92.0 - 3.6 * k + 0.6 * np.sin(np.linspace(0, 2.2, 7) + 0.7 * k), col, ms=0.8)
ax.text(ox + ow / 2, 80.4, "$K\\times30\\times2$", fontsize=FSS, ha="center", zorder=4)
card(ox, 54.5, ow, 22.0, SEC["out"][0], "Probabilities", "$p_k=\\mathrm{softmax}(s_k)$")
for k, hgt in enumerate((7.5, 3.6, 10.2, 2.2, 4.6, 1.6)):
    ax.add_patch(Rectangle((ox + 2.4 + k * 2.4, 57.2), 1.7, hgt, fc="#8E3FB0", ec="none", zorder=5))
ax.plot([ox + 1.8, ox + 16.8], [57.2, 57.2], color=INK, lw=0.6, zorder=5)
card(ox, 26.0, ow, 26.5, SEC["out"][0], "Uncertainty", "$\\sigma^{\\parallel}_{k,t},\\ \\sigma^{\\perp}_{k,t}\\ \\ (K\\times30)$")
ax.add_patch(Ellipse((ox + ow / 2, 36.0), 13.0, 6.2, fc="#FFE08A", ec="#B07A00", lw=0.7, zorder=5))
arr([(ox + ow / 2, 36.0), (ox + ow / 2 + 6.5, 36.0)], color=INK, lw=0.6); arr([(ox + ow / 2, 36.0), (ox + ow / 2, 39.1)], color=INK, lw=0.6)
ax.text(ox + ow / 2 + 3.6, 36.4, "$\\sigma^{\\parallel}$", fontsize=FS, ha="center", va="bottom", zorder=6)
ax.text(ox + ow / 2 - 0.6, 40.0, "$\\sigma^{\\perp}$", fontsize=FS, ha="right", zorder=6)
ax.text(ox + ow / 2, 29.2, "along / across track", fontsize=FSS, ha="center", color=GREY, zorder=5)
for yy in (89.5, 65.5, 39.0):
    arr([(dx0 + 45.2, 34.8), (159.2, 34.8), (159.2, yy), (ox, yy)], color=SEC["out"][0]) if yy == 39.0 else arr([(159.2, 34.8), (159.2, yy), (ox, yy)], color=SEC["out"][0])

# =========================== BOTTOM STRIP ===========================
yb, hb = 1.5, 20.5
def strip(x, w, title):
    rbox(x, yb, w, hb, "#FFFFFF", "#7A7F87", lw=0.7, r=1.2, z=1, shadow=False)
    ax.add_patch(Rectangle((x + 1.5, yb + hb - 4.3), w - 3.0, 0.25, fc="#7A7F87", ec="none", zorder=3))
    ax.text(x + 1.5, yb + hb - 2.3, title, fontsize=FSH, fontweight="bold", va="center", zorder=4)
strip(1.5, 52.0, "Notation")
notes = ["$A$: agents in scene (≤ 32)", "$L$: lane polylines (≤ 160)", "$K$: modes (6)",
         "$d$: token dim. (128)", "$d_e$: edge dim. (64)", "$T_{obs}/T_{pred}$: 20 / 30 steps"]
for i, t in enumerate(notes):
    ax.text(3.0 + (i // 3) * 25.0, yb + hb - 7.2 - (i % 3) * 4.4, t, fontsize=FS, va="center", zorder=4)
strip(55.0, 60.0, "Training objective")
rbox(57.0, yb + 2.5, 56.0, 11.6, "#FFF4D6", "#C9A227", lw=0.7, r=1.0, z=2, shadow=False)
ax.text(85.0, yb + 10.9, "$L=\\lambda_{prop}(L^{prop}_{reg}+L^{prop}_{end})+\\lambda_{goal}L_{goal}+\\lambda_{reg}L_{reg}$",
        fontsize=FS, ha="center", va="center", zorder=4)
ax.text(85.0, yb + 7.2, "$+\\,\\lambda_{end}L_{end}+\\lambda_{cls}L_{cls}+\\lambda_{nll}L_{nll}$", fontsize=FS, ha="center", va="center", zorder=4)
ax.text(85.0, yb + 4.2, "winner-takes-all on best mode;  all λ = 1,  λ$_{nll}$ = 0.1", fontsize=FSS, ha="center", va="center", color=GREY, zorder=4)
strip(116.5, 65.0, "Legend")
cols = [116.5 + 1.5, 116.5 + 23.0, 116.5 + 44.0]
leg = [[("mlp", "MLP / linear"), ("att", "Attention block"), ("pool", "Pooling")],
       [("emb", "Embedding"), ("data", "Data / tensor"), ("tok", "Tokens")],
       [("add", "Addition"), ("flow", "Data flow"), ("rep", "Repeated (×N)")]]
for c, items in zip(cols, leg):
    for r_, (k, t) in enumerate(items):
        ly = yb + hb - 7.2 - r_ * 4.4
        if k in BLK:
            rbox(c, ly - 1.3, 4.6, 2.6, BLK[k][0], BLK[k][1], lw=0.6, r=0.5, z=3, shadow=False)
        elif k == "tok":
            for q, col in enumerate((TOK["agent"], TOK["lane"], TOK["fused"])):
                ax.add_patch(Rectangle((c + q * 1.6, ly - 0.7), 1.3, 1.3, fc=col, ec="white", lw=0.3, zorder=4))
        elif k == "add":
            oplus(c + 2.3, ly, r=1.1)
        elif k == "flow":
            arr([(c, ly), (c + 4.6, ly)])
        else:
            rbox(c, ly - 1.3, 4.6, 2.6, "none", GREY, lw=0.6, r=0.4, z=3, shadow=False, ls=(0, (2, 1.2)))
        ax.text(c + 5.8, ly, t, fontsize=FS, va="center", zorder=4)

fig.savefig(sys.argv[1] if len(sys.argv) > 1 else "arch_visio.png", dpi=600)
print("saved")
