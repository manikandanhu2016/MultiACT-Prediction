"""MultiACT relative-pose fusion layer diagram. Usage: python tools/figures/fusion_diagram.py out.png"""
import sys, os
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "diagram_style.py")).read())


def column(x, w, key, title, sub, y0=24.0, y1=98.5):
    hc, tint = SEC[key]
    rbox(x, y0, w, y1 - y0, tint, hc, lw=1.0, r=1.6, z=0.5, shadow=False)
    ax.add_patch(FancyBboxPatch((x, y1 - 8.2), w, 8.2, boxstyle="round,pad=0,rounding_size=1.6", fc=hc, ec=hc, lw=1.0, zorder=0.6))
    ax.add_patch(Rectangle((x, y1 - 8.2), w, 2.0, fc=hc, ec="none", zorder=0.61))
    ax.text(x + w / 2, y1 - 2.9, title, ha="center", va="center", fontsize=FSH, color="white", fontweight="bold", zorder=5)
    ax.text(x + w / 2, y1 - 6.1, sub, ha="center", va="center", fontsize=FSS, color="white", zorder=5)


def rot(v, a):
    c, s_ = np.cos(a), np.sin(a)
    return np.array([c * v[0] - s_ * v[1], s_ * v[0] + c * v[1]])


EDGE = "#D2691E"
column(1.5, 57.0, "in", "(a) NEIGHBOURHOOD AND RELATIVE POSE", "every token is a query; pose of j in the frame of i")
column(60.5, 31.5, "fus", "(b) EDGE ENCODING", "computed once per edge")
column(94.0, 87.5, "dec", "(c) FUSION LAYER  ℓ = 1 … 4", "message construction, attention update, edge update")

# ---------------- (a) geometry ----------------
card(3.0, 39.0, 54.0, 50.0, SEC["in"][0])
ci = np.array([24.0, 59.0]); ti = 0.30
ax.add_patch(Circle(ci, 17.5, fc="none", ec=GREY, lw=0.6, ls=(0, (2, 1.5)), zorder=3))
ax.text(40.5, 43.0, "dashed circle: $N(i)$", fontsize=FSS, color=GREY, ha="left", style="italic", zorder=5)
# lanes (purple) in background
for (x0_, y0_, a_, n_) in ((5.0, 47.0, 0.30, 7), (8.0, 76.0, 0.18, 6), (41.0, 85.0, -0.25, 5)):
    pts = np.array([[x0_ + 3.2 * k * np.cos(a_), y0_ + 3.2 * k * np.sin(a_) + 0.25 * k * k * 0.2] for k in range(n_)])
    polyline(pts[:, 0], pts[:, 1], TOK["lane"], ms=0.8, lw=0.8, z=3)
# lane neighbour l with its pose arrow
lp = np.array([12.8, 49.6]); la = 0.38
ax.add_patch(FancyArrowPatch(lp, lp + rot([3.6, 0], la), arrowstyle="-|>", mutation_scale=4, color=TOK["lane"], lw=0.9, zorder=6, shrinkA=0, shrinkB=0))
ax.text(lp[0] + 0.6, lp[1] - 2.2, "lane $l$", fontsize=FSS, color=TOK["lane"], ha="center", zorder=6)
ax.plot([ci[0], lp[0]], [ci[1], lp[1]], color=GREY, lw=0.4, ls=(0, (1, 1)), zorder=4)
# other agent neighbours
for (dx_, dy_, a_) in ((-10.0, 9.0, 0.1), (5.0, -12.5, 0.6), (-13.5, -2.0, 0.25)):
    car(ci[0] + dx_, ci[1] + dy_, a_, "#3E9B47", L=3.0, Wd=1.45)
    ax.plot([ci[0], ci[0] + dx_], [ci[1], ci[1] + dy_], color=GREY, lw=0.4, ls=(0, (1, 1)), zorder=4)
# query token i with frame
car(ci[0], ci[1], ti, "#1E6FD9", L=4.0, Wd=1.9, z=8)
ax.text(ci[0] - 1.0, ci[1] - 3.0, "token $i$", fontsize=FSS, ha="center", color="#0B3D91", zorder=9)
xa = rot([1, 0], ti); ya = rot([0, 1], ti)
ax.plot(*np.c_[ci - 2 * xa, ci + 30 * xa], color="#0B3D91", lw=0.5, ls=(0, (3, 1.5)), zorder=4)
ax.add_patch(FancyArrowPatch(ci, ci + 6.5 * xa, arrowstyle="-|>", mutation_scale=5, color="#0B3D91", lw=0.9, zorder=9, shrinkA=0, shrinkB=0))
ax.add_patch(FancyArrowPatch(ci, ci + 6.5 * ya, arrowstyle="-|>", mutation_scale=5, color="#0B3D91", lw=0.9, zorder=9, shrinkA=0, shrinkB=0))
ax.text(*(ci + 7.6 * xa + [0, -1.4]), "$x_i$", fontsize=FS, color="#0B3D91", ha="center", zorder=9)
ax.text(*(ci + 7.4 * ya + [-1.0, 0]), "$y_i$", fontsize=FS, color="#0B3D91", ha="center", zorder=9)
# neighbour j with offsets
loc = np.array([16.0, 8.5]); cj = ci + rot(loc, ti); tj = ti + 0.65
foot = ci + rot([loc[0], 0], ti)
ax.plot(*np.c_[ci, cj], color=INK, lw=0.7, zorder=5)
ax.plot(*np.c_[foot, cj], color=EDGE, lw=0.8, ls=(0, (2, 1)), zorder=5)
off = -1.6 * ya
ax.add_patch(FancyArrowPatch(ci + off, foot + off, arrowstyle="<|-|>", mutation_scale=4, color=EDGE, lw=0.7, zorder=6, shrinkA=0, shrinkB=0))
mid = (ci + foot) / 2 + off - 1.6 * ya
ax.text(*mid, "$\\Delta x$", fontsize=FS, color=EDGE, ha="center", va="center", zorder=6)
ax.text(*((foot + cj) / 2 - 2.2 * xa), "$\\Delta y$", fontsize=FS, color=EDGE, ha="center", va="center", zorder=6)
ax.text(*((ci + cj) / 2 + rot([-1.5, 2.2], ti)), "$\\|\\Delta\\mathbf{p}\\|$", fontsize=FS, color=INK, ha="center", va="center", zorder=6)
# square mark at foot
sq = 1.0
ax.plot(*np.c_[foot - sq * xa, foot - sq * xa + sq * ya, foot + sq * ya], color=EDGE, lw=0.5, zorder=6)
car(cj[0], cj[1], tj, "#3E9B47", L=4.0, Wd=1.9, z=8)
ax.text(cj[0] - 6.0, cj[1] + 1.2, "token $j$", fontsize=FSS, ha="center", color="#1B5E20", zorder=9)
# heading difference arc at j
ax.plot(*np.c_[cj, cj + 8.0 * xa], color=GREY, lw=0.5, ls=(0, (2, 1.2)), zorder=5)
ax.add_patch(FancyArrowPatch(cj, cj + 8.0 * rot([1, 0], tj), arrowstyle="-|>", mutation_scale=5, color="#1B5E20", lw=0.9, zorder=9, shrinkA=0, shrinkB=0))
from matplotlib.patches import Arc
ax.add_patch(Arc(cj, 11.0, 11.0, theta1=np.degrees(ti), theta2=np.degrees(tj), color=EDGE, lw=0.8, zorder=6))
ax.text(*(cj + 7.0 * rot([1, 0], (ti + tj) / 2) + [0.9, 0.0]), "$\\Delta\\theta$", fontsize=FS, color=EDGE, ha="left", va="center", zorder=6)

card(3.0, 26.0, 54.0, 11.0, SEC["in"][0])
txt = ["Query: every token $i$ (agent or lane) with pose $(\\mathbf{p}_i,\\theta_i)$",
       "Keys: its 16 nearest agents + 32 nearest lanes (48 edges)",
       "Invariant to global translation and rotation of the scene"]
for k_, t_ in enumerate(txt):
    ax.text(4.6, 34.0 - 3.3 * k_, "•  " + t_, fontsize=FSS, va="center", zorder=4)

# ---------------- (b) edge encoding ----------------
bx, bw = 62.0, 28.5
card(bx, 57.5, bw, 31.5, SEC["fus"][0], "Relative-pose vector", "$\\mathbf{r}_{ij}\\in\\mathbb{R}^5$")
labs = ["$\\Delta x\\,/\\,10$ m", "$\\Delta y\\,/\\,10$ m", "$\\|\\Delta\\mathbf{p}\\|\\,/\\,10$ m", "$\\cos\\Delta\\theta$", "$\\sin\\Delta\\theta$"]
for k_, t_ in enumerate(labs):
    yy = 78.5 - k_ * 4.1
    ax.add_patch(Rectangle((bx + 3.0, yy), 22.5, 3.6, fc="#FCEFE2" if k_ < 3 else "#FFF4D6", ec=EDGE if k_ < 3 else "#C9A227", lw=0.6, zorder=3))
    ax.text(bx + 14.25, yy + 1.8, t_, fontsize=FS, ha="center", va="center", zorder=4)
em = block(bx + 2.0, 40.5, bw - 4.0, 12.0, "Edge MLP\nLinear 5 → 64, LN, ReLU\nLinear 64 → 64", "mlp", fs=FSS)
arr([(bx + bw / 2, 57.5), rc(em, "t")])
card(bx, 26.0, bw, 11.5, SEC["fus"][0])
for k_ in range(8):
    ax.add_patch(Rectangle((bx + 3.0 + k_ * 2.0, 31.8), 1.6, 1.6, fc=EDGE, ec="white", lw=0.3, zorder=5))
ax.text(bx + 20.0, 32.6, "···", fontsize=FS, va="center", zorder=5)
ax.text(bx + bw / 2, 35.4, "edge feature $\\mathbf{e}_{ij}\\in\\mathbb{R}^{64}$", fontsize=FSS, ha="center", va="center", zorder=5)
ax.text(bx + bw / 2, 28.6, "$N\\times48$ edges, passed to layer 1", fontsize=FSS, ha="center", va="center", color=GREY, zorder=5)
arr([rc(em, "b"), (bx + bw / 2, 37.5)])

# ---------------- (c) fusion layer ----------------
rbox(95.2, 25.2, 85.1, 64.0, "none", SEC["dec"][0], lw=0.8, r=1.2, z=1.5, shadow=False, ls=(0, (3, 2)))
ax.text(179.6, 87.6, "×4", fontsize=FS + 0.6, ha="right", va="center", color=SEC["dec"][0], fontweight="bold", zorder=5)
# left: message construction
lx0, lw0 = 96.5, 40.0
card(lx0, 26.5, lw0, 58.5, SEC["dec"][0])
tag(lx0 + 1.2, 80.0, 27.0, "Message construction", SEC["dec"][0])
chips = [("$\\mathbf{e}_{ij}$\n48 × 64", EDGE), ("$\\mathbf{x}_j,\\ j\\in N(i)$\n48 × 128", TOK["agent"]), ("$\\mathbf{x}_i$ (query)\n128", TOK["fused"])]
cb = []
for k_, (t_, col) in enumerate(chips):
    xx = lx0 + 1.5 + k_ * 12.6
    b_ = rbox(xx, 70.0, 11.8, 8.0, "#FFFFFF", col, lw=0.9, r=0.8, z=2)
    ax.text(xx + 5.9, 74.0, t_, fontsize=FSS, ha="center", va="center", zorder=4, linespacing=1.1)
    cb.append(b_)
cc = block(lx0 + 1.5, 60.0, 37.0, 6.4, "concat $[\\,\\mathbf{e}_{ij}\\,;\\ \\mathbf{x}_j\\,;\\ \\mathbf{x}_i\\,]$   48 × 320", "data", fs=FSS)
for b_ in cb:
    arr([rc(b_, "b"), (b_[0] + b_[2] / 2, 66.4)])
mm = block(lx0 + 6.0, 49.5, 28.0, 7.4, "Message MLP\nLinear 320 → 128, LN, ReLU", "mlp", fs=FSS)
arr([rc(cc, "b"), rc(mm, "t")])
for k_ in range(6):
    ax.add_patch(Rectangle((lx0 + 8.0 + k_ * 2.4, 43.0), 1.9, 1.9, fc=SEC["dec"][0], ec="white", lw=0.3, zorder=5))
ax.text(lx0 + 23.0, 43.95, "···", fontsize=FS, va="center", zorder=5)
ax.text(lx0 + 20.0, 41.0, "messages $\\mathbf{m}_{ij}$ (48 × 128) = keys and values", fontsize=FSS, ha="center", va="center", zorder=5)
arr([rc(mm, "b"), (lx0 + 20.0, 45.0)])
# edge update branch
ax.text(lx0 + 15.8, 37.3, "Edge update (layers 1–3)", fontsize=FSS, fontweight="bold", color=EDGE, va="center", zorder=5)
eu = block(lx0 + 6.0, 29.0, 15.5, 6.2, "Linear 128 → 64\nLN, ReLU", "mlp", fs=FSS)
arr([(lx0 + 13.75, 39.6), rc(eu, "t")])
oplus(lx0 + 25.0, 32.1, r=1.2)
ln_e = block(lx0 + 28.4, 29.6, 5.0, 5.0, "LN", "pool", fs=FSS)
arr([rc(eu, "r"), (lx0 + 23.8, 32.1)]); arr([(lx0 + 26.2, 32.1), rc(ln_e, "l")])
arr([(cb[0][0] + 1.2, 70.0), (cb[0][0] + 1.2, 68.6), (lx0 + 0.6, 68.6), (lx0 + 0.6, 27.6), (lx0 + 25.0, 27.6), (lx0 + 25.0, 30.9)], color=EDGE)
arr([rc(ln_e, "r"), (lx0 + 39.0, 32.1)], color=EDGE)
ax.text(lx0 + 36.0, 28.4, "$\\mathbf{e}^{(\\ell+1)}_{ij}$", fontsize=FSS, color=EDGE, ha="center", va="center", zorder=6)

# right: attention update
rx0, rw0 = 139.0, 40.0
card(rx0, 26.5, rw0, 58.5, SEC["dec"][0])
tag(rx0 + 1.2, 80.0, 24.0, "Attention update", SEC["dec"][0])
ma = block(rx0 + 3.0, 62.0, 30.0, 11.5, "Multi-head attention (8 heads)\nQ = $\\mathbf{x}_i$,  K = V = $\\mathbf{m}_{ij}$\nkey-padding mask on missing nbrs", "att", fs=FSS)
# Q route from x_i chip
xi = cb[2]
arr([(xi[0] + xi[2], 76.5), (rx0 + 18.0, 76.5), rc(ma, "t")], color=TOK["fused"])
ax.text(rx0 + 19.0, 75.0, "Q", fontsize=FSS, color=TOK["fused"], fontweight="bold", zorder=6)
# K,V route from messages
arr([(lx0 + 34.0, 43.95), (137.8, 43.95), (137.8, 67.75), rc(ma, "l")], color=SEC["dec"][0])
ax.text(rx0 + 1.0, 69.0, "K, V", fontsize=FSS, color=SEC["dec"][0], fontweight="bold", zorder=6)
o1 = (rx0 + 18.0, 57.8); oplus(*o1, r=1.2)
arr([rc(ma, "b"), (o1[0], o1[1] + 1.2)])
ln1 = block(rx0 + 13.0, 50.6, 10.0, 4.6, "LayerNorm", "pool", fs=FSS)
arr([(o1[0], o1[1] - 1.2), rc(ln1, "t")])
ff = block(rx0 + 4.0, 40.5, 28.0, 7.0, "FFN: Linear 128 → 256, ReLU\nLinear 256 → 128", "mlp", fs=FSS)
arr([rc(ln1, "b"), rc(ff, "t")])
o2 = (rx0 + 18.0, 36.8); oplus(*o2, r=1.2)
arr([rc(ff, "b"), (o2[0], o2[1] + 1.2)])
ln2 = block(rx0 + 13.0, 29.6, 10.0, 4.6, "LayerNorm", "pool", fs=FSS)
arr([(o2[0], o2[1] - 1.2), rc(ln2, "t")])
# residual skips (right side)
xs_ = rx0 + 36.5
arr([(rx0 + 18.0, 76.5), (xs_, 76.5), (xs_, o1[1]), (o1[0] + 1.2, o1[1])], color=GREY, lw=0.65)
ax.text(xs_ - 0.6, 66.0, "residual", fontsize=FSS, color=GREY, rotation=90, ha="right", va="center", zorder=6)
arr([(rx0 + 18.0, 49.0), (xs_, 49.0), (xs_, o2[1]), (o2[0] + 1.2, o2[1])], color=GREY, lw=0.65)
ax.text(xs_ - 0.6, 43.0, "residual", fontsize=FSS, color=GREY, rotation=90, ha="right", va="center", zorder=6)
arr([rc(ln2, "l"), (rx0 + 2.5, 31.9)], color=TOK["fused"])
ax.text(rx0 + 7.2, 34.0, "$\\mathbf{x}^{(\\ell+1)}_i$", fontsize=FSS, color=TOK["fused"], ha="center", zorder=6)

# ---------------- bottom strip ----------------
yb, hb = 1.5, 20.5
def strip(x, w, title):
    rbox(x, yb, w, hb, "#FFFFFF", "#7A7F87", lw=0.7, r=1.2, z=1, shadow=False)
    ax.add_patch(Rectangle((x + 1.5, yb + hb - 4.3), w - 3.0, 0.25, fc="#7A7F87", ec="none", zorder=3))
    ax.text(x + 1.5, yb + hb - 2.3, title, fontsize=FSH, fontweight="bold", va="center", zorder=4)
strip(1.5, 57.0, "Notation")
notes = ["$N = A + L$: agent and lane tokens", "$N(i)$: 16 nearest agents + 32 nearest lanes of $i$",
         "$\\mathbf{x}_i\\in\\mathbb{R}^{128}$: token feature;  $\\mathbf{e}_{ij}\\in\\mathbb{R}^{64}$: edge feature",
         "offsets in units of 10 m; $\\Delta\\theta = \\theta_j-\\theta_i$"]
for k_, t_ in enumerate(notes):
    ax.text(3.0, yb + hb - 7.2 - k_ * 3.6, t_, fontsize=FS, va="center", zorder=4)
strip(60.5, 55.0, "Layer update")
rbox(62.5, yb + 2.5, 51.0, 11.6, "#FFF4D6", "#C9A227", lw=0.7, r=1.0, z=2, shadow=False)
ax.text(88.0, yb + 11.0, "$\\mathbf{m}_{ij}=\\mathrm{MLP}([\\mathbf{e}_{ij};\\mathbf{x}_j;\\mathbf{x}_i])$", fontsize=FS, ha="center", va="center", zorder=4)
ax.text(88.0, yb + 7.4, "$\\mathbf{x}_i\\leftarrow\\mathrm{LN}(\\mathbf{x}_i+\\mathrm{MHA}(\\mathbf{x}_i,\\mathbf{m}_{i\\cdot}))$,  then FFN", fontsize=FS, ha="center", va="center", zorder=4)
ax.text(88.0, yb + 4.0, "$\\mathbf{e}_{ij}\\leftarrow\\mathrm{LN}(\\mathbf{e}_{ij}+\\mathrm{MLP}(\\mathbf{m}_{ij}))$,  layers 1–3", fontsize=FS, ha="center", va="center", zorder=4)
strip(117.0, 64.5, "Legend")
cols = [118.5, 140.0, 161.0]
leg = [[("mlp", "MLP / linear"), ("att", "Attention block"), ("pool", "Normalisation")],
       [("data", "Data / tensor"), ("tok", "Features"), ("add", "Addition")],
       [("flow", "Data flow"), ("res", "Residual path"), ("rep", "Repeated (×4)")]]
for c, items in zip(cols, leg):
    for r_, (k, t) in enumerate(items):
        ly = yb + hb - 7.2 - r_ * 4.4
        if k in BLK:
            rbox(c, ly - 1.3, 4.6, 2.6, BLK[k][0], BLK[k][1], lw=0.6, r=0.5, z=3, shadow=False)
        elif k == "tok":
            for q, col in enumerate((TOK["fused"], SEC["dec"][0], EDGE)):
                ax.add_patch(Rectangle((c + q * 1.6, ly - 0.7), 1.3, 1.3, fc=col, ec="white", lw=0.3, zorder=4))
        elif k == "add":
            oplus(c + 2.3, ly, r=1.1)
        elif k == "flow":
            arr([(c, ly), (c + 4.6, ly)])
        elif k == "res":
            arr([(c, ly), (c + 4.6, ly)], color=GREY, lw=0.65)
        else:
            rbox(c, ly - 1.3, 4.6, 2.6, "none", SEC["dec"][0], lw=0.6, r=0.4, z=3, shadow=False, ls=(0, (2, 1.2)))
        ax.text(c + 5.8, ly, t, fontsize=FS, va="center", zorder=4)

fig.savefig(sys.argv[1] if len(sys.argv) > 1 else "fusion_visio.png", dpi=600)
print("saved")
