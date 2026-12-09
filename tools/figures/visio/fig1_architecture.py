from vsdxgen import Drawing
from mk import M, P

W, H = 13.6, 8.45
d = Drawing(W, H)
FS = 9.5     # body text size (pt, at Visio page scale)
TS = 10.5    # box title size

KIND = {"mlp": (P["mlp"], P["mlp_l"]), "att": (P["att"], P["att_l"]), "emb": (P["emb"], P["emb_l"]),
        "pool": (P["pool"], P["pool_l"]), "data": (P["data"], P["data_l"]), "norm": (P["norm"], P["norm_l"])}

def box(x, y, w, h, kind, text, size=FS, **kw):
    f, l = KIND[kind]
    return d.rect(x, y, w, h, fill=f, line=l, lw=1.0, rnd=0.05, text=M(text) if isinstance(text, str) else text, size=size, **kw)

def card(x, y, w, h, title, sub=None, line="#7F7F7F"):
    d.rect(x, y, w, h, fill="#FFFFFF", line=line, lw=1.0, rnd=0.06)
    d.text(x, y + 0.04, w, 0.24, M(title), size=TS, bold=True)
    if sub:
        d.text(x, y + 0.27, w, 0.22, M(sub), size=FS, italic=False)

def head(x, y, w, title, sub, color):
    d.rect(x + 0.04, y + 0.04, w - 0.08, 0.5, fill=color, line=None, rnd=0.05)
    d.text(x + 0.04, y + 0.06, w - 0.08, 0.26, title, size=12 if len(title) < 18 else 10.5, bold=True, color="#FFFFFF")
    d.text(x + 0.04, y + 0.30, w - 0.08, 0.22, sub, size=9, color="#FFFFFF")

def col(x, w, title, sub, k):
    d.rect(x, 0.1, w, 6.2, fill=P[k + "_b"], line=P[k + "_l"], lw=1.25, dash=True, rnd=0.08)
    head(x, 0.1, w, title, sub, P[k + "_h"])

def plus(cx, cy, r=0.09):
    d.ellipse(cx, cy, r, r, fill="#FFFFFF", line="#000000", lw=0.9)
    d.arrow(cx - r * 0.65, cy, cx + r * 0.65, cy, arrow=False, lw=0.9)
    d.arrow(cx, cy - r * 0.65, cx, cy + r * 0.65, arrow=False, lw=0.9)

def A(*pts, color="#000000", lw=1.0, dash=False):
    d.poly(list(pts), line=color, lw=lw, dash=dash, arrow=True, arrow_size=0)

def track(x, y, w, color, dy=0.0, n=8):
    pts = [(x + w * i / (n - 1), y + dy * (i / (n - 1)) ** 2) for i in range(n)]
    d.poly(pts, line=color, lw=1.5, arrow=False)
    for (px, py) in pts:
        d.ellipse(px, py, 0.022, 0.022, fill=color, line=None)

def car(cx, cy, color, w=0.26, h=0.13):
    d.car(cx - w / 2, cy - h / 2, color, w, h)

# ------------------------------------------------------------------ columns
col(0.1, 2.0, "INPUT", "instance-centric representation", "in")
col(2.2, 3.45, "DUAL-STREAM ENCODER", "agent motion and lane context", "en")
col(5.75, 2.1, "RELATIVE-POSE FUSION", "symmetric k-NN interaction", "fu")
col(7.95, 3.6, "DUAL-STAGE DECODER", "scene-aware propose-then-refine", "de")
col(11.65, 1.85, "OUTPUT", "multimodal prediction", "ou")

# ------------------------------------------------------------------ INPUT
card(0.22, 0.75, 1.76, 1.15, "Agent histories", "{i:A} × 20 × 5")
for i, c in enumerate([P["agent"], P["green"], P["orange"]]):
    track(0.35, 1.32 + i * 0.17, 1.2, c, dy=0.03 * (1 - i))
    d.text(1.6, 1.24 + i * 0.17, 0.25, 0.16, "…", size=9)
card(0.22, 2.0, 1.76, 1.15, "Agent roles", "(Argoverse labels)")
for i, (c, lab) in enumerate([(P["red"], "AGENT"), ("#A6A6A6", "AV"), (P["agent"], "OTHERS")]):
    car(0.55 + i * 0.55, 2.72, c)
    d.text(0.28 + i * 0.55, 2.86, 0.55, 0.2, lab, size=8.5)
card(0.22, 3.25, 1.76, 1.15, "Lane polylines", "{i:L} × 9 segments × 11")
track(0.35, 3.95, 1.2, P["lane"], dy=-0.12, n=10)
d.text(1.6, 3.78, 0.25, 0.16, "…", size=9)
card(0.22, 4.5, 1.76, 1.68, "Per-token frames", "pose ({b:p}{i_:i}, {i:θ}{i_:i}) of every token")
car(0.62, 5.5, P["agent"])
A((0.62, 5.5), (0.95, 5.38), color=P["agent"], lw=1.1); d.text(0.92, 5.24, 0.18, 0.16, M("{i:x}"), size=9, color=P["agent"])
A((0.62, 5.5), (0.52, 5.2), color=P["agent"], lw=1.1); d.text(0.40, 5.06, 0.18, 0.16, M("{i:y}"), size=9, color=P["agent"])
d.poly([(1.18, 5.78), (1.40, 5.62), (1.58, 5.40), (1.70, 5.18)], line=P["lane"], lw=1.6, arrow=False)
A((1.40, 5.62), (1.62, 5.52), color=P["lane"], lw=1.1); d.text(1.6, 5.40, 0.18, 0.16, M("{i:x}"), size=9, color=P["lane"])
A((1.40, 5.62), (1.33, 5.34), color=P["lane"], lw=1.1); d.text(1.22, 5.20, 0.18, 0.16, M("{i:y}"), size=9, color=P["lane"])
d.text(0.30, 5.88, 0.7, 0.2, M("agent {i:i}"), size=9)
d.text(1.15, 5.88, 0.7, 0.2, M("lane {i:j}"), size=9)

# ------------------------------------------------------------------ ENCODER
for (y, h, t) in [(0.75, 2.55, "Stream 1: Temporal agent encoder"), (3.4, 2.8, "Stream 2: Lane polyline encoder")]:
    d.rect(2.32, y, 3.21, h, fill="#FFFFFF", line=P["en_l"], lw=1.0, rnd=0.06)
    d.text(2.32, y + 0.05, 3.21, 0.25, t, size=TS, bold=True, color="#00753A")
box(2.42, 1.55, 0.62, 0.62, "data", "[{b:p}, Δ{b:p}, {i:ν}]\n20 × 5", size=8.5)
box(3.13, 1.55, 0.58, 0.62, "mlp", "Linear\n5 → 128")
plus(3.86, 1.86)
box(3.41, 1.08, 0.9, 0.34, "emb", "Time emb. 20 × 128", size=8.5)
box(4.06, 1.51, 1.0, 0.7, "att", "Temporal\nTransformer\n×2, 4 heads")
box(4.06, 2.45, 1.0, 0.5, "emb", "last step\n+ role emb.")
A((3.04, 1.86), (3.13, 1.86)); A((3.71, 1.86), (3.77, 1.86)); A((3.86, 1.42), (3.86, 1.77)); A((3.95, 1.86), (4.06, 1.86))
A((4.56, 2.21), (4.56, 2.45))
d.text(2.42, 2.38, 1.6, 0.2, M("agent tokens {b:a}{i_:i}  ({i:A} × 128)"), size=8.5, align="left")
d.tokens(2.45, 2.65, 7, P["green"], s=0.11, gap=0.045, dots_after=5)
A((4.06, 2.70), (3.6, 2.70))

box(2.42, 4.05, 0.62, 0.62, "data", "segment\nfeatures\n9 × 11", size=8.5)
box(3.13, 4.05, 0.62, 0.62, "mlp", "Linear\n11 → 128\nLN, ReLU", size=8.5)
box(3.84, 4.05, 0.78, 0.62, "norm", "Point-\nAggregate\nblock ×2", size=8.5)
box(4.71, 4.05, 0.6, 0.62, "pool", "max-\npool")
A((3.04, 4.36), (3.13, 4.36)); A((3.75, 4.36), (3.84, 4.36)); A((4.62, 4.36), (4.71, 4.36))
d.text(2.42, 4.75, 2.8, 0.2, "concat [segment ; lane max] inside each block", size=8.5, italic=True, color="#595959")
d.text(2.42, 5.12, 1.8, 0.2, M("lane tokens {b:l}{i_:j}  ({i:L} × 128)"), size=8.5, align="left")
d.tokens(2.45, 5.45, 7, P["lane"], s=0.11, gap=0.045, dots_after=5)
A((5.01, 4.67), (5.01, 5.50), (3.62, 5.50))
d.text(3.4, 5.85, 2.05, 0.2, "+ token-type embedding", size=8.5, italic=True, color="#595959", align="right")

# ------------------------------------------------------------------ FUSION
card(5.85, 0.75, 1.9, 1.62, "k-NN neighbourhood", "{i:k}{_:agents} = 16,  {i:k}{_:lanes} = 32")
d.ellipse(6.8, 1.75, 0.5, 0.42, fill=None, line="#595959", lw=0.8, dash=True)
d.poly([(5.97, 1.66), (6.33, 1.52)], line=P["lane"], lw=1.6, arrow=False)
d.poly([(7.15, 2.22), (7.62, 2.06)], line=P["lane"], lw=1.6, arrow=False)
for (x, y) in [(6.45, 1.98), (7.2, 1.70), (6.95, 2.05), (7.05, 1.45)]:
    d.poly([(6.8, 1.75), (x, y)], line="#595959", lw=0.6, arrow=False, dot=True)
    car(x, y, P["green"], 0.2, 0.1)
car(6.8, 1.75, P["agent"], 0.24, 0.12)
box(5.85, 2.47, 1.9, 0.78, "data", "Relative-pose encoding\n{b:r}{i_:ij} = [Δ{i:x}, Δ{i:y}, ‖Δ{b:p}‖, cos Δ{i:θ}, sin Δ{i:θ}]\nin the frame of {i:i}", size=8.5)
box(6.15, 3.38, 1.3, 0.38, "mlp", "Edge MLP  5 → 64")
A((6.8, 3.25), (6.8, 3.38))
d.rect(5.85, 3.88, 1.9, 1.17, fill=None, line=P["fu_l"], lw=1.0, dash=True, rnd=0.05)
d.text(7.35, 3.89, 0.38, 0.18, "×4", size=9.5, bold=True, color=P["fu_l"])
box(5.95, 4.05, 1.7, 0.92, "att", "Fusion layer\nmessage MLP([{b:e}{i_:ij}; {b:x}{i_:j}; {b:x}{i_:i}])\nMHA (8 heads) + FFN\nedge update (layers 1–3)", size=8.5)
A((6.8, 3.76), (6.8, 4.05))
A((5.06, 2.70), (5.62, 2.70), (5.62, 4.35), (5.95, 4.35), color=P["green"])
A((5.01, 5.50), (5.62, 5.50), (5.62, 4.65), (5.95, 4.65), color=P["lane"])
d.ellipse(5.01, 5.50, 0.03, 0.03, fill="#000000", line=None)
d.text(5.85, 5.10, 1.9, 0.2, M("fused agent tokens {b:h}{i_:i}"), size=8.5)
d.tokens(6.1, 5.33, 7, P["agent"], s=0.11, gap=0.045, dots_after=5)
d.text(5.85, 5.55, 1.9, 0.2, M("fused lane tokens {b:l}′{i_:j}"), size=8.5)
d.tokens(6.1, 5.80, 7, P["lane"], s=0.11, gap=0.045, dots_after=5)
A((6.8, 4.97), (6.8, 5.10))

# ------------------------------------------------------------------ DECODER
d.rect(8.05, 0.75, 3.4, 2.5, fill="#FFFFFF", line=P["de_l"], lw=1.0, rnd=0.06)
d.rect(8.15, 0.82, 2.2, 0.3, fill=P["de_h"], line=None, rnd=0.04, text="Stage 1: Scene-aware proposal", size=TS, bold=True, color="#FFFFFF")
box(8.15, 1.25, 0.78, 1.45, "emb", "{i:K} mode\nqueries\n{b:q}{i_:k} =\nMLP({b:h}{i_:i} + {b:c}{i_:k})\n{i:K} = 6", size=8.5)
d.rect(9.03, 1.18, 1.45, 1.6, fill=None, line=P["de_l"], lw=1.0, dash=True, rnd=0.04)
d.text(10.1, 1.19, 0.36, 0.18, "×2", size=9.5, bold=True, color=P["de_l"])
box(9.1, 1.36, 0.66, 0.58, "att", "Cross-attn.\nmode ↔\n48 neighb.", size=8.5)
box(9.82, 1.36, 0.6, 0.58, "att", "Mode\nself-\nattention", size=8.5)
box(9.1, 2.2, 0.66, 0.5, "mlp", "Goal head\n(layer 1)", size=8.5)
box(9.82, 2.2, 0.6, 0.5, "emb", "Goal\nembedding", size=8.5)
plus(10.12, 2.07, 0.065)
A((8.93, 1.65), (9.1, 1.65)); A((9.76, 1.65), (9.82, 1.65)); A((9.43, 1.94), (9.43, 2.2)); A((9.76, 2.45), (9.82, 2.45)); A((10.12, 2.2), (10.12, 2.14)); A((10.12, 2.005), (10.12, 1.94))
box(10.56, 1.18, 0.82, 1.6, "data", "")
d.text(10.56, 1.22, 0.82, 0.62, M("Proposals\nỸ{i_:k}\n{i:K} × 30 × 2"), size=8.5)
for i, c in enumerate([P["agent"], P["green"], P["orange"]]):
    d.poly([(10.66, 1.94 + i * 0.12), (11.28, 1.91 + i * 0.12 - 0.03 * i)], line=c, lw=1.4, arrow=False)
d.text(10.56, 2.32, 0.82, 0.42, "CV prior\n+ residual", size=8.5)
A((10.48, 1.65), (10.56, 1.65))
A((7.14, 5.385), (7.85, 5.385), (7.85, 1.97), (8.15, 1.97), color=P["agent"])

d.rect(8.05, 3.35, 3.4, 2.85, fill="#FFFFFF", line=P["orange"], lw=1.0, rnd=0.06)
d.rect(9.15, 3.42, 2.22, 0.3, fill=P["orange"], line=None, rnd=0.04, text="Stage 2: Map-aware refinement", size=TS, bold=True, color="#FFFFFF")
box(8.15, 3.95, 0.75, 0.55, "data", "Ỹ{i_:k}\n(stop-grad)", size=8.5)
box(8.15, 4.72, 0.75, 0.6, "mlp", "Trajectory\nemb.\n60 → 128", size=8.5)
plus(9.04, 5.02)
A((8.52, 4.5), (8.52, 4.72)); A((8.9, 5.02), (8.95, 5.02))
d.rect(9.2, 3.85, 2.18, 2.0, fill=None, line=P["orange"], lw=1.0, dash=True, rnd=0.04)
d.text(9.2, 3.86, 2.18, 0.2, "Lane-conditioned decoder", size=9, bold=True, color=P["orange"])
box(9.28, 4.12, 0.95, 0.6, "data", "Anchors on Ỹ{i_:k}\n{i:t} = 1, 2, 3 s", size=8.5)
box(10.33, 4.12, 0.97, 0.6, "data", "8 nearest lanes\nper anchor\n(24 keys)", size=8.5)
box(9.28, 4.98, 0.95, 0.62, "att", "Cross-attention\nmode ↔ lanes", size=8.5)
box(10.33, 4.98, 0.97, 0.62, "att", "Mode\nself-attention", size=8.5)
A((10.23, 4.42), (10.33, 4.42)); A((10.81, 4.72), (10.81, 4.85), (9.75, 4.85), (9.75, 4.98)); A((9.13, 5.02), (9.28, 5.25))
A((10.23, 5.29), (10.33, 5.29))
A((9.75, 2.78), (9.75, 3.05), (9.04, 3.05), (9.04, 4.93), color=P["de_l"])
d.text(8.55, 3.06, 0.5, 0.2, M("{b:q}{i_:k}"), size=9, color=P["de_l"], align="right")
A((10.97, 2.78), (10.97, 3.79), (8.52, 3.79), (8.52, 3.95), color=P["de_l"])
A((7.14, 5.855), (7.92, 5.855), (7.92, 6.05), (11.40, 6.05), (11.40, 4.42), (11.30, 4.42), color=P["lane"])

# ------------------------------------------------------------------ OUTPUT
card(11.75, 0.75, 1.65, 1.62, "Trajectories", "Ŷ{i_:k} = Ỹ{i_:k} + 2 m · Δ{i_:k}")
for i, c in enumerate([P["agent"], P["green"], P["orange"]]):
    track(11.9, 1.45 + i * 0.2, 1.35, c, dy=0.04 * (i - 1))
d.text(11.75, 2.08, 1.65, 0.2, M("{i:K} × 30 × 2"), size=9)
card(11.75, 2.47, 1.65, 1.75, "Probabilities", "{i:p}{i_:k} = softmax({i:s}{i_:k})")
for i, hgt in enumerate([0.55, 0.28, 0.78, 0.16, 0.36, 0.1]):
    d.rect(11.95 + i * 0.21, 3.98 - hgt, 0.15, hgt, fill="#8E5CC2", line=None)
d.arrow(11.9, 3.98, 13.25, 3.98, arrow=False, lw=0.9)
card(11.75, 4.32, 1.65, 1.86, "Uncertainty", "{i:σ}{i_:k,t}{^:∥}, {i:σ}{i_:k,t}{^:⊥}  ({i:K} × 30)")
d.ellipse(12.57, 5.35, 0.55, 0.22, fill="#F5D76E", line="#B7950B", lw=1.0)
A((12.57, 5.35), (13.05, 5.35), lw=1.0); A((12.57, 5.35), (12.57, 5.15), lw=1.0)
d.text(12.75, 5.12, 0.3, 0.2, M("{i:σ}{^:∥}"), size=9.5)
d.text(12.25, 4.98, 0.3, 0.2, M("{i:σ}{^:⊥}"), size=9.5)
d.text(11.75, 5.75, 1.65, 0.2, "along / across track", size=9, italic=True, color="#595959")
A((11.38, 1.69), (11.55, 1.69), (11.55, 1.45), (11.75, 1.45), color=P["ou_l"])
A((11.30, 5.29), (11.6, 5.29), (11.6, 3.3), (11.75, 3.3), color=P["ou_l"])
A((11.6, 5.29), (11.75, 5.29), color=P["ou_l"])
A((11.6, 3.3), (11.6, 1.75), (11.75, 1.75), color=P["ou_l"])

# ------------------------------------------------------------------ bottom row
def panel(x, w, title):
    d.rect(x, 6.45, w, 1.9, fill="#FFFFFF", line="#7F7F7F", lw=1.0, rnd=0.06)
    d.text(x + 0.12, 6.5, w - 0.2, 0.26, title, size=11, bold=True, align="left")
    d.arrow(x + 0.12, 6.8, x + w - 0.12, 6.8, arrow=False, lw=0.6, line="#7F7F7F")

panel(0.1, 4.4, "Notation")
notes = [("{i:A}: agents in scene (≤ 32)", "{i:d}: token dimension (128)"),
         ("{i:L}: lane polylines (≤ 160)", "{i:d}{i_:e}: edge dimension (64)"),
         ("{i:K}: modes (6)", "{i:T}{_:obs} / {i:T}{_:pred}: 20 / 30 steps")]
for i, (a, b) in enumerate(notes):
    d.text(0.25, 6.95 + i * 0.4, 2.1, 0.3, M(a), size=10, align="left")
    d.text(2.4, 6.95 + i * 0.4, 2.05, 0.3, M(b), size=10, align="left")

panel(4.6, 4.6, "Training objective")
d.rect(4.75, 6.95, 4.3, 1.25, fill=P["att"], line=P["att_l"], lw=1.0, rnd=0.05)
d.text(4.8, 7.0, 4.2, 0.38, M("{i:L} = {i:λ}{_:prop}({i:L}{_:reg}{^:prop} + {i:L}{_:end}{^:prop}) + {i:λ}{_:goal}{i:L}{_:goal} + {i:λ}{_:reg}{i:L}{_:reg}"), size=10.5)
d.text(4.8, 7.38, 4.2, 0.38, M("+ {i:λ}{_:end}{i:L}{_:end} + {i:λ}{_:cls}{i:L}{_:cls} + {i:λ}{_:nll}{i:L}{_:nll}"), size=10.5)
d.text(4.8, 7.8, 4.2, 0.3, M("winner-takes-all on the best mode;  all {i:λ} = 1,  {i:λ}{_:nll} = 0.1"), size=9.5, color="#595959")

panel(9.3, 4.2, "Legend")
leg = [("mlp", "MLP / linear"), ("att", "Attention block"), ("norm", "Aggregation"),
       ("emb", "Embedding"), ("pool", "Pooling"), ("data", "Data / tensor")]
for i, (k, t) in enumerate(leg):
    cx = 9.45 + (i // 3) * 1.5
    cy = 6.98 + (i % 3) * 0.42
    box(cx, cy, 0.34, 0.24, k, "")
    d.text(cx + 0.42, cy - 0.03, 1.0, 0.3, t, size=10, align="left")
cx = 12.45
plus(cx + 0.12, 7.10, 0.08); d.text(cx + 0.28, 6.95, 0.9, 0.3, "Addition", size=10, align="left")
A((cx, 7.52), (cx + 0.28, 7.52)); d.text(cx + 0.32, 7.37, 0.9, 0.3, "Data flow", size=10, align="left")
d.rect(cx, 7.84, 0.25, 0.2, fill=None, line="#595959", dash=True); d.text(cx + 0.32, 7.79, 0.9, 0.3, "Repeated", size=10, align="left")

d.save("fig1_architecture.vsdx"); d.save_svg("fig1_architecture.svg")
