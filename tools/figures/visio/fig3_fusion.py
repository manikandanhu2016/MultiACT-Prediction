from vsdxgen import Drawing
from mk import M, P
import math

W, H = 13.6, 7.35
d = Drawing(W, H)
FS = 9.5
KIND = {"mlp": (P["mlp"], P["mlp_l"]), "att": (P["att"], P["att_l"]), "emb": (P["emb"], P["emb_l"]),
        "data": (P["data"], P["data_l"]), "norm": (P["norm"], P["norm_l"])}

def box(x, y, w, h, kind, text, size=FS, line=None, **kw):
    f, l = KIND[kind]
    return d.rect(x, y, w, h, fill=f, line=line or l, lw=1.0 if line is None else 1.4, rnd=0.05,
                  text=M(text), size=size, **kw)

def A(*pts, color="#000000", lw=1.0, dash=False):
    d.poly(list(pts), line=color, lw=lw, dash=dash, arrow=True)

def plus(cx, cy, r=0.08):
    d.ellipse(cx, cy, r, r, fill="#FFFFFF", line="#000000", lw=0.9)
    d.arrow(cx - r * 0.65, cy, cx + r * 0.65, cy, arrow=False, lw=0.9)
    d.arrow(cx, cy - r * 0.65, cx, cy + r * 0.65, arrow=False, lw=0.9)

def panel(x, w, h, title, sub, hc, bc):
    d.rect(x, 0.1, w, h, fill=bc, line=hc, lw=1.25, dash=True, rnd=0.08)
    d.rect(x + 0.04, 0.14, w - 0.08, 0.5, fill=hc, line=None, rnd=0.05)
    d.text(x + 0.04, 0.15, w - 0.08, 0.27, title, size=12, bold=True, color="#FFFFFF")
    d.text(x + 0.04, 0.40, w - 0.08, 0.22, sub, size=9.5, color="#FFFFFF")

def car(cx, cy, color, heading, L=0.3, B=0.15):
    if heading in ("E", "W"):
        d.rect(cx - L / 2, cy - B / 2, L, B, fill=color, line="#333333", lw=0.5, rnd=0.03)
        wx = cx + (L * 0.12 if heading == "E" else -L * 0.38)
        d.rect(wx, cy - B * 0.36, L * 0.26, B * 0.72, fill="#DDEEFF", line=None, rnd=0.01)
    else:
        d.rect(cx - B / 2, cy - L / 2, B, L, fill=color, line="#333333", lw=0.5, rnd=0.03)
        wy = cy - L * 0.38 if heading == "N" else cy + L * 0.12
        d.rect(cx - B * 0.36, wy, B * 0.72, L * 0.26, fill="#DDEEFF", line=None, rnd=0.01)

TEAL, BLUE, PURP, OR = "#12858F", "#1F5FBF", "#5B2C8C", "#E46C0A"

# ------------------------------------------------ (a)
panel(0.1, 4.4, 5.0, "(a) NEIGHBOURHOOD AND RELATIVE POSE", "every token is a query; pose of j in the frame of i", TEAL, "#E8F5F6")
d.rect(0.22, 0.75, 4.16, 3.2, fill="#FFFFFF", line=TEAL, lw=1.0, rnd=0.05)
cx, cy = 1.7, 2.55
d.ellipse(2.0, 2.4, 1.5, 1.3, fill=None, line="#595959", lw=0.9, dash=True)
for (a, b) in [[(0.45, 1.45), (1.35, 1.2)], [(0.5, 3.35), (1.45, 3.05)], [(3.0, 0.95), (3.95, 1.15)]]:
    d.poly([a, b], line=P["lane"], lw=1.8, arrow=False)
d.text(1.05, 3.12, 0.6, 0.2, M("lane {i:l}"), size=9.5, color=P["lane"])
for (x, y, hd) in [(0.85, 2.05, "E"), (1.05, 2.95, "W"), (2.55, 3.35, "N")]:
    d.poly([(cx, cy), (x, y)], line="#7F7F7F", lw=0.7, dot=True, arrow=False)
    car(x, y, P["green"], hd, 0.24, 0.12)
jx, jy = 3.0, 1.55
# relative pose
A((cx, cy), (jx, cy), color=OR, lw=1.3)
A((jx, cy), (jx, jy + 0.12), color=OR, lw=1.3)
d.poly([(cx, cy), (jx - 0.05, jy + 0.06)], line="#000000", lw=1.2, arrow=False)
d.text(2.2, cy + 0.02, 0.4, 0.22, M("Δ{i:x}"), size=10.5, color=OR)
d.text(jx + 0.03, 1.95, 0.4, 0.22, M("Δ{i:y}"), size=10.5, color=OR)
d.text(2.0, 1.85, 0.6, 0.22, M("‖Δ{b:p}‖"), size=10.5)
car(jx, jy, "#2E8B57", "N")
d.poly([(jx, jy), (jx + 0.55, jy)], line="#7F7F7F", lw=0.8, dash=True, arrow=False)
A((jx, jy), (jx, jy - 0.5), color="#2E8B57", lw=1.3)
d.poly([(jx + 0.32 * math.cos(math.radians(a)), jy - 0.32 * math.sin(math.radians(a))) for a in range(0, 91, 10)], line=OR, lw=1.1, arrow=True)
d.text(jx + 0.12, jy - 0.45, 0.4, 0.22, M("Δ{i:θ}"), size=10.5, color=OR)
d.text(jx - 0.62, jy - 0.15, 0.55, 0.2, M("token {i:j}"), size=9.5, color="#2E8B57")
car(cx, cy, BLUE, "E")
A((cx, cy), (cx + 0.5, cy), color=BLUE, lw=1.2)
A((cx, cy), (cx, cy - 0.5), color=BLUE, lw=1.2)
d.text(cx + 0.38, cy - 0.24, 0.3, 0.2, M("{i:x}{i_:i}"), size=10, color=BLUE)
d.text(cx - 0.3, cy - 0.58, 0.3, 0.2, M("{i:y}{i_:i}"), size=10, color=BLUE)
d.text(cx - 0.55, cy + 0.12, 0.6, 0.2, M("token {i:i}"), size=9.5, color=BLUE)
d.text(2.9, 3.6, 1.4, 0.22, M("dashed circle: {i:N}({i:i})"), size=9, italic=True, color="#595959")
d.rect(0.22, 4.05, 4.16, 0.95, fill="#FFFFFF", line=TEAL, lw=1.0, rnd=0.05)
for k, t in enumerate(["• Query: every token {i:i} (agent or lane) with pose ({b:p}{i_:i}, {i:θ}{i_:i})",
                       "• Keys: its 16 nearest agents + 32 nearest lanes (48 edges)",
                       "• Invariant to translation and rotation of the scene"]):
    d.text(0.35, 4.12 + k * 0.27, 4.0, 0.26, M(t), size=9.5, align="left")

# ------------------------------------------------ (b)
panel(4.6, 2.6, 5.0, "(b) EDGE ENCODING", "computed once per edge", BLUE, "#EAF0FB")
d.rect(4.72, 0.75, 2.36, 2.0, fill="#FFFFFF", line=BLUE, lw=1.0, rnd=0.05)
d.text(4.72, 0.78, 2.36, 0.42, M("{b:Relative-pose vector}\n{b:r}{i_:ij} ∈ ℝ{^:5}"), size=10)
rows = [("Δ{i:x} / 10 m", "#FDE9D9", OR), ("Δ{i:y} / 10 m", "#FDE9D9", OR), ("‖Δ{b:p}‖ / 10 m", "#FDE9D9", OR),
        ("cos Δ{i:θ}", "#FFF2CC", "#C9A100"), ("sin Δ{i:θ}", "#FFF2CC", "#C9A100")]
for k, (t, f, l) in enumerate(rows):
    d.rect(4.95, 1.25 + k * 0.29, 1.9, 0.25, fill=f, line=l, lw=0.9, text=M(t), size=10)
A((5.9, 2.75), (5.9, 2.98))
box(4.85, 2.98, 2.1, 0.75, "mlp", "Edge MLP\nLinear 5 → 64, LN, ReLU\nLinear 64 → 64", size=9.5)
A((5.9, 3.73), (5.9, 3.95))
d.rect(4.72, 3.95, 2.36, 1.05, fill="#FFFFFF", line=BLUE, lw=1.0, rnd=0.05)
d.text(4.72, 3.98, 2.36, 0.25, M("edge feature {b:e}{i_:ij} ∈ ℝ{^:64}"), size=10)
d.tokens(4.95, 4.3, 9, OR, s=0.12, gap=0.05, dots_after=8)
d.text(4.72, 4.6, 2.36, 0.25, M("{i:N} × 48 edges, passed to layer 1"), size=9, italic=True, color="#595959")

# ------------------------------------------------ (c)
panel(7.3, 6.2, 5.0, "(c) FUSION LAYER  ℓ = 1 … 4", "message construction, attention update, edge update", PURP, "#F3EDF8")
d.rect(7.4, 0.74, 6.0, 4.28, fill=None, line=PURP, lw=1.0, dash=True, rnd=0.05)
d.text(13.0, 0.75, 0.38, 0.2, "×4", size=10, bold=True, color=PURP)
# message construction
d.rect(7.5, 0.98, 2.95, 3.95, fill="#FFFFFF", line=PURP, lw=1.0, rnd=0.05)
d.rect(7.58, 1.04, 1.8, 0.3, fill=PURP, line=None, rnd=0.04, text="Message construction", size=10, bold=True, color="#FFFFFF")
box(7.6, 1.48, 0.86, 0.55, "data", "{b:e}{i_:ij}\n48 × 64", line=OR)
box(8.53, 1.48, 0.93, 0.55, "data", "{b:x}{i_:j},  {i:j} ∈ {i:N}({i:i})\n48 × 128", line="#2E8B57", size=8.5)
box(9.53, 1.48, 0.84, 0.55, "data", "{b:x}{i_:i} (query)\n128", line=BLUE)
box(7.6, 2.25, 2.77, 0.38, "data", "concat [{b:e}{i_:ij} ; {b:x}{i_:j} ; {b:x}{i_:i}]   48 × 320")
for x in (8.03, 9.0, 9.95):
    A((x, 2.03), (x, 2.25))
box(8.0, 2.85, 1.95, 0.5, "mlp", "Message MLP\nLinear 320 → 128, LN, ReLU", size=9)
A((8.98, 2.63), (8.98, 2.85))
d.tokens(8.3, 3.52, 7, PURP, s=0.12, gap=0.05, dots_after=6)
A((8.98, 3.35), (8.98, 3.5))
d.text(7.55, 3.68, 2.85, 0.22, M("messages {b:m}{i_:ij} (48 × 128) = keys and values"), size=9)
d.text(7.55, 3.92, 2.85, 0.2, "Edge update (layers 1–3)", size=9.5, bold=True, color=OR)
box(7.62, 4.18, 1.15, 0.5, "mlp", "Linear 128 → 64\nLN, ReLU", size=9)
plus(8.98, 4.43)
box(9.2, 4.23, 0.42, 0.4, "norm", "LN", size=9.5)
A((8.77, 4.43), (8.9, 4.43)); A((9.06, 4.43), (9.2, 4.43)); A((9.62, 4.43), (10.05, 4.43), color=OR)
d.text(9.75, 4.5, 0.6, 0.25, M("{b:e}{i_:ij}{^:(ℓ+1)}"), size=9.5, color=OR)
A((7.75, 2.03), (7.75, 2.12), (7.55, 2.12), (7.55, 4.82), (8.98, 4.82), (8.98, 4.51), color=OR)
A((8.28, 3.58), (7.85, 3.58), (7.85, 4.18))
# attention update
d.rect(10.55, 0.98, 2.8, 3.95, fill="#FFFFFF", line=PURP, lw=1.0, rnd=0.05)
d.rect(10.63, 1.04, 1.6, 0.3, fill=PURP, line=None, rnd=0.04, text="Attention update", size=10, bold=True, color="#FFFFFF")
box(10.7, 1.55, 2.2, 0.72, "att", "Multi-head attention (8 heads)\nQ = {b:x}{i_:i},  K = V = {b:m}{i_:ij}\nkey-padding mask for missing nbrs", size=9)
A((9.95, 1.48), (9.95, 1.4), (11.8, 1.4), (11.8, 1.55), color=BLUE)
d.text(11.82, 1.34, 0.3, 0.18, "Q", size=9.5, bold=True, color=BLUE)
A((9.42, 3.58), (10.5, 3.58), (10.5, 1.9), (10.7, 1.9), color=PURP)
d.text(9.98, 3.36, 0.45, 0.2, "K, V", size=9, bold=True, color=PURP)
plus(11.8, 2.45)
box(11.35, 2.65, 0.9, 0.3, "norm", "LayerNorm", size=9)
box(10.75, 3.12, 2.1, 0.5, "mlp", "FFN: Linear 128 → 256, ReLU\nLinear 256 → 128", size=9)
plus(11.8, 3.82)
box(11.35, 4.02, 0.9, 0.3, "norm", "LayerNorm", size=9)
A((11.8, 2.27), (11.8, 2.37)); A((11.8, 2.53), (11.8, 2.65)); A((11.8, 2.95), (11.8, 3.12)); A((11.8, 3.62), (11.8, 3.74)); A((11.8, 3.9), (11.8, 4.02))
A((11.8, 1.4), (13.15, 1.4), (13.15, 2.45), (11.88, 2.45), color="#7F7F7F")
d.ellipse(11.8, 1.4, 0.03, 0.03, fill="#7F7F7F", line=None)
A((11.8, 3.03), (13.15, 3.03), (13.15, 3.82), (11.88, 3.82), color="#7F7F7F")
d.ellipse(11.8, 3.03, 0.03, 0.03, fill="#7F7F7F", line=None)
d.text(12.6, 1.75, 0.55, 0.2, "residual", size=8, italic=True, color="#7F7F7F")
d.text(12.6, 3.38, 0.55, 0.2, "residual", size=8, italic=True, color="#7F7F7F")
A((11.35, 4.17), (10.8, 4.17), color=BLUE)
d.text(10.6, 4.3, 0.7, 0.25, M("{b:x}{i_:i}{^:(ℓ+1)}"), size=9.5, color=BLUE)

# ------------------------------------------------ bottom row
def bpanel(x, w, title):
    d.rect(x, 5.25, w, 2.0, fill="#FFFFFF", line="#7F7F7F", lw=1.0, rnd=0.06)
    d.text(x + 0.12, 5.3, w - 0.2, 0.26, title, size=11, bold=True, align="left")
    d.arrow(x + 0.12, 5.6, x + w - 0.12, 5.6, arrow=False, lw=0.6, line="#7F7F7F")

bpanel(0.1, 4.4, "Notation")
for k, t in enumerate(["{i:N} = {i:A} + {i:L}: agent and lane tokens",
                       "{i:N}({i:i}): 16 nearest agents + 32 nearest lanes of {i:i}",
                       "{b:x}{i_:i} ∈ ℝ{^:128}: token feature;  {b:e}{i_:ij} ∈ ℝ{^:64}: edge feature",
                       "offsets in units of 10 m;  Δ{i:θ} = {i:θ}{i_:j} − {i:θ}{i_:i}"]):
    d.text(0.25, 5.7 + k * 0.35, 4.2, 0.3, M(t), size=10, align="left")
bpanel(4.6, 4.6, "Layer update")
d.rect(4.75, 5.72, 4.3, 1.4, fill=P["att"], line=P["att_l"], lw=1.0, rnd=0.05)
for k, t in enumerate(["{b:m}{i_:ij} = MLP([{b:e}{i_:ij} ; {b:x}{i_:j} ; {b:x}{i_:i}])",
                       "{b:x}{i_:i} ← LN({b:x}{i_:i} + MHA({b:x}{i_:i}, {b:m}{i_:i·})),  then FFN",
                       "{b:e}{i_:ij} ← LN({b:e}{i_:ij} + MLP({b:m}{i_:ij})),  layers 1–3"]):
    d.text(4.8, 5.8 + k * 0.42, 4.2, 0.36, M(t), size=10.5)
bpanel(9.3, 4.2, "Legend")
leg = [("mlp", "MLP / linear"), ("att", "Attention block"), ("norm", "Normalisation"), ("data", "Data / tensor")]
for k, (kk, t) in enumerate(leg):
    xx = 9.45 + (k // 3) * 1.55; yy = 5.75 + (k % 3) * 0.45
    box(xx, yy, 0.34, 0.24, kk, "")
    d.text(xx + 0.42, yy - 0.03, 1.1, 0.3, t, size=10, align="left")
d.tokens(11.0, 6.3, 3, OR, s=0.1, gap=0.04); d.text(11.45, 6.2, 0.9, 0.3, "Features", size=10, align="left")
plus(11.12, 6.82); d.text(11.45, 6.65, 0.9, 0.3, "Addition", size=10, align="left")
A((12.45, 5.87), (12.75, 5.87)); d.text(12.8, 5.72, 0.7, 0.3, "Data flow", size=10, align="left")
A((12.45, 6.32), (12.75, 6.32), color="#7F7F7F"); d.text(12.8, 6.17, 0.7, 0.3, "Residual", size=10, align="left")
d.rect(12.45, 6.72, 0.28, 0.2, fill=None, line=PURP, dash=True); d.text(12.8, 6.65, 0.7, 0.3, "Repeated", size=10, align="left")

d.save("fig3_fusion.vsdx"); d.save_svg("fig3_fusion.svg")
