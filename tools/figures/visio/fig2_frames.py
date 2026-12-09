from vsdxgen import Drawing
from mk import M, P

W, H = 13.6, 4.5
d = Drawing(W, H)

def car(cx, cy, color, heading, L=0.34, B=0.17):
    if heading in ("E", "W"):
        d.rect(cx - L / 2, cy - B / 2, L, B, fill=color, line="#333333", lw=0.5, rnd=0.035)
        wx = cx + (L * 0.12 if heading == "E" else -L * 0.38)
        d.rect(wx, cy - B * 0.36, L * 0.26, B * 0.72, fill="#DDEEFF", line=None, rnd=0.01)
    else:
        d.rect(cx - B / 2, cy - L / 2, B, L, fill=color, line="#333333", lw=0.5, rnd=0.035)
        wy = cy - L * 0.38 if heading == "N" else cy + L * 0.12
        d.rect(cx - B * 0.36, wy, B * 0.72, L * 0.26, fill="#DDEEFF", line=None, rnd=0.01)

VEC = {"E": (1, 0), "N": (0, -1), "W": (-1, 0), "S": (0, 1)}
LEFT = {"E": "N", "N": "W", "W": "S", "S": "E"}

def axes(ox, oy, heading, color, L=0.42, lab=True, origin_label=None):
    ux, uy = VEC[heading]; vx, vy = VEC[LEFT[heading]]
    d.poly([(ox, oy), (ox + ux * L, oy + uy * L)], line=color, lw=1.3, arrow=True)
    d.poly([(ox, oy), (ox + vx * L, oy + vy * L)], line=color, lw=1.3, arrow=True)
    d.ellipse(ox, oy, 0.035, 0.035, fill=color, line=None)
    if lab:
        d.text(ox + ux * (L + 0.09) - 0.1, oy + uy * (L + 0.09) - 0.1, 0.2, 0.2, M("{i:x}"), size=10, color=color)
        d.text(ox + vx * (L + 0.09) - 0.1, oy + vy * (L + 0.09) - 0.1, 0.2, 0.2, M("{i:y}"), size=10, color=color)
    if origin_label:
        d.text(ox - 0.32, oy + 0.02, 0.3, 0.2, M(origin_label), size=10, bold=True, color=color)

def scene(x0, y0, mode):
    w, h = 4.2, 2.95
    d.rect(x0, y0, w, h, fill="#FFFFFF", line="#7F7F7F", lw=1.0, rnd=0.05)
    # roads
    d.rect(x0 + 0.05, y0 + 1.15, w - 0.1, 0.62, fill="#E3E3E3", line=None)
    d.rect(x0 + 1.78, y0 + 0.05, 0.62, h - 0.1, fill="#E3E3E3", line=None)
    d.poly([(x0 + 0.08, y0 + 1.46), (x0 + 1.74, y0 + 1.46)], line="#FFFFFF", lw=1.2, dash=True, arrow=False)
    d.poly([(x0 + 2.44, y0 + 1.46), (x0 + w - 0.08, y0 + 1.46)], line="#FFFFFF", lw=1.2, dash=True, arrow=False)
    d.poly([(x0 + 2.09, y0 + 0.08), (x0 + 2.09, y0 + 1.11)], line="#FFFFFF", lw=1.2, dash=True, arrow=False)
    d.poly([(x0 + 2.09, y0 + 1.81), (x0 + 2.09, y0 + h - 0.08)], line="#FFFFFF", lw=1.2, dash=True, arrow=False)
    # lane tokens (centrelines)
    lanes = [((x0 + 2.75, y0 + 1.63), (x0 + 3.95, y0 + 1.63), "E"), ((x0 + 2.25, y0 + 0.95), (x0 + 2.25, y0 + 0.15), "N")]
    for (a, b, hd) in lanes:
        d.poly([a, b], line="#C9A3DE", lw=3.2, arrow=True)
    # agents
    focal = (x0 + 0.85, y0 + 1.63); B = (x0 + 2.25, y0 + 2.45); C = (x0 + 3.35, y0 + 1.30)
    car(*focal, "#D62728", "E"); car(*B, P["agent"], "N"); car(*C, P["green"], "W")
    lane_pts = [((x0 + 3.35, y0 + 1.63), "E"), ((x0 + 2.25, y0 + 0.55), "N")]
    tokens = [(focal, "E", "#D62728"), (B, "N", P["agent"]), (C, "W", P["green"])] + [(p, hd, "#5E2083") for p, hd in lane_pts]
    if mode == "scene":
        for (p, hd, col) in tokens[1:]:
            d.poly([focal, p], line="#595959", lw=0.8, dot=True, arrow=True)
        axes(focal[0], focal[1], "E", "#000000", L=0.55, origin_label="O")
    elif mode == "trans":
        for (p, hd, col) in tokens:
            axes(p[0], p[1], "E", col, L=0.36, lab=(col == "#D62728"))
    else:
        for (p, hd, col) in tokens:
            axes(p[0], p[1], hd, col, L=0.36, lab=(col == "#D62728"))

panels = [
    ("(a) Scene-centric", "one shared frame for all tokens", "#1A73E8", "#EAF2FD", "scene",
     "All tokens are described in the frame of the focal\nagent at {i:t}{_:0}; neighbours enter by their position in it."),
    ("(b) Translation-only", "own origin, shared axes", "#E6A100", "#FFF6DD", "trans",
     "Every token has its own origin, but all axes are\nparallel to the heading of the focal agent."),
    ("(c) Instance-centric (MultiACT)", "own origin and own axes", "#00A651", "#E9F7EE", "inst",
     "Every agent and lane has its own origin and axes;\nneighbours enter only through relative poses."),
]
for i, (t, sub, hc, bc, mode, txt) in enumerate(panels):
    x = 0.1 + i * 4.5
    d.rect(x, 0.1, 4.4, 4.3, fill=bc, line=hc, lw=1.25, rnd=0.08)
    d.rect(x + 0.04, 0.14, 4.32, 0.52, fill=hc, line=None, rnd=0.06)
    d.text(x + 0.04, 0.15, 4.32, 0.28, t, size=12, bold=True, color="#FFFFFF")
    d.text(x + 0.04, 0.40, 4.32, 0.24, sub, size=10, color="#FFFFFF")
    d.text(x + 0.1, 0.72, 4.2, 0.55, M(txt), size=10)
    scene(x + 0.1, 1.33, mode)

d.save("fig2_frames.vsdx"); d.save_svg("fig2_frames.svg")
