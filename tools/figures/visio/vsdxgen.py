"""Minimal Visio (.vsdx) writer: shapes are drawn on one page with explicit geometry,
so the result opens and edits in Microsoft Visio like any hand-made drawing.
Coordinates are given in inches from the top-left corner of the page."""
import zipfile, os
from xml.sax.saxutils import escape

SKEL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "skeleton")   # Visio document styles and theme

def _c(n, v, u=None):
    return f"<Cell N='{n}' V='{v}'" + (f" U='{u}'" if u else "") + "/>"

class Drawing:
    def __init__(self, w, h):
        self.W, self.H = w, h
        self.shapes = []
        self.prims = []
        self.nid = 1

    def _id(self):
        self.nid += 1
        return self.nid

    # ---------- text helpers
    @staticmethod
    def _runs(text):
        """text: str or list of (str, dict) runs; dict keys: b, i, sub, sup, color, size"""
        if isinstance(text, str):
            return [(text, {})]
        return [(t, d) if isinstance(t, str) else t for t in text] if text and isinstance(text[0], tuple) else [(t, {}) for t in text]

    def _text_xml(self, runs, size, bold, italic, color, font):
        chars, body = [], []
        for ix, (t, d) in enumerate(runs):
            style = (1 if d.get("b", bold) else 0) | (2 if d.get("i", italic) else 0)
            pos = 2 if d.get("sub") else (1 if d.get("sup") else 0)
            col = d.get("color", color)
            sz = d.get("size", size)
            chars.append(f"<Row IX='{ix}'>" + _c("Font", d.get("font", font)) + _c("Color", col) +
                         _c("Style", style) + _c("Size", sz / 72.0, "PT") + _c("Pos", pos) +
                         _c("ComplexScriptFont", font) + "</Row>")
            body.append(f"<cp IX='{ix}'/>" + escape(t).replace("\n", " "))
        return "<Section N='Character'>" + "".join(chars) + "</Section>", "<Text>" + "".join(body) + "</Text>"

    # ---------- primitives
    def rect(self, x, y, w, h, fill=None, line="#000000", lw=0.75, dash=False, rnd=0.0,
             text=None, size=7, bold=False, italic=False, color="#000000", font="Times New Roman",
             align="center", valign="middle", trans=0.0, margin=0.03, shadow=False):
        sid = self._id()
        self.prims.append(("rect", dict(x=x, y=y, w=w, h=h, fill=fill, line=line, lw=lw, dash=dash, rnd=rnd, trans=trans,
                           text=None if text is None else self._runs(text), size=size, bold=bold, italic=italic,
                           color=color, align=align, valign=valign)))
        px, py = x + w / 2, self.H - (y + h / 2)
        cells = [_c("PinX", px), _c("PinY", py), _c("Width", w), _c("Height", h),
                 _c("LocPinX", w / 2), _c("LocPinY", h / 2), _c("Angle", 0),
                 _c("LineWeight", lw / 72.0, "PT"),
                 _c("LineColor", line or "#000000"), _c("LinePattern", 0 if line is None else (2 if dash else 1)),
                 _c("FillForegnd", fill or "#FFFFFF"), _c("FillPattern", 0 if fill is None else 1),
                 _c("FillForegndTrans", trans), _c("ShdwPattern", 0), _c("Rounding", rnd),
                 _c("LeftMargin", margin, "PT"), _c("RightMargin", margin, "PT"),
                 _c("TopMargin", 0.01, "PT"), _c("BottomMargin", 0.01, "PT"),
                 _c("VerticalAlign", {"top": 0, "middle": 1, "bottom": 2}[valign]),
                 _c("TxtPinX", w / 2), _c("TxtPinY", h / 2), _c("TxtWidth", w), _c("TxtHeight", h),
                 _c("TxtLocPinX", w / 2), _c("TxtLocPinY", h / 2),
                 _c("QuickStyleLineMatrix", 0), _c("QuickStyleFillMatrix", 0), _c("QuickStyleEffectsMatrix", 0),
                 _c("FillGradientEnabled", 0), _c("LineGradientEnabled", 0)]
        geo = ("<Section N='Geometry' IX='0'>" + _c("NoFill", 1 if fill is None else 0) +
               _c("NoLine", 1 if line is None else 0) + _c("NoShow", 0) +
               "<Row T='MoveTo' IX='1'>" + _c("X", 0) + _c("Y", 0) + "</Row>" +
               "<Row T='LineTo' IX='2'>" + _c("X", w) + _c("Y", 0) + "</Row>" +
               "<Row T='LineTo' IX='3'>" + _c("X", w) + _c("Y", h) + "</Row>" +
               "<Row T='LineTo' IX='4'>" + _c("X", 0) + _c("Y", h) + "</Row>" +
               "<Row T='LineTo' IX='5'>" + _c("X", 0) + _c("Y", 0) + "</Row></Section>")
        txt = ""
        sec = ""
        if text is not None:
            sec, txt = self._text_xml(self._runs(text), size, bold, italic, color, font)
            sec += ("<Section N='Paragraph'><Row IX='0'>" +
                    _c("HorzAlign", {"left": 0, "center": 1, "right": 2}[align]) +
                    _c("SpLine", -1.0) + "</Row></Section>")
        self.shapes.append(f"<Shape ID='{sid}' Type='Shape' LineStyle='3' FillStyle='3' TextStyle='3'>" +
                           "".join(cells) + sec + geo + txt + "</Shape>")
        return sid

    def text(self, x, y, w, h, text, **kw):
        kw.setdefault("align", "center")
        return self.rect(x, y, w, h, fill=None, line=None, text=text, **kw)

    def ellipse(self, cx, cy, rx, ry, fill=None, line="#000000", lw=0.75, dash=False, trans=0.0, text=None, size=7, bold=False, color="#000000"):
        sid = self._id()
        self.prims.append(("ellipse", dict(cx=cx, cy=cy, rx=rx, ry=ry, fill=fill, line=line, lw=lw, dash=dash, trans=trans)))
        w, h = 2 * rx, 2 * ry
        cells = [_c("PinX", cx), _c("PinY", self.H - cy), _c("Width", w), _c("Height", h),
                 _c("LocPinX", rx), _c("LocPinY", ry), _c("Angle", 0),
                 _c("LineWeight", lw / 72.0, "PT"), _c("LineColor", line or "#000000"),
                 _c("LinePattern", 0 if line is None else (2 if dash else 1)),
                 _c("FillForegnd", fill or "#FFFFFF"), _c("FillPattern", 0 if fill is None else 1),
                 _c("FillForegndTrans", trans), _c("ShdwPattern", 0),
                 _c("TxtPinX", rx), _c("TxtPinY", ry), _c("TxtWidth", w), _c("TxtHeight", h),
                 _c("TxtLocPinX", rx), _c("TxtLocPinY", ry), _c("VerticalAlign", 1),
                 _c("QuickStyleLineMatrix", 0), _c("QuickStyleFillMatrix", 0), _c("QuickStyleEffectsMatrix", 0)]
        geo = ("<Section N='Geometry' IX='0'>" + _c("NoFill", 1 if fill is None else 0) + _c("NoLine", 1 if line is None else 0) +
               "<Row T='Ellipse' IX='1'>" + _c("X", rx) + _c("Y", ry) + _c("A", w) + _c("B", ry) + _c("C", rx) + _c("D", h) + "</Row></Section>")
        sec = txt = ""
        if text is not None:
            sec, txt = self._text_xml(self._runs(text), size, bold, False, color, "Times New Roman")
            sec += "<Section N='Paragraph'><Row IX='0'>" + _c("HorzAlign", 1) + "</Row></Section>"
        self.shapes.append(f"<Shape ID='{sid}' Type='Shape' LineStyle='3' FillStyle='3' TextStyle='3'>" + "".join(cells) + sec + geo + txt + "</Shape>")
        return sid

    def poly(self, pts, line="#000000", lw=0.75, dash=False, arrow=True, start_arrow=False, fill=None, closed=False, arrow_size=1, trans=0.0, dot=False):
        """Polyline through pts [(x,y),...] (inches, top-left origin)."""
        sid = self._id()
        self.prims.append(("poly", dict(pts=pts, line=line, lw=lw, dash=dash, dot=dot, arrow=arrow, start_arrow=start_arrow,
                           fill=fill, closed=closed, trans=trans)))
        xs = [p[0] for p in pts]; ys = [self.H - p[1] for p in pts]
        x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
        w, h = max(x1 - x0, 1e-4), max(y1 - y0, 1e-4)
        cells = [_c("PinX", x0 + w / 2), _c("PinY", y0 + h / 2), _c("Width", w), _c("Height", h),
                 _c("LocPinX", w / 2), _c("LocPinY", h / 2), _c("Angle", 0),
                 _c("LineWeight", lw / 72.0, "PT"), _c("LineColor", line),
                 _c("LinePattern", 3 if dot else (2 if dash else 1)),
                 _c("BeginArrow", 13 if start_arrow else 0), _c("EndArrow", 13 if arrow else 0),
                 _c("BeginArrowSize", arrow_size), _c("EndArrowSize", arrow_size),
                 _c("FillForegnd", fill or "#FFFFFF"), _c("FillPattern", 1 if fill else 0),
                 _c("FillForegndTrans", trans), _c("ShdwPattern", 0),
                 _c("QuickStyleLineMatrix", 0), _c("QuickStyleFillMatrix", 0), _c("QuickStyleEffectsMatrix", 0)]
        rows = []
        for i, (X, Y) in enumerate(zip(xs, ys)):
            rows.append(f"<Row T='{'MoveTo' if i == 0 else 'LineTo'}' IX='{i + 1}'>" + _c("X", X - x0) + _c("Y", Y - y0) + "</Row>")
        if closed:
            rows.append(f"<Row T='LineTo' IX='{len(xs) + 1}'>" + _c("X", xs[0] - x0) + _c("Y", ys[0] - y0) + "</Row>")
        geo = "<Section N='Geometry' IX='0'>" + _c("NoFill", 0 if (fill and closed) else 1) + _c("NoLine", 0) + "".join(rows) + "</Section>"
        self.shapes.append(f"<Shape ID='{sid}' Type='Shape' LineStyle='3' FillStyle='3' TextStyle='3'>" + "".join(cells) + geo + "</Shape>")
        return sid

    def arrow(self, x0, y0, x1, y1, **kw):
        return self.poly([(x0, y0), (x1, y1)], **kw)

    # ---------- composite helpers
    def column(self, x, y, w, h, title, head, body, line):
        """Stage panel in the style of the original Fig. 1: tinted dashed panel with a coloured title bar."""
        self.rect(x, y, w, h, fill=body, line=line, lw=1.0, dash=True, rnd=0.06)
        self.rect(x + 0.04, y + 0.04, w - 0.08, 0.26, fill=head, line=None, rnd=0.04,
                  text=title, size=7.5, bold=True, color="#FFFFFF")

    def car(self, x, y, color, w=0.22, h=0.11):
        self.rect(x, y, w, h, fill=color, line="#333333", lw=0.4, rnd=0.03)
        self.rect(x + w * 0.55, y + h * 0.15, w * 0.25, h * 0.7, fill="#DDEEFF", line=None, rnd=0.01)

    def tokens(self, x, y, n, color, s=0.09, gap=0.035, dots_after=None):
        for i in range(n):
            xx = x + i * (s + gap)
            if dots_after is not None and i == dots_after:
                self.text(xx - 0.01, y - 0.02, s + 0.02, s + 0.04, "…", size=8)
                continue
            self.rect(xx, y, s, s, fill=color, line=None, rnd=0.015)

    # ---------- output
    def save(self, path):
        page = ("<?xml version='1.0' encoding='utf-8' ?>\n<PageContents xmlns='http://schemas.microsoft.com/office/visio/2012/main' "
                "xmlns:r='http://schemas.openxmlformats.org/officeDocument/2006/relationships' xml:space='preserve'><Shapes>" +
                "".join(self.shapes) + "</Shapes></PageContents>")
        pages = open(os.path.join(SKEL, "visio/pages/pages.xml"), encoding="utf8").read()
        import re
        pages = re.sub(r"<Cell N='PageWidth' V='[^']*'/>", f"<Cell N='PageWidth' V='{self.W}'/>", pages)
        pages = re.sub(r"<Cell N='PageHeight' V='[^']*'/>", f"<Cell N='PageHeight' V='{self.H}'/>", pages)
        pages = pages.replace("<Cell N='PageScale' V='0.03937007874015748' U='MM'/>", "<Cell N='PageScale' V='1' U='IN'/>")
        pages = pages.replace("<Cell N='DrawingScale' V='0.03937007874015748' U='MM'/>", "<Cell N='DrawingScale' V='1' U='IN'/>")
        ct = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
              '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/>'
              '<Override PartName="/visio/document.xml" ContentType="application/vnd.ms-visio.drawing.main+xml"/>'
              '<Override PartName="/visio/pages/pages.xml" ContentType="application/vnd.ms-visio.pages+xml"/>'
              '<Override PartName="/visio/pages/page1.xml" ContentType="application/vnd.ms-visio.page+xml"/>'
              '<Override PartName="/visio/windows.xml" ContentType="application/vnd.ms-visio.windows+xml"/>'
              '<Override PartName="/docProps/core.xml" ContentType="application/vnd.openxmlformats-package.core-properties+xml"/>'
              '<Override PartName="/docProps/app.xml" ContentType="application/vnd.openxmlformats-officedocument.extended-properties+xml"/></Types>')
        rootrels = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                    '<Relationship Id="rId3" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/extended-properties" Target="docProps/app.xml"/>'
                    '<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/package/2006/relationships/metadata/core-properties" Target="docProps/core.xml"/>'
                    '<Relationship Id="rId1" Type="http://schemas.microsoft.com/visio/2010/relationships/document" Target="visio/document.xml"/></Relationships>')
        docrels = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                   '<Relationship Id="rId3" Type="http://schemas.microsoft.com/visio/2010/relationships/windows" Target="windows.xml"/>'
                   '<Relationship Id="rId2" Type="http://schemas.microsoft.com/visio/2010/relationships/pages" Target="pages/pages.xml"/></Relationships>')
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr("[Content_Types].xml", ct)
            z.writestr("_rels/.rels", rootrels)
            z.write(os.path.join(SKEL, "docProps/core.xml"), "docProps/core.xml")
            z.write(os.path.join(SKEL, "docProps/app.xml"), "docProps/app.xml")
            z.write(os.path.join(SKEL, "visio/document.xml"), "visio/document.xml")
            z.writestr("visio/_rels/document.xml.rels", docrels)
            z.writestr("visio/pages/pages.xml", pages)
            z.write(os.path.join(SKEL, "visio/pages/_rels/pages.xml.rels"), "visio/pages/_rels/pages.xml.rels")
            z.writestr("visio/pages/page1.xml", page)
            z.write(os.path.join(SKEL, "visio/windows.xml"), "visio/windows.xml")


    # ---------- SVG export (used for the preview image and as an editable vector copy)
    def save_svg(self, path):
        S = 96.0                      # px per inch
        PT = S / 72.0
        out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.W*S:.1f}" height="{self.H*S:.1f}" '
               f'viewBox="0 0 {self.W*S:.1f} {self.H*S:.1f}" font-family="Times New Roman, Liberation Serif, serif">']
        out.append('<rect width="100%" height="100%" fill="#FFFFFF"/>')
        markers = {}
        def marker(col):
            if col not in markers:
                mid = f"m{len(markers)}"
                markers[col] = mid
                out.insert(2, f'<defs><marker id="{mid}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="5.5" markerHeight="5.5" '
                              f'markerUnits="strokeWidth" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{col}"/></marker></defs>')
            return markers[col]
        def stroke(line, lw, dash, dot=False):
            if line is None: return 'stroke="none"'
            a = f'stroke="{line}" stroke-width="{lw*PT:.2f}"'
            if dash: a += f' stroke-dasharray="{4*lw*PT+2:.1f},{2.5*lw*PT+1.5:.1f}"'
            if dot: a += f' stroke-dasharray="{1*lw*PT+0.5:.1f},{2*lw*PT+1:.1f}"'
            return a
        def fill(f, trans):
            if f is None: return 'fill="none"'
            return f'fill="{f}"' + (f' fill-opacity="{1-trans:.2f}"' if trans else "")
        from xml.sax.saxutils import escape as esc
        for kind, p in self.prims:
            if kind == "rect":
                x, y, w, h = p["x"]*S, p["y"]*S, p["w"]*S, p["h"]*S
                if p["fill"] is not None or p["line"] is not None:
                    out.append(f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" rx="{p["rnd"]*S:.2f}" '
                               f'{fill(p["fill"], p["trans"])} {stroke(p["line"], p["lw"], p["dash"])}/>')
                if p["text"]:
                    # split runs into lines
                    lines = [[]]
                    for t, dd in p["text"]:
                        parts = t.split("\n")
                        for k, part in enumerate(parts):
                            if k: lines.append([])
                            if part: lines[-1].append((part, dd))
                    lh = p["size"] * PT * 1.18
                    n = len(lines)
                    tot = n * lh
                    if p["valign"] == "middle": y0 = y + h/2 - tot/2 + lh*0.80
                    elif p["valign"] == "top": y0 = y + 2 + lh*0.80
                    else: y0 = y + h - tot + lh*0.8
                    anchor = {"center": "middle", "left": "start", "right": "end"}[p["align"]]
                    tx = {"center": x + w/2, "left": x + 3, "right": x + w - 3}[p["align"]]
                    for li, ln in enumerate(lines):
                        spans = []
                        for t, dd in ln:
                            b = dd.get("b", p["bold"]); it = dd.get("i", p["italic"])
                            col = dd.get("color", p["color"]); sz = dd.get("size", p["size"]) * PT
                            attrs = f'fill="{col}"' + (' font-weight="bold"' if b else '') + (' font-style="italic"' if it else '')
                            if dd.get("sub"):
                                attrs += f' font-size="{sz*0.68:.2f}" baseline-shift="-{sz*0.22:.2f}"'
                            elif dd.get("sup"):
                                attrs += f' font-size="{sz*0.68:.2f}" baseline-shift="{sz*0.38:.2f}"'
                            else:
                                attrs += f' font-size="{sz:.2f}"'
                            spans.append(f'<tspan {attrs}>{esc(t)}</tspan>')
                        out.append(f'<text x="{tx:.2f}" y="{y0 + li*lh:.2f}" text-anchor="{anchor}" xml:space="preserve">' + "".join(spans) + '</text>')
            elif kind == "ellipse":
                out.append(f'<ellipse cx="{p["cx"]*S:.2f}" cy="{p["cy"]*S:.2f}" rx="{p["rx"]*S:.2f}" ry="{p["ry"]*S:.2f}" '
                           f'{fill(p["fill"], p["trans"])} {stroke(p["line"], p["lw"], p["dash"])}/>')
            elif kind == "poly":
                pts = " ".join(f"{x*S:.2f},{y*S:.2f}" for x, y in p["pts"])
                tag = "polygon" if p["closed"] else "polyline"
                m = ""
                if p["arrow"]: m += f' marker-end="url(#{marker(p["line"])})"'
                if p["start_arrow"]: m += f' marker-start="url(#{marker(p["line"])})"'
                f = fill(p["fill"], p["trans"]) if (p["fill"] and p["closed"]) else 'fill="none"'
                out.append(f'<{tag} points="{pts}" {f} {stroke(p["line"], p["lw"], p["dash"], p["dot"])} stroke-linejoin="round"{m}/>')
        out.append("</svg>")
        open(path, "w", encoding="utf8").write("\n".join(out))
