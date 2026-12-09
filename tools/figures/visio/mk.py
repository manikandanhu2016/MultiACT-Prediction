"""Shared helpers for the Visio figures: inline markup and colour palette.
Markup: {i:x} italic, {b:x} bold, {_:x} subscript, {^:x} superscript, {i_:x} italic subscript, {i^:x} italic superscript."""
import re

def M(s, **base):
    runs = []
    pos = 0
    for m in re.finditer(r"\{(i_|i\^|i|b|_|\^|bi):([^{}]*)\}", s):
        if m.start() > pos:
            runs.append((s[pos:m.start()], dict(base)))
        k, t = m.group(1), m.group(2)
        d = dict(base)
        if "i" in k: d["i"] = True
        if "b" in k: d["b"] = True
        if "_" in k: d["sub"] = True
        if "^" in k: d["sup"] = True
        runs.append((t, d))
        pos = m.end()
    if pos < len(s):
        runs.append((s[pos:], dict(base)))
    return runs

# palette modelled on the original Visio Fig. 1
P = dict(
    in_h="#1CA3DE", in_b="#EAF6FC", in_l="#1CA3DE",
    en_h="#00A651", en_b="#EAF7EF", en_l="#00A651",
    fu_h="#1F5FBF", fu_b="#EAF0FB", fu_l="#1F5FBF",
    de_h="#7030A0", de_b="#F4ECFA", de_l="#7030A0",
    ou_h="#C00000", ou_b="#FDEDED", ou_l="#C00000",
    mlp="#DDF3FB", mlp_l="#00A0D8",
    att="#FFF2CC", att_l="#C9A100",
    emb="#E9DDF5", emb_l="#8E5CC2",
    pool="#FFE1E1", pool_l="#C00000",
    norm="#DCE6F4", norm_l="#4A6FA5",
    data="#FFFFFF", data_l="#7F7F7F",
    agent="#1F5FBF", lane="#8E44AD", green="#00A651", orange="#ED7D31", red="#C00000", grey="#7F7F7F",
)
