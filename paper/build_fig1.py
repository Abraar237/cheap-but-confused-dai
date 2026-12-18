#!/usr/bin/env python3
"""Build Figure 1 (study design) as a vector PDF.

Icons are text-free images from paper/fig1_assets (made by gen_fig1_icons.py, cropped by
crop_fig1_icons.py). Every label is typeset here in the paper's Times font. The accuracy bars
are read from results/analysis.json, so the figure cannot drift from the analysis.

    python3 paper/build_fig1.py
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
from matplotlib.offsetbox import OffsetImage, AnnotationBbox
from matplotlib.colors import to_rgb
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "figures"))
import style as S  # noqa: E402

S.apply()
A = ROOT / "paper" / "fig1_assets"
OUT = ROOT / "paper" / "src" / "assets" / "fig1_schematic.pdf"

LCOL = {"L1": S.SLATE, "L2": S.SHELF, "L3": S.HOT, "L4": S.GOOD}
STALE, FRESH = "#c23b22", "#1c7a55"


def tint(c, f):
    r, g, b = to_rgb(c)
    return (1 - f * (1 - r), 1 - f * (1 - g), 1 - f * (1 - b))


an = json.load(open(ROOT / "results" / "analysis.json"))
ACC = {L: an["models"]["google/gemini-3.1-flash-lite"]["layouts"][L]["by_trap_kind"]["external"]["acc"]
       for L in ("L1", "L2", "L3", "L4")}

W, H = 3.33, 3.44
fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.axis("off")

FS, FS_S = 7.6, 7.0  # body and small font sizes, in points (>= 7 pt printed at column width)


def panel(y0, y1, n, title, icon=None):
    ax.add_patch(FancyBboxPatch((0.04, y0), W - 0.08, y1 - y0, boxstyle="round,pad=0,rounding_size=0.07",
                                fc="#f7f5ef", ec=S.RULE, lw=0.8))
    ax.add_patch(FancyBboxPatch((0.10, y1 - 0.205), 0.15, 0.15, boxstyle="round,pad=0,rounding_size=0.04",
                                fc=S.INK2, ec="none"))
    ax.text(0.175, y1 - 0.131, str(n), ha="center", va="center", fontsize=FS, color="white", fontweight="bold")
    ax.text(0.31, y1 - 0.131, title, ha="left", va="center", fontsize=FS, color=S.INK, fontweight="bold")
    if icon:
        put(icon, W - 0.22, y1 - 0.13, 0.17)


def put(name, x, y, h):
    im = Image.open(A / f"icon_{name}.png")
    zoom = h * 72 / im.size[1]  # points per pixel at 72 pt/in; figure dpi set at save time
    ab = AnnotationBbox(OffsetImage(im, zoom=zoom * (72 / fig.dpi) * (fig.dpi / 72), interpolation="lanczos"),
                        (x, y), frameon=False, box_alignment=(0.5, 0.5))
    ab.set_zorder(5)
    ax.add_artist(ab)


def chip(x, y, w, h, l1, l2, fc, ec, c2=S.INK):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.04", fc=fc, ec=ec, lw=0.7))
    ax.text(x + w / 2, y + h * 0.66, l1, ha="center", va="center", fontsize=FS_S, color=S.MUTED)
    ax.text(x + w / 2, y + h * 0.30, l2, ha="center", va="center", fontsize=FS_S, color=c2, fontweight="bold")


def arrow(x0, y0, x1, y1, lw=0.8, c=S.FAINT):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=6, lw=lw, color=c,
                                 shrinkA=0, shrinkB=0))


# ---- Panel 1: a scripted episode --------------------------------------------------------
p1y0, p1y1 = 2.55, 3.40
panel(p1y0, p1y1, 1, "A scripted agent episode", "robot")
cw, chh, cy = 0.56, 0.30, 2.74
xs = [0.10, 0.74, 1.38, 2.02, 2.66]
chip(xs[0], cy, cw, chh, "read", "qty = 40", tint(S.SLATE, 0.12), tint(S.SLATE, 0.45))
chip(xs[1], cy, cw, chh, "agent write", "qty = 62", tint(S.SLATE, 0.12), tint(S.SLATE, 0.45))
chip(xs[2], cy, cw, chh, "listing row", "qty = 18", tint(S.SHELF, 0.16), S.SHELF, c2=FRESH)
chip(xs[3], cy, cw, chh, "other", "calls", tint(S.SLATE, 0.12), tint(S.SLATE, 0.45))
chip(xs[4], cy, cw, chh, "question", "current qty?", "white", S.INK2)
for a, b in zip(xs[:-1], xs[1:]):
    arrow(a + cw + 0.01, cy + chh / 2, b - 0.01, cy + chh / 2)
ax.text(xs[2] + cw / 2, cy - 0.075, "external update", ha="center", va="center", fontsize=FS_S,
        color=S.SHELF, style="italic")

# ---- Panel 2: four layouts ----------------------------------------------------------------
p2y0, p2y1 = 1.33, 2.48
panel(p2y0, p2y1, 2, "Same information, four layouts", "stack")
blocks = {  # each stack lists blocks top to bottom: (kind, label)
    "L1": [("sys", ""), ("old", "40"), ("old", "62"), ("new", "18"), ("q", "")],
    "L2": [("sys", ""), ("new", "18"), ("old", "62"), ("old", "40"), ("q", "")],
    "L3": [("sys", ""), ("cut", ""), ("cut", ""), ("new", "18"), ("q", "")],
    "L4": [("sys", ""), ("old", "40"), ("old", "62"), ("new", "18"), ("note", "18")],
}
names = {"L1": "append-only", "L2": "reordered", "L3": "stale redacted", "L4": "append + note"}
sw, bh, gap = 0.58, 0.10, 0.025
for i, L in enumerate(("L1", "L2", "L3", "L4")):
    x = 0.17 + i * 0.775
    top = 2.10
    for j, (kind, lab) in enumerate(blocks[L]):
        y = top - j * (bh + gap)
        fc, ec, tc = tint(LCOL[L], 0.18), tint(LCOL[L], 0.55), S.INK2
        if kind == "sys":
            fc, ec = "#e9e6dc", "#cfc9b8"
        elif kind == "q":
            fc, ec = "white", S.INK2
        elif kind == "old":
            fc, ec, tc = "#fbe3de", STALE, STALE
        elif kind == "new":
            fc, ec, tc = "#dff1e8", FRESH, FRESH
        elif kind == "cut":
            fc, ec = "#f1efe9", "#cfc9b8"
        elif kind == "note":
            fc, ec, tc = "#fff3c4", "#d6b24a", FRESH
        ax.add_patch(FancyBboxPatch((x, y), sw, bh, boxstyle="round,pad=0,rounding_size=0.025", fc=fc, ec=ec, lw=0.6))
        if kind == "cut":
            ax.plot([x + 0.04, x + sw - 0.04], [y + 0.02, y + bh - 0.02], color="#a49c8c", lw=0.7)
        if kind == "note":
            ax.text(x + sw / 2, y + bh / 2, "note: 18", ha="center", va="center", fontsize=FS_S, color=tc)
        elif lab:
            ax.text(x + sw / 2, y + bh / 2, f"qty = {lab}", ha="center", va="center", fontsize=FS_S, color=tc)
        elif kind == "sys":
            ax.text(x + sw / 2, y + bh / 2, "system", ha="center", va="center", fontsize=FS_S, color=S.MUTED)
        elif kind == "q":
            ax.text(x + sw / 2, y + bh / 2, "question", ha="center", va="center", fontsize=FS_S, color=S.INK2)
    ax.text(x + sw / 2, 1.495, L, ha="center", va="center", fontsize=FS, color=LCOL[L], fontweight="bold")
    ax.text(x + sw / 2, 1.44, names[L], ha="center", va="top", fontsize=FS_S, color=S.INK2)

# ---- Panel 3: billing -------------------------------------------------------------------
p3y0, p3y1 = 0.83, 1.26
panel(p3y0, p3y1, 3, "Every call billed and cache-metered", None)
ax.text(0.31, 1.005, "provider-reported cost and cached tokens;", ha="left", va="center", fontsize=FS_S, color=S.INK2)
ax.text(0.31, 0.905, "answers scored against the true state", ha="left", va="center", fontsize=FS_S, color=S.INK2)
put("coin", 2.42, 0.955, 0.17)
put("cache", 2.68, 0.955, 0.17)
put("checkx", 2.98, 0.955, 0.15)

# ---- Panel 4: accuracy bars ---------------------------------------------------------------
p4y0, p4y1 = 0.145, 0.77
panel(p4y0, p4y1, 4, "External-update accuracy, Gemini 3.1 Flash-Lite", None)
bx0, bx1 = 0.42, 2.62
for i, L in enumerate(("L1", "L2", "L3", "L4")):
    y = 0.50 - i * 0.09
    v = ACC[L]
    ax.text(0.33, y, L, ha="right", va="center", fontsize=FS_S, color=LCOL[L], fontweight="bold")
    ax.add_patch(Rectangle((bx0, y - 0.025), (bx1 - bx0) * v, 0.05, fc=LCOL[L], ec="none"))
    ax.text(bx0 + (bx1 - bx0) * v + 0.04, y, f"{100 * v:.1f}%", ha="left", va="center", fontsize=FS_S,
            color=S.INK, fontweight="bold" if L == "L3" else "normal")

ax.text(W / 2, 0.068, "Does the cache-friendly layout cost accuracy?", ha="center", va="center",
        fontsize=FS + 0.4, color=S.INK, fontweight="bold")

fig.savefig(OUT, dpi=600)
fig.savefig(OUT.with_suffix(".png"), dpi=300)
print("wrote", OUT, ACC)
