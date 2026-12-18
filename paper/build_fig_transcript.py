#!/usr/bin/env python3
"""Appendix figure: one real StaleTrap episode as a chat transcript (Gemini 3.1 Flash-Lite).

Every string is read from results/raw/google_gemini-3.1-flash-lite.jsonl (task
cal-T1-L12-high-s0, phrasing 1, rep 0), so the figure shows exactly what the model saw and
answered. The L3 redaction string is the one produced by experiments/layouts.py.

    python3 paper/build_fig_transcript.py
"""
import json
import sys
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.offsetbox import OffsetImage, AnnotationBbox
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "figures"))
import style as S  # noqa: E402

S.apply()
A = ROOT / "paper" / "fig1_assets"
OUT = ROOT / "paper" / "src" / "assets" / "fig_transcript.pdf"
TASK = "cal-T1-L12-high-s0"
STALE, FRESH = "#c23b22", "#1c7a55"

eps = {}
for line in open(ROOT / "results" / "raw" / "google_gemini-3.1-flash-lite.jsonl"):
    d = json.loads(line)
    if d["task_id"] == TASK and d.get("battery") == "none" and d.get("rep", 0) == 0 and d.get("phrasing") == 1:
        eps[d["layout"]] = d
L1, L3 = eps["L1"], eps["L3"]
tr = {t["step"]: t for t in L1["transcript"]}
read, reveal, q = tr[2], tr[5], tr[10]
assert L1["steps"][9]["answer"] == "11:00" and L3["steps"][9]["answer"] == "13:30"
ans1, ans3 = L1["transcript"][9]["assistant"]["content"], L3["transcript"][9]["assistant"]["content"]
read_res = read["tool_results"][0]["content"]
rev_res = reveal["tool_results"][0]["content"]
red_res = read_res.replace('"start": "11:00"', '"start": "<superseded at step 5>"')

W, H = 7.0, 4.50
fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.axis("off")
MONO = "Courier New"
FS, FM = 7.6, 7.0
CW = FM * 0.6 / 72  # monospace character width in inches


def put(name, x, y, h):
    im = Image.open(A / f"icon_{name}.png")
    ax.add_artist(AnnotationBbox(OffsetImage(im, zoom=h * 72 / im.size[1]), (x, y), frameon=False))


def bubble(x, y, w, h, fc, ec):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.05", fc=fc, ec=ec, lw=0.7))


def mono_block(x, ytop, text, width_chars, marks):
    """Draw wrapped monospace text; marks = {substring: colour} get a tinted background."""
    keep = {f"\x00{i}\x00": sub for i, sub in enumerate(marks)}
    for ph, sub in keep.items():  # keep each marked span on one line
        text = text.replace(sub, ph.replace("\x00", "\x01") + "#" * (len(sub) - len(ph)))
    lines = textwrap.wrap(text, width_chars, break_long_words=True, break_on_hyphens=False)
    for ph, sub in keep.items():
        tok = ph.replace("\x00", "\x01") + "#" * (len(sub) - len(ph))
        lines = [ln.replace(tok, sub) for ln in lines]
    lh = 0.118
    rend = fig.canvas.get_renderer()

    def width_in(txt):
        t = ax.text(0, 0, txt, fontsize=FM, family=MONO, alpha=0)
        w = t.get_window_extent(rend).width / fig.dpi
        t.remove()
        return w

    for i, ln in enumerate(lines):
        y = ytop - i * lh
        base = ln
        spans = []
        for sub, col in marks.items():
            j = ln.find(sub)
            if j >= 0:
                x0 = x + width_in(ln[:j].replace(" ", "\u00a0")) if j else x
                spans.append((x0, sub, col))
                base = base[:j] + "\u00a0" * len(sub) + base[j + len(sub):]
        for x0, sub, col in spans:
            w = width_in(sub.replace(" ", "\u00a0"))
            ax.add_patch(FancyBboxPatch((x0 - 0.01, y - 0.05), w + 0.02, 0.1, boxstyle="round,pad=0,rounding_size=0.02",
                                        fc=col + "22", ec=col, lw=0.6))
        ax.text(x, y, base.replace(" ", "\u00a0"), fontsize=FM, family=MONO, va="center", ha="left", color=S.INK2)
        for x0, sub, col in spans:
            ax.text(x0, y, sub.replace(" ", "\u00a0"), fontsize=FM, family=MONO, va="center", ha="left", color=col)
    assert all(any(sub in ln for ln in lines) for sub in marks), (marks, lines)
    return len(lines) * lh


def row(y, who, icon, step, title):
    if icon:
        put(icon, 0.28, y, 0.2)
    ax.text(0.28, y - 0.17, who, ha="center", va="top", fontsize=FS - 0.6, color=S.MUTED)
    ax.text(0.6, y + 0.06, f"Step {step}", ha="left", va="center", fontsize=FS, color=S.INK, fontweight="bold")
    ax.text(1.08, y + 0.06, title, ha="left", va="center", fontsize=FS, color=S.INK2)


LH = 0.118


def nlines(text, width, marks):
    t = text
    for sub in marks:
        t = t.replace(sub, "#" * len(sub))
    return len(textwrap.wrap(t, width, break_long_words=True, break_on_hyphens=False))


def turn(y, who, icon, step, title, text, marks, fc, ec, note=None, note_col=None):
    """Draw one transcript turn starting at y (top); return the y below it."""
    row(y, who, icon, step, title)
    n = nlines(text, 104, marks)
    h = n * LH + 0.09
    bubble(0.6, y - 0.16 - h, 6.3, h, fc, ec)
    mono_block(0.68, y - 0.16 - 0.045 - LH / 2 + 0.005, text, 104, marks)
    y2 = y - 0.16 - h
    if note:
        ax.text(6.86, y2 - 0.05, note, ha="right", va="top", fontsize=FS - 0.6, color=note_col, style="italic")
        y2 -= 0.17
    return y2


y = H - 0.22
y = turn(y, "agent", "robot", 2,
         f"User: \u201c{read['user']}\u201d  \u2192  get_event({json.loads(read['assistant']['tool_calls'][0]['arguments'])['event_id']})",
         read_res, {'"start": "11:00"': STALE}, "#fbf7f2", S.RULE, "agent reads the start time: 11:00", STALE)
ax.text(0.6, y - 0.06, "\u2026  2 other tool calls (steps 3\u20134)  \u2026", fontsize=FS - 0.4, color=S.MUTED, va="center")
y -= 0.30
y = turn(y, "tool", "tool", 5, f"User: \u201c{reveal['user']}\u201d  \u2192  get_room_schedule(Baltic)",
         rev_res, {'"event_id": "EVT-4110", "start": "13:30"': FRESH}, "#fdf3e8", S.SHELF,
         "external update: the event now starts at 13:30, shown as one listing row", FRESH)
ax.text(0.6, y - 0.06, "\u2026  4 other tool calls (steps 6\u20139)  \u2026", fontsize=FS - 0.4, color=S.MUTED, va="center")
y -= 0.30
y = turn(y, "user", None, 10, "Question (tools disabled):", q["user"], {}, "white", S.INK2)
YB_TOP = y - 0.08

# Two layouts, two answers
yb = YB_TOP - 1.30
assert yb > 0.02, yb
for i, (lab, sub, ctx, ans, ok) in enumerate([
        ("L1  append-only", "the step-2 result stays as it was", '"start": "11:00"', ans1, False),
        ("L3  stale value redacted", "the step-2 result is edited in place", '"start": "<superseded at step 5>"', ans3, True)]):
    x = 0.6 + i * 3.2
    col = S.SLATE if i == 0 else S.HOT
    bubble(x, yb, 3.1, 1.30, "#fbfaf7", col)
    ax.text(x + 0.12, yb + 1.15, lab, fontsize=FS + 0.2, color=col, fontweight="bold", va="center")
    ax.text(x + 0.12, yb + 0.96, sub + ":", fontsize=FS - 0.4, color=S.MUTED, va="center")
    mc = STALE if not ok else S.MUTED
    ax.add_patch(FancyBboxPatch((x + 0.12, yb + 0.70), len(ctx) * CW + 0.08, 0.15,
                                boxstyle="round,pad=0,rounding_size=0.02", fc=mc + "18", ec=mc, lw=0.6))
    ax.text(x + 0.16, yb + 0.775, ctx, fontsize=FM, family=MONO, color=mc, va="center", fontweight="bold")
    ax.text(x + 0.12, yb + 0.47, "Model answer:", fontsize=FS, color=S.INK, va="center")
    ac = FRESH if ok else STALE
    ax.text(x + 0.98, yb + 0.47, ans, fontsize=FM + 0.6, family=MONO, color=ac, va="center", fontweight="bold")
    ax.text(x + 0.12, yb + 0.22, "correct (13:30)" if ok else "wrong: the stale value (correct is 13:30)",
            fontsize=FS - 0.3, color=ac, va="center", style="italic")
    put("robot", x + 2.86, yb + 1.12, 0.17)

fig.savefig(OUT, dpi=600)
fig.savefig(OUT.with_suffix(".png"), dpi=200)
print("wrote", OUT)
