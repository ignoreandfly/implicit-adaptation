"""Method figure: the rule adapter on one GSM8K test problem (#1085), OLMo 2 1B Base.
Layout follows CyclicReflex (Fan et al., ICLR 2026, Fig. 1): original vs rule-adjusted next-token distributions at
the steps where a rule changes the greedy choice, ending in the two outputs. All probabilities are measured
(analysis/fig_method_probe.py -> results/final/fig_method_probe.json).

    python analysis/fig_method.py   # -> results/final/fig_method.{pdf,png}
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = Path("results/final")
probe = {o["t"]: o for o in json.load(open(OUT / "fig_method_probe.json"))}

BASE_C, RULE_C = "#a3a3a3", "#257de0"
INK, INK2 = "#191919", "#666666"
WRONG, RIGHT = "#dc3c3d", "#008a17"
HL = "#d6e8fc"  # highlight behind tokens a rule changed (blue ramp step 100)

plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 8,
                     "axes.edgecolor": INK2, "axes.linewidth": 0.6, "pdf.fonttype": 42})


def p(t, tok):
    """(Base prob, rule-adjusted prob) of `tok` at step t, from the probe's candidate lists."""
    for c in probe[t]["base_top"] + probe[t]["rules_top"]:
        if c[0] == tok:
            return c[1], c[3]
    raise KeyError((t, tok))


EOS = "<|endoftext|>"
# (step, context shown, [(token, label)], rule name, rule detail); first token is Base's choice, second is ours
PANELS = [
    (1, "The ___", [(" answer", "answer"), (" cro", "cro(codile)")],
     "Answer penalty", "$-2$ on answer"),
    (14, "...in 4 years. So, ___", [(" in", "in"), (" it", "it")],
     "Diversity", "$-1.5$ on tokens already used"),
    (47, "...= 26 inches.\\n ___", [("The", "The"), ("So", "So")],
     "Structure", "$+1$ on So, Step, First, \\n"),
    (52, "So, the answer is ___", [(" N", "N"), (" ", "␣ (then 26)")],
     "Format", "$-4$ on N, <, | (prompt leaks)"),
    (55, "...the answer is 26. ___", [(" The", "The"), (EOS, "EOS")],
     "Stop", "EOS $-10$ before \u201canswer is\u201d,\n$+5$ once that sentence ends"),
]

fig = plt.figure(figsize=(7.0, 3.55))
bg = fig.add_axes([0, 0, 1, 1]); bg.set_xlim(0, 100); bg.set_ylim(0, 50.7); bg.axis("off")


def box(x, y, w, h, fc="#f9f9f9", ec="#d0d0d0"):
    bg.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.8", fc=fc, ec=ec, lw=0.6))


# --- top: problem and scoring rule -------------------------------------------------------------------------------
box(0.8, 41.6, 52.5, 8.4)
bg.text(1.8, 48.6, "GSM8K problem (test #1085), OLMo 2 1B Base, chat template", color=INK2, fontsize=7, va="top")
bg.text(1.8, 46.2, "A crocodile grows 8 inches long in 4 years. At this rate, how many inches\n"
        "will it grow in 13 years?   (gold: 26)", color=INK, fontsize=8, va="top", linespacing=1.25)
box(54.5, 41.6, 44.7, 8.4, fc="#eef5fe", ec="#b6d5f8")
bg.text(76.85, 47.6, r"$\mathrm{score}(w)=\log p_{\mathrm{Base}}(w\mid x,y_{<t})+r(w,\,y_{<t})$",
        ha="center", va="top", fontsize=10, color=INK)
bg.text(76.85, 43.9, "greedy decoding; weights frozen; $r$ = five hand-written rules (G)",
        ha="center", va="top", fontsize=7.5, color=INK2)

# --- middle: five decision steps -------------------------------------------------------------------------------
W, GAP, X0 = 18.3, 1.55, 0.8
for k, (t, ctx, toks, name, detail) in enumerate(PANELS):
    x = X0 + k * (W + GAP)
    box(x, 16.0, W, 24.2, fc="#ffffff")
    bg.text(x + 1.0, 39.2, f"{k + 1}", fontsize=8, fontweight="bold", color="white", va="top", ha="center",
            bbox=dict(boxstyle="circle,pad=0.18", fc=RULE_C, ec="none"))
    bg.text(x + 2.5, 39.3, name, fontsize=8.5, fontweight="bold", color=INK, va="top")
    bg.text(x + 0.9, 36.6, detail, fontsize=6.4, color=INK2, va="top", linespacing=1.05)
    bg.text(x + W / 2, 32.9, ctx, fontsize=7.2, color=INK, va="top", ha="center", style="italic")
    ax = fig.add_axes([(x + 1.0) / 100, 16.6 / 50.7, (W - 2.0) / 100, 13.8 / 50.7])
    ax.axis("off"); ax.set_xlim(0, 1.32); ax.set_ylim(0, 2.0)
    h = 0.28
    for i, (tok, lab) in enumerate(toks):
        pb, pr = p(t, tok)
        shift = next(c[2] for c in probe[t]["base_top"] + probe[t]["rules_top"] if c[0] == tok)
        top = 2.0 - i * 1.0
        ax.text(0, top - 0.06, lab, va="top", fontsize=7.8, color=INK if i else INK2,
                fontweight="bold" if i else "normal")
        if shift:
            ax.text(1.30, top - 0.06, f"$r={shift:+g}$", va="top", ha="right", fontsize=7, color=RULE_C)
        for y, v, c in ((top - 0.47, pb, BASE_C), (top - 0.47 - h - 0.04, pr, RULE_C)):
            ax.barh(y, max(v, 0.004), h, color=c, edgecolor="none")
            ax.text(v + 0.03, y, f"{v:.2f}", va="center", fontsize=6.5, color=INK)
        ax.plot([0, 0], [top - 0.47 + h / 2 + 0.03, top - 0.47 - h - 0.04 - h / 2 - 0.03], color=INK2, lw=0.6)
    bg.text(x + W - 0.8, 39.3, f"step {t}", fontsize=6.3, color=INK2, va="top", ha="right")

# legend for the bars
for i, (c, lab) in enumerate(((BASE_C, "Base"), (RULE_C, "Base + rules"))):
    lx = 39.5 + i * 11
    bg.add_patch(plt.Rectangle((lx, 13.2), 1.6, 1.1, color=c))
    bg.text(lx + 2.1, 13.75, lab, fontsize=7.5, color=INK, va="center")
bg.text(37.5, 13.75, "next-token probability:", fontsize=7.5, color=INK2, va="center", ha="right")

# --- bottom: the two outputs -----------------------------------------------------------------------------------
fig.canvas.draw()
R = fig.canvas.get_renderer()


def runs(x, y, parts, size=7.6):
    """Write (text, highlight-index or None) parts left to right; highlighted parts get a numbered tint."""
    inv = bg.transData.inverted()
    for s, k in parts:
        t = bg.text(x, y, s, fontsize=size, color=INK, va="baseline",
                    bbox=dict(boxstyle="round,pad=0.12", fc=HL, ec="none") if k else None)
        bb = t.get_window_extent(R)
        x1 = inv.transform((bb.x1, bb.y0))[0]
        if k:
            bg.text((inv.transform((bb.x0, 0))[0] + x1) / 2, y + 2.0, str(k), fontsize=5.8, color=RULE_C,
                    ha="center", fontweight="bold")
        x = x1 + (0.35 if k else 0)
    return x


box(0.8, 8.3, 98.4, 3.9, fc="#ffffff")
bg.text(1.8, 9.55, "Base", fontsize=8, fontweight="bold", color=INK)
end = runs(14.5, 9.55, [("The answer is: 8", None)])
bg.text(end + 1.5, 9.55, "stops at once; answers 8 (wrong)", fontsize=7.5, color=WRONG, style="italic")

box(0.8, 0.6, 98.4, 7.2, fc="#ffffff")
bg.text(1.8, 5.3, "Base + rules", fontsize=8, fontweight="bold", color=INK)
runs(14.5, 5.3, [("The ", None), ("crocodile", 1), (" grows 8 inches in 4 years. So, ", None), ("it", 2),
                 (" grows 8/4 = 2 inches per year. In 13 years, the crocodile will grow 2 * 13 = 26 inches.", None)])
end = runs(14.5, 1.75, [("So", 3), (", the answer is ", None), ("26", 4), (". ", None), ("[EOS]", 5)])
bg.text(end + 1.5, 1.75, "answers 26 (correct)", fontsize=7.5, color=RIGHT, style="italic")

for ext in ("pdf", "png"):
    fig.savefig(OUT / f"fig_method.{ext}", dpi=300)
print("wrote", OUT / "fig_method.pdf")
