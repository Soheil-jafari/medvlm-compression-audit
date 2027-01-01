"""Draw the README's pictures from the committed results.

    python paper/readme/build_readme_images.py results paper/tmlr/figures FONTS docs/assets

FONTS is a folder with InterStatic-Regular.ttf, -SemiBold.ttf and -Bold.ttf (Inter, OFL). All text is
drawn as outlines, because GitHub loads no fonts inside an SVG. Needs fonttools and poppler
(pdftocairo).

Writes hero.svg (animated with CSS, no script), study.svg, cautious.svg and memory.svg, and
social_preview.svg, the source of the picture for the repository's settings page. The drawings show
no patient image: every dot stands for one of 100 small polyps, net and rounded.
"""

from __future__ import annotations

import csv
import math
import random
import re
import subprocess
import sys
import tempfile
from pathlib import Path

from fontTools.pens.svgPathPen import SVGPathPen
from fontTools.pens.transformPen import TransformPen
from fontTools.ttLib import TTFont

RESULTS, FIGURES, FONTS, OUT = (Path(p) for p in sys.argv[1:5])
OUT.mkdir(parents=True, exist_ok=True)
SMALL, BALANCED = "op_small_finding_recall", "op_macro_balanced_accuracy"

INK, SOFT, FAINT = "#F4F6FB", "#AEB8D2", "#5A668A"
FOUND, BACK, LOST = "#FFB07C", "#5FE3C0", "#FF5C74"
WEIGHTS = {"r": "Regular", "s": "SemiBold", "b": "Bold"}
_fonts = {k: TTFont(FONTS / f"InterStatic-{v}.ttf") for k, v in WEIGHTS.items()}


# ---- the four numbers of the animation
def external(run: str, metric: str) -> float:
    with open(RESULTS / run / "seed0/metrics_external.csv", newline="") as handle:
        return next(float(r["value"]) for r in csv.DictReader(handle) if r["metric"] == metric)


def matched(model: str) -> float:
    """Small-polyp recall at the reference's specificity, minus the reference's (post hoc)."""
    table = (RESULTS.parent / "paper/tables/post_hoc_cautious.tex").read_text()
    table = table[table.index("PolypGen") :]
    row = next(x for x in table.splitlines() if x.startswith(f"{model} - E2 &"))
    return float(re.findall(r"(-?\d\.\d{3}) \[", row)[2])


reference, pruned = external("E2/nobudget", SMALL), external("E5/magnitude/B2", SMALL)
found = [round(100 * x) for x in (reference, pruned, reference + matched("E5:magnitude@B2"),
                                  reference + matched("E6@B2"))]  # fmt: skip
balanced = [external(r, BALANCED) for r in ("E2/nobudget", "E5/magnitude/B2")]
assert found == [66, 55, 65, 59], found
assert [f"{x:.2f}" for x in balanced] == ["0.75", "0.75"], balanced


# ---- drawing
def width(s: str, size: float, weight: str) -> float:
    font = _fonts[weight]
    cmap, hmtx = font.getBestCmap(), font["hmtx"]
    return sum(hmtx[cmap[ord(c)]][0] for c in s) * size / font["head"].unitsPerEm


def text(x: float, y: float, s: str, size: float, weight: str = "r", fill: str = INK,
         anchor: str = "start") -> str:  # fmt: skip
    font = _fonts[weight]
    glyphs, cmap, scale = font.getGlyphSet(), font.getBestCmap(), size / font["head"].unitsPerEm
    x -= {"start": 0.0, "middle": 0.5, "end": 1.0}[anchor] * width(s, size, weight)
    pen = SVGPathPen(glyphs, ntos=lambda v: f"{v:.1f}".rstrip("0").rstrip("."))
    for c in s:
        name = cmap[ord(c)]
        glyphs[name].draw(TransformPen(pen, (scale, 0, 0, -scale, x, y)))
        x += font["hmtx"][name][0] * scale
    return f'<path fill="{fill}" d="{pen.getCommands()}"/>'


def dot(x: float, y: float, r: float, fill: str, more: str = "") -> str:
    return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{fill}"{more}/>'


def ring(x: float, y: float, r: float) -> str:
    return dot(x, y, r, "none", f' stroke="{FAINT}" stroke-width="2.2"')


def cross(x: float, y: float, q: float) -> str:
    return (f'<path d="M{x - q:.1f} {y - q:.1f}L{x + q:.1f} {y + q:.1f}M{x + q:.1f} {y - q:.1f}'
            f'L{x - q:.1f} {y + q:.1f}" stroke="{LOST}" stroke-width="5" stroke-linecap="round"/>')  # fmt: skip


def places(cx: float, cy: float, radius: float) -> list[tuple[float, float]]:
    """100 even places in a round view, in a fixed random order."""
    out = []
    for k in range(100):
        r, a = radius * math.sqrt((k + 0.5) / 100), k * math.pi * (3 - math.sqrt(5))
        out.append((cx + r * math.cos(a), cy + r * math.sin(a)))
    random.Random(4).shuffle(out)
    return out


def view(cx: float, cy: float, r: float) -> str:
    return (dot(cx, cy, r + 12, "#070A14") + dot(cx, cy, r, "url(#lens)")
            + dot(cx, cy, r, "none", ' stroke="#33406A" stroke-width="2"'))  # fmt: skip


DEFS = (
    '<defs><linearGradient id="card" x1="0" y1="0" x2="1" y2="1"><stop offset="0" '
    'stop-color="#0D1328"/><stop offset="1" stop-color="#1A2342"/></linearGradient>'
    '<radialGradient id="lens"><stop offset="0" stop-color="#2B3761"/><stop offset="1" '
    'stop-color="#141B34"/></radialGradient></defs>'
)


# ---- hero.svg: four states of 4.5 seconds. Without animation it shows the second one.
SECONDS, FADE = 18, 1.6


def keyframes(states: str) -> str:
    """Opacity over the loop for something seen in these states, such as "24"."""
    on = [str(i) in states for i in range(1, 5)]
    points = []
    for i, now in enumerate(on):
        points += [(25 * i, now), (25 * (i + 1) - FADE, now)]
    points.append((100, on[0]))
    body = "".join(f"{p:g}%{{opacity:{int(v)}}}" for p, v in points)
    return f"@keyframes v{states}{{{body}}}"


def seen(states: str, inner: str, delay: float = 0) -> str:
    late = f' style="animation-delay:{delay:.2f}s"' if delay else ""
    return f'<g class="v v{states}"{late}>{inner}</g>'


W, H = 1280, 620
cx, cy, R = 262, 250, 200
spots = places(cx, cy, 184)
body = [f'<rect width="{W}" height="{H}" rx="28" fill="url(#card)"/>', view(cx, cy, R)]
for k, (x, y) in enumerate(spots):
    if k < found[1]:  # found in every state
        body.append(dot(x, y, 11, FOUND))
        continue
    body.append(ring(x, y, 9.5))
    if k >= found[0]:  # missed in every state
        continue
    late = 0.09 * (k - found[1])
    hidden = dot(x, y, 12.5, "#1D2646")
    again, layers = k < found[2], k < found[3]  # the last state is another model, so nothing is "again"
    body.append(seen("14" if layers else "1", dot(x, y, 11, FOUND), late))
    body.append(seen("2" + "3" * (not again) + "4" * (not layers), hidden + cross(x, y, 7), late))
    if again:
        body.append(seen("3", dot(x, y, 11, BACK), late))

X = 540
body.append(text(X, 82, "PER 100 SMALL POLYPS ON POLYPGEN, SIX CENTRES", 19, "s", SOFT))
STATES = [
    ("The original model", INK, FOUND, "Balanced accuracy 0.75", ""),
    ("Prune 30 % of its decoder", INK, LOST, "Balanced accuracy 0.75", "It looks just as good. It isn't."),
    ("Set its threshold again", INK, BACK, "Same false-alarm rate as the original",
     "Most of the loss was caution, not blindness."),
    ("Remove whole layers instead", INK, LOST, "Threshold set again, same false-alarm rate",
     "This time a real loss remains."),
]  # fmt: skip
for i, (head, c1, c2, line1, line2) in enumerate(STATES):
    n = str(found[i])
    body.append(seen(str(i + 1), "".join([
        text(X, 146, head, 42, "b", c1), text(X - 6, 292, n, 150, "b", c2),
        text(X + 4 + width(n, 150, "b"), 292, "found", 44, "s", c2),
        text(X, 348, line1, 27, "r", INK), text(X, 386, line2, 27, "s", c2) if line2 else ""])))  # fmt: skip
lx, ly = X, 441
for draw, label in ((dot(lx + 9, ly, 9, FOUND), "found"), (None, "missed"), (None, "newly missed"),
                    (None, "found again")):  # fmt: skip
    draw = {"missed": ring(lx + 9, ly, 8), "newly missed": cross(lx + 9, ly, 6),
            "found again": dot(lx + 9, ly, 9, BACK)}.get(label, draw)  # fmt: skip
    body.append(draw + text(lx + 26, ly + 7, label, 20, "r", SOFT))
    lx += 26 + width(label, 20, "r") + 30

step, gap, y0 = 287, 20, 496
for i, label in enumerate(("Original", "30 % pruned", "Threshold set again", "Layers removed")):
    x = 36 + i * (step + gap)
    colour = STATES[i][2]
    body.append(f'<rect x="{x}" y="{y0}" width="{step}" height="5" rx="2.5" fill="#33406A"/>')
    body.append(seen(str(i + 1), f'<rect class="bar" x="{x}" y="{y0}" width="{step}" height="5" '
                                 f'rx="2.5" fill="{colour}"/>'))  # fmt: skip
    body.append(text(x, y0 + 60, str(found[i]), 44, "b", colour))
    body.append(text(x + 64, y0 + 57, label, 21, "s", INK))
body.append(text(36, 598, "Net counts, rounded, seed 0. Setting the threshold again is post hoc and uses the "
                          "test's own labels: a diagnosis, not a deployment.", 16.5, "r", SOFT))  # fmt: skip

used = sorted(set(re.findall(r'class="v v(\d+)"', "".join(body))))
css = "".join(keyframes(s) for s in used)
css += "".join(f".v{s}{{opacity:{int('2' in s)};animation-name:v{s}}}" for s in used)
css += (f".v{{animation-duration:{SECONDS}s;animation-iteration-count:infinite;"
        "animation-timing-function:ease-in-out;animation-fill-mode:both}"
        f"@keyframes fill{{from{{transform:scaleX(0)}}to{{transform:scaleX(1)}}}}"
        f".bar{{transform-box:fill-box;transform-origin:left;animation:fill {SECONDS / 4}s linear "
        "infinite}@media (prefers-reduced-motion:reduce){.v,.bar{animation:none}}")  # fmt: skip
TITLE = (f"Of 100 small polyps the original model finds {found[0]}. With 30 % of its decoder pruned, {found[1]} at "
         f"the same balanced accuracy, 0.75. With the threshold set again it finds {found[2]}. With whole "
         f"layers removed and the threshold set again it finds {found[3]}.")  # fmt: skip
(OUT / "hero.svg").write_text(
    f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img">'
    f"<title>{TITLE}</title><style>{css}</style>{DEFS}{''.join(body)}</svg>\n")  # fmt: skip


# ---- social_preview.svg, 1280 x 640
spots = places(1056, 262, 176)
card = [f'<rect width="1280" height="640" fill="url(#card)"/>', view(1056, 262, 192)]
for k, (x, y) in enumerate(spots):
    card.append(dot(x, y, 10.5, FOUND) if k < found[1] else
                cross(x, y, 7) if k < found[0] else ring(x, y, 9))  # fmt: skip
for y, line in ((150, "What"), (234, "Compression"), (318, "Forgets")):
    card.append(text(70, y, line, 86, "b", INK))
card.append(text(74, 396, "We removed 30 % of a medical AI model's decoder.", 30, "r", SOFT))
card.append(text(74, 438, "On an external test, its average score didn't move.", 30, "r", SOFT))
card.append(text(74, 480, f"It went from finding {found[0]} small polyps in 100 to {found[1]}.", 30, "s", FOUND))
card.append(text(74, 572, "Pruning, quantization and distillation of one medical vision-language model, "
                          "tested on images from six centres", 21, "r", SOFT))  # fmt: skip
(OUT / "social_preview.svg").write_text(
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1280 640" width="1280" height="640">'
    f"{DEFS}{''.join(card)}</svg>\n")  # fmt: skip


# ---- figures of the paper on a white card, so that they also read in GitHub's dark mode
def figure(pdf: str, name: str, box: tuple[float, float, float, float], pad: float = 10) -> None:
    """``box``: the part of the page to show, x, y, width and height in points."""
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp) / "page.svg"
        subprocess.run(["pdftocairo", "-svg", FIGURES / pdf, target], check=True)
        page = target.read_text()
    inner = page[page.index(">", page.index("<svg")) + 1 : page.rindex("</svg>")]
    x, y, w, h = box
    vx, vy, vw, vh = x - pad, y - pad, w + 2 * pad, h + 2 * pad
    clip = f'<clipPath id="part"><rect x="{x}" y="{y}" width="{w}" height="{h}"/></clipPath>'
    (OUT / name).write_text(
        f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" '
        f'viewBox="{vx:g} {vy:g} {vw:g} {vh:g}" width="{2 * vw:g}" height="{2 * vh:g}">{clip}'
        f'<rect x="{vx:g}" y="{vy:g}" width="{vw:g}" height="{vh:g}" rx="8" fill="white"/>'
        f'<g clip-path="url(#part)">{inner}</g></svg>\n')  # fmt: skip


figure("overview.pdf", "study.svg", (0, 14.5, 468, 97))
figure("cautious.pdf", "cautious.svg", (0, 0, 468, 262.8))
figure("memory.pdf", "memory.svg", (0, 0, 468, 212.4))
print("wrote", ", ".join(sorted(p.name for p in OUT.glob("*.svg"))), "| found per 100:", found)
