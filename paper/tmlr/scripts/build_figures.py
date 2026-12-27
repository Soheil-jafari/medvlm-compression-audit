"""Draw the paper's figures from the committed results (the same sources as build_values.py).

    python build_figures.py <repo>/results <folder with post_hoc_cautious.tex> <paper folder> [<fonts>]
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch, FancyBboxPatch, Rectangle

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_values as V  # noqa: E402

FIG = V.PAPER / "figures"
FIG.mkdir(exist_ok=True)
W = 6.5  # TMLR's text width, inches
INK, SOFT, FAINT = "#1F2430", "#6B6B6B", "#D9DCE1"
COL = {"ref": INK, "quant": "#0B62A8", "qat": "#5B8FC7", "prune": "#C8500A", "clin": "#7B2D8B",
       "native": "#00806A"}
MARK = {"ref": "D", "quant": "s", "qat": "P", "prune": "o", "clin": "^", "native": "*"}
FAMILY = {"E0": "ref", "E1": "ref", "E2": "ref", "E9": "quant", "W8": "quant", "INT8": "quant",
          "W4": "quant", "AWQ": "quant", "QAT": "qat", "MAG": "prune", "ACT": "prune",
          "TAY": "prune", "RND": "prune", "LAY": "prune", "ACT3": "prune", "CLI": "clin",
          "UNI": "clin", "CLI1": "clin", "CLI3": "clin", "CQ": "clin", "NAT": "native",
          "NATQ": "native"}
NAME = {**V.NAMES, "CLI1": "Clinical (ours), 15 %", "ACT3": "Activation, 45 %",
        "CLI3": "Clinical (ours), 45 %", "CQ": "Clinical, 30 % + GPTQ 4-bit",
        "UNI": "Clinical, uniform alloc.", "E2": "Reference student", "QAT": "4-bit QAT + distil.",
        "E9": "Teacher, GPTQ 4-bit"}
SIZE = {"s": 26, "D": 24, "o": 30, "^": 34, "P": 36, "*": 70}


def style() -> None:
    # TrueType cuts of Inter, if a folder of them is given as the fourth argument.
    for path in sorted(Path(sys.argv[4]).glob("*.ttf")) if len(sys.argv) > 4 else []:
        font_manager.fontManager.addfont(path)
    plt.rcParams.update({
        "font.family": "sans-serif", "font.size": 8,
        "font.sans-serif": ["InterStatic", "Open Sans", "Arial", "DejaVu Sans"],
        "axes.labelsize": 8, "axes.titlesize": 8.5, "xtick.labelsize": 7.2, "ytick.labelsize": 7.6,
        "legend.fontsize": 7.4, "axes.spines.top": False, "axes.spines.right": False,
        "axes.linewidth": 0.7, "xtick.major.width": 0.7, "ytick.major.width": 0.7,
        "xtick.major.size": 3, "ytick.major.size": 0, "axes.edgecolor": "#50545C",
        "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
        "pdf.fonttype": 42, "legend.frameon": False, "axes.titlelocation": "left",
        "axes.titleweight": "regular", "savefig.facecolor": "white"})


def letter(fig, s: str, x: float, y: float = 0.995) -> None:
    fig.text(x, y, s, fontsize=10, fontweight="bold", ha="left", va="top")


def layout(groups):
    """y position of every row, with a gap between groups; and the header rows."""
    y, pos, heads = 0.0, {}, []
    for title, members in groups:
        heads.append((title, y))
        y += 0.95
        for m in members:
            pos[m] = y
            y += 1.0
        y += 0.35
    return pos, heads, y


def frame(ax, pos, heads, bottom, labels=True):
    ax.set_ylim(bottom - 0.3, -0.75)
    ax.set_yticks(list(pos.values()))
    ax.set_yticklabels([NAME[m] for m in pos] if labels else [])
    for p in pos.values():
        ax.axhline(p, color=FAINT, lw=0.5, zorder=0)
    if labels:
        for title, y in heads:
            ax.text(0, y, title, transform=ax.get_yaxis_transform(), ha="right", va="center",
                    fontsize=7.6, fontweight="semibold", color=INK, clip_on=False)
    ax.spines["left"].set_visible(False)


def point(ax, x, y, run, filled=True, **kw):
    f = FAMILY[run]
    m = MARK[f]
    ax.scatter([x], [y], s=SIZE[m], marker=m, facecolor=COL[f] if filled else "white",
               edgecolor=COL[f], linewidth=1.0, zorder=4, **kw)


def ci(ax, t, y, run):
    ax.plot([t[1], t[2]], [y, y], color=COL[FAMILY[run]], lw=1.4, solid_capstyle="round", zorder=3)


# ------------------------------------------------------------------ Figure 1: the study
def study():
    fig, ax = plt.subplots(figsize=(W, 3.3))
    ax.set_xlim(-0.3, 100.3)
    ax.set_ylim(0, 50.8)
    ax.axis("off")

    def box(x, y, w, h, title, body, color=INK):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.9",
                                    fc="white", ec=color, lw=1.0, zorder=2))
        n = body.count("\n") + 1
        top = y + h / 2 + (2.3 + 2.75 * n) / 2
        ax.text(x + 1.3, top, title, fontsize=7.6, fontweight="semibold", va="top", color=color,
                zorder=3)
        ax.text(x + 1.3, top - 3.35, body, fontsize=7.1, va="top", color=INK, linespacing=1.27,
                zorder=3)

    def arrow(a, b):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=8, lw=1.0, color=SOFT,
                                     shrinkA=0, shrinkB=0, zorder=1))

    def line(xs, ys, **kw):
        ax.plot(xs, ys, color=SOFT, lw=1.0, zorder=1, solid_joinstyle="round", **kw)

    for x, t in ((0, "Models"), (23.5, "Compression"), (58.5, "Threshold"), (77, "Two tests")):
        ax.text(x, 50.6, t, fontsize=8, color=SOFT, va="top")
    box(0, 37.2, 18.5, 9.8, "Teacher, 7B", "fine-tuned on\nendoscopy VQA")
    box(0, 22.6, 18.5, 9.8, "Reference, 3B", "distilled from the\nteacher; 7.62 GB")
    arrow((9.2, 37.2), (9.2, 32.4))
    box(23.5, 37.8, 30, 9.2, "Quantization", "GPTQ, LLM.int8(), AWQ;\n4-bit during training",
        COL["quant"])
    box(23.5, 27.0, 30, 9.2, "Generic pruning + recovery", "magnitude, activation, Taylor,\n"
        "random, layer removal", COL["prune"])
    box(23.5, 18.6, 30, 6.8, "Clinical pruning + recovery", "our criterion and its ablations",
        COL["clin"])
    box(23.5, 10.2, 30, 6.8, "Native small model", "Qwen3-VL-2B, same distillation",
        COL["native"])
    for y in (42.4, 31.6, 22.0):
        line([18.5, 21, 21, 23.5], [27.5, 27.5, y, y])
    line([9.2, 9.2, 23.5], [22.6, 13.6, 13.6], ls=(0, (3, 2)))
    ax.text(10.2, 14.2, "not derived", fontsize=7, color=SOFT, va="bottom")
    box(58.5, 21.6, 14, 14, "Validation", "one per finding,\nat specificity\n0.95; then fixed")
    for y in (42.4, 31.6, 22.0, 13.6):
        line([53.5, 56, 56, 58.5], [y, y, 28.6, 28.6])
    box(77, 32.0, 23, 13.4, "Internal, one source", "3 findings, 226 images\n105 polyps, of which\n"
        "19 are small")
    box(77, 13.0, 23, 13.4, "PolypGen, 6 centres", "polyps only, 6,304 images\n2,769 polyps, of "
        "which\n1,424 are small")
    line([72.5, 74.7, 74.7, 77], [28.6, 28.6, 38.7, 38.7])
    line([72.5, 74.7, 74.7, 77], [28.6, 28.6, 19.7, 19.7])
    # the order of events
    ax.plot([0.8, 99.2], [5.0, 5.0], color=INK, lw=1.0, zorder=1)
    events = (("8 Nov 2026", "analysis plan frozen", 0.8, "left"),
              ("20 Nov", "stopping rule fires", 25.5, "center"),
              ("23\u201325 Dec", "PolypGen scored", 49, "center"),
              ("27 Dec", "results frozen", 72.5, "center"),
              ("27 Dec", "post hoc analyses", 99.2, "right"))
    for date, what, x, ha in events:
        ax.scatter([x], [5.0], s=16, color="white" if "post" in what else INK, edgecolor=INK,
                   linewidth=1.0, zorder=3)
        ax.text(x, 6.3, date, fontsize=7, color=SOFT, ha=ha, va="bottom")
        ax.text(x, 3.6, what, fontsize=7.1, color=INK, ha=ha, va="top")
    fig.subplots_adjust(0.005, 0.01, 0.995, 0.995)
    fig.savefig(FIG / "study.pdf")
    return fig


# ------------------------------------------------------------------ Figure 2: the loss
GROUPS2 = [("Quantization", ("W8", "INT8", "W4", "AWQ", "QAT")),
           ("Pruning, 30 %", ("MAG", "ACT", "TAY", "RND", "LAY", "CLI", "UNI")),
           ("Pruning, 45 %", ("ACT3", "CLI3"))]


def loss():
    pos, heads, bottom = layout(GROUPS2)
    fig, (a, b) = plt.subplots(1, 2, figsize=(W, 3.35), gridspec_kw={"width_ratios": [1.25, 1]})
    S, B = V.SHORT["Small"], V.SHORT["Bal"]
    r0, b0 = V.cell("E2", "ext", S), V.cell("E2", "ext", B)
    for m, y in pos.items():
        dr, db = V.cell(m, "ext", S) - r0, V.cell(m, "ext", B) - b0
        a.plot([dr, db], [y, y], color=COL[FAMILY[m]], lw=1.0, alpha=0.45, zorder=2)
        a.scatter([db], [y], s=26, marker="|", color=INK, linewidth=1.6, zorder=3)
        point(a, dr, y, m)
        if m in V.GAPS:
            t = V.comparison("ext", V.GAPS[m][0], "diff:drop_gap", V.GAPS[m][1])
            ci(b, t, y, m)
            point(b, t[0], y, m)
        else:  # the comparison step has no row for these two, so there is no interval
            gap = -dr / r0 + db / b0
            point(b, gap, y, m, filled=False)
    for ax in (a, b):
        ax.axvline(0, color=INK, lw=0.8, zorder=1)
    frame(a, pos, heads, bottom)
    frame(b, pos, heads, bottom, labels=False)
    a.set_xlim(-0.38, 0.11)
    a.set_xticks([-0.3, -0.2, -0.1, 0, 0.1])
    b.set_xlim(-0.25, 0.62)
    b.set_xticks([-0.2, 0, 0.2, 0.4, 0.6])
    a.set_xlabel("Change from the reference")
    b.set_xlabel("Extra loss of small polyps [95 % CI]")
    a.legend(handles=[Line2D([], [], marker="o", ls="", mfc=SOFT, mec=SOFT, ms=5,
                             label="small-polyp recall"),
                      Line2D([], [], marker="|", ls="", color=INK, ms=6, mew=1.6,
                             label="balanced accuracy")],
             loc="lower center", bbox_to_anchor=(0.45, 1.0), ncols=2, handletextpad=0.2,
             columnspacing=1.2)
    b.text(1.0, 1.018, "small polyps lose more than accuracy \u2192", transform=b.transAxes,
           fontsize=7.2, color=SOFT, ha="right", va="bottom")
    letter(fig, "a", 0.005)
    letter(fig, "b", 0.638)
    fig.subplots_adjust(0.235, 0.129, 0.985, 0.922, wspace=0.09)
    fig.savefig(FIG / "loss.pdf")
    return fig


# ------------------------------------------------------------------ Figure 3: cautious or blind
GROUPS3 = [("Quantization", ("W8", "INT8", "W4", "AWQ", "QAT")),
           ("Pruning, 30 %", ("MAG", "ACT", "TAY", "RND", "LAY", "CLI", "UNI")),
           ("Pruning, 45 %", ("ACT3", "CLI3")), ("Native small model", ("NAT", "NATQ"))]


def cautious():
    pos, heads, bottom = layout(GROUPS3)
    fig, (a, b) = plt.subplots(1, 2, figsize=(W, 3.65), gridspec_kw={"width_ratios": [1.45, 1]})
    S = V.SHORT["Small"]
    r0 = V.cell("E2", "ext", S)
    for m, y in pos.items():
        deployed, matched = V.cell(m, "ext", S) - r0, V.C["ext"][m][2]
        if abs(deployed - matched[0]) > 0.02:
            a.annotate("", xy=(matched[0], y - 0.0), xytext=(deployed, y), zorder=2,
                       arrowprops={"arrowstyle": "-", "color": COL[FAMILY[m]], "lw": 0.9,
                                   "alpha": 0.45, "ls": (0, (2, 1.5))})
        ci(a, matched, y, m)
        point(a, deployed, y, m, filled=False)
        point(a, matched[0], y, m)
        t = V.C["ext"][m][0]
        ci(b, t, y, m)
        point(b, t[0], y, m)
    for ax in (a, b):
        ax.axvline(0, color=INK, lw=0.8, zorder=1)
    frame(a, pos, heads, bottom)
    frame(b, pos, heads, bottom, labels=False)
    a.set_xlim(-0.38, 0.35)
    a.set_xticks([-0.3, -0.2, -0.1, 0, 0.1, 0.2, 0.3])
    b.set_xlim(-0.17, 0.2)
    b.set_xticks([-0.1, 0, 0.1])
    a.set_xlabel("Small-polyp recall, change from the reference")
    b.set_xlabel("AUROC of small polyps, change")
    a.legend(handles=[Line2D([], [], marker="o", ls="", mfc="white", mec=SOFT, ms=5,
                             label="deployed threshold"),
                      Line2D([], [], marker="o", ls="-", color=SOFT, ms=5, lw=1.4,
                             label="reference\u2019s specificity [95 % CI]")],
             loc="lower center", bbox_to_anchor=(0.43, 1.0), ncols=2, handletextpad=0.4,
             columnspacing=1.2, handlelength=1.4)
    letter(fig, "a", 0.005)
    letter(fig, "b", 0.668)
    fig.subplots_adjust(0.235, 0.120, 0.985, 0.926, wspace=0.08)
    fig.savefig(FIG / "cautious.pdf")
    return fig


# ------------------------------------------------------------------ Figure 4: per finding
GROUPS4 = [("Uncompressed", ("E0", "E2")), ("Quantization", ("W8", "INT8", "W4", "AWQ", "QAT")),
           ("Pruning, 30 %", ("MAG", "ACT", "TAY", "RND", "LAY", "CLI", "UNI")),
           ("Native small model", ("NAT",))]


def findings():
    pos, heads, bottom = layout(GROUPS4)
    fig, axes = plt.subplots(1, 4, figsize=(W, 3.5), gridspec_kw={"width_ratios": [1, 1, 1, 1.1]})
    for ax, key, title in zip(axes, ("polyp", "oesophagitis", "ulcerative_colitis"),
                              ("Polyp", "Oesophagitis", "Ulcerative colitis")):
        for m, y in pos.items():
            t = tuple(V.cell(m, "int", f"auroc:{key}", c) for c in ("value", "ci_low", "ci_high"))
            ci(ax, t, y, m)
            point(ax, t[0], y, m)
        ax.axvline(0.5, color=SOFT, lw=0.8, ls=(0, (3, 2)), zorder=1)
        ax.set_xlim(0.18, 1.04)
        ax.set_xticks([0.25, 0.5, 0.75, 1.0])
        ax.set_xticklabels([".25", ".5", ".75", "1"])
        ax.set_title(title, pad=5)
        frame(ax, pos, heads, bottom, labels=ax is axes[0])
    axes[1].set_xlabel("AUROC, internal test [95 % CI]")
    axes[0].text(0.51, bottom - 0.42, "chance", fontsize=7, color=SOFT, va="bottom", ha="left")
    ax = axes[3]
    arm = {"E2": "E2", "MAG": "E5_magnitude", "ACT": "E5_activation", "TAY": "E5_taylor",
           "RND": "E5R", "LAY": "E6", "CLI": "E7", "UNI": "E7U"}
    for m, y in pos.items():
        before = V.cell(m, "int", V.UC)
        if m in arm:
            after = V.recipe(arm[m], V.UC, "value_a")
            ax.plot([before, after], [y, y], color=COL[FAMILY[m]], lw=1.0, alpha=0.45, zorder=2)
            point(ax, after, y, m)
        point(ax, before, y, m, filled=False)
    ax.set_xlim(-0.06, 1.05)
    ax.set_xticks([0, 0.5, 1.0])
    ax.set_xticklabels(["0", ".5", "1"])
    ax.set_title("Ulcerative colitis", pad=5)
    ax.set_xlabel("Sensitivity")
    frame(ax, pos, heads, bottom, labels=False)
    fig.legend(handles=[Line2D([], [], marker="o", ls="", mfc="white", mec=SOFT, ms=5,
                               label="as registered"),
                        Line2D([], [], marker="o", ls="", mfc=SOFT, mec=SOFT, ms=5,
                               label="labelled probes added to the recovery data")],
               loc="upper right", bbox_to_anchor=(0.995, 1.0), ncols=2, handletextpad=0.1,
               columnspacing=1.0)
    letter(fig, "a", 0.005, 0.925)
    letter(fig, "b", 0.779, 0.925)
    fig.subplots_adjust(0.225, 0.124, 0.985, 0.859, wspace=0.13)
    fig.savefig(FIG / "findings.pdf")
    return fig


# ------------------------------------------------------------------ Figure 5: memory
def memory():
    fig, (a, b) = plt.subplots(1, 2, figsize=(W, 2.95), sharey=True)
    S = V.SHORT["Small"]
    runs = ("E2", "W8", "INT8", "W4", "AWQ", "QAT", "MAG", "ACT", "TAY", "RND", "LAY", "CLI", "UNI",
            "CLI1", "ACT3", "CLI3", "CQ", "NAT", "NATQ")
    r0 = V.cell("E2", "ext", S)
    P = {}
    for m in runs:
        x = V.cell(m, "eff", "peak_memory_bytes") / 1e9
        yd = V.cell(m, "ext", S)
        ym = r0 if m == "E2" else r0 + V.C["ext"][m][2][0]
        P[m] = (x, yd, ym)
        point(a, x, yd, m)
        point(b, x, ym, m)
    for ax in (a, b):
        ax.axhline(r0, color=INK, lw=0.7, ls=(0, (3, 2)), zorder=1)
        ax.set_xlim(1.7, 8.35)
        ax.set_ylim(0.27, 0.93)
        ax.set_yticks([0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
        ax.grid(axis="y", color=FAINT, lw=0.5)
        ax.set_axisbelow(True)
        ax.set_xlabel("Measured peak memory (GB)")
    a.set_ylabel("Small-polyp recall, PolypGen")
    a.set_title("At the deployed threshold", pad=6)
    b.set_title("At the reference\u2019s specificity (post hoc)", pad=6)

    def tag(ax, m, i, text, dx, dy, ha="left"):
        x, y = P[m][0], P[m][i]
        ax.annotate(text, (x, y), xytext=(x + dx, y + dy), fontsize=7, ha=ha, va="center",
                    color=COL[FAMILY[m]],
                    arrowprops={"arrowstyle": "-", "lw": 0.5, "color": COL[FAMILY[m]],
                                "shrinkA": 1, "shrinkB": 3})

    tag(a, "NAT", 1, "native 2B", 0.5, 0.05)
    tag(a, "NATQ", 1, "native 2B, 4-bit", -0.4, 0.135)
    tag(a, "QAT", 1, "4-bit, in training", -0.1, 0.065, "center")
    tag(a, "W8", 1, "8-bit", 0.55, 0.035)
    tag(a, "W4", 1, "4-bit", -0.4, -0.05, "right")
    tag(a, "ACT3", 1, "activation, 45 %", -0.35, -0.055, "right")
    tag(a, "CLI3", 1, "clinical, 45 %", -0.4, 0.0, "right")
    tag(a, "CQ", 1, "clinical, 30 %, 4-bit", -0.2, -0.075, "left")
    tag(a, "CLI1", 1, "clinical, 15 %", 0.1, -0.09, "center")
    tag(a, "E2", 1, "reference", 0.0, 0.07, "center")
    a.text(6.35, 0.405, "seven methods\nat 30 %", fontsize=7, color=SOFT, ha="center", va="top",
           linespacing=1.15)
    tag(b, "NAT", 2, "native 2B", 0.5, 0.02)
    tag(b, "NATQ", 2, "native 2B, 4-bit", 0.05, -0.075)
    tag(b, "W8", 2, "8-bit", 0.0, 0.07, "center")
    tag(b, "W4", 2, "4-bit", -0.1, 0.07, "center")
    tag(b, "CLI3", 2, "clinical, 45 %", -0.4, -0.03, "right")
    tag(b, "ACT3", 2, "activation, 45 %", -0.35, -0.025, "right")
    tag(b, "LAY", 2, "layer removal, 30 %", 0.12, -0.09)
    tag(b, "E2", 2, "reference", 0.0, 0.07, "center")
    fig.legend(handles=[Line2D([], [], marker=MARK[f], ls="", mfc=COL[f], mec=COL[f],
                               ms=8 if f == "native" else 5.2, label=t) for f, t in
                        (("quant", "quantized"), ("qat", "quantized in training"),
                         ("prune", "generic pruning"), ("clin", "clinical pruning"),
                         ("native", "native small model"))],
               loc="lower center", bbox_to_anchor=(0.53, 0.0), ncols=5, handletextpad=0.1,
               columnspacing=1.3)
    letter(fig, "a", 0.005)
    letter(fig, "b", 0.522)
    fig.subplots_adjust(0.075, 0.235, 0.99, 0.915, wspace=0.09)
    fig.savefig(FIG / "memory.pdf")
    return fig


# ------------------------------------------------------------------ Figure 6: the mask audit
def mask():
    fig, (a, b) = plt.subplots(1, 2, figsize=(W, 2.9), gridspec_kw={"width_ratios": [1, 1.05]})
    prefix = {"E5": "prune", "E6": "prune", "E3": "quant", "E9": "quant", "E4": "qat", "E7": "clin",
              "E8": "clin", "A1": "clin", "A2": "clin", "A3": "clin", "A4": "clin", "A5": "clin",
              "A6": "clin", "E1": "ref", "E0": "ref", "E2": "ref"}
    for run, r in V.audit.items():
        name = run.split(" ")[0]
        key = "native" if name.startswith("E10") else prefix[name[:2]]
        m = MARK[key]
        a.scatter([float(r["plain_original_yes_rate"])], [float(r["plain_lesion_mask_effect"])],
                  s=SIZE[m] * 0.8, marker=m, facecolor=COL[key], edgecolor="white", linewidth=0.5,
                  zorder=3)
    a.set_xlabel("Lesion images answered \u201cyes\u201d (plain answer)")
    a.set_ylabel("Lesion-mask effect, plain answer")
    a.set_xlim(-0.04, 0.93)
    a.set_ylim(-0.04, 0.62)
    a.grid(color=FAINT, lw=0.5)
    a.set_axisbelow(True)
    zeros = sum(float(r["plain_original_yes_rate"]) == 0 for r in V.audit.values())
    a.annotate(f"{zeros} models never say \u201cyes\u201d,\nso no answer can flip", (0.0, 0.0),
               xytext=(0.1, 0.235), fontsize=7.2, color=SOFT, va="bottom",
               bbox={"fc": "white", "ec": "none", "pad": 1.0},
               arrowprops={"arrowstyle": "-", "lw": 0.6, "color": SOFT, "shrinkB": 4})
    fig.legend(handles=[Line2D([], [], marker=MARK[f], ls="", mfc=COL[f], mec=COL[f],
                               ms=8 if f == "native" else 5, label=t) for f, t in
                        (("ref", "uncompressed"), ("quant", "quantized"),
                         ("qat", "quantized in training"), ("prune", "generic pruning"),
                         ("clin", "clinical pruning"), ("native", "native 2B"))],
               loc="lower center", bbox_to_anchor=(0.5, 0.0), ncols=6, handletextpad=0.1,
               columnspacing=1.1)
    order = (("E2", "E2 seed0"), ("MAG", "E5:magnitude@B2 seed0"), ("ACT", "E5:activation@B2 seed0"),
             ("TAY", "E5:taylor@B2 seed0"), ("RND", "E5R@B2 seed0"), ("LAY", "E6@B2 seed0"),
             ("CLI", "E7@B2 seed0"), ("UNI", "E7U@B2 seed0"), ("NAT", "E10 seed0"))
    for i, (m, run) in enumerate(order):
        r = V.audit[run]
        t = tuple(float(r[c]) for c in ("op_lesion_mask_effect", "op_lesion_mask_effect_ci_low",
                                        "op_lesion_mask_effect_ci_high"))
        b.axhline(i, color=FAINT, lw=0.5, zorder=0)
        ci(b, t, i, m)
        point(b, t[0], i, m)
        point(b, float(r["plain_lesion_mask_effect"]), i, m, filled=False)
    b.axvline(0, color=INK, lw=0.8, zorder=1)
    b.set_yticks(range(len(order)))
    b.set_yticklabels([NAME[m] for m, _ in order])
    b.set_ylim(len(order) - 0.4, -0.7)
    b.set_xlim(-0.05, 0.75)
    b.spines["left"].set_visible(False)
    b.set_xlabel("Lesion-mask effect")
    b.legend(handles=[Line2D([], [], marker="o", ls="", mfc="white", mec=SOFT, ms=5,
                             label="plain answer"),
                      Line2D([], [], marker="o", ls="-", color=SOFT, ms=5, lw=1.4,
                             label="fitted threshold [95 % CI]")],
             loc="lower center", bbox_to_anchor=(0.42, 0.995), ncols=2, handletextpad=0.4,
             columnspacing=1.1, handlelength=1.4)
    letter(fig, "a", 0.005)
    letter(fig, "b", 0.448)
    fig.subplots_adjust(0.075, 0.245, 0.985, 0.915, wspace=0.52)
    fig.savefig(FIG / "mask.pdf")
    return fig


# ------------------------------------------------------------------ appendix: two explanations
def canvas(height):
    fig, ax = plt.subplots(figsize=(W, height))
    ax.set_xlim(-0.3, 100.3)
    ax.set_ylim(0, 100.6 * height / W)  # one unit is as long in x as in y
    ax.set_aspect("equal")
    ax.axis("off")
    fig.subplots_adjust(0.002, 0.005, 0.998, 0.995)
    return fig, ax


def card(ax, x, y, w, h, color, fc="white"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.9", fc=fc,
                                ec=color, lw=1.0, zorder=2))


def step(ax, a, b, color=SOFT):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=8, lw=1.0, color=color,
                                 shrinkA=0, shrinkB=0, zorder=4))


def view(ax, x, y, r, patch=None):
    """A drawn endoscopic view with one polyp; ``patch`` covers the polyp or a place beside it."""
    ax.add_patch(Circle((x, y), r, fc="#F1C9BC", ec=INK, lw=1.0, zorder=3))
    for k, c in ((0.70, "#E8B3A3"), (0.44, "#DD9C8B"), (0.20, "#B96F60")):
        ax.add_patch(Circle((x + 0.10 * r, y + 0.12 * r), k * r, fc=c, ec="none", zorder=3))
    polyp, beside = (x - 0.42 * r, y - 0.36 * r), (x + 0.48 * r, y - 0.40 * r)
    ax.add_patch(Ellipse(polyp, 0.50 * r, 0.40 * r, fc="#C8500A", ec=INK, lw=0.8, zorder=4))
    if patch:
        ax.add_patch(Ellipse(polyp if patch == "polyp" else beside, 0.50 * r, 0.40 * r,
                             fc="#8A8D93", ec=INK, lw=0.8, zorder=5))


def method():
    fig, ax = canvas(2.15)
    top, w, gap, color = 32.9, 17.6, 3.0, COL["clin"]
    x = [i * (w + gap) for i in range(5)]
    for i, title in enumerate(("Ask", "Switch off", "Score", "Remove", "Recover")):
        card(ax, x[i], 0.4, w, top - 0.8, color)
        ax.text(x[i] + 1.3, top - 1.9, f"{i + 1}  {title}", fontsize=7.8, fontweight="semibold",
                color=color, va="top", zorder=3)
        if i:
            step(ax, (x[i] - gap + 0.3, 16.5), (x[i] - 0.3, 16.5))

    def words(i, y, text, **kw):
        ax.text(x[i] + w / 2, y, text, **{**dict(fontsize=7.1, ha="center", va="center", color=INK,
                                                 linespacing=1.3, zorder=3), **kw})

    view(ax, x[0] + w / 2, 21.8, 5.0)
    words(0, 12.0, "\u201cIs there a polyp\nin this image?\u201d")
    words(0, 4.8, "how likely is the\ncorrect answer?", color=SOFT)
    for k in range(6):  # the units, one of them off
        off = k == 3
        ax.add_patch(FancyBboxPatch((x[1] + 3.3, 24.6 - 2.35 * k), w - 6.6, 1.5,
                                    boxstyle="round,pad=0,rounding_size=0.3", zorder=3, lw=0.8,
                                    fc="white" if off else "#C9B3D2", ec=color,
                                    ls=(0, (2, 1.5)) if off else "-"))
    words(1, 4.8, "one part at a time,\nthen ask again", color=SOFT)
    words(2, 22.8, "drop in the\ncorrect answer")
    words(2, 17.6, "\u00d7", fontsize=8.5)
    words(2, 12.4, "weight of\nthe finding")
    words(2, 4.8, "higher if rare or\ntreated at once", color=SOFT)
    for k, h in enumerate((1.6, 2.6, 3.8, 6.2, 8.8, 11.4)):  # units in the order of their score
        gone = k < 2
        ax.add_patch(Rectangle((x[3] + 2.4 + 2.2 * k, 13.0), 1.6, h, zorder=3, lw=0.8, ec=color,
                               fc="white" if gone else "#C9B3D2",
                               ls=(0, (2, 1.5)) if gone else "-"))
    ax.plot([x[3] + 1.8, x[3] + w - 1.8], [13.0, 13.0], color=INK, lw=0.8, zorder=4)
    words(3, 10.8, "score per parameter", fontsize=7)
    words(3, 4.8, "lowest first, until the\nmemory target is met", color=SOFT)
    card(ax, x[4] + 2.2, 21.2, w - 4.4, 5.0, INK)
    words(4, 23.7, "teacher")
    step(ax, (x[4] + w / 2, 21.0), (x[4] + w / 2, 17.4))
    card(ax, x[4] + 2.2, 12.2, w - 4.4, 5.0, color)
    words(4, 14.7, "pruned model")
    words(4, 4.8, "the same training for\nevery pruned model", color=SOFT)
    fig.savefig(FIG / "method.pdf")
    return fig


def maskidea():
    fig, ax = canvas(1.95)
    r, y = 8.0, 17.4
    for x, title, note, patch in (
            (9.5, "Original", "the model answers\n\u201cyes\u201d or \u201cno\u201d", None),
            (33.5, "Polyp covered", "how often does\nthe answer flip?", "polyp"),
            (57.5, "Other place covered", "how often does\nthe answer flip?", "beside")):
        ax.text(x, 29.4, title, fontsize=7.8, fontweight="semibold", ha="center", va="top")
        view(ax, x, y, r, patch)
        ax.text(x, 7.2, note, fontsize=7.1, ha="center", va="top", linespacing=1.3)
    card(ax, 73.5, 5.8, 26.3, 21.6, INK)
    ax.text(86.65, 25.4, "Lesion-mask effect", fontsize=7.8, fontweight="semibold", ha="center",
            va="top", zorder=3)
    ax.text(86.65, 18.0, "flips, polyp covered\n\u2212 flips, other place covered", fontsize=7.1,
            ha="center", va="center", linespacing=1.45, zorder=3)
    ax.text(86.65, 9.9, "large: the answer\ndepends on the polyp", fontsize=7.1, ha="center",
            va="center", color=SOFT, linespacing=1.3, zorder=3)
    step(ax, (66.6, y), (73.1, y))
    fig.savefig(FIG / "maskidea.pdf")
    return fig


style()
FIGURES = {"study": study, "loss": loss, "cautious": cautious, "findings": findings,
           "memory": memory, "mask": mask, "method": method, "maskidea": maskidea}
if __name__ == "__main__":
    for name, draw in FIGURES.items():
        plt.close(draw())
        print(name)
