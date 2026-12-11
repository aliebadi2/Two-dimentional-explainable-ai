"""Figures for paper v5. Same verified numbers; cleaner Figure 2."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

HERE = Path(__file__).resolve().parent
DATA = json.loads((HERE / "results" / "verified_numbers.json").read_text(encoding="utf-8"))
FIG = HERE.parent / "figures_v5"
FIG.mkdir(exist_ok=True)

NAVY = "#1f3a5f"
TEAL = "#2a9d8f"
ORANGE = "#d55e00"
GOLD = "#e69f00"
GREY = "#5f6b7a"
LIGHT = "#eef2f7"
PALE_TEAL = "#e6f3f0"
PALE_ORANGE = "#fbe9e2"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.6,
    "axes.labelsize": 8.6,
    "axes.titlesize": 9.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": "#e2e7ed",
    "grid.linewidth": 0.6,
    "legend.frameon": False,
    "savefig.dpi": 300,
})


def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight", facecolor="white")
    fig.savefig(FIG / f"{name}.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", name)


def row(k, m, scheme):
    for r in DATA[scheme]:
        if r["k"] == k and r["m"] == m:
            return r
    raise KeyError((scheme, k, m))


def box(ax, x, y, w, h, text, fc=LIGHT, ec=NAVY, fs=7.5, lw=0.9):
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.006,rounding_size=0.012",
        linewidth=lw, edgecolor=ec, facecolor=fc,
    ))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fs, linespacing=1.22, color="#17202a")


def arrow(ax, x1, y1, x2, y2, color=GREY, lw=0.9):
    ax.add_patch(FancyArrowPatch(
        (x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=8,
        linewidth=lw, color=color, shrinkA=0, shrinkB=0,
    ))


# ---------------------------------------------------------------- Figure 1
def fig1():
    comp = DATA["components"]
    fusion = DATA["fusion"]
    base = DATA["baseline"]["all"]["triple"][0]
    s6 = row(5, 1, "separate")["all"]["triple"][0]
    s9 = row(8, 1, "separate")["all"]["triple"][0]
    s26 = row(8, 1, "separate")["2026"]["triple"][0]

    fig, axes = plt.subplots(
        1, 3, figsize=(7.6, 3.05),
        gridspec_kw={"width_ratios": [1.30, 1.00, 1.05]},
    )

    # (a) the target is a cell
    ax = axes[0]
    n_ch, n_band = 42, 17
    for i in range(n_ch):
        for j in range(n_band):
            fc = "#f2a07b" if (i == 26 and j == 8) else ("#f4f6f8" if j % 2 == 0 else "#eef1f5")
            ax.add_patch(Rectangle((i, j), 1, 1, facecolor=fc,
                                   edgecolor="#aeb9c6", linewidth=0.35))
    ax.add_patch(Rectangle((26, 8), 1, 1, fill=False,
                           edgecolor=ORANGE, linewidth=1.5))
    ax.set_xlim(0, n_ch)
    ax.set_ylim(0, 20)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xlabel("42 channels", labelpad=5)
    ax.set_ylabel("17 bands / frames", labelpad=2)
    ax.annotate(
        "one cell\n(channel c, band b)",
        xy=(27.0, 9.0), xytext=(30.0, 18.6),
        fontsize=7.2, color=ORANGE,
        arrowprops=dict(arrowstyle="-", color=ORANGE, lw=0.9),
        ha="left", va="center",
        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.9),
    )
    ax.text(
        0.02, 0.97, "chance = 1/714 = 0.0014",
        transform=ax.transAxes, fontsize=7.0, color=GREY,
        va="top", ha="left",
        bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.9),
    )
    ax.set_title("(a) One cell in 42 × 17", pad=8)

    # (b) fusion dilutes in both directions
    ax = axes[1]
    labels = [
        "region map\nalone",
        "region map\n+5% channel",
        "channel map\nalone",
        "channel map\n+100% region",
    ]
    vals = [
        fusion["sx_alone"]["cell_aup"],
        fusion["weighted_product_a0.05"],
        comp["cl_channel_aup3"],
        comp["sx_channel_sum_aup3"],
    ]
    colors = [TEAL, ORANGE, NAVY, ORANGE]
    ypos = np.array([3, 2, 1, 0])
    ax.barh(ypos, vals, color=colors, height=0.58)
    ax.set_yticks(ypos)
    ax.set_yticklabels(labels, fontsize=7.4)
    ax.set_xlim(0, 1.0)
    ax.set_xlabel("AUP@3", labelpad=2)
    ax.invert_yaxis()
    for y, v in zip(ypos, vals):
        ax.text(v + 0.018, y, f"{v:.3f}", va="center", fontsize=7.2, color="#17202a")
    ax.set_title("(b) Fusion dilutes", pad=5)

    # (c) separate arbitration recovers the cell
    ax = axes[2]
    labels = ["no\narb.", "+6", "+9", "2026\n+9"]
    vals = [base, s6, s9, s26]
    colors = [GREY, TEAL, NAVY, ORANGE]
    xpos = np.arange(4)
    ax.bar(xpos, vals, color=colors, width=0.62)
    ax.set_xticks(xpos)
    ax.set_xticklabels(labels, fontsize=7.4)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("channel × band cell", labelpad=2)
    for x, v in zip(xpos, vals):
        ax.text(x, v + 0.025, f"{v:.3f}", ha="center", fontsize=7.2)
    ax.text(
        0.03, 0.96, "chance 0.0014\n237–578× chance",
        transform=ax.transAxes, fontsize=7.0, color=GREY,
        va="top", ha="left",
    )
    ax.set_title("(c) Arbitration recovers", pad=5)

    fig.tight_layout(w_pad=1.1)
    save(fig, "fig1_teaser")


# ---------------------------------------------------------------- Figure 2
def fig2():
    fig, axes = plt.subplots(
        2, 1, figsize=(7.6, 3.6),
        gridspec_kw={"height_ratios": [1.0, 1.0], "hspace": 0.38},
    )

    # (a) market/substrate
    ax = axes[0]
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    box(ax, 0.01, 0.57, 0.21, 0.30, "TSETMC\nindex · 455 stocks\n52 local indices", fs=7.0)
    box(ax, 0.01, 0.30, 0.21, 0.20, "TGJU\nFX · gold", fs=7.1)
    box(ax, 0.01, 0.04, 0.21, 0.20, "Sentiment data\nPersian news", fs=7.1)
    box(ax, 0.29, 0.27, 0.19, 0.39, "daily build\n4,272 × 215", fs=7.4)
    box(ax, 0.55, 0.18, 0.24, 0.57,
        "42 channels\n12 price · 4 sentiment\n16 breadth · 10 index", fs=7.0)
    box(ax, 0.55, 0.04, 0.24, 0.11, "3 calendar channels", fs=7.0, fc=PALE_TEAL, ec=TEAL)
    box(ax, 0.85, 0.29, 0.14, 0.35, "frozen\nmodel\n42 × 48", fs=7.2, fc=PALE_TEAL, ec=TEAL)
    for y in (0.72, 0.40, 0.14):
        arrow(ax, 0.22, y, 0.29, 0.47)
    arrow(ax, 0.48, 0.47, 0.55, 0.52)
    arrow(ax, 0.79, 0.52, 0.85, 0.47)
    arrow(ax, 0.79, 0.10, 0.85, 0.34, color=TEAL)
    ax.set_title("(a) Market data and the 42-channel substrate", pad=4, loc="left", fontsize=9.0)

    # (b) sentiment pipeline + audit
    ax = axes[1]
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    box(ax, 0.01, 0.30, 0.21, 0.36, "692,669 articles\n5,099 issues\n4,064 days", fs=7.1)
    box(ax, 0.27, 0.30, 0.22, 0.36, "daily batch\nGLM-5.3-Flash\nIran-specific prompt", fs=7.0)
    box(ax, 0.54, 0.30, 0.21, 0.36, "tone 0–100\nnarrative\narticle weights", fs=7.1)
    box(ax, 0.80, 0.30, 0.19, 0.36, "4 sentiment\nchannels", fs=7.2, fc=PALE_TEAL, ec=TEAL)
    arrow(ax, 0.22, 0.48, 0.27, 0.48)
    arrow(ax, 0.49, 0.48, 0.54, 0.48)
    arrow(ax, 0.75, 0.48, 0.80, 0.48)
    ax.set_title("(b) Persian news and the sentiment channel", pad=4, loc="left", fontsize=9.0)

    save(fig, "fig2_data")


# ---------------------------------------------------------------- Figure 3
def fig3():
    fig, ax = plt.subplots(figsize=(7.6, 3.25))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    box(ax, 0.01, 0.38, 0.17, 0.40, "frozen\nforecaster\n13,793 params\n42 × 48 input", fs=7.0)
    box(ax, 0.22, 0.32, 0.17, 0.52,
        "exact keys\nchannel 42\npatch 504\nsnapshot 42\nlast patch 168\nregion 378–1,638", fs=6.8)
    box(ax, 0.43, 0.55, 0.17, 0.25, "SpectralX\nregion map", fs=7.2, fc=PALE_TEAL, ec=TEAL)
    box(ax, 0.43, 0.25, 0.17, 0.25, "ContraLSP\nchannel map", fs=7.2, fc="#f7f1dc", ec=GOLD)
    box(ax, 0.64, 0.38, 0.17, 0.40,
        "separate\narbitration\nk channels\n+ 1 band", fs=7.1, fc=PALE_ORANGE, ec=ORANGE)
    box(ax, 0.85, 0.38, 0.14, 0.40, "cell\n+ card", fs=7.4, fc=PALE_TEAL, ec=TEAL)

    arrow(ax, 0.18, 0.58, 0.22, 0.58)
    arrow(ax, 0.39, 0.62, 0.43, 0.68, color=TEAL)
    arrow(ax, 0.39, 0.54, 0.43, 0.38, color=GOLD)
    arrow(ax, 0.60, 0.68, 0.64, 0.62, color=TEAL)
    arrow(ax, 0.60, 0.38, 0.64, 0.48, color=GOLD)
    arrow(ax, 0.81, 0.58, 0.85, 0.58, color=ORANGE)

    ax.plot([0.04, 0.96], [0.19, 0.19], color=GREY, lw=0.8, ls=":")
    ax.text(
        0.50, 0.11,
        "grade every claim: AUP@3 · 200-draw permutation null · oracle aggregation · 10,000-draw day bootstrap",
        ha="center", va="center", fontsize=7.2, color=GREY,
    )
    ax.text(0.50, 0.03, "The two explainers are not interchangeable; the arbitration spends the budget on the axis that is failing.",
            ha="center", va="center", fontsize=7.0, color=NAVY)
    save(fig, "fig3_protocol")


# ---------------------------------------------------------------- Figure 4
def fig4():
    fig, ax = plt.subplots(figsize=(7.2, 2.95))

    sep = sorted([
        (r["budget"], r["all"]["triple"][0], r["all"]["triple"][1], r["all"]["triple"][2])
        for r in DATA["separate"] if r["m"] == 1
    ], key=lambda p: p[0])
    joint_points = {(1, 1), (2, 1), (2, 2), (2, 3), (3, 3), (5, 5)}
    joint = sorted([
        (r["budget"], r["all"]["triple"][0], r["all"]["triple"][1], r["all"]["triple"][2])
        for r in DATA["joint"] if (r["k"], r["m"]) in joint_points
    ], key=lambda p: p[0])
    band = sorted([
        (r["budget"], r["all"]["triple"][0], r["all"]["triple"][1], r["all"]["triple"][2])
        for r in DATA["separate"] if r["k"] == 1
    ], key=lambda p: p[0])

    def draw(points, color, marker, label, ls="-"):
        x = np.array([p[0] for p in points], dtype=float)
        y = np.array([p[1] for p in points], dtype=float)
        lo = np.array([p[2] for p in points], dtype=float)
        hi = np.array([p[3] for p in points], dtype=float)
        ax.fill_between(x, lo, hi, color=color, alpha=0.13, linewidth=0)
        ax.plot(x, y, color=color, marker=marker, lw=1.5, ms=4.4, ls=ls, label=label)

    draw(sep, NAVY, "o", "separate")
    draw(joint, ORANGE, "s", "joint")
    draw(band, TEAL, "^", "bands only", ls="--")

    ax.axvline(6, color=GREY, lw=0.8, ls=":")
    ax.annotate("0.696", (6, 0.696), xytext=(7.1, 0.735), fontsize=7.2, color=NAVY,
                arrowprops=dict(arrowstyle="-", color=NAVY, lw=0.7))
    ax.annotate("0.267", (6, 0.267), xytext=(7.1, 0.235), fontsize=7.2, color=ORANGE,
                arrowprops=dict(arrowstyle="-", color=ORANGE, lw=0.7))
    ax.text(9.2, 0.50, "same 6 occlusions\n0.696 vs 0.267", fontsize=7.0, color=GREY)

    ax.annotate("0.748", (9, 0.748), xytext=(10.2, 0.78), fontsize=7.2, color=NAVY)
    ax.annotate("0.220", (9, 0.220), xytext=(10.2, 0.19), fontsize=7.2, color=ORANGE)

    ax.set_xlabel("exact occlusions per day", labelpad=2)
    ax.set_ylabel("channel × band cell", labelpad=2)
    ax.set_xlim(0, 26)
    ax.set_ylim(0.15, 0.85)
    ax.set_xticks([0, 2, 4, 6, 8, 10, 15, 20, 25])
    ax.text(0.02, 0.96, "separate", transform=ax.transAxes, color=NAVY, fontsize=7.2, va="top")
    ax.text(0.02, 0.89, "joint", transform=ax.transAxes, color=ORANGE, fontsize=7.2, va="top")
    ax.text(0.02, 0.82, "bands only", transform=ax.transAxes, color=TEAL, fontsize=7.2, va="top")

    fig.tight_layout()
    save(fig, "fig4_budget")


# ---------------------------------------------------------------- Figure 5
def fig5():
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.05), sharey=True)
    ks = [1, 2, 3, 5, 8]

    def vals(scheme, window):
        return [row(k, 1, scheme)[window]["triple"] for k in ks]

    for ax, window, title in [
        (axes[0], "all", "(a) Full sample: 322 days"),
        (axes[1], "2026", "(b) 2026 slice: 94 days"),
    ]:
        for scheme, color, marker, label, ls, offset in [
            ("separate", NAVY, "o", "channel × band", "-", (4, 6)),
            ("time", TEAL, "s", "channel × time frame", "--", (4, -13)),
        ]:
            rows = vals(scheme, window)
            y = np.array([r[0] for r in rows])
            lo = np.array([r[1] for r in rows])
            hi = np.array([r[2] for r in rows])
            ax.fill_between(ks, lo, hi, color=color, alpha=0.07, linewidth=0)
            ax.plot(ks, y, color=color, marker=marker, lw=1.4, ms=4.2, ls=ls, label=label)
            ax.annotate(f"{y[-1]:.3f}", (ks[-1], y[-1]), xytext=offset,
                        textcoords="offset points", fontsize=7.0, color=color)
        ax.set_xlabel("channel candidates k (one band/frame)", labelpad=2)
        ax.set_xticks(ks)
        ax.set_xlim(0.7, 8.8)
        ax.set_ylim(0.28, 0.90)
        ax.set_title(title, pad=5)
    axes[0].set_ylabel("channel × band/frame cell", labelpad=2)
    axes[0].legend(loc="lower right", fontsize=7.0)
    fig.tight_layout(w_pad=1.4)
    save(fig, "fig5_transfer")


if __name__ == "__main__":
    fig1()
    fig2()
    fig3()
    fig4()
    fig5()
