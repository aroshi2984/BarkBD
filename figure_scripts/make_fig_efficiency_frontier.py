#!/usr/bin/env python3
"""
Generate fig_efficiency_frontier.pdf for the BarkNet-Lite / BarkBD paper.

Panel (a): test accuracy against multiply-accumulate cost (log axis).
Panel (b): test accuracy against total parameter count (log axis).
Both panels draw the empirical Pareto staircase so that the position of
BarkNet-Lite relative to the frontier is unambiguous.

Usage
-----
    python make_fig_efficiency_frontier.py SRC_DIR DST_DIR [--png] [--jpg]

SRC_DIR must contain:
    efficiency_baselines.csv      model, params, macs_M, flops_M, size_fp32_MB
    efficiency_Bark_Model.csv     one row, total_params / macs_M / ...

DST_DIR receives fig_efficiency_frontier.pdf (and .png/.jpg if requested).
"""

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

# ======================================================================
# LAYOUT CONSTANTS -- tune these, nothing below needs editing
# ======================================================================

FIG_W_IN = 7.16          # full text width of the elsarticle 5p layout
FIG_H_IN = 2.85
DPI_RASTER = 400

FONT_FAMILY = "serif"
FS_TICK = 7.5
FS_LABEL = 8.5
FS_ANNOT = 6.6           # model name labels inside the axes
FS_PANEL = 9.5           # the (a) / (b) panel tags
FS_LEGEND = 7.0

MS_BASELINE = 42         # scatter marker area, baselines
MS_OURS = 210            # scatter marker area, proposed model (star)
LW_PARETO = 1.1
LW_ERRBAR = 0.9
GRID_LW = 0.4
GRID_ALPHA = 0.55

C_BASELINE = "#4C72B0"
C_OURS = "#C44E52"
C_PARETO = "#808080"
C_GRID = "#BFBFBF"

Y_LIM = (93.0, 99.6)     # accuracy axis, percent
X_LIM_MACS = (130.0, 4600.0)     # panel (a) x range, leaves room for labels
X_LIM_PARAMS = (1.60, 40.0)       # panel (b) x range
PANEL_TAG_XY = (-0.155, 1.04)   # axes-fraction position of "(a)" / "(b)"
SUBPLOT_ADJUST = dict(left=0.085, right=0.995, top=0.95,
                      bottom=0.155, wspace=0.20)

# Per-model label offsets in points (dx, dy) and horizontal alignment.
# Adjust these if a label collides after changing the figure size.
OFFSETS_MACS = {
    "MNV4-Hyb-M":      (0, 8, "center"),
    "EffNetV2-S":      (-6, 4, "right"),
    "EffFormerV2-S0":  (-6, 4, "right"),
    "EffFormerV2-S1":  (-5, 5, "right"),
    "MobileViTv2-1.0": (0, 8, "center"),
    "EffNetV2-B0":     (4, -9, "left"),
    "MNV4-Conv-S":     (0, 9, "center"),
    "MobileViT-S":     (6, -1, "left"),
    "GhostNetV2-1.0":  (6, -8, "left"),
    "BarkNet-Lite":    (8, -6, "left"),
}
OFFSETS_PARAMS = {
    "MNV4-Hyb-M":      (0, 8, "center"),
    "EffNetV2-S":      (-6, 4, "right"),
    "EffFormerV2-S0":  (6, 2, "left"),
    "EffFormerV2-S1":  (5, 5, "left"),
    "MobileViTv2-1.0": (0, 8, "center"),
    "EffNetV2-B0":     (5, -8, "left"),
    "MNV4-Conv-S":     (-6, 2, "right"),
    "MobileViT-S":     (6, 0, "left"),
    "GhostNetV2-1.0":  (5, -7, "left"),
    "BarkNet-Lite":    (8, -7, "left"),
}

# ======================================================================
# DATA
# ======================================================================

# Test accuracies of the fine-tuned baselines on the BarkBD test split.
# These come from the training logs, not from the efficiency exports, and
# must stay in step with Table 5 of the manuscript.
BASELINE_ACC = {
    "mobilenetv4_hybrid_medium": 98.93,
    "tf_efficientnetv2_s":       98.09,
    "efficientformerv2_s0":      98.09,
    "efficientformerv2_s1":      97.25,
    "mobilevitv2_100":           97.25,
    "tf_efficientnetv2_b0":      97.11,
    "mobilenetv4_conv_small":    96.88,
    "mobilevit_s":               95.58,
    "ghostnetv2_100":            93.72,
}

SHORT_NAME = {
    "mobilenetv4_hybrid_medium": "MNV4-Hyb-M",
    "tf_efficientnetv2_s":       "EffNetV2-S",
    "efficientformerv2_s0":      "EffFormerV2-S0",
    "efficientformerv2_s1":      "EffFormerV2-S1",
    "mobilevitv2_100":           "MobileViTv2-1.0",
    "tf_efficientnetv2_b0":      "EffNetV2-B0",
    "mobilenetv4_conv_small":    "MNV4-Conv-S",
    "mobilevit_s":               "MobileViT-S",
    "ghostnetv2_100":            "GhostNetV2-1.0",
}

# Five-seed mean and standard deviation of the proposed model.
OURS_ACC = 96.64
OURS_SD = 0.66
OURS_NAME = "BarkNet-Lite"


def load(src):
    base = pd.read_csv(os.path.join(src, "efficiency_baselines.csv"))
    ours = pd.read_csv(os.path.join(src, "efficiency_Bark_Model.csv")).iloc[0]

    base["name"] = base["model"].map(SHORT_NAME)
    base["acc"] = base["model"].map(BASELINE_ACC)
    base["params_M"] = base["params"] / 1e6
    if base["acc"].isna().any():
        missing = base.loc[base["acc"].isna(), "model"].tolist()
        raise ValueError(f"no accuracy recorded for: {missing}")

    ours_row = {
        "name": OURS_NAME,
        "acc": OURS_ACC,
        "params_M": ours["total_params"] / 1e6,
        "macs_M": float(ours["macs_M"]),
        "size_fp32_MB": float(ours["tflite_fp32_MB"]),
    }
    return base, ours_row


def pareto(points):
    """Return the staircase of points not dominated on (low x, high y)."""
    front, best = [], -float("inf")
    for x, y in sorted(points):
        if y > best:
            front.append((x, y))
            best = y
    return front


def draw_panel(ax, xs, names, accs, ours_x, ours_acc, xlabel, offsets, xlim):
    front = pareto(list(zip(xs, accs)) + [(ours_x, ours_acc)])
    fx = [p[0] for p in front]
    fy = [p[1] for p in front]
    # extend the staircase to the right edge so it reads as a frontier
    ax.step(fx + [xlim[1]], fy + [fy[-1]],
            where="post", color=C_PARETO, lw=LW_PARETO, ls="--",
            zorder=1, label="Pareto frontier")

    ax.scatter(xs, accs, s=MS_BASELINE, c=C_BASELINE, marker="o",
               edgecolors="white", linewidths=0.5, zorder=3,
               label="ImageNet-pre-trained")
    ax.errorbar(ours_x, ours_acc, yerr=OURS_SD, fmt="none",
                ecolor=C_OURS, elinewidth=LW_ERRBAR, capsize=2.2, zorder=4)
    ax.scatter([ours_x], [ours_acc], s=MS_OURS, c=C_OURS, marker="*",
               edgecolors="white", linewidths=0.5, zorder=5,
               label=f"{OURS_NAME} (from scratch)")

    for x, y, n in list(zip(xs, accs, names)) + [(ours_x, ours_acc, OURS_NAME)]:
        dx, dy, ha = offsets.get(n, (5, 4, "left"))
        ax.annotate(n, (x, y), textcoords="offset points", xytext=(dx, dy),
                    fontsize=FS_ANNOT, ha=ha, va="center",
                    color=C_OURS if n == OURS_NAME else "black",
                    zorder=6)

    ax.set_xscale("log")
    ax.set_xlim(*xlim)
    ax.set_xlabel(xlabel, fontsize=FS_LABEL)
    ax.set_ylim(*Y_LIM)
    ax.grid(True, which="major", lw=GRID_LW, alpha=GRID_ALPHA,
            color=C_GRID, zorder=0)
    ax.tick_params(labelsize=FS_TICK)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", help="folder holding the efficiency CSV exports")
    ap.add_argument("dst", help="folder to write the figure into")
    ap.add_argument("--png", action="store_true", help="also write PNG")
    ap.add_argument("--jpg", action="store_true", help="also write JPG")
    args = ap.parse_args()

    os.makedirs(args.dst, exist_ok=True)
    base, ours = load(args.src)

    plt.rcParams.update({
        "font.family": FONT_FAMILY,
        "pdf.fonttype": 42,      # embed as TrueType, keeps text selectable
        "ps.fonttype": 42,
        "axes.linewidth": 0.6,
    })

    fig, axes = plt.subplots(1, 2, figsize=(FIG_W_IN, FIG_H_IN))

    draw_panel(axes[0], base["macs_M"].values, base["name"].values,
               base["acc"].values, ours["macs_M"], ours["acc"],
               "Multiply\u2013accumulate operations (M, log scale)",
               OFFSETS_MACS, X_LIM_MACS)
    axes[0].set_ylabel("Test accuracy (%)", fontsize=FS_LABEL)

    draw_panel(axes[1], base["params_M"].values, base["name"].values,
               base["acc"].values, ours["params_M"], ours["acc"],
               "Total parameters (M, log scale)", OFFSETS_PARAMS,
               X_LIM_PARAMS)
    axes[1].tick_params(labelleft=False)

    for ax, tag in zip(axes, ("(a)", "(b)")):
        ax.annotate(tag, xy=PANEL_TAG_XY, xycoords="axes fraction",
                    fontsize=FS_PANEL, fontweight="bold", va="top")

    axes[0].legend(fontsize=FS_LEGEND, loc="lower right", frameon=True,
                   framealpha=0.92, edgecolor="none", handletextpad=0.4,
                   borderpad=0.35)

    fig.subplots_adjust(**SUBPLOT_ADJUST)

    stem = os.path.join(args.dst, "fig_efficiency_frontier")
    fig.savefig(stem + ".pdf")
    if args.png:
        fig.savefig(stem + ".png", dpi=DPI_RASTER)
    if args.jpg:
        fig.savefig(stem + ".jpg", dpi=DPI_RASTER)
    plt.close(fig)
    print(f"wrote {stem}.pdf")


if __name__ == "__main__":
    main()
