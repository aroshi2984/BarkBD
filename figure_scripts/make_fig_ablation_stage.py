#!/usr/bin/env python3
"""
Generate fig_ablation_stage.pdf for the BarkNet-Lite / BarkBD paper.

Panel (a): test accuracy of each single-stage removal against the five-seed
           full-model band, so that the reader can see at once which removals
           fall outside seed noise and which do not.
Panel (b): accuracy against parameter count for the same four variants plus the
           full model, which exposes the monotonic depth effect -- removing a
           later stage costs more accuracy and more parameters at once.

The full-model reference (five-seed mean and standard deviation) is passed as
constants, since it comes from the main experiment rather than from the ablation
exports.

Usage
-----
    python make_fig_ablation_stage.py SRC_DIR DST_DIR [--png] [--jpg]

SRC_DIR must contain stage_ablation_comparison.json (or .csv), with one record
per removed stage carrying variant, parameter_count and test_accuracy.

DST_DIR receives fig_ablation_stage.pdf (and .png/.jpg if requested).
"""

import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ======================================================================
# LAYOUT CONSTANTS -- tune these
# ======================================================================

FIG_W_IN = 7.16
FIG_H_IN = 2.95
DPI_RASTER = 400

FONT_FAMILY = "serif"
FS_TICK = 7.5
FS_LABEL = 8.5
FS_ANNOT = 6.8
FS_PANEL = 9.5
FS_LEGEND = 7.2

GRID_LW = 0.4
GRID_ALPHA = 0.55
C_GRID = "#BFBFBF"

C_BAR = "#4C72B0"
C_BAR_NOISE = "#B0B0B0"        # bar colour when the removal is within seed noise
C_FULL = "#C44E52"
C_BAND = "#C44E52"
BAND_ALPHA = 0.14

BAR_HEIGHT = 0.62
MS_POINT = 90

PANEL_TAG_XY = [(-0.155, 1.10), (-0.16, 1.10)]
WIDTH_RATIOS = [1.0, 1.05]
SUBPLOT_ADJUST = dict(left=0.105, right=0.985, top=0.9,
                      bottom=0.145, wspace=0.30)

# Full-model reference from the five-seed main experiment.
FULL_ACC_MEAN = 96.64
FULL_ACC_SD = 0.66
FULL_PARAMS_M = 2.96
FULL_LABEL = "Full model"

# A removal counts as "within seed noise" if it lands inside this many standard
# deviations of the full-model mean; such bars are greyed and the panel-(a)
# note is drawn.
NOISE_SD = 1.0

ACC_XLIM_A = (92.5, 98.0)      # accuracy axis for panel (a) bars
ACC_YLIM_B = (93.0, 97.2)      # accuracy axis for panel (b) scatter
PARAM_XLIM_B = (0.75, 3.5)

STAGE_LABELS = {
    "without_stage_1": "\u2212 Stage 1",
    "without_stage_2": "\u2212 Stage 2",
    "without_stage_3": "\u2212 Stage 3",
    "without_stage_4": "\u2212 Stage 4",
}
# Per-point label offsets (dx, dy) in points for panel (b).
OFFSETS_B = {
    "Full model":     (7, 8, "left"),
    "\u2212 Stage 1": (-7, -8, "right"),
    "\u2212 Stage 2": (0, 11, "center"),
    "\u2212 Stage 3": (0, 11, "center"),
    "\u2212 Stage 4": (9, 0, "left"),
}


def load(src):
    jpath = os.path.join(src, "stage_ablation_comparison.json")
    if os.path.exists(jpath):
        with open(jpath) as fh:
            df = pd.DataFrame(json.load(fh))
    else:
        df = pd.read_csv(os.path.join(src, "stage_ablation_comparison.csv"))
    df["acc"] = df["test_accuracy"] * 100
    df["params_M"] = df["parameter_count"] / 1e6
    df["label"] = df["variant"].map(STAGE_LABELS)
    # order by removed stage index 1..4
    df["order"] = df["variant"].str.extract(r"(\d+)").astype(int)
    return df.sort_values("order").reset_index(drop=True)


def panel_bars(ax, df):
    y = np.arange(len(df))[::-1]
    lo, hi = FULL_ACC_MEAN - FULL_ACC_SD, FULL_ACC_MEAN + FULL_ACC_SD
    ax.axvspan(lo, hi, color=C_BAND, alpha=BAND_ALPHA, lw=0, zorder=0)
    ax.axvline(FULL_ACC_MEAN, color=C_FULL, lw=1.0, ls="--", zorder=1)

    colours = [C_BAR_NOISE if abs(a - FULL_ACC_MEAN) <= NOISE_SD * FULL_ACC_SD
               else C_BAR for a in df["acc"]]
    ax.barh(y, df["acc"], BAR_HEIGHT, color=colours, edgecolor="white",
            linewidth=0.4, zorder=3)
    for yi, a in zip(y, df["acc"]):
        ax.text(a - 0.12, yi, f"{a:.2f}", va="center", ha="right",
                fontsize=FS_ANNOT, color="white", zorder=4)

    ax.set_yticks(y)
    ax.set_yticklabels(df["label"], fontsize=FS_TICK)
    ax.set_xlim(*ACC_XLIM_A)
    ax.set_xlabel("Test accuracy (%)", fontsize=FS_LABEL)
    ax.grid(True, axis="x", which="major", lw=GRID_LW, alpha=GRID_ALPHA,
            color=C_GRID, zorder=0)
    ax.tick_params(labelsize=FS_TICK)
    ax.annotate(f"Full model\n{FULL_ACC_MEAN:.2f} $\\pm$ {FULL_ACC_SD:.2f}",
                xy=(FULL_ACC_MEAN, y[0] + 0.5),
                xytext=(FULL_ACC_MEAN + 0.15, y[0] + 0.35),
                fontsize=FS_ANNOT, color=C_FULL, va="center", ha="left")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def panel_scatter(ax, df):
    lo, hi = FULL_ACC_MEAN - FULL_ACC_SD, FULL_ACC_MEAN + FULL_ACC_SD
    ax.axhspan(lo, hi, color=C_BAND, alpha=BAND_ALPHA, lw=0, zorder=0)

    ax.scatter(df["params_M"], df["acc"], s=MS_POINT, c=C_BAR, marker="o",
               edgecolors="white", linewidths=0.5, zorder=3)
    ax.scatter([FULL_PARAMS_M], [FULL_ACC_MEAN], s=MS_POINT + 40, c=C_FULL,
               marker="*", edgecolors="white", linewidths=0.5, zorder=4)
    ax.errorbar([FULL_PARAMS_M], [FULL_ACC_MEAN], yerr=FULL_ACC_SD, fmt="none",
                ecolor=C_FULL, elinewidth=0.9, capsize=2.2, zorder=3)

    points = list(zip(df["params_M"], df["acc"], df["label"])) + \
        [(FULL_PARAMS_M, FULL_ACC_MEAN, FULL_LABEL)]
    for x, a, lab in points:
        dx, dy, ha = OFFSETS_B.get(lab, (8, 0, "left"))
        ax.annotate(lab, (x, a), textcoords="offset points", xytext=(dx, dy),
                    fontsize=FS_ANNOT, ha=ha, va="center",
                    color=C_FULL if lab == FULL_LABEL else "black", zorder=5)

    ax.set_xlim(*PARAM_XLIM_B)
    ax.set_ylim(*ACC_YLIM_B)
    ax.set_xlabel("Parameters (millions)", fontsize=FS_LABEL)
    ax.set_ylabel("Test accuracy (%)", fontsize=FS_LABEL)
    ax.grid(True, which="major", lw=GRID_LW, alpha=GRID_ALPHA,
            color=C_GRID, zorder=0)
    ax.tick_params(labelsize=FS_TICK)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--png", action="store_true")
    ap.add_argument("--jpg", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.dst, exist_ok=True)
    df = load(args.src)

    plt.rcParams.update({
        "font.family": FONT_FAMILY,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.linewidth": 0.6,
    })

    fig, axes = plt.subplots(1, 2, figsize=(FIG_W_IN, FIG_H_IN),
                             gridspec_kw=dict(width_ratios=WIDTH_RATIOS))
    panel_bars(axes[0], df)
    panel_scatter(axes[1], df)
    for ax, tag, xy in zip(axes, ("(a)", "(b)"), PANEL_TAG_XY):
        ax.annotate(tag, xy=xy, xycoords="axes fraction",
                    fontsize=FS_PANEL, fontweight="bold", va="top")

    fig.subplots_adjust(**SUBPLOT_ADJUST)
    stem = os.path.join(args.dst, "fig_ablation_stage")
    fig.savefig(stem + ".pdf")
    if args.png:
        fig.savefig(stem + ".png", dpi=DPI_RASTER)
    if args.jpg:
        fig.savefig(stem + ".jpg", dpi=DPI_RASTER)
    plt.close(fig)
    print(f"wrote {stem}.pdf")


if __name__ == "__main__":
    main()
