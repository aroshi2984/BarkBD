#!/usr/bin/env python3
"""
Generate fig_ondevice.pdf for the BarkNet-Lite / BarkBD paper.

Panel (a): single-image latency of the three TFLite variants across the seven
           execution backends, on a logarithmic axis, with the spread across
           the three repeats as error bars.
Panel (b): peak resident memory for the same sweep.
Panel (c): the accuracy / latency trade-off of the three precisions, which is
           where the post-training quantisation failure becomes visible.

Usage
-----
    python make_fig_ondevice.py SRC_DIR DST_DIR [--png] [--jpg]

SRC_DIR must contain:
    edge_summary.csv              per-config aggregate of the device sweep
    efficiency_Bark_Model.csv     one row, holds the per-variant accuracies

DST_DIR receives fig_ondevice.pdf (and .png/.jpg if requested).
"""

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ======================================================================
# LAYOUT CONSTANTS -- tune these, nothing below needs editing
# ======================================================================

FIG_W_IN = 7.16
FIG_H_IN = 2.55
DPI_RASTER = 400

FONT_FAMILY = "serif"
FS_TICK = 7.0
FS_TICK_X_A = 6.8        # backend labels, panel (a)
FS_TICK_X_B = 6.2        # backend labels, panel (b), narrower axes
FS_LABEL = 8.5
FS_ANNOT = 6.1
FS_PANEL = 9.5
FS_LEGEND = 7.0

BAR_WIDTH = 0.26
LW_ERRBAR = 0.7
CAPSIZE = 1.6
GRID_LW = 0.4
GRID_ALPHA = 0.5

C_FP32 = "#4C72B0"
C_DYN = "#DD8452"
C_INT8 = "#55A868"
C_GRID = "#BFBFBF"
C_UNSTABLE = "#C44E52"      # shading over the discarded 4-thread column
ALPHA_UNSTABLE = 0.10

WIDTH_RATIOS = [1.34, 1.06, 0.92]
Y_LIM_LATENCY = (3.5, 900.0)   # log axis, headroom left for the legend
Y_LIM_ACC = (80.0, 100.0)      # panel (c) accuracy axis
SUBPLOT_ADJUST = dict(left=0.060, right=0.995, top=0.93,
                      bottom=0.235, wspace=0.30)
# Panel tag positions in axes fractions, one per panel (narrow axes need a
# smaller horizontal offset to stay clear of the y label).
PANEL_TAG_XY = [(-0.125, 1.07), (-0.155, 1.07), (-0.215, 1.07)]

# Backend sweep, in the order the panels display it.
CONFIG_ORDER = ["cpu_ref_1t", "cpu_ref_4t", "xnnpack_1t", "xnnpack_2t",
                "xnnpack_4t", "nnapi", "gpu"]
CONFIG_LABEL = {
    "cpu_ref_1t": "Ref\n1 thr",
    "cpu_ref_4t": "Ref\n4 thr",
    "xnnpack_1t": "XNN\n1 thr",
    "xnnpack_2t": "XNN\n2 thr",
    "xnnpack_4t": "XNN\n4 thr",
    "nnapi":      "NNAPI",
    "gpu":        "GPU",
}
# Shorter forms for the narrower memory panel.
CONFIG_LABEL_SHORT = {
    "cpu_ref_1t": "Ref\n1t", "cpu_ref_4t": "Ref\n4t",
    "xnnpack_1t": "XNN\n1t", "xnnpack_2t": "XNN\n2t",
    "xnnpack_4t": "XNN\n4t", "nnapi": "NN\nAPI", "gpu": "GPU",
}
# Configurations excluded from the headline figure because the repeats are
# bimodal; shaded in panel (a) so the exclusion is visible rather than silent.
UNSTABLE_CONFIGS = ["cpu_ref_4t", "xnnpack_4t"]
HEADLINE_CONFIG = "xnnpack_2t"

VARIANTS = [
    ("Bark_Model_fp32.tflite", "FP32", C_FP32),
    ("Bark_Model_dynamic.tflite", "Dynamic-range INT8", C_DYN),
    ("Bark_Model_int8_full.tflite", "Full-integer INT8", C_INT8),
]

BAR_WIDTH_C = 0.62
X_LIM_C = (-0.62, 2.72)


def load(src):
    edge = pd.read_csv(os.path.join(src, "edge_summary.csv"))
    ours = pd.read_csv(os.path.join(src, "efficiency_Bark_Model.csv")).iloc[0]
    acc = {
        "Bark_Model_fp32.tflite": float(ours["tflite_fp32_accuracy"]) * 100,
        "Bark_Model_dynamic.tflite": float(ours["tflite_dynamic_accuracy"]) * 100,
        "Bark_Model_int8_full.tflite": float(ours["tflite_int8_full_accuracy"]) * 100,
    }
    size = {
        "Bark_Model_fp32.tflite": float(ours["tflite_fp32_MB"]),
        "Bark_Model_dynamic.tflite": float(ours["tflite_dynamic_MB"]),
        "Bark_Model_int8_full.tflite": float(ours["tflite_int8_full_MB"]),
    }
    return edge, acc, size


def series(edge, model, column):
    sub = edge[edge["model"] == model].set_index("config")
    return np.array([sub.loc[c, column] for c in CONFIG_ORDER], dtype=float)


def bar_panel(ax, edge, column, ylabel, logy, shade_unstable, fs_xtick,
              labels=None, ylim=None):
    x = np.arange(len(CONFIG_ORDER))
    for k, (model, label, colour) in enumerate(VARIANTS):
        vals = series(edge, model, column)
        off = (k - 1) * BAR_WIDTH
        err = (series(edge, model, "latency_std_across_repeats_ms")
               if column == "latency_mean_ms" else None)
        ax.bar(x + off, vals, BAR_WIDTH, color=colour, label=label,
               yerr=err, error_kw=dict(elinewidth=LW_ERRBAR, capsize=CAPSIZE,
                                       ecolor="0.25"), zorder=3)

    if shade_unstable:
        for c in UNSTABLE_CONFIGS:
            i = CONFIG_ORDER.index(c)
            ax.axvspan(i - 0.5, i + 0.5, color=C_UNSTABLE,
                       alpha=ALPHA_UNSTABLE, lw=0, zorder=0)

    if logy:
        ax.set_yscale("log")
    if ylim is not None:
        ax.set_ylim(*ylim)
    ax.set_xticks(x)
    labels = labels if labels is not None else CONFIG_LABEL
    ax.set_xticklabels([labels[c] for c in CONFIG_ORDER], fontsize=fs_xtick)
    ax.set_ylabel(ylabel, fontsize=FS_LABEL)
    ax.grid(True, axis="y", which="major", lw=GRID_LW, alpha=GRID_ALPHA,
            color=C_GRID, zorder=0)
    ax.tick_params(axis="y", labelsize=FS_TICK)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def tradeoff_panel(ax, edge, acc, size):
    """Accuracy of the three exported precisions, with the loss annotated."""
    ref = acc["Bark_Model_fp32.tflite"]
    x = np.arange(len(VARIANTS))
    for k, (model, label, colour) in enumerate(VARIANTS):
        ax.bar(x[k], acc[model], BAR_WIDTH_C, color=colour, zorder=3)
        drop = ref - acc[model]
        ax.annotate(f"{acc[model]:.2f}%", (x[k], acc[model]),
                    textcoords="offset points", xytext=(0, 3),
                    ha="center", va="bottom", fontsize=FS_ANNOT, zorder=5)
        if k > 0:
            ax.annotate(f"$-${drop:.2f}", (x[k], acc[model]),
                        textcoords="offset points", xytext=(0, -9),
                        ha="center", va="top", fontsize=FS_ANNOT,
                        color="white", zorder=5)

    ax.set_xticks(x)
    ax.set_xticklabels(["FP32", "Dyn.\nINT8", "Full\nINT8"],
                       fontsize=FS_TICK_X_A)
    ax.set_xlim(*X_LIM_C)
    ax.set_ylim(*Y_LIM_ACC)
    ax.set_ylabel("Test accuracy (%)", fontsize=FS_LABEL)
    ax.grid(True, axis="y", which="major", lw=GRID_LW, alpha=GRID_ALPHA,
            color=C_GRID, zorder=0)
    ax.tick_params(axis="y", labelsize=FS_TICK)
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", help="folder holding the edge/efficiency CSV exports")
    ap.add_argument("dst", help="folder to write the figure into")
    ap.add_argument("--png", action="store_true", help="also write PNG")
    ap.add_argument("--jpg", action="store_true", help="also write JPG")
    args = ap.parse_args()

    os.makedirs(args.dst, exist_ok=True)
    edge, acc, size = load(args.src)

    plt.rcParams.update({
        "font.family": FONT_FAMILY,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.linewidth": 0.6,
    })

    fig, axes = plt.subplots(1, 3, figsize=(FIG_W_IN, FIG_H_IN),
                             gridspec_kw=dict(width_ratios=WIDTH_RATIOS))

    bar_panel(axes[0], edge, "latency_mean_ms",
              "Latency (ms, log scale)", logy=True, shade_unstable=True,
              fs_xtick=FS_TICK_X_A, ylim=Y_LIM_LATENCY)
    bar_panel(axes[1], edge, "peak_mem_MB",
              "Peak memory (MB)", logy=False, shade_unstable=False,
              fs_xtick=FS_TICK_X_B, labels=CONFIG_LABEL_SHORT)
    tradeoff_panel(axes[2], edge, acc, size)

    axes[0].legend(fontsize=FS_LEGEND, loc="upper left", ncol=3,
                   frameon=True, framealpha=0.92, edgecolor="none",
                   handletextpad=0.35, columnspacing=0.7, borderpad=0.3,
                   handlelength=1.2)

    for ax, tag, xy in zip(axes, ("(a)", "(b)", "(c)"), PANEL_TAG_XY):
        ax.annotate(tag, xy=xy, xycoords="axes fraction",
                    fontsize=FS_PANEL, fontweight="bold", va="top")

    fig.subplots_adjust(**SUBPLOT_ADJUST)

    stem = os.path.join(args.dst, "fig_ondevice")
    fig.savefig(stem + ".pdf")
    if args.png:
        fig.savefig(stem + ".png", dpi=DPI_RASTER)
    if args.jpg:
        fig.savefig(stem + ".jpg", dpi=DPI_RASTER)
    plt.close(fig)
    print(f"wrote {stem}.pdf")


if __name__ == "__main__":
    main()
