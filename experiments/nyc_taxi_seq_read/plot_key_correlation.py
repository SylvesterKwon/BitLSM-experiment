#!/usr/bin/env python3
"""Plot ULID key-correlation latency against query selectivity.

One single-column panel over the read_window workloads. These are pickup >= x
AND dropoff < y at ten selectivity levels, log-spaced over [1e-5, 1e-2]. Each
point is the mean latency of one level's queries for one method, levels
joined by lines. See level_stat for the choice of mean.

Input: the read_window result directory holding key_correlation_queries.csv
from summarize_key_correlation.py.

Usage:
    python3 experiments/nyc_taxi_seq_read/plot_key_correlation.py <window_result_dir> \
        [-o <output_dir>]
"""

import argparse
import csv
import os
import statistics
from collections import defaultdict

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

plt.rcParams.update({
    "font.size": 6,
    "xtick.direction": "in", "ytick.direction": "in",
    "xtick.major.size": 2, "ytick.major.size": 2,
    "xtick.minor.size": 1, "ytick.minor.size": 1,
    "xtick.major.width": 0.3, "ytick.major.width": 0.3,
    "xtick.minor.width": 0.3, "ytick.minor.width": 0.3,
})

# Plot-box height/width. The figure height is derived from it below.
PANEL_BOX_ASPECT = 0.5
FIG_W = 3.333               # single text column, inches
LEFT, RIGHT = 0.135, 0.965  # room for the y label and the last x tick label
LEGEND_H = 0.20             # legend strip above the box
TICKS_H = 0.15              # x tick labels under the box
XLABEL_H = 0.15             # x label under the ticks

# (file-name key, legend label, color, marker, linestyle). Per-Block Filters
# overlap BitLSM, so they are dashed, plus-marked and drawn last.
METHODS = [
    ("embedded_bloom_bits10", "Per-Block Filters", "#1FA8A0", "+",
     (0, (2, 1.2))),
    ("bitlsm-global_rho0.001", "BitLSM-Global", "#E69F00", "D", "-"),
    ("bitlsm_rho0.001", "BitLSM", "#9B1B1B", "o", "-"),
]
DRAW_ORDER = ["bitlsm-global_rho0.001", "bitlsm_rho0.001",
              "embedded_bloom_bits10"]
# Span of the levels. Every decade gets a tick label.
SEL_MIN, SEL_MAX = 1e-5, 1e-2

QUERIES_CSV = "key_correlation_queries.csv"


def load_levels(result_dir):
    """{method: {level selectivity: [latency ms, ...]}} over the window queries.

    The level is the workload's nominal selectivity from its file name. Every
    query's measured selectivity is within 2 % of it."""
    path = os.path.join(result_dir, QUERIES_CSV)
    if not os.path.exists(path):
        raise SystemExit(f"{path} not found; run summarize_key_correlation.py "
                         "first")
    levels = defaultdict(lambda: defaultdict(list))
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            if r["family"] != "window":
                continue
            levels[r["method"]][float(r["selectivity"])].append(
                float(r["time_elapsed_ms"]))
    return levels


def level_stat(levels, stat):
    """[(level selectivity, statistic of latency ms)] in ascending selectivity.
    The default is the mean. A global-bins query costs an integer number of
    bins, so the median jumps by a bin while the mean is smooth in sigma."""
    agg = statistics.mean if stat == "mean" else statistics.median
    return [(s, agg(lat)) for s, lat in sorted(levels.items())]


def plot(levels, stat, out_path):
    box_w = FIG_W * (RIGHT - LEFT)
    box_h = box_w * PANEL_BOX_ASPECT + 0.01   # slack
    above, below = LEGEND_H, TICKS_H + XLABEL_H
    fig_h = above + box_h + below
    fig, ax = plt.subplots(figsize=(FIG_W, fig_h))

    style = {key: (label, color, marker, ls)
             for key, label, color, marker, ls in METHODS}
    for key in DRAW_ORDER:
        if key not in levels:
            continue
        label, color, marker, ls = style[key]
        xs, ys = zip(*level_stat(levels[key], stat))
        plus = marker == "+"
        ax.plot(xs, ys, marker=marker, linestyle=ls, linewidth=0.9,
                markersize=3.2 if plus else 2.5,
                markeredgewidth=0.8 if plus else 0.5, color=color, label=label)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(SEL_MIN, SEL_MAX)
    ax.xaxis.set_major_formatter(mticker.LogFormatterMathtext())
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax.yaxis.set_minor_formatter(mticker.NullFormatter())
    ax.set_xlabel(r"Query selectivity $\sigma$")
    ax.set_ylabel(f"{stat.capitalize()} query latency (ms)")
    ax.set_box_aspect(PANEL_BOX_ASPECT)
    ax.grid(False)

    # Legend in METHODS order.
    by_label = dict(zip(*reversed(ax.get_legend_handles_labels())))
    labels = [label for _, label, _, _, _ in METHODS if label in by_label]
    fig.legend([by_label[l] for l in labels], labels, loc="upper center",
               ncol=len(labels), frameon=False, handlelength=2.0,
               columnspacing=1.4)
    fig.subplots_adjust(left=LEFT, right=RIGHT, bottom=below / fig_h,
                        top=1 - above / fig_h)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved: {out_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Plot ULID window-query latency against window width")
    parser.add_argument("result_dir",
                        help=f"read_window result directory ({QUERIES_CSV})")
    parser.add_argument("--stat", choices=["mean", "median"], default="mean",
                        help="Per-level statistic (see level_stat)")
    parser.add_argument("-o", "--output-dir", default=None,
                        help="Output directory (default: result_dir)")
    args = parser.parse_args()

    output_dir = args.output_dir or args.result_dir
    os.makedirs(output_dir, exist_ok=True)
    plot(load_levels(args.result_dir), args.stat,
         os.path.join(output_dir, "key_correlation_latency.pdf"))


if __name__ == "__main__":
    main()
