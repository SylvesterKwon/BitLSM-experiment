#!/usr/bin/env python3
"""Plot the per-query latency breakdown of the phase-profile run.

One single-column figure per selectivity band. One panel per method, one
stacked bar per c: index evaluation, record fetch and validation, and the
wall time the scan thread spent off the CPU. Bars are means over the
queries, since only means of the parts add up to the mean of the whole.

Input: a run_phase_ab.py result directory holding phase_profile_summary.csv
from summarize_phase_profile.py.

Usage:
    python3 experiments/nyc_taxi_seq_read/plot_phase_profile.py <result_dir> \
        [--selectivity 0.00001] [-o <output_dir>]
"""

import argparse
import csv
import math
import os

import matplotlib.pyplot as plt
from matplotlib.patches import Patch

plt.rcParams.update({"font.size": 6, "axes.titlesize": "medium",
                     "hatch.linewidth": 0.3})

SUMMARY_CSV = "phase_profile_summary.csv"

FIG_W = 3.333               # single text column, inches
PANEL_BOX_ASPECT = 1.0
LEFT, RIGHT = 0.125, 0.985
WSPACE = 0.12               # gap between panels, fraction of a panel width
LEGEND_H = 0.15             # legend strip above the panel titles
TITLE_H = 0.22              # method name row and configuration row
TITLE_PAD = 2.0             # points between a box and its title
LABEL_OFFSET = 1.5          # points between a bar and its value label
TICKS_H = 0.10              # x tick labels under the boxes
XLABEL_H = 0.14             # shared x label under the ticks

# (summary method key, method name, configuration, color, hatch). Adjacent
# panels of one method share one name over both configurations.
METHODS = [
    ("embedded-postings_il2", "Embedded Postings", "(Top-2 Intersection)",
     "#2F6FD0", ""),
    ("embedded-postings_il0", "Embedded Postings", "(Intersection)",
     "#2F6FD0", "xxxxxx"),
    ("bitlsm_rho0.001", "BitLSM", "", "#E04040", ""),
]

# (legend label, summary columns summed into the segment, tint of the method
# color: 1 is the color itself, 0 is white). Bottom to top, which is also the
# legend order from left to right.
SEGMENTS = [
    ("Index evaluation", ["cpu_index_eval", "cpu_fragment_merge"], 1.0),
    ("Record fetch & validation",
     ["cpu_locate", "cpu_fetch_validate", "cpu_freshness",
      "cpu_memtable_scan", "cpu_other"], 0.35),
    ("I/O wait", ["wait_ms"], 0.0),
]
LEGEND_GRAY = "#555555"


def tint(color, amount):
    """color blended toward white; amount 1 keeps it, 0 is white."""
    rgb = [int(color[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    return tuple(1 - amount * (1 - c) for c in rgb)


def load_summary(result_dir):
    """{selectivity: {method: {k: row}}} from the summary CSV."""
    path = os.path.join(result_dir, SUMMARY_CSV)
    if not os.path.exists(path):
        raise SystemExit(f"{path} not found; run summarize_phase_profile.py "
                         "first")
    data = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            data.setdefault(r["selectivity"], {}).setdefault(
                r["method"], {})[int(r["k"])] = r
    return data


def segment_means(row):
    """Mean ms of each segment. Their sum is the row's mean latency."""
    parts = [sum(float(row[f"{c}_mean"]) for c in cols)
             for _, cols, _ in SEGMENTS]
    total = float(row["latency_ms_mean"])
    if abs(sum(parts) - total) > 1e-3:
        raise SystemExit(f"{row['method']} sel {row['selectivity']} "
                         f"c={row['k']}: segments add up to {sum(parts):.3f} "
                         f"ms, latency_ms_mean is {total:.3f} ms")
    return parts


def _name_row(fig, axes, methods):
    """Method names over the configuration titles, one per run of adjacent
    panels. A method without configurations takes the configuration row."""
    groups, i = [], 0
    while i < len(methods):
        j = i
        while j + 1 < len(methods) and methods[j + 1][1] == methods[i][1]:
            j += 1
        groups.append((i, j))
        if not any(m[2] for m in methods[i:j + 1]):
            axes[i].set_title(methods[i][1], pad=TITLE_PAD)
        i = j + 1
    fig.canvas.draw()
    to_fig = fig.transFigure.inverted()
    for i, j in groups:
        if not any(m[2] for m in methods[i:j + 1]):
            continue
        title_top = max(to_fig.transform(
            axes[k].title.get_window_extent())[1][1] for k in range(i, j + 1))
        x0, x1 = axes[i].get_position().x0, axes[j].get_position().x1
        fig.text((x0 + x1) / 2, title_top, methods[i][1], ha="center",
                 va="bottom")


def plot(by_method, out_path):
    methods = [m for m in METHODS if m[0] in by_method]
    n = len(methods)
    box_w = FIG_W * (RIGHT - LEFT) / (n + (n - 1) * WSPACE)
    box_h = box_w * PANEL_BOX_ASPECT
    above, below = LEGEND_H + TITLE_H, TICKS_H + XLABEL_H
    fig_h = above + box_h + below
    fig, axes = plt.subplots(1, n, figsize=(FIG_W, fig_h), sharey=True,
                             squeeze=False)
    axes = axes[0]

    top = 0.0
    for ax, (key, _, config, color, hatch) in zip(axes, methods):
        ks = sorted(by_method[key])
        bottoms = [0.0] * len(ks)
        for si, (_, _, amount) in enumerate(SEGMENTS):
            heights = [segment_means(by_method[key][k])[si] for k in ks]
            ax.bar(range(len(ks)), heights, width=0.62, bottom=bottoms,
                   color=tint(color, amount), edgecolor="black",
                   linewidth=0.5, hatch=hatch)
            bottoms = [b + h for b, h in zip(bottoms, heights)]
        for x, total in enumerate(bottoms):
            ax.annotate(f"{total:.0f}", (x, total), xytext=(0, LABEL_OFFSET),
                        textcoords="offset points", ha="center",
                        va="bottom")
        top = max(top, *bottoms)
        ax.set_xticks(range(len(ks)))
        ax.set_xticklabels([str(k) for k in ks])
        ax.set_xlim(-0.6, len(ks) - 0.4)
        ax.set_title(config, pad=TITLE_PAD)
        ax.tick_params(axis="x", length=0)
        ax.tick_params(axis="y", length=2, width=0.3, direction="in")
        ax.set_box_aspect(PANEL_BOX_ASPECT)
        ax.grid(False)

    # Head room for the value label over the tallest bar.
    label_pts = LABEL_OFFSET + plt.rcParams["font.size"] * 1.2 + TITLE_PAD
    axes[0].set_ylim(0, top / (1 - label_pts / (box_h * 72)))
    axes[0].set_ylabel("Mean query latency (ms)")
    fig.supxlabel("Number of predicates $c$", y=0.0, va="bottom")

    handles = [Patch(facecolor=tint(LEGEND_GRAY, amount), edgecolor="black",
                     linewidth=0.5, label=label)
               for label, _, amount in SEGMENTS]
    fig.legend(handles=handles, loc="upper center", ncol=len(handles),
               frameon=False, handlelength=1.0, handleheight=1.0,
               handletextpad=0.4, columnspacing=1.2, borderaxespad=0.2)
    fig.subplots_adjust(left=LEFT, right=RIGHT, bottom=below / fig_h,
                        top=1 - above / fig_h, wspace=WSPACE)
    _name_row(fig, axes, methods)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved: {out_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Plot the phase breakdown of mean query latency")
    parser.add_argument("result_dir",
                        help=f"phase-profile result directory ({SUMMARY_CSV})")
    parser.add_argument("--selectivity", action="append", default=None,
                        help="Workload selectivity as in the file names, e.g. "
                             "0.00001; repeatable (default: every one in the "
                             "summary)")
    parser.add_argument("-o", "--output-dir", default=None,
                        help="Output directory (default: result_dir)")
    args = parser.parse_args()

    data = load_summary(args.result_dir)
    sels = args.selectivity or sorted(data, key=float)
    output_dir = args.output_dir or args.result_dir
    os.makedirs(output_dir, exist_ok=True)
    for sel in sels:
        if sel not in data:
            raise SystemExit(f"selectivity {sel} not in the summary "
                             f"({', '.join(sorted(data, key=float))})")
        exp = int(round(math.log10(float(sel))))
        print(f"sel {sel}: sigma in [1e{exp - 1}, 1e{exp})")
        plot(data[sel], os.path.join(output_dir,
                                     f"phase_breakdown_sel{sel}.pdf"))


if __name__ == "__main__":
    main()
