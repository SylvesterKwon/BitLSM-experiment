#!/usr/bin/env python3
"""Plot read query latency boxplots for nyc_taxi_seq_read.

Grid rows are selectivity bands, fine to coarse. Columns are c, the predicate
count. Each cell is one boxplot of per-query time_elapsed_ms per method.

Usage:
    python3 experiments/nyc_taxi_seq_read/plot.py <result_dir>
    python3 experiments/nyc_taxi_seq_read/plot.py <result_dir> -o <output_dir>
"""

import argparse
import csv
import math
import os
import re

import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({"font.size": 6, "hatch.linewidth": 0.3})

# Bands drawn, keyed by the upper edge in the workload filename. sel0.0001 is
# [1e-5, 1e-4). The [1e-3, 1e-2) band is measured but not plotted.
FIGURE_BANDS = (1e-5, 1e-4, 1e-3)

# Figure height (in) that gives each panel's plot box the 0.702 aspect.
# Re-measure with ax.get_position() if FIGURE_BANDS or the grid changes.
FIG_HEIGHT_IN = 3.87

METHOD_ORDER = [
    "no-index",
    "si-lu_strategy_pf",
    "si-lu_strategy_im",
    "si-ck_strategy_pf",
    "si-ck_strategy_im",
    "lazy-bitmaps_rho0.001",
    "embedded_bloom_bits10",
    "embedded-postings_il2",
    "embedded-postings_il0",
    "bitlsm_rho0.03",
    "bitlsm_rho0.01",
    "bitlsm_rho0.003",
    "bitlsm_rho0.001",
]
METHOD_LABELS = {
    "no-index": "No Index",
    "si-lu_strategy_pf": "Lazy (Post Filtering)",
    "si-lu_strategy_im": "Lazy (Intersection)",
    "si-ck_strategy_pf": "Composite (Post Filtering)",
    "si-ck_strategy_im": "Composite (Intersection)",
    "lazy-bitmaps_rho0.001": "Lazy Bitmaps",
    "embedded_bloom_bits10": "Per-Block Filters",
    # il=2 is Cassandra's default cap on intersected predicates. il=0 lifts it.
    "embedded-postings_il0": "Embedded Postings (Intersection)",
    "embedded-postings_il2": "Embedded Postings (Top-2 Intersection)",
    # rho is fixed in this figure's exp_set. Every arm is labelled BitLSM.
    "bitlsm_rho0.03": "BitLSM",
    "bitlsm_rho0.01": "BitLSM",
    "bitlsm_rho0.003": "BitLSM",
    "bitlsm_rho0.001": "BitLSM",
}
METHOD_COLORS = {
    "no-index": "#808080",
    "si-ck_strategy_im": "#9888B8",
    "si-ck_strategy_pf": "#9888B8",
    "lazy-bitmaps_rho0.001": "#C0409A",
    "si-lu_strategy_im": "#4CC850",
    "si-lu_strategy_pf": "#4CC850",
    "embedded_bloom_bits10": "#1FA8A0",
    "embedded-postings_il0": "#2F6FD0",
    "embedded-postings_il2": "#2F6FD0",
    "bitlsm_rho0.03": "#E04040",
    "bitlsm_rho0.01": "#E04040",
    "bitlsm_rho0.003": "#E04040",
    "bitlsm_rho0.001": "#E04040",
}
METHOD_HATCHES = {
    "si-ck_strategy_im": "xxxxxx",
    "si-lu_strategy_im": "xxxxxx",
    # The two Embedded Postings arms share the blue. il=0 gets the hatch.
    "embedded-postings_il0": "xxxxxx",
}

# Pattern: read_seq_sel{sel}_k{k}_r{r}_{method}_read_log.csv
FILE_PATTERN = re.compile(
    r"^read_seq_sel([\d.]+)_k(\d+)_r(\d+)_(.+)_read_log\.csv$"
)


def load_result_dir(result_dir):
    """Load the read CSVs from result_dir that FIGURE_BANDS covers.

    Returns {(sel, k): {method: [time_ms, ...]}}.
    """
    data = {}
    skipped = set()
    for fname in os.listdir(result_dir):
        m = FILE_PATTERN.match(fname)
        if not m:
            continue
        sel = float(m.group(1))
        k = int(m.group(2))
        method = m.group(4)

        if sel not in FIGURE_BANDS:
            skipped.add(sel)
            continue

        times = []
        path = os.path.join(result_dir, fname)
        with open(path, newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                times.append(float(row["time_elapsed_ms"]))

        key = (sel, k)
        data.setdefault(key, {})
        data[key][method] = times

    for sel in sorted(skipped):
        exp = int(round(math.log10(sel)))
        print(f"Skipped band not on the figure: "
              f"sigma in [1e{exp - 1}, 1e{exp})")
    return data


def plot_grid(data, output_dir):
    """Create a grid of boxplots: rows=selectivity, cols=c."""
    all_sels = sorted(set(sel for sel, _ in data))
    all_ks = sorted(set(k for _, k in data))

    if not all_sels or not all_ks:
        print("No data to plot.")
        return

    nrows = len(all_sels)
    ncols = len(all_ks)

    def sel_label(s):
        exp = int(round(math.log10(s)))
        return rf"$\sigma \in [10^{{{exp - 1}}}, 10^{{{exp}}})$"

    all_methods = []
    for cell_data in data.values():
        for m in cell_data:
            if m not in all_methods:
                all_methods.append(m)
    all_methods = [m for m in METHOD_ORDER if m in all_methods]

    fig, axes = plt.subplots(nrows, ncols, figsize=(7, FIG_HEIGHT_IN),
                             squeeze=False)

    for ri, sel in enumerate(all_sels):
        for ci, k in enumerate(all_ks):
            ax = axes[ri][ci]
            cell_data = data.get((sel, k), {})

            # no-index is drawn as an hline
            noindex_times = cell_data.get("no-index")
            bp_methods = [m for m in METHOD_ORDER
                          if m in cell_data and m != "no-index"]
            if not bp_methods and noindex_times is None:
                ax.text(0.5, 0.5, "N/A",
                        ha="center", va="center", transform=ax.transAxes)
                ax.set_xticks([])
                ax.set_yticks([])
                if ri == 0:
                    ax.set_title(f"c = {k}")
                if ci == 0:
                    ax.set_ylabel(f"{sel_label(sel)}\nQuery Latency (ms)")
                continue

            if noindex_times:
                noindex_mean = np.mean(noindex_times)
                ax.axhline(noindex_mean, color=METHOD_COLORS["no-index"],
                           linestyle="--", linewidth=0.8)

            if bp_methods:
                bp_data = [cell_data[m] for m in bp_methods]
                colors = [METHOD_COLORS.get(m, "#CCCCCC") for m in bp_methods]
                hatches = [METHOD_HATCHES.get(m, "") for m in bp_methods]

                bp = ax.boxplot(bp_data, patch_artist=True, widths=0.6,
                                showfliers=False,
                                medianprops=dict(color="black", linewidth=0.8),
                                boxprops=dict(linewidth=0.5),
                                whiskerprops=dict(linewidth=0.5),
                                capprops=dict(linewidth=0.5))
                for patch, color, hatch in zip(bp["boxes"], colors, hatches):
                    patch.set_facecolor(color)
                    patch.set_hatch(hatch)

            # Log y. A cell spans about three decades.
            ax.set_yscale("log")
            ax.set_xticks([])
            ax.tick_params(axis="x", length=0)
            ax.tick_params(axis="y", length=2, width=0.3, direction="in")
            # Minor ticks would otherwise point outward.
            ax.tick_params(axis="y", which="minor", length=1, width=0.3,
                           direction="in")
            ax.grid(False)

            if ri == 0:
                ax.set_title(f"c = {k}")
            if ci == 0:
                ax.set_ylabel(f"{sel_label(sel)}\nQuery Latency (ms)")

    # Shared legend at top. No Index goes last so each method's two arms
    # stack in one column.
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    legend_methods = ([m for m in all_methods if m != "no-index"] +
                      [m for m in all_methods if m == "no-index"])
    legend_handles = []
    for m in legend_methods:
        if m == "no-index":
            legend_handles.append(
                Line2D([0], [0], color=METHOD_COLORS["no-index"],
                       linestyle="--", linewidth=0.8,
                       label=METHOD_LABELS.get(m, m)))
        else:
            legend_handles.append(
                Patch(facecolor=METHOD_COLORS.get(m, "#CCCCCC"),
                      hatch=METHOD_HATCHES.get(m, ""),
                      edgecolor="black", linewidth=0.5,
                      label=METHOD_LABELS.get(m, m)))
    legend_ncol = math.ceil(len(legend_methods) / 2)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.legend(handles=legend_handles, loc="center",
               bbox_to_anchor=(0.5, 0.958),
               ncol=legend_ncol, frameon=False)

    out_path = os.path.join(output_dir, "read_query_time_distribution.pdf")
    fig.savefig(out_path, dpi=150)
    print(f"Saved: {out_path}")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description="Plot read query time distribution for nyc_taxi_seq_read"
    )
    parser.add_argument("result_dir", help="Path to result directory")
    parser.add_argument("-o", "--output-dir", default=None,
                        help="Output directory (default: same as result_dir)")
    args = parser.parse_args()

    output_dir = args.output_dir or args.result_dir
    os.makedirs(output_dir, exist_ok=True)

    data = load_result_dir(args.result_dir)
    if not data:
        print("No read log CSVs found.")
        return

    plot_grid(data, output_dir)


if __name__ == "__main__":
    main()
