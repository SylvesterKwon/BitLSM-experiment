#!/usr/bin/env python3
"""Plot median query latency vs block-cache budget for memory_pressure.

One subplot per k (number of query attributes), one line per method. x is the
block-cache budget in MB (log scale). Reads the per-budget subdirs (mb8192/,
..., default/) the runner writes.

Usage:
    python3 experiments/memory_pressure/plot.py <result_dir>
    python3 experiments/memory_pressure/plot.py <result_dir> -o <out>
"""

import argparse
import csv
import os
import re

import matplotlib.pyplot as plt
import numpy as np

# Height/width of one panel's plot box.
PANEL_BOX_ASPECT = 0.702

plt.rcParams.update({
    "font.size": 6,
    "xtick.direction": "in", "ytick.direction": "in",
    "xtick.major.size": 2, "ytick.major.size": 2,
    "xtick.minor.size": 1, "ytick.minor.size": 1,
    "xtick.major.width": 0.3, "ytick.major.width": 0.3,
    "xtick.minor.width": 0.3, "ytick.minor.width": 0.3,
})

# Fixed legend order and labels. honk_player appends "_ondemand" to the CSV
# name of a method run with --index_mode ondemand. A result dir holds either
# the resident or the ondemand key for a method.
METHOD_ORDER = [
    "no-index",
    "si-lu_strategy_pf",
    "si-lu_strategy_im",
    "si-ck_strategy_pf",
    "si-ck_strategy_im",
    "embedded_bloom_bits10",
    "embedded_bloom_bits10_ondemand",
    "embedded-postings_il2",
    "embedded-postings_il0",
    "embedded-postings_il2_ondemand",
    "embedded-postings_il0_ondemand",
    "bitlsm_rho0.01",
    "bitlsm_rho0.01_ondemand",
    "bitlsm_rho0.001",
    "bitlsm_rho0.001_ondemand",
]
METHOD_LABELS = {
    "no-index": "No Index",
    "si-lu_strategy_pf": "Lazy (Post Filtering)",
    "si-lu_strategy_im": "Lazy (Intersection)",
    "si-ck_strategy_pf": "Composite (Post Filtering)",
    "si-ck_strategy_im": "Composite (Intersection)",
    "embedded_bloom_bits10": "Per-Block Filters",
    "embedded_bloom_bits10_ondemand": "Per-Block Filters",
    "embedded-postings_il0": "Embedded Postings (Intersection)",
    "embedded-postings_il2": "Embedded Postings (Top-2 Intersection)",
    "embedded-postings_il0_ondemand": "Embedded Postings (Intersection)",
    "embedded-postings_il2_ondemand": "Embedded Postings (Top-2 Intersection)",
    "bitlsm_rho0.01": "BitLSM",
    "bitlsm_rho0.01_ondemand": "BitLSM",
    "bitlsm_rho0.001": "BitLSM",
    "bitlsm_rho0.001_ondemand": "BitLSM",
}
METHOD_COLORS = {
    "no-index": "#808080",
    "si-ck_strategy_im": "#9888B8",
    "si-ck_strategy_pf": "#9888B8",
    "si-lu_strategy_im": "#4CC850",
    "si-lu_strategy_pf": "#4CC850",
    "embedded_bloom_bits10": "#1FA8A0",
    "embedded_bloom_bits10_ondemand": "#1FA8A0",
    "embedded-postings_il0": "#2F6FD0",
    "embedded-postings_il2": "#2F6FD0",
    "embedded-postings_il0_ondemand": "#2F6FD0",
    "embedded-postings_il2_ondemand": "#2F6FD0",
    "bitlsm_rho0.01": "#9B1B1B",
    "bitlsm_rho0.01_ondemand": "#9B1B1B",
    "bitlsm_rho0.001": "#E04040",
    "bitlsm_rho0.001_ondemand": "#E04040",
}
# Dashed marks the second variant of a same-coloured pair.
METHOD_LINESTYLE = {
    "si-ck_strategy_im": "--",
    "si-lu_strategy_im": "--",
    "embedded-postings_il0": "--",
    "embedded-postings_il0_ondemand": "--",
}

BUDGET_DIR = re.compile(r"^mb(\d+)$")
FILE_PATTERN = re.compile(
    r"^read_seq_sel([\d.]+)_k(\d+)_r(\d+)_(.+)_read_log\.csv$"
)


def budget_tick_labels(budgets):
    """Label every other budget, blanking the rest.

    Counted from the largest budget so the axis starts on a labelled tick.
    """
    last = len(budgets) - 1
    return [str(b) if (last - i) % 2 == 0 else "" for i, b in enumerate(budgets)]


def median_latency_ms(path):
    """Median per-query latency in ms."""
    times = []
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            times.append(float(row["time_elapsed_ms"]))
    return float(np.median(times)) if times else None


def index_read_mb_per_query(path):
    """Mean index MB read from the device per query.

    A mean because per-query volume falls as the cache warms.
    """
    vals = []
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            if row.get("idx_read_mb"):
                vals.append(float(row["idx_read_mb"]))
    return sum(vals) / len(vals) if vals else None


def data_read_mb_per_query(path):
    """Mean data-block MB read per query, disk_read_mb minus idx_read_mb."""
    vals = []
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            if row.get("disk_read_mb") and row.get("idx_read_mb"):
                vals.append(max(0.0, float(row["disk_read_mb"]) - float(row["idx_read_mb"])))
    return sum(vals) / len(vals) if vals else None


def cpu_ms_per_query(path):
    """Mean process CPU time per query in ms, user plus system.

    None when the CSV lacks the CPU columns.
    """
    vals = []
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            if row.get("cpu_user_ms") is None:
                return None
            vals.append(float(row["cpu_user_ms"]) + float(row["cpu_sys_ms"]))
    return sum(vals) / len(vals) if vals else None


def peak_rss_gb(path):
    """Highest peak RSS of the run, in GB."""
    peaks = []
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            if row.get("peak_rss_kb"):
                peaks.append(float(row["peak_rss_kb"]) / 1048576.0)
    return max(peaks) if peaks else None


def load_result_dir(result_dir):
    """Return (latency, rss, idx, dat, cpu), each {k: {method: {budget_mb: value}}}.

    budget_mb is an int. The 'default' subdir maps to 0.
    """
    data = {}
    rss = {}
    dat = {}
    cpu = {}
    idx = {}
    for entry in os.listdir(result_dir):
        sub = os.path.join(result_dir, entry)
        if not os.path.isdir(sub):
            continue
        m = BUDGET_DIR.match(entry)
        if m:
            budget = int(m.group(1))
        elif entry == "default":
            budget = 0
        else:
            continue
        for fname in os.listdir(sub):
            fm = FILE_PATTERN.match(fname)
            if not fm:
                continue
            k = int(fm.group(2))
            method = fm.group(4)
            path = os.path.join(sub, fname)
            med = median_latency_ms(path)
            if med is None:
                continue
            data.setdefault(k, {}).setdefault(method, {})[budget] = med
            peak = peak_rss_gb(path)
            if peak is not None:
                rss.setdefault(k, {}).setdefault(method, {})[budget] = peak
            idx.setdefault(k, {}).setdefault(method, {})[budget] = index_read_mb_per_query(path)
            dat.setdefault(k, {}).setdefault(method, {})[budget] = data_read_mb_per_query(path)
            c = cpu_ms_per_query(path)
            if c is not None:
                cpu.setdefault(k, {}).setdefault(method, {})[budget] = c
    return data, rss, idx, dat, cpu


# The figures stack as (a) latency, (b) index reads, (c) data reads. Column
# titles and legend go on the top panel, the x label on the bottom one. Panel
# geometry is fixed so the columns stay aligned once stacked.
LEFT, RIGHT, WSPACE = 0.061, 0.995, 0.11
# Each row is the panel box plus the margins it carries. The axes area must
# equal the box or the fixed aspect resizes it. The rotated y label is longer
# than the box and needs YLABEL_OVERHANG above and below.
FIG_W = 7.0            # two-column figure width in inches
TICKS_H = 0.14         # x tick labels under the box
YLABEL_OVERHANG = 0.13  # half the amount a rotated y label exceeds the box
LEGEND_H = 0.28        # legend strip above
TITLES_H = 0.13        # "c = N" column titles
XLABEL_H = 0.10        # shared x label under the ticks


ROLE_FURNITURE = {
    # role: (inches above the box, inches below it)
    "top": (LEGEND_H + TITLES_H, TICKS_H),
    "middle": (YLABEL_OVERHANG, TICKS_H),
    "bottom": (YLABEL_OVERHANG, TICKS_H + XLABEL_H),
    "solo": (LEGEND_H + TITLES_H, TICKS_H + XLABEL_H),
}


def row_layout(role, ncols):
    """(figure height in inches, bottom, top) for one row of panels.

    Box height is derived from the column width.
    """
    box_w = FIG_W * (RIGHT - LEFT) / (ncols + (ncols - 1) * WSPACE)
    box_h = box_w * PANEL_BOX_ASPECT + 0.01  # slack
    above, below = ROLE_FURNITURE[role]
    h = box_h + above + below
    return h, below / h, 1.0 - above / h


def draw_panels(series_by_k, ylabel, out_name, output_dir, role="solo",
                reference_line=False):
    """One row of per-c panels sharing a y axis.

    `role` picks the margins for stacking: "top" keeps column titles and
    legend, "bottom" the x label, "middle" neither, "solo" all.
    """
    all_ks = sorted(series_by_k)
    if not all_ks:
        return

    ncols = len(all_ks)
    fig_h, bottom, top = row_layout(role, ncols)
    fig, axes = plt.subplots(1, ncols, figsize=(FIG_W, fig_h),
                             squeeze=False, sharey=True)

    present = []
    for k in all_ks:
        for method in series_by_k[k]:
            if method not in present:
                present.append(method)
    ordered = [m for m in METHOD_ORDER if m in present]
    ordered += [m for m in present if m not in METHOD_ORDER]

    for ci, k in enumerate(all_ks):
        ax = axes[0][ci]
        budgets = []
        for method in ordered:
            series = series_by_k[k].get(method)
            if not series:
                continue
            budgets = sorted(b for b in series if b > 0)
            if not budgets:
                continue
            ax.plot(budgets, [series[b] for b in budgets],
                    marker="o", markersize=3, linewidth=1.0,
                    color=METHOD_COLORS.get(method, "#333333"),
                    linestyle=METHOD_LINESTYLE.get(method, "-"),
                    label=METHOD_LABELS.get(method, method))
        if reference_line and budgets:
            # y = budget reference line.
            ax.plot(budgets, [b / 1024.0 for b in budgets],
                    color="#999999", linewidth=0.6, linestyle=":")
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        # MB tick labels, every other one blanked.
        ax.set_xticks(budgets)
        ax.set_xticklabels(budget_tick_labels(budgets))
        ax.tick_params(axis="x", which="minor", length=0)
        # Largest budget on the left.
        ax.invert_xaxis()
        if ci == 0:
            ax.set_ylabel(ylabel)
        ax.set_box_aspect(PANEL_BOX_ASPECT)
        if role in ("top", "solo"):
            ax.set_title(f"c = {k}")
        ax.grid(False)

    if role in ("bottom", "solo"):
        # Just under the tick labels. The default y leaves a gap under stacked rows.
        fig.supxlabel("block cache budget (MB)", fontsize=6, y=0.015)
    if role in ("top", "solo"):
        handles, labels = axes[0][0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center",
                   ncol=min(len(labels), 5), frameon=False, fontsize=6)
    fig.subplots_adjust(left=LEFT, right=RIGHT, bottom=bottom, top=top,
                        wspace=WSPACE)

    out_path = os.path.join(output_dir, out_name)
    fig.savefig(out_path, dpi=150)
    print(f"Saved: {out_path}")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description="Plot latency vs block-cache budget"
    )
    parser.add_argument("result_dir", help="Path to result directory")
    parser.add_argument("-o", "--output-dir", default=None,
                        help="Output directory (default: same as result_dir)")
    args = parser.parse_args()

    output_dir = args.output_dir or args.result_dir
    os.makedirs(output_dir, exist_ok=True)

    data, rss, idx, dat, cpu = load_result_dir(args.result_dir)
    draw_panels(data, "Median query latency (ms)",
                "memory_pressure.pdf", output_dir, role="top")
    # Latency and index reads stack. The rest stand alone.
    draw_panels(idx, "Mean index read (MB/query)",
                "memory_pressure_index_reads.pdf", output_dir, role="bottom")
    draw_panels(cpu, "Mean CPU time (ms/query)",
                "memory_pressure_cpu.pdf", output_dir, role="solo")
    draw_panels(dat, "Mean data read (MB/query)",
                "memory_pressure_data_reads.pdf", output_dir, role="solo")
    draw_panels(rss, "Peak RSS (GB)",
                "memory_pressure_rss.pdf", output_dir, role="solo",
                reference_line=True)


if __name__ == "__main__":
    main()
