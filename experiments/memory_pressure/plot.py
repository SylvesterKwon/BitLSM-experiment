#!/usr/bin/env python3
"""Plot query latency and read volume vs block-cache budget for memory_pressure.

One subplot per k (number of query attributes). x has one evenly spaced slot
per block-cache budget in MB, largest on the left. The latency row draws one
line per method. The read row draws one bar per method, index read stacked
under data read. Both give each panel its own linear y axis. Reads the
per-budget subdirs (mb8192/, ..., default/) the runner writes.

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
from matplotlib.colors import to_rgb
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

# Height/width of one panel's plot box.
PANEL_BOX_ASPECT = 0.702

plt.rcParams.update({
    "font.size": 6,
    "xtick.direction": "in", "ytick.direction": "in",
    "xtick.major.size": 2, "ytick.major.size": 2,
    "xtick.minor.size": 1, "ytick.minor.size": 1,
    "xtick.major.width": 0.3, "ytick.major.width": 0.3,
    "xtick.minor.width": 0.3, "ytick.minor.width": 0.3,
    "hatch.linewidth": 0.3,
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
# Bars hatch the variants that lines dash.
METHOD_HATCHES = {m: "xxxxxx" for m in METHOD_LINESTYLE}

BAR_EDGE_W = 0.3
# Fraction of a budget slot the bars of one group occupy.
BAR_GROUP_W = 0.84
# Margin outside the first and last budget slot, in slots.
X_MARGIN = 0.5
# Fill of the Index key. The Data key is its tint.
COMPONENT_KEY_COLOR = "#555555"
# Fraction of the tallest value left free above it on a linear y axis.
Y_HEADROOM = 0.08

BUDGET_DIR = re.compile(r"^mb(\d+)$")
FILE_PATTERN = re.compile(
    r"^read_seq_sel([\d.]+)_k(\d+)_r(\d+)_(.+)_read_log\.csv$"
)


def tint(color, strength=0.38):
    """`color` mixed toward white. strength 1 returns it unchanged."""
    return tuple(1 - strength * (1 - v) for v in to_rgb(color))


def panel_budgets(by_method):
    """Positive budgets any method has in one panel, largest first."""
    return sorted({b for series in by_method.values() for b in series if b > 0},
                  reverse=True)


def budget_tick_labels(budgets):
    """Label every other budget of a largest-first list, blanking the rest."""
    return [str(b) if i % 2 == 0 else "" for i, b in enumerate(budgets)]


def set_budget_axis(ax, budgets):
    """One evenly spaced slot per budget, in list order."""
    ax.set_xticks(range(len(budgets)))
    ax.set_xticklabels(budget_tick_labels(budgets))
    ax.set_xlim(-X_MARGIN, len(budgets) - 1 + X_MARGIN)


def set_zero_based_y(ax):
    """Linear y axis from zero to just above the panel's tallest value."""
    top = ax.dataLim.y1
    if np.isfinite(top) and top > 0:
        ax.set_ylim(0, top * (1 + Y_HEADROOM))


def plotted_methods(series_by_k):
    """Methods with a positive budget in any panel, in legend order."""
    present = []
    for by_method in series_by_k.values():
        for method, series in by_method.items():
            if method not in present and any(b > 0 for b in series):
                present.append(method)
    ordered = [m for m in METHOD_ORDER if m in present]
    return ordered + [m for m in present if m not in METHOD_ORDER]


def add_legend(fig, methods, lines=True, bars=False):
    """Legend strip above the panels, one entry per method.

    An entry shows a line sample, a bar swatch, or both side by side.
    """
    handles, labels = [], []
    for m in methods:
        color = METHOD_COLORS.get(m, "#333333")
        parts = []
        if lines:
            parts.append(Line2D([0], [0], color=color, marker="o", markersize=3,
                                linewidth=1.0,
                                linestyle=METHOD_LINESTYLE.get(m, "-")))
        if bars:
            parts.append(Patch(facecolor=color, hatch=METHOD_HATCHES.get(m),
                               edgecolor="black", linewidth=BAR_EDGE_W))
        handles.append(tuple(parts))
        labels.append(METHOD_LABELS.get(m, m))
    # A paired handle needs room for both samples.
    handlelength = 5.0 if lines and bars else 2.0
    fig.legend(handles, labels, loc="upper center",
               ncol=min(len(labels), 5), frameon=False, fontsize=6,
               handlelength=handlelength,
               handler_map={tuple: HandlerTuple(ndivide=None, pad=0.5)})


def add_component_key(ax):
    """Index/Data key in the panel's upper-left corner, ordered as in a bar."""
    handles = [
        Patch(facecolor=tint(COMPONENT_KEY_COLOR), edgecolor="black",
              linewidth=BAR_EDGE_W, label="Data read"),
        Patch(facecolor=COMPONENT_KEY_COLOR, edgecolor="black",
              linewidth=BAR_EDGE_W, label="Index read"),
    ]
    ax.legend(handles=handles, loc="upper left", frameon=False, fontsize=6,
              handlelength=0.9, handleheight=1.0, labelspacing=0.3,
              borderaxespad=0.25, handletextpad=0.5)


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


# The figures stack as (a) latency, (b) read breakdown. (a) carries the column
# titles and the legend for both, (b) the x label. Panel geometry is fixed so
# the columns stay aligned once stacked. WSPACE leaves room for per-panel
# y tick labels.
LEFT, RIGHT, WSPACE = 0.061, 0.995, 0.24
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
ROLES_WITH_TITLES = ("top", "solo")
ROLES_WITH_LEGEND = ("top", "solo")
ROLES_WITH_XLABEL = ("bottom", "solo")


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
                reference_line=False, linear=False, legend_bars=False):
    """One row of per-c panels, one line per method.

    The panels share a log y axis. `linear` gives each panel its own linear
    y axis from zero instead.
    `role` picks the margins for stacking: "top" keeps column titles and
    legend, "bottom" the x label, "middle" neither, "solo" all.
    `legend_bars` adds the bar swatches of a read breakdown stacked below.
    """
    all_ks = sorted(series_by_k)
    if not all_ks:
        return

    ncols = len(all_ks)
    fig_h, bottom, top = row_layout(role, ncols)
    fig, axes = plt.subplots(1, ncols, figsize=(FIG_W, fig_h),
                             squeeze=False, sharey=not linear)

    ordered = plotted_methods(series_by_k)

    for ci, k in enumerate(all_ks):
        ax = axes[0][ci]
        budgets = panel_budgets(series_by_k[k])
        slot = {b: i for i, b in enumerate(budgets)}
        for method in ordered:
            series = series_by_k[k].get(method, {})
            have = [b for b in budgets if b in series]
            if not have:
                continue
            ax.plot([slot[b] for b in have], [series[b] for b in have],
                    marker="o", markersize=3, linewidth=1.0,
                    color=METHOD_COLORS.get(method, "#333333"),
                    linestyle=METHOD_LINESTYLE.get(method, "-"))
        if reference_line and budgets:
            # y = budget reference line.
            ax.plot(range(len(budgets)), [b / 1024.0 for b in budgets],
                    color="#999999", linewidth=0.6, linestyle=":")
        if linear:
            set_zero_based_y(ax)
        else:
            ax.set_yscale("log")
        set_budget_axis(ax, budgets)
        if ci == 0:
            ax.set_ylabel(ylabel)
        ax.set_box_aspect(PANEL_BOX_ASPECT)
        if role in ROLES_WITH_TITLES:
            ax.set_title(f"c = {k}")
        ax.grid(False)

    if role in ROLES_WITH_XLABEL:
        # Just under the tick labels. The default y leaves a gap under stacked rows.
        fig.supxlabel("block cache budget (MB)", fontsize=6, y=0.015)
    if role in ROLES_WITH_LEGEND:
        add_legend(fig, ordered, bars=legend_bars)
    fig.subplots_adjust(left=LEFT, right=RIGHT, bottom=bottom, top=top,
                        wspace=WSPACE)

    out_path = os.path.join(output_dir, out_name)
    fig.savefig(out_path, dpi=150)
    print(f"Saved: {out_path}")
    plt.close(fig)


def draw_read_breakdown(idx_by_k, dat_by_k, out_name, output_dir, role="solo"):
    """One row of per-c panels, one stacked bar per method and budget.

    Index read sits on the baseline in the method colour, data read on top in
    its tint. Each panel has its own linear y axis. `role` as in draw_panels.
    """
    all_ks = sorted(idx_by_k)
    if not all_ks:
        return

    ncols = len(all_ks)
    fig_h, bottom, top = row_layout(role, ncols)
    fig, axes = plt.subplots(1, ncols, figsize=(FIG_W, fig_h), squeeze=False)

    ordered = plotted_methods(idx_by_k)
    bar_w = BAR_GROUP_W / len(ordered) if ordered else BAR_GROUP_W

    for ci, k in enumerate(all_ks):
        ax = axes[0][ci]
        budgets = panel_budgets(idx_by_k[k])
        for mi, method in enumerate(ordered):
            idx = idx_by_k[k].get(method, {})
            dat = dat_by_k.get(k, {}).get(method, {})
            xs, index_mb, data_mb = [], [], []
            for slot, b in enumerate(budgets):
                if idx.get(b) is None or dat.get(b) is None:
                    continue
                xs.append(slot - BAR_GROUP_W / 2 + bar_w * (mi + 0.5))
                index_mb.append(idx[b])
                data_mb.append(dat[b])
            color = METHOD_COLORS.get(method, "#333333")
            ax.bar(xs, index_mb, bar_w, color=color,
                   hatch=METHOD_HATCHES.get(method),
                   edgecolor="black", linewidth=BAR_EDGE_W)
            ax.bar(xs, data_mb, bar_w, bottom=index_mb, color=tint(color),
                   hatch=METHOD_HATCHES.get(method),
                   edgecolor="black", linewidth=BAR_EDGE_W)
        set_budget_axis(ax, budgets)
        ax.tick_params(axis="x", length=0)
        set_zero_based_y(ax)
        if ci == 0:
            ax.set_ylabel("Mean read (MB/query)")
        ax.set_box_aspect(PANEL_BOX_ASPECT)
        if role in ROLES_WITH_TITLES:
            ax.set_title(f"c = {k}")
        ax.grid(False)

    add_component_key(axes[0][0])
    if role in ROLES_WITH_XLABEL:
        fig.supxlabel("block cache budget (MB)", fontsize=6, y=0.015)
    if role in ROLES_WITH_LEGEND:
        add_legend(fig, ordered, lines=False, bars=True)
    fig.subplots_adjust(left=LEFT, right=RIGHT, bottom=bottom, top=top,
                        wspace=WSPACE)

    out_path = os.path.join(output_dir, out_name)
    fig.savefig(out_path, dpi=150)
    print(f"Saved: {out_path}")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description="Plot latency and read volume vs block-cache budget"
    )
    parser.add_argument("result_dir", help="Path to result directory")
    parser.add_argument("-o", "--output-dir", default=None,
                        help="Output directory (default: same as result_dir)")
    args = parser.parse_args()

    output_dir = args.output_dir or args.result_dir
    os.makedirs(output_dir, exist_ok=True)

    data, rss, idx, dat, cpu = load_result_dir(args.result_dir)
    # Latency and the read breakdown stack. The rest stand alone.
    draw_panels(data, "Median query latency (ms)",
                "memory_pressure.pdf", output_dir, role="top", linear=True,
                legend_bars=True)
    draw_read_breakdown(idx, dat, "memory_pressure_reads.pdf", output_dir,
                        role="bottom")
    draw_panels(cpu, "Mean CPU time (ms/query)",
                "memory_pressure_cpu.pdf", output_dir, role="solo")
    draw_panels(rss, "Peak RSS (GB)",
                "memory_pressure_rss.pdf", output_dir, role="solo",
                reference_line=True)


if __name__ == "__main__":
    main()
