#!/usr/bin/env python3
"""Plot the rho sensitivity experiment, one PDF per row of panels.

Reads the CSVs summarize_rho_sensitivity.py writes. The two rows are separate
single-column images of one geometry, to be stacked as subfigures. Every panel
has a log rho x-axis, coarse on the left and fine on the right, with a dotted
line at the default rho = 0.001. Only the ingest row carries the rho axis label.
A rho below EXACT_BELOW is the exact arm (every distinct value in its own bin).
It is drawn past an axis break right of the finest sweep rho and joined to
that point by a dotted line.
  rho_sensitivity_query.pdf   median query latency per predicate count c, and
                              median candidate-to-match ratio per c, 1 when
                              every candidate matches
  rho_sensitivity_ingest.pdf  ingest time and DB size relative to No Index
Each ingest panel has its own y range, which always includes 1, the No Index
level.

Usage:
    python3 experiments/nyc_taxi_seq_read/summarize_rho_sensitivity.py \\
        <read_dir> <candidates_dir> <ingest_dir>
    python3 experiments/nyc_taxi_seq_read/plot_rho_sensitivity.py <read_dir> \\
        [-o <output_dir>]
"""

import argparse
import csv
import math
import os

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

COLUMN_W = 3.333          # single text column, inches
BOX_ASPECT = 0.702        # panel aspect

# Geometry of one row image in inches. The panel size follows from the column
# width.
MARGIN_L, MARGIN_R = 0.56, 0.10
MARGIN_B, MARGIN_B_XLABEL = 0.15, 0.27
MARGIN_T, MARGIN_T_LEGEND = 0.05, 0.17
GAP_W = 0.60
YLABEL_X = 0.31           # axes edge to the y label, the same in every panel

QUERY_SUMMARY_CSV = "rho_sensitivity_query_summary.csv"
INGEST_CSV = "rho_sensitivity_ingest.csv"

# BitLSM red family, one shade per c.
C_COLORS = {1: "#F09080", 2: "#E05545", 3: "#B02525", 4: "#6B0F0F"}
C_MARKERS = {1: "o", 2: "s", 3: "D", 4: "^"}
INGEST_COLOR = "#E04040"  # the BitLSM method colour of the other figures

DEFAULT_RHO = 0.001

# The exact arm: 1/rho exceeds every attribute's per-SST distinct count. It is
# plotted at x = finest sweep rho / EXACT_GAP, past a break centred between the
# two in log x; BREAK_HALF is the x ratio from that centre to each break mark.
EXACT_BELOW = 1e-5
EXACT_GAP = 5.0
EXACT_LABEL = "Exact"
BREAK_HALF = 1.2

QUERY_PANELS = [
    ("{stat}_latency_ms", "{Stat} query\nlatency (ms)"),
    ("median_candidate_ratio", "Median candidate-\nto-match"),
]
INGEST_PANELS = [
    ("ingest_ms_vs_no_index", "Ingestion time\nw.r.t. No Index"),
    ("db_size_vs_no_index", "DB size\nw.r.t. No Index"),
]


def read_csv_rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def load_query_cells(summary_dir):
    """{(c, rho): summary row with numeric fields as floats}."""
    cells = {}
    for r in read_csv_rows(os.path.join(summary_dir, QUERY_SUMMARY_CSV)):
        row = {k: float(v) if v not in ("",) and k != "c" else v
               for k, v in r.items()}
        cells[(int(r["c"]), float(r["rho"]))] = row
    return cells


def load_ingest(summary_dir):
    """({rho: row}, no_index_row) with numeric fields as floats."""
    path = os.path.join(summary_dir, INGEST_CSV)
    if not os.path.exists(path):
        return {}, None
    arms, base = {}, None
    for r in read_csv_rows(path):
        row = {k: (float(v) if v != "" and k != "method" else v)
               for k, v in r.items()}
        if r["method"] == "no-index":
            base = row
        else:
            arms[float(r["rho"])] = row
    return arms, base


def split_rhos(rhos):
    """(sweep rhos ascending, exact rho or None)."""
    sweep = sorted(r for r in rhos if r >= EXACT_BELOW)
    exact = sorted(r for r in rhos if r < EXACT_BELOW)
    if len(exact) > 1:
        raise SystemExit(f"more than one rho below {EXACT_BELOW:g}: {exact}")
    return sweep, (exact[0] if exact else None)


def exact_x(sweep):
    """x position of the exact arm."""
    return min(sweep) / EXACT_GAP


def style_rho_axis(ax, rhos, label_all=False, decades=False, xlabel=True):
    """Log rho axis, coarse on the left and fine on the right.
    Every sampled rho gets a tick. By default every other one is labelled.
    decades=True labels only the decades. label_all labels them all.
    The exact arm's tick, past the break, is always labelled EXACT_LABEL."""
    sweep, exact = split_rhos(rhos)
    ticks = list(sweep)
    finest = min(sweep)
    if exact is not None:
        ticks.append(exact_x(sweep))
        finest = exact_x(sweep)
    ax.set_xscale("log")
    ax.set_xlim(max(sweep) * 1.35, finest / 1.35)   # inverted: fine to the right
    ax.xaxis.set_major_locator(mticker.FixedLocator(ticks))
    ax.xaxis.set_minor_locator(mticker.NullLocator())
    shown = sorted(sweep, reverse=True)
    if decades:
        shown = [r for r in shown
                 if abs(math.log10(r) - round(math.log10(r))) < 1e-9]
    elif not label_all:
        shown = shown[::2]

    def fmt(v, _):
        if exact is not None and abs(math.log(v / exact_x(sweep))) < 1e-6:
            return EXACT_LABEL
        hit = [r for r in shown if abs(math.log(v / r)) < 1e-6]
        return f"{hit[0]:g}" if hit else ""
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(fmt))
    if xlabel:
        ax.set_xlabel(r"$\rho$  (coarse $\rightarrow$ fine)")
    ax.tick_params(which="both", top=False, right=False)


def draw_axis_break(ax, sweep):
    """A '//' mark on the bottom and top spines between the finest sweep rho
    and the exact arm, each over a gap cut into the spine."""
    mid = math.sqrt(min(sweep) * exact_x(sweep))
    xs = [mid * BREAK_HALF, mid / BREAK_HALF]
    trans = ax.get_xaxis_transform()   # x in data, y in axes fraction
    for y in (0.0, 1.0):
        ax.plot(xs, [y, y], color="white", linewidth=2.0,
                solid_capstyle="butt", transform=trans, clip_on=False,
                zorder=4)
        ax.plot(xs, [y, y], linestyle="none", marker=[(-1, -1.8), (1, 1.8)],
                markersize=3.0, markeredgewidth=0.5, color="black",
                transform=trans, clip_on=False, zorder=5)


def plot_series(ax, points, axis_rhos, label=None, **style):
    """points is {rho: y}. Sweep points as one line in the given style; the
    exact arm as a marker past the break, joined to the finest sweep point by
    a dotted line."""
    sweep, exact = split_rhos(axis_rhos)
    xs = [r for r in sweep if r in points]
    ax.plot(xs, [points[r] for r in xs], label=label, **style)
    if exact is None or exact not in points or not xs:
        return
    x_end = exact_x(sweep)
    ax.plot([xs[0], x_end], [points[xs[0]], points[exact]], linestyle=":",
            color=style.get("color"), linewidth=style.get("linewidth"),
            zorder=style.get("zorder"))
    ax.plot([x_end], [points[exact]], linestyle="none",
            marker=style.get("marker"), markersize=style.get("markersize"),
            color=style.get("color"), zorder=style.get("zorder"))


def log_y(ax):
    """Log y labelled at the decades as powers of ten."""
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(mticker.LogLocator(base=10.0, numticks=12))
    ax.yaxis.set_major_formatter(mticker.LogFormatterMathtext())
    ax.yaxis.set_minor_formatter(mticker.NullFormatter())


def save(fig, out_dir, name):
    out = os.path.join(out_dir, name)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"  wrote {out}")


def row_figure(rhos, ylabels, legend=False, xlabel=True):
    """One image: two panels side by side in the shared geometry, with room
    above them for a legend row when legend is set, and below them for the
    rho axis label when xlabel is set."""
    margin_t = MARGIN_T_LEGEND if legend else MARGIN_T
    margin_b = MARGIN_B_XLABEL if xlabel else MARGIN_B
    panel_w = (COLUMN_W - MARGIN_L - MARGIN_R - GAP_W) / 2
    panel_h = panel_w * BOX_ASPECT
    fig_h = margin_b + panel_h + margin_t
    fig, axes = plt.subplots(1, 2, figsize=(COLUMN_W, fig_h))
    fig.subplots_adjust(left=MARGIN_L / COLUMN_W,
                        right=1 - MARGIN_R / COLUMN_W,
                        bottom=margin_b / fig_h, top=1 - margin_t / fig_h,
                        wspace=GAP_W / panel_w)
    sweep, exact = split_rhos(rhos)
    for ax, ylabel in zip(axes, ylabels):
        ax.axvline(DEFAULT_RHO, color="#5A5A5A", linewidth=0.5,
                   linestyle=":", zorder=1)
        style_rho_axis(ax, rhos, decades=True, xlabel=False)
        if exact is not None:
            draw_axis_break(ax, sweep)
        ax.set_ylabel(ylabel)
        ax.yaxis.set_label_coords(-YLABEL_X / panel_w, 0.5)
    if xlabel:
        # Centred on the panels, not on the image: the left margin is the
        # wider.
        fig.supxlabel(r"$\rho$  (coarse $\rightarrow$ fine)", fontsize=6,
                      x=panels_center(axes), y=0.015)
    return fig, axes


def panels_center(axes):
    """Figure x of the middle of the span the panels cover."""
    return (axes[0].get_position().x0 + axes[-1].get_position().x1) / 2


def plot_query_row(cells, out_dir, stat):
    rhos = sorted({rho for _, rho in cells})
    counts = sorted({c for c, _ in cells})
    if not rhos:
        print("  no read cells found, skipping the query row")
        return
    fig, axes = row_figure(
        rhos, [ylabel.format(Stat=stat.capitalize())
               for _, ylabel in QUERY_PANELS], legend=True, xlabel=False)
    for ax, (col, _) in zip(axes, QUERY_PANELS):
        col = col.format(stat=stat)
        for c in counts:
            points = {r: cells[(c, r)][col] for r in rhos if (c, r) in cells}
            plot_series(ax, points, rhos, label=f"c = {c}",
                        marker=C_MARKERS.get(c, "o"), markersize=1.6,
                        linewidth=1.0, color=C_COLORS.get(c, "#5A5A5A"),
                        zorder=3)
        log_y(ax)
    axes[1].set_ylim(bottom=0.6)
    # The c legend on one row above the panels.
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=len(labels), frameon=False,
               handlelength=1.6, loc="lower center",
               bbox_to_anchor=(panels_center(axes),
                               axes[0].get_position().y1))
    save(fig, out_dir, "rho_sensitivity_query.pdf")


def plot_ingest_row(arms, out_dir):
    if not arms:
        print("  no ingest summary found, skipping the ingest row")
        return
    rhos = sorted(arms)
    fig, axes = row_figure(rhos, [ylabel for _, ylabel in INGEST_PANELS])
    for ax, (col, _) in zip(axes, INGEST_PANELS):
        ys = [arms[r][col] for r in rhos]
        plot_series(ax, {r: arms[r][col] for r in rhos}, rhos, marker="o",
                    markersize=1.6, linewidth=1.0, color=INGEST_COLOR,
                    zorder=3)
        # From 1, the No Index level, whatever the panel's own range.
        lo, hi = min(ys + [1.0]), max(ys)
        ax.set_ylim(lo - 0.15 * (hi - lo), hi + 0.15 * (hi - lo))
    save(fig, out_dir, "rho_sensitivity_ingest.pdf")


def main():
    parser = argparse.ArgumentParser(
        description="Plot the rho sensitivity experiment")
    parser.add_argument("summary_dir",
                        help="Directory holding summarize_rho_sensitivity.py "
                             "output (by default the read result directory)")
    parser.add_argument("-o", "--output-dir", default=None,
                        help="Where to write the PDFs (default: summary_dir)")
    parser.add_argument("--stat", choices=["median", "mean"], default="median",
                        help="Per-cell statistic for the latency curves")
    args = parser.parse_args()

    out_dir = args.output_dir or args.summary_dir
    os.makedirs(out_dir, exist_ok=True)

    cells = load_query_cells(args.summary_dir)
    arms, _ = load_ingest(args.summary_dir)
    print(f"read cells: {len(cells)} "
          f"(c = {sorted({c for c, _ in cells})}, "
          f"{len({r for _, r in cells})} rho values); "
          f"ingest arms: {len(arms)}")
    plot_query_row(cells, out_dir, args.stat)
    plot_ingest_row(arms, out_dir)


if __name__ == "__main__":
    main()
