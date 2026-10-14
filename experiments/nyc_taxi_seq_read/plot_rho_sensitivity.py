#!/usr/bin/env python3
"""Plot the rho sensitivity experiment, one two-column figure.

Reads the CSVs summarize_rho_sensitivity.py writes and draws rho_sensitivity.pdf.
Three panels share a log rho x-axis, coarse on the left and fine on the right,
with a dotted line at the default rho = 0.001. Panels:
  median query latency per predicate count c
  median candidate-to-match ratio per c, 1 when every candidate matches
  ingest time and DB size relative to No Index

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

QUERY_SUMMARY_CSV = "rho_sensitivity_query_summary.csv"
INGEST_CSV = "rho_sensitivity_ingest.csv"

# BitLSM red family, one shade per c.
C_COLORS = {1: "#F09080", 2: "#E05545", 3: "#B02525", 4: "#6B0F0F"}
C_MARKERS = {1: "o", 2: "s", 3: "D", 4: "^"}

DEFAULT_RHO = 0.001

# Brown, a hue no method uses.
INGEST_STYLES = {
    "ingest_ms_vs_no_index":
        ("Ingest time", dict(color="#7A4A2A", marker="o")),
    "db_size_vs_no_index":
        ("DB size", dict(color="#C49A6C", marker="^")),
}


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


def style_rho_axis(ax, rhos, label_all=False, decades=False, xlabel=True):
    """Log rho axis, coarse on the left and fine on the right.
    Every sampled rho gets a tick. By default every other one is labelled.
    decades=True labels only the decades. label_all labels them all."""
    ax.set_xscale("log")
    ax.set_xlim(max(rhos) * 1.35, min(rhos) / 1.35)   # inverted: fine to the right
    ax.xaxis.set_major_locator(mticker.FixedLocator(rhos))
    ax.xaxis.set_minor_locator(mticker.NullLocator())
    shown = sorted(rhos, reverse=True)
    if decades:
        shown = [r for r in shown
                 if abs(math.log10(r) - round(math.log10(r))) < 1e-9]
    elif not label_all:
        shown = shown[::2]

    def fmt(v, _):
        hit = [r for r in shown if abs(math.log(v / r)) < 1e-6]
        return f"{hit[0]:g}" if hit else ""
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(fmt))
    if xlabel:
        ax.set_xlabel(r"$\rho$  (coarse $\rightarrow$ fine)")
    ax.tick_params(which="both", top=False, right=False)


def log_y(ax):
    """Log y labelled at the decades as powers of ten."""
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(mticker.LogLocator(base=10.0))
    ax.yaxis.set_major_formatter(mticker.LogFormatterMathtext())
    ax.yaxis.set_minor_formatter(mticker.NullFormatter())


def save(fig, out_dir, name):
    out = os.path.join(out_dir, name)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {out}")


def c_legend(fig_or_ax, handles, labels, **kw):
    fig_or_ax.legend(handles, labels, ncol=len(labels), frameon=False,
                     handlelength=1.6, **kw)


def plot_row(cells, arms, out_dir, stat):
    rhos = sorted({rho for _, rho in cells})
    counts = sorted({c for c, _ in cells})
    if not rhos:
        print("  no read cells found, skipping the figure")
        return

    fig, axes = plt.subplots(1, 3, figsize=(7, 1.85))
    fig.subplots_adjust(left=0.07, right=0.995, bottom=0.16, top=0.86,
                        wspace=0.42)
    for ax in axes:
        ax.set_box_aspect(BOX_ASPECT)
        ax.axvline(DEFAULT_RHO, color="#5A5A5A", linewidth=0.5,
                   linestyle=":", zorder=1)

    query_panels = [
        (axes[0], f"{stat}_latency_ms",
         f"{stat.capitalize()} query latency (ms)"),
        (axes[1], "median_candidate_ratio", "Median candidate-to-match"),
    ]
    for ax, col, ylabel in query_panels:
        for c in counts:
            xs = [r for r in rhos if (c, r) in cells]
            ax.plot(xs, [cells[(c, r)][col] for r in xs],
                    marker=C_MARKERS.get(c, "o"), markersize=2.5,
                    linewidth=1.0, color=C_COLORS.get(c, "#5A5A5A"),
                    label=f"c = {c}", zorder=3)
        ax.set_ylabel(ylabel)
        log_y(ax)
    axes[1].set_ylim(bottom=0.6)
    ax = axes[2]
    if arms:
        irhos = sorted(arms)
        vals = []
        for col, (label, style) in INGEST_STYLES.items():
            ys = [arms[r][col] for r in irhos]
            vals += ys
            ax.plot(irhos, ys, markersize=2.5, linewidth=1.0, label=label,
                    zorder=3, **style)
        lo, hi = min(vals + [1.0]), max(vals)
        ax.set_ylim(lo - 0.15 * (hi - lo), hi + 0.15 * (hi - lo))
    else:
        print("  no ingest summary found, leaving the third panel empty")
    ax.set_ylabel("Ingest cost relative\nto No Index")

    for ax in axes:
        style_rho_axis(ax, rhos, xlabel=False)
    fig.supxlabel(r"$\rho$  (coarse $\rightarrow$ fine)", fontsize=6,
                  y=0.035)
    # Legends on one row above the panels. c over the two query panels, the
    # ingest costs over the third.
    b0, b1, b2 = (ax.get_position() for ax in axes)
    handles, labels = axes[0].get_legend_handles_labels()
    c_legend(fig, handles, labels, loc="lower center",
             bbox_to_anchor=((b0.x0 + b1.x1) / 2, b0.y1 + 0.005))
    if arms:
        handles, labels = axes[2].get_legend_handles_labels()
        c_legend(fig, handles, labels, loc="lower center",
                 bbox_to_anchor=((b2.x0 + b2.x1) / 2, b2.y1 + 0.005))
    save(fig, out_dir, "rho_sensitivity.pdf")


def main():
    parser = argparse.ArgumentParser(
        description="Plot the rho sensitivity experiment")
    parser.add_argument("summary_dir",
                        help="Directory holding summarize_rho_sensitivity.py "
                             "output (by default the read result directory)")
    parser.add_argument("-o", "--output-dir", default=None,
                        help="Where to write the PDF (default: summary_dir)")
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
    plot_row(cells, arms, out_dir, args.stat)


if __name__ == "__main__":
    main()
