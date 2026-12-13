#!/usr/bin/env python3
"""Summarize a phase-profile A/B result directory (run_phase_ab.py layout).

Reads <result_dir>/<arm>/rep<k>/*_read_log.csv and writes three CSVs into
<result_dir>:

  phase_profile_summary.csv   per (method, k): mean and median of latency, the
                              CPU phases and the counters, from arm `on`
  phase_profile_checks.csv    per (method, k): phase sum vs thread CPU, and
                              the process-minus-thread CPU gap, from arm `on`
  phase_profile_overhead.csv  per (method, k, arm pair): median latency of
                              each arm and the paired per-query delta
  phase_profile_reference.csv with --reference-dir, per (method, k, arm):
                              records_matched against an earlier result
                              directory and the two median latencies

A query's value in an arm is its median over the repetitions. Deltas pair the
same query across two arms.

Usage:
    python3 experiments/nyc_taxi_seq_read/summarize_phase_profile.py <result_dir>
        [--candidates-dir <count_candidates result>]
        [--pred-matches-dir <count_pred_matches result>]
        [--reference-dir <earlier nyc_taxi_seq_read result>]
"""

import argparse
import csv
import os
import re
import statistics as st
from collections import defaultdict

FILE_PATTERN = re.compile(
    r"^(read_seq_sel([\d.]+)_k(\d+)_r\d+)_(.+)_read_log\.csv$")

PHASES = [
    "cpu_index_eval", "cpu_fragment_merge", "cpu_locate", "cpu_fetch_validate",
    "cpu_freshness", "cpu_memtable_scan", "cpu_other",
]
TIMES = ["latency_ms"] + PHASES + [
    "cpu_index_rank", "cpu_thread", "cpu_offthread", "wait_ms"]
COUNTERS = [
    "records_matched", "candidates", "index_units", "freshness_skipped",
    "freshness_multiget", "memtable_entries",
]


def load_arm(result_dir, arm):
    """{(workload, sel, k, method): {query_id: {column: [value per rep]}}}"""
    cells = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    arm_dir = os.path.join(result_dir, arm)
    if not os.path.isdir(arm_dir):
        return cells
    for rep in sorted(os.listdir(arm_dir)):
        rep_dir = os.path.join(arm_dir, rep)
        if not os.path.isdir(rep_dir):
            continue
        for fname in sorted(os.listdir(rep_dir)):
            m = FILE_PATTERN.match(fname)
            if not m:
                continue
            workload, sel, k, method = m.groups()
            with open(os.path.join(rep_dir, fname), newline="") as f:
                for r in csv.DictReader(f):
                    q = cells[(workload, sel, int(k), method)][int(r["query_id"])]
                    q["latency_ms"].append(float(r["time_elapsed_us"]) / 1000)
                    for c in TIMES[1:] + COUNTERS:
                        if r.get(c, "") != "":
                            q[c].append(float(r[c]))
    return cells


def per_query(cell, column):
    """Median over reps of `column`, per query that has it."""
    return {qid: st.median(cols[column])
            for qid, cols in cell.items() if cols.get(column)}


def write_csv(path, header, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    print(f"wrote {path} ({len(rows)} rows)")


def summarize_on(result_dir, on):
    summary, checks = [], []
    for key in sorted(on, key=lambda x: (float(x[1]), x[3], x[2])):
        _, sel, k, method = key
        cell = on[key]
        row = [method, sel, k, len(cell)]
        for c in TIMES + COUNTERS:
            v = list(per_query(cell, c).values())
            row += ([f"{st.mean(v):.6f}", f"{st.median(v):.6f}"]
                    if v else ["", ""])
        summary.append(row)

        thread = per_query(cell, "cpu_thread")
        if not thread:
            continue
        gaps, offs = [], []
        for qid, cols in cell.items():
            for i, t in enumerate(cols["cpu_thread"]):
                gaps.append(abs(sum(cols[p][i] for p in PHASES) - t))
                offs.append(cols["cpu_offthread"][i])
        offs.sort()
        med_thread = st.median(thread.values())
        pct = lambda p: offs[int(p * (len(offs) - 1))]
        checks.append([
            method, sel, k, len(gaps), f"{max(gaps):.6f}",
            f"{med_thread:.6f}", f"{offs[0]:.6f}", f"{st.median(offs):.6f}",
            f"{pct(0.95):.6f}", f"{pct(0.99):.6f}", f"{offs[-1]:.6f}",
            f"{sum(offs):.6f}", sum(1 for o in offs if o > 0.1),
            f"{100 * st.median(offs) / med_thread:.3f}" if med_thread else "",
        ])

    header = ["method", "selectivity", "k", "queries"]
    for c in TIMES + COUNTERS:
        header += [f"{c}_mean", f"{c}_median"]
    write_csv(os.path.join(result_dir, "phase_profile_summary.csv"),
              header, summary)
    write_csv(os.path.join(result_dir, "phase_profile_checks.csv"),
              ["method", "selectivity", "k", "samples",
               "max_abs_phase_sum_minus_thread_ms", "cpu_thread_median_ms",
               "cpu_offthread_min_ms", "cpu_offthread_median_ms",
               "cpu_offthread_p95_ms", "cpu_offthread_p99_ms",
               "cpu_offthread_max_ms", "cpu_offthread_sum_ms",
               "samples_offthread_over_0.1ms",
               "cpu_offthread_median_pct_of_thread"],
              checks)


def summarize_overhead(result_dir, arms):
    rows = []
    for a, b in (("off", "on"), ("base", "off"), ("base", "on")):
        if not arms.get(a) or not arms.get(b):
            continue
        for key in sorted(set(arms[a]) & set(arms[b]),
                          key=lambda x: (float(x[1]), x[3], x[2])):
            _, sel, k, method = key
            la = per_query(arms[a][key], "latency_ms")
            lb = per_query(arms[b][key], "latency_ms")
            ma = per_query(arms[a][key], "records_matched")
            mb = per_query(arms[b][key], "records_matched")
            common = sorted(set(la) & set(lb))
            if not common:
                continue
            deltas = [lb[q] - la[q] for q in common]
            med_a = st.median(la[q] for q in common)
            med_b = st.median(lb[q] for q in common)
            rows.append([
                method, sel, k, a, b, len(common),
                f"{med_a:.6f}", f"{med_b:.6f}",
                f"{100 * (med_b - med_a) / med_a:.3f}" if med_a else "",
                f"{st.median(deltas):.6f}",
                f"{100 * st.median(deltas) / med_a:.3f}" if med_a else "",
                sum(1 for d in deltas if d > 0),
                all(ma[q] == mb[q] for q in common),
            ])
    write_csv(os.path.join(result_dir, "phase_profile_overhead.csv"),
              ["method", "selectivity", "k", "arm_a", "arm_b", "queries",
               "latency_median_a_ms", "latency_median_b_ms",
               "median_diff_pct_of_a", "paired_delta_median_ms",
               "paired_delta_median_pct_of_a", "queries_b_slower",
               "matched_equal"],
              rows)


def summarize_reference(result_dir, arms, reference_dir):
    """records_matched and median latency of every arm against an earlier
    result directory. The reference logs carry integer ms only, so both
    medians are taken over ms truncated the same way."""
    rows = []
    for arm in ("base", "off", "on"):
        for key in sorted(arms.get(arm, {}),
                          key=lambda x: (float(x[1]), x[3], x[2])):
            workload, sel, k, method = key
            path = os.path.join(reference_dir,
                                f"{workload}_{method}_read_log.csv")
            if not os.path.exists(path):
                continue
            with open(path, newline="") as f:
                ref = {int(r["query_id"]): r for r in csv.DictReader(f)}
            matched = per_query(arms[arm][key], "records_matched")
            latency = per_query(arms[arm][key], "latency_ms")
            common = sorted(set(matched) & set(ref))
            if not common:
                continue
            bad = [q for q in common
                   if int(ref[q]["records_matched"]) != matched[q]]
            med_ref = st.median(float(ref[q]["time_elapsed_ms"])
                                for q in common)
            med_now = st.median(float(int(latency[q])) for q in common)
            rows.append([
                method, sel, k, arm, len(common), len(bad),
                f"{med_ref:.1f}", f"{med_now:.1f}",
                f"{100 * (med_now - med_ref) / med_ref:.2f}" if med_ref else "",
            ])
    write_csv(os.path.join(result_dir, "phase_profile_reference.csv"),
              ["method", "selectivity", "k", "arm", "queries",
               "records_matched_mismatches", "reference_latency_median_ms",
               "latency_median_ms", "diff_pct_of_reference"],
              rows)


def read_joined(path, column):
    with open(path, newline="") as f:
        return {int(r["query_id"]): r[column] for r in csv.DictReader(f)}


def cross_check(on, candidates_dir, pred_matches_dir):
    """Counter equality against the offline tools. Prints mismatches only."""
    for key in sorted(on, key=lambda x: (float(x[1]), x[3], x[2])):
        workload, _, k, method = key
        cell = on[key]
        if candidates_dir and method.startswith("bitlsm"):
            path = os.path.join(candidates_dir,
                                f"{workload}_{method}_candidates.csv")
            if os.path.exists(path):
                ref = read_joined(path, "candidates")
                got = per_query(cell, "candidates")
                bad = [q for q in got if q in ref and int(ref[q]) != got[q]]
                print(f"[candidates] {method} k={k}: {len(got)} queries, "
                      f"{len(bad)} mismatch(es) vs candidate_count")
        if pred_matches_dir and k == 1:
            path = os.path.join(pred_matches_dir,
                                f"{workload}_pred_matches.csv")
            if os.path.exists(path):
                ref = read_joined(path, "pred_matches")
                got = per_query(cell, "records_matched")
                bad = [q for q in got if q in ref and int(ref[q]) != got[q]]
                print(f"[pred_matches] {method} k=1: {len(got)} queries, "
                      f"{len(bad)} mismatch(es) vs records_matched")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("result_dir")
    ap.add_argument("--candidates-dir", default=None,
                    help="count_candidates.py result directory")
    ap.add_argument("--pred-matches-dir", default=None,
                    help="count_pred_matches.py result directory")
    ap.add_argument("--reference-dir", default=None,
                    help="Earlier nyc_taxi_seq_read result directory to "
                         "compare records_matched and latency against")
    args = ap.parse_args()

    arms = {arm: load_arm(args.result_dir, arm)
            for arm in ("base", "off", "on")}
    if not arms["on"]:
        raise SystemExit(f"No arm `on` read logs under {args.result_dir}")
    summarize_on(args.result_dir, arms["on"])
    summarize_overhead(args.result_dir, arms)
    if args.reference_dir:
        summarize_reference(args.result_dir, arms, args.reference_dir)
    cross_check(arms["on"], args.candidates_dir, args.pred_matches_dir)


if __name__ == "__main__":
    main()
