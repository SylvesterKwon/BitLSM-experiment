#!/usr/bin/env python3
"""MyRocks integration test, perf-mode sweep.

Measures execution latency and counters per (engine, index_layout, query,
plan) cell on the release build. Each cell is a fresh server boot, then 1 cold
and K warm executions. Under direct I/O the OS page cache is not on the read
path, so the restart is the cold mechanism.

Requires build_kind=release and direct_io on every engine. All engines get a
unified 1G cache budget. Measurement args differ from load args and
server_args_hash records them per row. Every query must produce the same
order-independent result set on every engine and plan, or the sweep fails.

Usage:
    python3 experiments/myrocks_integration_test/perf_run.py exp_set/<params>.json [options]
"""

import csv
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

from run_common import (  # noqa: E402
    add_common_args, make_result_dir, maybe_run_as_daemon,
    parse_method_filter,
    setup_logging, teardown_logging, warn_if_cpu_unpinned,
)
from myrocks import metrics, server_profile  # noqa: E402
from myrocks.loader import (  # noqa: E402
    check_fixture_build, datadir_for, ensure_loaded, is_loaded,
)
from myrocks.server import MysqldServer  # noqa: E402
from myrocks.workloads.registry import make_workload  # noqa: E402

CSV_FIELDS = [
    "ts", "workload", "engine", "index_layout", "engine_params",
    "session_vars", "query_id", "plan", "forced_index",
    "chosen_access", "chosen_key",
    "cold_ms", "cold_ms_min", "cold_ms_max", "cold_reps",
    "warm_ms_median", "warm_ms_min", "warm_ms_max", "warm_reps",
    "rows_returned", "result_fingerprint", "fp_match",
] + metrics.KEY_COUNTERS + [
    "lsm_state", "server_args_hash", "mysql_commit", "bitlsm_commit",
]


def _measure_cold_once(datadir, profile, engine, workload, qid, sql, plan,
                       sec_idx, session_vars, warm_reps, sidecar_path,
                       force_index):
    """One boot, one cold execution, then the warm reps.

    Returns (row, build_info, args_hash)."""
    srv = MysqldServer(datadir, "release",
                       extra_args=server_profile.build_args(engine, profile))
    with srv:
        # Open every table before the timed run so cold_ms excludes table-open
        # cost. LOCK TABLES READ instantiates each handler and reads no rows.
        wconn = srv.connect(database=workload.name)
        wcur = wconn.cursor()
        wcur.execute("LOCK TABLES " + ", ".join(
            f"{t} READ" for t in workload.tables()))
        wcur.execute("UNLOCK TABLES")
        # bitlsm builds its estimator stats asynchronously after first open.
        # Force them current or every auto plan uses the sysvar fallback.
        if engine == "bitlsm":
            wcur.execute("SET GLOBAL rocksdb_bitlsm_estimator_refresh = 1")
        wcur.close()
        wconn.close()
        row = metrics.run_perf_cell(
            srv, workload.name, qid, sql, plan,
            secondary_indexes=sec_idx, session_vars=session_vars,
            warm_reps=warm_reps, sidecar_path=sidecar_path,
            force_index=force_index)
        return row, srv.build_info(), srv.args_hash()


def run(config_path, dry_run, start_from, method_filter=None):
    with open(config_path) as f:
        config = json.load(f)
    if method_filter:
        config["cells"] = [c for c in config["cells"]
                           if c["engine"] in method_filter]
        if not config["cells"]:
            sys.exit(f"No methods matched: {method_filter}")
    if config.get("build_kind") != "release":
        raise SystemExit("perf-mode requires build_kind=release; "
                         f"got {config.get('build_kind')!r}")

    exp_set = os.path.splitext(os.path.basename(config_path))[0]
    exp_name = os.path.basename(os.path.dirname(os.path.abspath(__file__)))
    exp_label = f"{exp_name}_{exp_set}"
    workload = make_workload(config)
    profile = server_profile.resolve(config.get("server_common"))
    if not profile["direct_io"]:
        # Without direct I/O the OS page cache survives a restart and no run
        # after the first is cold.
        raise SystemExit("perf-mode requires direct_io; got false")
    warm_reps = config.get("warm_reps", 5)
    # cold_ms is the median of cold_reps samples, one boot each. min/max carry
    # the spread. Median because interference only makes a run slower.
    cold_reps = config.get("cold_reps", 1)
    queries = workload.queries()
    if config.get("queries", "all") != "all":
        queries = {q: queries[q] for q in config["queries"]}
    cells = config["cells"]
    total = sum(len(queries) * len(c["plans"]) for c in cells)

    out_dir = make_result_dir(exp_label)
    log_file, log_path = setup_logging(exp_label)
    try:
        print(f"config : {config_path}")
        print(f"label  : {exp_label}")
        print(f"cells  : {total} (cold_reps={cold_reps}, warm_reps={warm_reps})")
        print(f"server : {profile}")
        print(f"output : {out_dir}")
        warn_if_cpu_unpinned()
        if dry_run:
            for c in cells:
                identity = workload.identity(
                    c["engine"], c["index_layout"], c.get("engine_params"))
                state = "cached" if is_loaded(identity) else "NEEDS LOAD"
                print(f"  [{state:>10}] {c['engine']}/{c['index_layout']} "
                      f"plans={c['plans']}")
                print(f"               {datadir_for(identity)}")
                print(f"               args="
                      f"{server_profile.build_args(c['engine'], profile)}")
            missing = sum(1 for c in cells if not is_loaded(
                workload.identity(c["engine"], c["index_layout"],
                                  c.get("engine_params"))))
            if missing:
                print(f"{missing} cell(s) need a datadir built first — "
                      f"load_run.py builds them")
            return 0

        os.makedirs(out_dir, exist_ok=True)
        csv_path = os.path.join(out_dir, "perf_mode.csv")
        fp_seen = {}      # query_id -> first fingerprint seen
        fp_mismatch = []
        idx = 0
        with open(csv_path, "w", newline="") as cf:
            writer = csv.DictWriter(cf, fieldnames=CSV_FIELDS)
            writer.writeheader()
            for cell in cells:
                engine, layout = cell["engine"], cell["index_layout"]
                eparams = cell.get("engine_params")
                identity = workload.identity(engine, layout, eparams)
                check_fixture_build(identity, "release")
                ensure_loaded(workload, engine, layout, "release", eparams)
                with open(os.path.join(datadir_for(identity),
                                       "LOADED.json")) as f:
                    marker = json.load(f)
                sec_idx = workload.secondary_indexes(layout)
                for qid, sql in queries.items():
                    for plan in cell["plans"]:
                        idx += 1
                        if idx < start_from:
                            continue
                        force_index = (workload.composite_index_for(qid)
                                       if plan == "force_composite" else None)
                        # q02 has no WHERE and no composite index. Run it
                        # un-hinted so all cells cover the same queries.
                        exec_plan = ("auto"
                                     if plan == "force_composite"
                                     and not force_index else plan)
                        sidecar = os.path.join(
                            out_dir, "counters",
                            f"{engine}-{layout}-{qid}-{plan}")
                        reps = []
                        for rep in range(cold_reps):
                            reps.append(_measure_cold_once(
                                datadir_for(identity), profile, engine,
                                workload, qid, sql, exec_plan, sec_idx,
                                cell.get("session_vars"), warm_reps,
                                f"{sidecar}-rep{rep}.json" if cold_reps > 1
                                else f"{sidecar}.json",
                                force_index))
                        # The median cold sample carries the row, so its
                        # counters and plan match the reported cold_ms.
                        reps.sort(key=lambda t: t[0]["cold_ms"])
                        row, binfo, args_hash = reps[len(reps) // 2]
                        colds = [t[0]["cold_ms"] for t in reps]
                        row["cold_ms_min"] = min(colds)
                        row["cold_ms_max"] = max(colds)
                        row["cold_reps"] = len(colds)
                        keys = {(t[0]["chosen_access"], t[0]["chosen_key"])
                                for t in reps}
                        if len(keys) > 1:
                            print(f"  PLAN UNSTABLE {engine}/{layout} {qid} "
                                  f"{plan}: {sorted(keys)}")
                        fp = row["result_fingerprint"]
                        if qid not in fp_seen:
                            fp_seen[qid] = fp
                        row["fp_match"] = int(fp == fp_seen[qid])
                        if not row["fp_match"]:
                            fp_mismatch.append((engine, layout, qid, plan))
                            print(f"RESULT MISMATCH {engine}/{layout} "
                                  f"{qid} {plan}")
                        row.update({
                            "ts": time.strftime("%H:%M:%S"),
                            "workload": workload.name,
                            "engine": engine,
                            "index_layout": layout,
                            # The driver stamps the plan it executed. The row
                            # keeps the plan the cell asked for.
                            "plan": plan,
                            "forced_index": force_index or "",
                            "engine_params": ";".join(
                                f"{k}={v}" for k, v in
                                sorted((eparams or {}).items())),
                            # Part of the cell identity. Two cells can differ
                            # only here.
                            "session_vars": ";".join(
                                f"{k}={v}" for k, v in
                                sorted((cell.get("session_vars")
                                        or {}).items())),
                            "lsm_state": marker.get("lsm_state"),
                            "server_args_hash": args_hash,
                            "mysql_commit": binfo["mysql_commit"][:12],
                            "bitlsm_commit": binfo["bitlsm_commit"][:12],
                        })
                        writer.writerow(row)
                        cf.flush()
                        spread = (f" [{row['cold_ms_min']}-"
                                  f"{row['cold_ms_max']}]"
                                  if cold_reps > 1 else "")
                        print(f"[{idx}/{total}] {engine}/{layout} {qid} "
                              f"{plan}: cold={row['cold_ms']}ms{spread} "
                              f"warm={row['warm_ms_median']}ms "
                              f"access={row['chosen_access']} "
                              f"key={row['chosen_key']}")
        print(f"result crosscheck: {len(fp_mismatch)} mismatches")
        for m in fp_mismatch:
            print(f"  MISMATCH {m[0]}/{m[1]} {m[2]} {m[3]}")
        print(f"done -> {csv_path}")
        return 1 if fp_mismatch else 0
    finally:
        teardown_logging(log_file, log_path)


def main():
    import argparse
    parser = argparse.ArgumentParser(
        description="MyRocks integration test perf sweep")
    add_common_args(parser)
    args = parser.parse_args()
    maybe_run_as_daemon(args)
    sys.exit(run(args.config, dry_run=args.dry_run,
                 start_from=args.start_from,
                 method_filter=parse_method_filter(args)))


if __name__ == "__main__":
    main()
