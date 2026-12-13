#!/usr/bin/env python3
"""
Per-query, per-predicate match counts for the workloads of a read param set.

Runs pred_matches offline against the si-ck DB, whose composite-key index
gives exact single-predicate counts. The counts are a property of the query
and the data, so one CSV per workload serves every method. Each output CSV
joins honk_player's read CSV on query_id.

Usage:
    python3 experiments/nyc_taxi_seq_read/count_pred_matches.py \\
        experiments/nyc_taxi_seq_read/exp_set/<params>.json --pk_mode uuid
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from run import workload_stem  # noqa: E402
from run_common import (  # noqa: E402
    PROJECT_ROOT,
    make_result_dir,
    resolve_workload_paths,
    run_process,
    write_run_meta,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("config")
    parser.add_argument("--pk_mode", choices=["uuid", "ulid"], required=True)
    parser.add_argument("--build-dir", default="build",
                        help="Build directory holding bin/pred_matches")
    parser.add_argument("--db-path-base", default=None,
                        help="Override the exp_set's db_path_base")
    parser.add_argument("--query_limit", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    binary = os.path.join(PROJECT_ROOT, args.build_dir, "bin", "pred_matches")
    with open(args.config) as f:
        config = json.load(f)
    exp_set = os.path.splitext(os.path.basename(args.config))[0]
    common = config.get("common_params", {})
    db_path_base = args.db_path_base or config["db_path_base"]
    db_path = f"{db_path_base}/{args.pk_mode}/si-ck/default"
    output_dir = None if args.dry_run else make_result_dir(
        f"nyc_taxi_seq_read_pred_matches_{exp_set}")
    if output_dir:
        write_run_meta(output_dir, args.config, config, binary)

    for workload in resolve_workload_paths(config["workload"]):
        name = f"{workload_stem(workload)}_pred_matches.csv"
        cmd = [binary, "--db_path", db_path, "--workload", workload,
               "--indexed_attrs", common["indexed_attrs"],
               "--output", os.path.join(output_dir or "<result>", name)]
        if args.query_limit:
            cmd += ["--query_limit", str(args.query_limit)]
        print(" ".join(cmd))
        if args.dry_run:
            continue
        if not os.path.exists(db_path):
            sys.exit(f"DB path does not exist: {db_path}")
        rc, _ = run_process(cmd)
        if rc != 0:
            sys.exit(f"pred_matches failed (exit {rc})")


if __name__ == "__main__":
    main()
