#!/usr/bin/env python3
"""
Paired A/B of the read-path phase profile.

Runs every (workload, method) cell of a read exp_set under several arms
against the same DBs. An arm is a honk_player binary plus a phase_profile
setting:

    base  baseline build, no instrumentation in the binary
    off   instrumented build, phase_profile 0
    on    instrumented build, phase_profile 1

The arms of a cell run back to back and their order rotates per cell and per
repetition. Each arm writes its read CSVs to <result>/<arm>/rep<k>/.
summarize_phase_profile.py reads that layout.

The arms are comparable only while the LSM stays as it is, so the SST files
of each DB (name and size) are recorded before its first run and compared
after every run. Any change aborts the sweep.

Usage:
    python3 experiments/nyc_taxi_seq_read/run_phase_ab.py exp_set/<params>.json \\
        --pk_mode uuid --build-dir build-perfctx \\
        --base-build-dir build-base-fefb6fb --reps 2 --hw-reset --cooldown 10
"""

import argparse
import json
import os
import sys
from datetime import datetime

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from run import binary_path, build_command, encode_method_params, workload_stem  # noqa: E402
from run_common import (  # noqa: E402
    add_common_args,
    cartesian_combinations,
    cooldown_sleep,
    make_result_dir,
    maybe_run_as_daemon,
    parse_method_filter,
    reset_hardware,
    resolve_workload_paths,
    run_process,
    setup_logging,
    teardown_logging,
    write_run_meta,
)


def sst_listing(db_path: str) -> dict:
    """{name: size} of the SST files of a DB directory."""
    return {e.name: e.stat().st_size for e in os.scandir(db_path)
            if e.name.endswith(".sst")}


def abort(message: str):
    """Exit with `message` on stdout too: the run log captures stdout only,
    and daemon mode discards stderr."""
    print(message, flush=True)
    sys.exit(message)


def binary_stat(path: str) -> dict:
    st = os.stat(path)
    return {"path": path, "size": st.st_size,
            "mtime": datetime.fromtimestamp(st.st_mtime)
            .isoformat(timespec="seconds")}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    add_common_args(parser)
    parser.add_argument("--pk_mode", choices=["uuid", "ulid"], required=True)
    parser.add_argument("--build-dir", default="build",
                        help="Instrumented build (arms off, on)")
    parser.add_argument("--base-build-dir", default=None,
                        help="Baseline build (arm base)")
    parser.add_argument("--arms", default=None,
                        help="Comma-separated arms to run "
                             "(default: off,on, plus base with --base-build-dir)")
    parser.add_argument("--reps", type=int, default=1)
    parser.add_argument("--db-path-base", default=None,
                        help="Override the exp_set's db_path_base")
    args = parser.parse_args()

    if args.arms:
        arms = args.arms.split(",")
    else:
        arms = (["base"] if args.base_build_dir else []) + ["off", "on"]
    for arm in arms:
        if arm not in ("base", "off", "on"):
            sys.exit(f"Unknown arm: {arm}")
    if "base" in arms and not args.base_build_dir:
        sys.exit("Arm base needs --base-build-dir")

    maybe_run_as_daemon(args)

    binaries = {"off": binary_path(args.build_dir),
                "on": binary_path(args.build_dir)}
    if args.base_build_dir:
        binaries["base"] = binary_path(args.base_build_dir)

    with open(args.config) as f:
        config = json.load(f)
    exp_set_name = os.path.splitext(os.path.basename(args.config))[0]
    exp_label = f"nyc_taxi_seq_read_phase_ab_{exp_set_name}"
    db_path_base = args.db_path_base or config["db_path_base"]
    workloads = resolve_workload_paths(config["workload"])
    # phase_profile is the arm's, not the exp_set's.
    common_params = {k: v for k, v in config.get("common_params", {}).items()
                     if k != "phase_profile"}
    methods = config["methods"]
    method_filter = parse_method_filter(args)
    if method_filter:
        methods = [m for m in methods if m["name"] in method_filter]
        if not methods:
            sys.exit(f"No methods matched: {method_filter}")

    cells = [(w, m, combo)
             for w in workloads
             for m in methods
             for combo in cartesian_combinations(m.get("params", {}))]
    total_runs = args.reps * len(cells) * len(arms)
    output_dir = make_result_dir(exp_label)
    log_file, log_path = setup_logging(exp_label)

    try:
        print(f"config   : {args.config}")
        print(f"label    : {exp_label}")
        print(f"db base  : {db_path_base}")
        print(f"arms     : {', '.join(arms)}")
        for arm in arms:
            print(f"           - {arm}: {binaries[arm]}")
        print(f"axes     : {args.reps} rep(s) x {len(cells)} cell(s) "
              f"x {len(arms)} arm(s)")
        print(f"total    : {total_runs} run(s)")
        print(f"cooldown : {args.cooldown}s between runs")
        print(f"hw-reset : {'on (sudo)' if args.hw_reset else 'off'}")
        if args.dry_run:
            print("mode     : dry-run\n")
        else:
            print()
            write_run_meta(output_dir, args.config, config, binaries[arms[0]],
                           log_path)
            with open(os.path.join(output_dir, "ab_meta.json"), "w") as f:
                json.dump({"arms": arms, "reps": args.reps,
                           "binaries": {a: binary_stat(binaries[a])
                                        for a in arms}}, f, indent=2)
            if args.hw_reset:
                print("[pre-run] initial hw-reset ...")
                reset_hardware(db_path_base)
                if args.cooldown > 0:
                    cooldown_sleep(args.cooldown)

        idx = 0
        sst_before = {}
        for rep in range(1, args.reps + 1):
            for cell_idx, (workload, method, combo) in enumerate(cells):
                name = method["name"]
                db_path = (f"{db_path_base}/{args.pk_mode}/{name}/"
                           f"{encode_method_params(combo)}")
                shift = (rep - 1 + cell_idx) % len(arms)
                for arm in arms[shift:] + arms[:shift]:
                    idx += 1
                    arm_params = dict(common_params)
                    if arm != "base":
                        arm_params["phase_profile"] = 1 if arm == "on" else 0
                    arm_dir = os.path.join(output_dir, arm, f"rep{rep}")
                    cmd = build_command(name, workload, db_path, arm_dir, combo,
                                        arm_params,
                                        method.get("query_limit", 0),
                                        binaries[arm])
                    print(f"[{idx}/{total_runs}] [rep{rep}]"
                          f"[{workload_stem(workload)}][{name}][{arm}] "
                          f"{' '.join(cmd)}")
                    if args.dry_run or idx < args.start_from:
                        continue
                    if not os.path.exists(db_path):
                        abort(f"DB path does not exist: {db_path}")
                    os.makedirs(arm_dir, exist_ok=True)
                    if db_path not in sst_before:
                        sst_before[db_path] = sst_listing(db_path)
                        print(f"  [sst-guard] {db_path}: "
                              f"{len(sst_before[db_path])} SST files recorded")
                    rc, _ = run_process(cmd)
                    if rc != 0:
                        abort(f"Run failed (exit {rc}): {' '.join(cmd)}")
                    sst_after = sst_listing(db_path)
                    if sst_after != sst_before[db_path]:
                        before = sst_before[db_path]
                        gone = sorted(set(before) - set(sst_after))
                        new = sorted(set(sst_after) - set(before))
                        resized = sorted(n for n in set(before) & set(sst_after)
                                         if before[n] != sst_after[n])
                        abort(f"[sst-guard] SST files of {db_path} changed "
                              f"during run {idx}: {len(gone)} removed, "
                              f"{len(new)} added, {len(resized)} resized. "
                              f"Aborting.")
                    print(f"  [sst-guard] {db_path}: unchanged")
                    print()
                    if args.hw_reset:
                        reset_hardware(db_path_base)
                    if args.cooldown > 0 and idx < total_runs:
                        cooldown_sleep(args.cooldown)
    finally:
        teardown_logging(log_file, log_path)


if __name__ == "__main__":
    main()
