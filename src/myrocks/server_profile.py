"""Measurement-server settings profile.

exp_set JSONs override DEFAULTS through a top-level "server_common" block.
Knobs are semantic and expand to both engines. Per-engine raw args are not
exposed: a one-sided setting distorts results.

    "server_common": {
        "cache_bytes": 1073741824,      # buffer pool == block cache
        "direct_io": true,              # bypass OS page cache, both engines
        "relaxed_commit_flush": true,   # flush_log_at_trx_commit=0, both
        "io_capacity_iops": 1000,       # background IO not throttled below
        "lsm_background_jobs": 6         # the device, both engines
    }
"""

DEFAULTS = {
    "cache_bytes": 1 << 30,
    "direct_io": True,
    "relaxed_commit_flush": True,
    # innodb_io_capacity defaults to 200, a spinning-disk figure. 1000 and 2500
    # are the MySQL manual's figures for bus-attached SSDs.
    "io_capacity_iops": 1000,
    "io_capacity_max_iops": 2500,
    # RocksDB's max_background_jobs defaults to 2. 6 is RocksDB's recommendation
    # and what the honk write experiments use. InnoDB's background threads
    # default to 4 each.
    "lsm_background_jobs": 6,
}

COMMON_ARGS = ["--skip-log-bin", "--character-set-server=latin1",
               "--collation-server=latin1_swedish_ci"]


def resolve(server_common: dict = None) -> dict:
    profile = {**DEFAULTS, **(server_common or {})}
    unknown = set(profile) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"unknown server_common keys: {sorted(unknown)} "
                         f"(known: {sorted(DEFAULTS)})")
    return profile


def build_args(engine: str, profile: dict, write_path: bool = False) -> list:
    """mysqld args for one engine under a resolved profile. write_path=True
    also bypasses the OS page cache for LSM flush and compaction."""
    args = list(COMMON_ARGS)
    if engine == "innodb":
        args.append(f"--innodb-buffer-pool-size={profile['cache_bytes']}")
        if profile["direct_io"]:
            args.append("--innodb-flush-method=O_DIRECT")
        if profile["relaxed_commit_flush"]:
            args.append("--innodb-flush-log-at-trx-commit=0")
        args += [f"--innodb-io-capacity={profile['io_capacity_iops']}",
                 f"--innodb-io-capacity-max="
                 f"{profile['io_capacity_max_iops']}"]
    elif engine in ("myrocks", "bitlsm"):
        args.append(f"--rocksdb-block-cache-size={profile['cache_bytes']}")
        # Index/filter blocks outside the block cache, resident from boot. Cold
        # then measures data I/O only.
        args.append(
            f"--rocksdb-max-background-jobs={profile['lsm_background_jobs']}")
        args += ["--rocksdb-max-open-files=-1",
                 "--rocksdb-cache-index-and-filter-blocks=0",
                 "--rocksdb-pin-l0-filter-and-index-blocks-in-cache=0"]
        if profile["direct_io"]:
            args.append("--rocksdb-use-direct-reads=1")
            if write_path:
                args.append("--rocksdb-use-direct-io-for-flush-and-compaction=1")
        if profile["relaxed_commit_flush"]:
            args.append("--rocksdb-flush-log-at-trx-commit=0")
        # No io_capacity_iops counterpart: rocksdb_rate_limiter_bytes_per_sec
        # defaults to unlimited.
    else:
        raise ValueError(f"unknown engine: {engine}")
    return args
