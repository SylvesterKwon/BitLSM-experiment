"""Per-identity datadir loading with caching.

ensure_loaded() is idempotent. identity -> deterministic datadir under
data/sql/db/. init + CREATE + LOAD + ANALYZE run once, marked by LOADED.json.
Later runs boot the cached datadir.
"""

import json
import os
import re
import shutil
import time

from . import server as _server
from .server import MysqldServer

# Load-server args, one set per engine. Also used by run.py (plan mode).
# Every value is set on both engines.
LOAD_CACHE_BYTES = 2 << 30      # 2 GiB, both engines
LOAD_IO_CAPACITY = 1000         # see server_profile.DEFAULTS
LOAD_IO_CAPACITY_MAX = 2500
LOAD_LSM_BACKGROUND_JOBS = 6    # see server_profile.DEFAULTS

_COMMON = ["--skip-log-bin",
           "--character-set-server=latin1",
           "--collation-server=latin1_swedish_ci"]
SERVER_ARGS = {
    "innodb": _COMMON + [
        f"--innodb-buffer-pool-size={LOAD_CACHE_BYTES}",
        "--innodb-flush-log-at-trx-commit=0",
        f"--innodb-io-capacity={LOAD_IO_CAPACITY}",
        f"--innodb-io-capacity-max={LOAD_IO_CAPACITY_MAX}"],
    # No io-capacity counterpart: rocksdb_rate_limiter_bytes_per_sec defaults
    # to 0 (unlimited).
    "myrocks": _COMMON + [
        f"--rocksdb-block-cache-size={LOAD_CACHE_BYTES}",
        "--rocksdb-flush-log-at-trx-commit=0",
        f"--rocksdb-max-background-jobs={LOAD_LSM_BACKGROUND_JOBS}"],
}
SERVER_ARGS["bitlsm"] = SERVER_ARGS["myrocks"]

MARKER = "LOADED.json"


def datadir_for(identity: str) -> str:
    # Read through the module: a caller may reassign server.DB_BASE.
    return os.path.join(_server.DB_BASE, identity)


def is_loaded(identity: str) -> bool:
    return os.path.exists(os.path.join(datadir_for(identity), MARKER))


def fixture_build(identity: str) -> dict:
    """The build recorded in a fixture's marker, or {} when unloaded."""
    path = os.path.join(datadir_for(identity), MARKER)
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        return json.load(f).get("build_info", {})


def check_fixture_build(identity: str, build_kind: str = "release") -> None:
    """Refuse a fixture written by a different engine build. The datadir name
    says nothing about the writer. Compares recorded commits. The remedy is
    to delete the datadir."""
    was = fixture_build(identity)
    if not was:
        return
    try:
        now = MysqldServer(datadir_for(identity), build_kind).build_info()
    except OSError:
        return
    drift = [(k, was.get(k), now.get(k))
             for k in ("bitlsm_commit", "mysql_commit")
             if was.get(k) and now.get(k) and was[k] != now[k]]
    if not drift:
        return
    parts = ", ".join(f"{k} {a[:12]} -> {b[:12]}" for k, a, b in drift)
    raise RuntimeError(
        f"{identity}: fixture was built by a different engine ({parts}). "
        f"Delete {datadir_for(identity)} and let the runner rebuild it.")


def server_for(workload, engine: str, index_layout: str,
               build_kind: str = "debug", engine_params: dict = None
               ) -> MysqldServer:
    identity = workload.identity(engine, index_layout, engine_params)
    return MysqldServer(datadir_for(identity), build_kind,
                        extra_args=SERVER_ARGS[engine])


# ROCKSDB_CFSTATS counters that are non-zero while the LSM has outstanding
# background work. The pending-byte estimate is logged only.
SETTLE_COUNTERS = ("COMPACTION_PENDING", "NUM_RUNNING_COMPACTIONS",
                   "MEM_TABLE_FLUSH_PENDING", "NUM_RUNNING_FLUSHES")
SETTLE_BYTES = "ESTIMATE_PENDING_COMPACTION_BYTES"
SETTLE_POLL_S = 2.0
# One zero reading can be the gap between two scheduled jobs. The backlog
# must stay empty this long to count as settled.
SETTLE_QUIET_S = 30.0
SETTLE_TIMEOUT_S = 3600.0


def _cfstats_sum(cur, stat_types) -> int:
    ph = ", ".join(["%s"] * len(stat_types))
    cur.execute(
        "SELECT COALESCE(SUM(VALUE), 0) FROM information_schema.ROCKSDB_CFSTATS"
        f" WHERE STAT_TYPE IN ({ph})", tuple(stat_types))
    row = cur.fetchone()
    return int(row[0]) if row and row[0] is not None else 0


def _wait_until_settled(cur, log, tag: str) -> str:
    """Block until RocksDB reports no pending or running compactions/flushes in
    any column family. Issues no manual compaction. Returns the lsm_state
    marker."""
    t0 = time.time()
    quiet_since = None
    while True:
        backlog = _cfstats_sum(cur, SETTLE_COUNTERS)
        now = time.time()
        if backlog:
            quiet_since = None
        else:
            if quiet_since is None:
                quiet_since = now
            elif now - quiet_since >= SETTLE_QUIET_S:
                pending = _cfstats_sum(cur, (SETTLE_BYTES,))
                log(f"[load:{tag}] lsm settled in {now - t0:.1f}s "
                    f"(pending compaction bytes: {pending})")
                return "settled"
        if now - t0 > SETTLE_TIMEOUT_S:
            log(f"[load:{tag}] lsm still busy after {now - t0:.0f}s "
                f"(backlog={backlog}) — recording settled-timeout")
            return "settled-timeout"
        time.sleep(SETTLE_POLL_S)



# InnoDB secondary indexes are added after the load and built by sorting.
# Insert-built, the load takes days once the change buffer fills.
_KEY_RE = re.compile(r"^\s*(?:UNIQUE\s+)?KEY\s+`?(\w+)`?\s*\(([^)]*)\)\s*,?\s*$",
                     re.IGNORECASE)


def _split_secondary_indexes(ddl: str):
    """(CREATE TABLE without its KEY clauses, [ADD INDEX fragments]). Returns
    the ddl unchanged and [] when there is nothing to split."""
    kept, adds = [], []
    for line in ddl.splitlines():
        m = _KEY_RE.match(line)
        if m:
            adds.append(f"ADD INDEX {m.group(1)} ({m.group(2).strip()})")
        else:
            kept.append(line)
    if not adds:
        return ddl, []
    # The line before the closing paren now ends in a stray comma.
    for i in range(len(kept) - 1, -1, -1):
        t = kept[i].rstrip()
        if t.endswith(","):
            kept[i] = t[:-1]
            break
    return "\n".join(kept), adds


def ensure_loaded(workload, engine: str, index_layout: str,
                  build_kind: str = "debug", engine_params: dict = None,
                  log=print) -> str:
    identity = workload.identity(engine, index_layout, engine_params)
    datadir = datadir_for(identity)
    if is_loaded(identity):
        return datadir

    log(f"[load:{identity}] verifying data against MANIFEST ...")
    workload.verify_data()

    if os.path.exists(datadir):
        log(f"[load:{identity}] incomplete previous load — rebuilding")
        shutil.rmtree(datadir)

    t0 = time.time()
    srv = server_for(workload, engine, index_layout, build_kind, engine_params)
    counts = {}
    with srv:
        conn = srv.connect()
        cur = conn.cursor()
        cur.execute(f"CREATE DATABASE {workload.name}")
        cur.execute(f"USE {workload.name}")

        rocks = engine in ("myrocks", "bitlsm")
        # Deferred only for InnoDB: a BITLSM_INDEX must exist during the load
        # to be built.
        deferred = {}
        for table in workload.tables():
            ddl = workload.create_table_sql(table, engine, index_layout)
            if not rocks:
                ddl, adds = _split_secondary_indexes(ddl)
                if adds:
                    deferred[table] = adds
            cur.execute(ddl)

        for table in workload.tables():
            csv_path = workload.data_file(table)
            # Bulk load writes SSTs directly and skips the memtable path that
            # builds the bitmap. bi tables load normally.
            bulk = rocks and table not in workload.bi_tables(index_layout)
            if bulk:
                cur.execute("SET SESSION rocksdb_bulk_load_allow_unsorted=1")
                cur.execute("SET SESSION rocksdb_bulk_load_allow_sk=1")
                cur.execute("SET SESSION rocksdb_bulk_load=1")
            elif rocks:
                # A multi-million-row LOAD in one transaction exceeds
                # rocksdb_max_row_locks. Periodic auto-commit releases them.
                cur.execute("SET SESSION rocksdb_commit_in_the_middle=1")
            t1 = time.time()
            cur.execute(workload.load_sql(table, csv_path))
            if bulk:
                cur.execute("SET SESSION rocksdb_bulk_load=0")
            cur.execute(f"SELECT COUNT(*) FROM {table}")
            counts[table] = cur.fetchone()[0]
            log(f"[load:{identity}] {table}: {counts[table]} rows "
                f"({time.time() - t1:.1f}s)")
            if counts[table] == 0:
                raise RuntimeError(f"{table} loaded 0 rows — aborting")
            want = getattr(workload, "EXPECTED_ROWS", {}).get(table)
            if want is not None and counts[table] != want:
                raise RuntimeError(
                    f"{table}: loaded {counts[table]} rows, expected {want} "
                    f"(canonical count for the frozen snapshot) — aborting")

        for table, adds in deferred.items():
            t1 = time.time()
            log(f"[load:{identity}] {table}: building {len(adds)} indexes ...")
            cur.execute(f"ALTER TABLE {table} " + ", ".join(adds))
            log(f"[load:{identity}] {table}: indexes built "
                f"({time.time() - t1:.1f}s)")

        want_total = getattr(workload, "EXPECTED_TOTAL_ROWS", None)
        if want_total is not None and sum(counts.values()) != want_total:
            raise RuntimeError(
                f"total rows {sum(counts.values())} != canonical "
                f"{want_total} — aborting")

        # Flush, then wait for leveled compaction to settle. No manual full
        # compaction: it would leave a read shape no running system is in.
        lsm_state = "n/a"
        if rocks:
            cur.execute("SET GLOBAL rocksdb_force_flush_memtable_now = 1")
            lsm_state = _wait_until_settled(cur, log, identity)

        for table in workload.tables():
            cur.execute(f"ANALYZE TABLE {table}")
            cur.fetchall()

        # engine_params {"hist": <tag>}: column histograms on the filter columns
        # for innodb and myrocks. Consulted only where index dives cannot
        # answer. Identity-forked.
        hist = "off"
        if engine in ("innodb", "myrocks") and (engine_params or {}).get("hist"):
            cols = workload.histogram_columns()
            if not cols:
                raise RuntimeError("hist engine_param set but workload "
                                   "defines no histogram_columns()")
            for table in workload.tables():
                cur.execute(f"ANALYZE TABLE {table} UPDATE HISTOGRAM ON "
                            + ", ".join(cols))
                cur.fetchall()
            hist = f"on:{engine_params['hist']}"

        marker = {
            "identity": identity,
            "workload": workload.name,
            "engine": engine,
            "index_layout": index_layout,
            "engine_params": engine_params or {},
            "row_counts": counts,
            "server_args_hash": srv.args_hash(),
            "build_info": srv.build_info(),
            "innodb_histograms": hist,
            "lsm_state": lsm_state,
            "load_seconds": round(time.time() - t0, 1),
            "loaded_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        }
        cur.close()
        conn.close()
    # Written after shutdown. A crashed load leaves no marker.
    with open(os.path.join(datadir, MARKER), "w") as f:
        json.dump(marker, f, indent=2)
    log(f"[load:{identity}] done in {marker['load_seconds']}s")
    return datadir
