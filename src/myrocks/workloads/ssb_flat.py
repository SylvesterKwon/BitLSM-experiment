"""SSB denormalized (lineorder_flat) workload.

Generated set: third_party/ssb-dbgen (pinned submodule) emits the 5
normalized .tbl files for a scale factor. A streaming join materializes
lineorder_flat as one pipe-delimited file. All engines load that file
byte-identically. The flat column set follows ClickHouse's lineorder_flat,
incl. D_YEAR/D_YEARMONTHNUM/D_YEARMONTH/D_WEEKNUMINYEAR. All 13 queries are
single-table conjunctive selections. LO_ORDERDATE is an integer datekey
(yyyymmdd). Filter-target dim strings are VARBINARY on all engines:
BITLSM_INDEX takes binary strings.

Index layouts:
  std          composite PK only
  sk_v1        std + one SK per filter column
  bi_v1        std + BITLSM_INDEX over the same filter columns (bitlsm)
  sk_bi_v1     sk_v1 + bi (bitlsm)
  composite_v1 std + per-template composites (COMPOSITE_INDEXES), SK upper
               bound
"""

import hashlib
import json
import os
import subprocess

from .base import (ENGINE_CLAUSE, SK_CF_COMMENT, Workload,
                   check_range_columns)

REPO_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", ".."))
DBGEN_SRC = os.path.join(REPO_ROOT, "third_party", "ssb-dbgen")
SSB_DATA = os.path.join(REPO_ROOT, "data", "sql", "ssb")
QUERY_DIR = os.path.join(REPO_ROOT, "workloads", "sql", "ssb_flat", "queries")

FLATTEN_VERSION = 1  # bump on any change to the flat schema/join logic

# (column, type, not_null). Order == on-disk column order of the flat file.
FLAT_COLUMNS = [
    ("LO_ORDERKEY", "BIGINT", True),
    ("LO_LINENUMBER", "INT", True),
    ("LO_CUSTKEY", "INT", True),
    ("LO_PARTKEY", "INT", True),
    ("LO_SUPPKEY", "INT", True),
    ("LO_ORDERDATE", "INT", True),          # yyyymmdd datekey
    ("LO_ORDERPRIORITY", "VARCHAR(15)", True),
    ("LO_SHIPPRIORITY", "INT", True),
    ("LO_QUANTITY", "INT", True),
    ("LO_EXTENDEDPRICE", "INT", True),
    ("LO_ORDTOTALPRICE", "INT", True),
    ("LO_DISCOUNT", "INT", True),
    ("LO_REVENUE", "INT", True),
    ("LO_SUPPLYCOST", "INT", True),
    ("LO_TAX", "INT", True),
    ("LO_COMMITDATE", "INT", True),
    ("LO_SHIPMODE", "VARCHAR(10)", True),
    ("C_NAME", "VARCHAR(25)", True),
    ("C_ADDRESS", "VARCHAR(25)", True),
    ("C_CITY", "VARBINARY(10)", True),
    ("C_NATION", "VARBINARY(15)", True),
    ("C_REGION", "VARBINARY(12)", True),
    ("C_PHONE", "VARCHAR(15)", True),
    ("C_MKTSEGMENT", "VARCHAR(10)", True),
    ("S_NAME", "VARCHAR(25)", True),
    ("S_ADDRESS", "VARCHAR(25)", True),
    ("S_CITY", "VARBINARY(10)", True),
    ("S_NATION", "VARBINARY(15)", True),
    ("S_REGION", "VARBINARY(12)", True),
    ("S_PHONE", "VARCHAR(15)", True),
    ("P_NAME", "VARCHAR(22)", True),
    ("P_MFGR", "VARBINARY(6)", True),
    ("P_CATEGORY", "VARBINARY(7)", True),
    ("P_BRAND", "VARBINARY(9)", True),
    ("P_COLOR", "VARCHAR(11)", True),
    ("P_TYPE", "VARCHAR(25)", True),
    ("P_SIZE", "INT", True),
    ("P_CONTAINER", "VARCHAR(10)", True),
    ("D_YEAR", "SMALLINT", True),
    ("D_YEARMONTHNUM", "INT", True),
    ("D_YEARMONTH", "VARCHAR(7)", True),
    ("D_WEEKNUMINYEAR", "TINYINT", True),
]

# Filter columns whose BITLSM key part is declared ORDERED. A binary key part
# is kEquality by default and cannot express a range. A binary column needs
# ORDERED when some query ranges over it. Only P_BRAND does (Q2.2 BETWEEN).
# Checked against the queries in create_table_sql.
BITLSM_RANGE_COLUMNS = {"P_BRAND"}

# Union of predicate columns across the 13 flat queries.
FILTER_COLUMNS = [
    "D_YEAR", "D_YEARMONTHNUM", "D_WEEKNUMINYEAR",
    "LO_DISCOUNT", "LO_QUANTITY",
    "P_MFGR", "P_CATEGORY", "P_BRAND",
    "S_REGION", "S_NATION", "S_CITY",
    "C_REGION", "C_NATION", "C_CITY",
]

# composite_v1: one composite per query template over its sargable predicate
# columns, equality columns first, range column last. Duplicates collapse.
# An index whose columns are a leading prefix of another is omitted. Entries
# are (name, columns, templates). plan=force_composite binds against the
# template list.
COMPOSITE_INDEXES = [
    ("comp_01", ["D_YEAR", "LO_DISCOUNT", "LO_QUANTITY"], ["q1_1"]),
    ("comp_02", ["D_YEARMONTHNUM", "LO_DISCOUNT", "LO_QUANTITY"], ["q1_2"]),
    ("comp_03", ["D_WEEKNUMINYEAR", "D_YEAR",
                "LO_DISCOUNT", "LO_QUANTITY"], ["q1_3"]),
    ("comp_04", ["P_CATEGORY", "S_REGION"], ["q2_1"]),
    ("comp_05", ["S_REGION", "P_BRAND"], ["q2_2", "q2_3"]),
    ("comp_06", ["C_REGION", "S_REGION", "D_YEAR"], ["q3_1"]),
    ("comp_07", ["C_NATION", "S_NATION", "D_YEAR"], ["q3_2"]),
    ("comp_08", ["C_CITY", "S_CITY", "D_YEAR"], ["q3_3"]),
    ("comp_09", ["C_CITY", "S_CITY", "D_YEARMONTHNUM"], ["q3_4"]),
    ("comp_10", ["C_REGION", "S_REGION", "P_MFGR", "D_YEAR"],
     ["q4_1", "q4_2"]),
    ("comp_11", ["S_NATION", "P_CATEGORY", "C_REGION", "D_YEAR"], ["q4_3"]),
]
COMPOSITE_FOR_QUERY = {f"ssbflat_{q}": name
                       for name, _, qs in COMPOSITE_INDEXES for q in qs}

# Canonical dbgen row counts at the submodule pin (SF1).
EXPECTED_TBL_ROWS_SF1 = {
    "customer": 30_000, "part": 200_000, "supplier": 2_000,
    "date": 2_557, "lineorder": 6_001_215,
}


class SsbFlatWorkload(Workload):

    def __init__(self, sf: int = 1):
        self.sf = sf
        self.name = f"ssbflat_sf{sf}"
        self.gen_dir = os.path.join(SSB_DATA, f"sf{sf}")
        self.flat_path = os.path.join(
            self.gen_dir, f"lineorder_flat.v{FLATTEN_VERSION}.tbl")
        self.EXPECTED_ROWS = {}
        self.EXPECTED_TOTAL_ROWS = None
        if sf == 1:
            self.EXPECTED_ROWS = {
                "lineorder_flat": EXPECTED_TBL_ROWS_SF1["lineorder"]}
            self.EXPECTED_TOTAL_ROWS = EXPECTED_TBL_ROWS_SF1["lineorder"]

    # ---- generation -------------------------------------------------------

    def _dbgen_binary(self) -> str:
        build = os.path.join(SSB_DATA, "dbgen-build")
        binary = os.path.join(build, "dbgen")
        if not os.path.exists(binary):
            subprocess.run(["cmake", "-S", DBGEN_SRC, "-B", build,
                            "-DCMAKE_BUILD_TYPE=Release"],
                           check=True, capture_output=True)
            subprocess.run(["cmake", "--build", build],
                           check=True, capture_output=True)
        return binary

    def _ensure_tbls(self):
        missing = [t for t in EXPECTED_TBL_ROWS_SF1
                   if not os.path.exists(os.path.join(self.gen_dir, f"{t}.tbl"))]
        if not missing:
            return
        binary = self._dbgen_binary()
        os.makedirs(self.gen_dir, exist_ok=True)
        env = dict(os.environ, DSS_CONFIG=os.path.dirname(binary))
        for flag in ("c", "p", "s", "d", "l"):
            subprocess.run([binary, "-f", "-s", str(self.sf), "-T", flag],
                           check=True, cwd=self.gen_dir, env=env,
                           capture_output=True)

    def _ensure_flat(self, log=print):
        """Streaming join. Dims in memory, lineorder streamed once. Deterministic
        given the .tbl set and FLATTEN_VERSION."""
        if os.path.exists(self.flat_path):
            return
        self._ensure_tbls()
        g = self.gen_dir

        def read_dim(fname, keycol=0):
            out = {}
            with open(os.path.join(g, fname)) as f:
                for line in f:
                    parts = line.rstrip("\n").rstrip("|").split("|")
                    out[parts[keycol]] = parts
            return out

        log(f"[{self.name}] flattening (v{FLATTEN_VERSION}) ...")
        cust = read_dim("customer.tbl")
        supp = read_dim("supplier.tbl")
        part = read_dim("part.tbl")
        date = read_dim("date.tbl")

        tmp = self.flat_path + ".tmp"
        rows = 0
        with open(os.path.join(g, "lineorder.tbl")) as fin, \
                open(tmp, "w") as fout:
            for line in fin:
                lo = line.rstrip("\n").rstrip("|").split("|")
                c, s, p = cust[lo[2]], supp[lo[4]], part[lo[3]]
                d = date[lo[5]]
                # c[1:8]=C_NAME..C_MKTSEGMENT, s[1:7]=S_NAME..S_PHONE,
                # p[1:9]=P_NAME..P_CONTAINER, d[4,5,6,11]=D_YEAR..D_WEEKNUMINYEAR
                fout.write("|".join(
                    lo + c[1:8] + s[1:7] + p[1:9]
                    + [d[4], d[5], d[6], d[11]]) + "\n")
                rows += 1
        os.replace(tmp, self.flat_path)

        meta = {
            "flatten_version": FLATTEN_VERSION,
            "sf": self.sf,
            "rows": rows,
            "dbgen_commit": subprocess.run(
                ["git", "-C", DBGEN_SRC, "rev-parse", "HEAD"],
                capture_output=True, text=True).stdout.strip(),
            "sha256": _file_sha256(self.flat_path),
        }
        with open(self.flat_path + ".meta.json", "w") as f:
            json.dump(meta, f, indent=2)
        log(f"[{self.name}] flat rows: {rows}")

    # ---- Workload interface ------------------------------------------------

    def verify_data(self):
        """Ensure the flat file exists, generating it if needed, and matches
        its recorded meta hash."""
        self._ensure_flat()
        with open(self.flat_path + ".meta.json") as f:
            meta = json.load(f)
        if meta["flatten_version"] != FLATTEN_VERSION:
            raise RuntimeError("flat file built by a different flatten "
                               "version — delete it to regenerate")
        if _file_sha256(self.flat_path) != meta["sha256"]:
            raise RuntimeError("lineorder_flat sha256 mismatch vs meta — "
                               "refusing to load corrupted data")

    def tables(self):
        return ["lineorder_flat"]

    def data_file(self, table):
        return self.flat_path

    def create_table_sql(self, table, engine, index_layout):
        cols = [f"    {c} {t}{' NOT NULL' if nn else ''}"
                for c, t, nn in FLAT_COLUMNS]
        cols.append("    PRIMARY KEY (LO_ORDERKEY, LO_LINENUMBER)")
        sk_cf = SK_CF_COMMENT if engine in ("myrocks", "bitlsm") else ""
        if index_layout in ("sk_v1", "sk_bi_v1"):
            for c in FILTER_COLUMNS:
                cols.append(f"    KEY sk_{c.lower()} ({c}){sk_cf}")
        if index_layout == "composite_v1":
            for name, icols, _ in COMPOSITE_INDEXES:
                cols.append(f"    KEY {name} ({', '.join(icols)}){sk_cf}")
        if index_layout in ("bi_v1", "sk_bi_v1"):
            assert engine == "bitlsm", "bi layouts are bitlsm-engine only"
            check_range_columns(
                BITLSM_RANGE_COLUMNS, self.queries(), FILTER_COLUMNS,
                {c for c, t, _ in FLAT_COLUMNS if "BINARY" in t.upper()},
                "ssb_flat")
            bi_parts = [f"{c} ORDERED" if c in BITLSM_RANGE_COLUMNS else c
                        for c in FILTER_COLUMNS]
            cols.append(
                f"    INDEX bi ({', '.join(bi_parts)}) BITLSM_INDEX")
        if index_layout not in ("std", "sk_v1", "bi_v1", "sk_bi_v1",
                                "composite_v1"):
            raise ValueError(f"unknown index_layout: {index_layout}")
        body = ",\n".join(cols)
        return (f"CREATE TABLE {table} (\n{body}\n) "
                f"ENGINE={ENGINE_CLAUSE[engine]}")

    def load_sql(self, table, csv_path):
        cols = ", ".join(c for c, _, _ in FLAT_COLUMNS)
        return (f"LOAD DATA LOCAL INFILE '{csv_path}' INTO TABLE {table} "
                f"CHARACTER SET latin1 "
                f"FIELDS TERMINATED BY '|' LINES TERMINATED BY '\\n' "
                f"({cols})")

    def bi_tables(self, index_layout):
        return ({"lineorder_flat"}
                if index_layout in ("bi_v1", "sk_bi_v1") else set())

    def secondary_indexes(self, index_layout):
        sks = [f"sk_{c.lower()}" for c in FILTER_COLUMNS]
        if index_layout == "sk_v1":
            return {"lineorder_flat": sks}
        if index_layout == "composite_v1":
            return {"lineorder_flat": [n for n, _, _ in COMPOSITE_INDEXES]}
        if index_layout == "bi_v1":
            return {"lineorder_flat": ["bi"]}
        if index_layout == "sk_bi_v1":
            return {"lineorder_flat": sks + ["bi"]}
        return {}

    def histogram_columns(self):
        return list(FILTER_COLUMNS)

    def composite_index_for(self, query_id):
        return COMPOSITE_FOR_QUERY.get(query_id)

    # ---- write axis (ingest_run.py) ---------------------------------------

    def insert_columns(self):
        return [c for c, _, _ in FLAT_COLUMNS]

    def parse_row(self, line: bytes):
        # Bytes: the connector sends them unconverted.
        return tuple(line.rstrip(b"\n").split(b"|"))

    def total_rows(self):
        with open(self.flat_path + ".meta.json") as f:
            return json.load(f)["rows"]

    def queries(self):
        out = {}
        for fname in sorted(os.listdir(QUERY_DIR)):
            if fname.endswith(".sql"):
                with open(os.path.join(QUERY_DIR, fname)) as f:
                    out[f"ssbflat_{fname[:-4]}"] = f.read().strip()
        return out


def _file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
