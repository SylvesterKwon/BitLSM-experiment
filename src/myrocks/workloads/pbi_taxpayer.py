"""Public BI benchmark, Taxpayer workload, frozen set.

Source: cwida/public_bi_benchmark "Taxpayer" workbook (CMS Medicare Physician
& Other Supplier PUF), pinned to instance Taxpayer_2. Canonical table name
`taxpayer`, the target of all 22 vendored queries. MANIFEST.json pins the
sha256 of the source .gz and the prepared file. verify_data() only verifies.
Download and prep run via scripts/prepare_taxpayer.py.

Source dialect: pipe-delimited, no quote character, NULL = literal `null`,
indistinguishable from the string "null". Prep (PREP_VERSION) is
byte-transparent. It asserts 28 fields per line, prepends rid (1-based line
number) as surrogate PK, rewrites `null` -> \\N and escapes backslashes.
BITLSM attr columns cannot be PK columns. The server charset stays latin1:
UTF-8 source bytes pass through 1:1 and fit their Vertica octet widths.

Filter columns, the union over the 22 queries: hcpcs_description,
nppes_provider_city, nppes_provider_first_name, nppes_provider_last_org_name,
nppes_provider_state. VARBINARY on every engine: BITLSM_INDEX needs binary
strings.

Index layouts:
  std          PK (rid) only
  sk_v1        std + one SK per filter column
  bi_v1        std + BITLSM_INDEX over the filter columns (bitlsm engine)
  sk_bi_v1     sk_v1 + bi (bitlsm engine)
  composite_v1 std + per-template composites (COMPOSITE_INDEXES), SK upper
               bound
"""

import gzip
import hashlib
import json
import os

from .base import ENGINE_CLAUSE, SK_CF_COMMENT, Workload

REPO_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", ".."))
PBI_DATA = os.path.join(REPO_ROOT, "data", "sql", "public_bi")
WORKLOAD_DIR = os.path.join(REPO_ROOT, "workloads", "sql",
                            "publicbi_taxpayer")
QUERY_DIR = os.path.join(WORKLOAD_DIR, "queries")
MANIFEST_PATH = os.path.join(WORKLOAD_DIR, "MANIFEST.json")

PREP_VERSION = 1
NULL_TOKEN = b"null"
ZENODO_RECORD = "6344717"  # Public BI part 2

# (column, mysql_type, not_null). Order == CSV field order == Vertica DDL
# order. Tableau's "Number of Records" (always 1) is renamed number_of_records.
COLUMNS = [
    ("number_of_records", "SMALLINT", True),
    ("average_Medicare_allowed_amt", "DOUBLE", False),
    ("average_Medicare_payment_amt", "DOUBLE", False),
    ("average_submitted_chrg_amt", "DOUBLE", False),
    ("bene_day_srvc_cnt", "INT", False),
    ("bene_unique_cnt", "INT", False),
    ("hcpcs_code", "INT", False),
    ("hcpcs_description", "VARBINARY(28)", False),
    ("line_srvc_cnt", "INT", False),
    ("medicare_participation_indicator", "VARCHAR(1)", False),
    ("npi", "INT", True),
    ("nppes_credentials", "VARCHAR(20)", False),
    ("nppes_entity_code", "VARCHAR(1)", False),
    ("nppes_provider_city", "VARBINARY(28)", False),
    ("nppes_provider_country", "VARCHAR(2)", False),
    ("nppes_provider_first_name", "VARBINARY(20)", False),
    ("nppes_provider_gender", "VARCHAR(1)", False),
    ("nppes_provider_last_org_name", "VARBINARY(70)", False),
    ("nppes_provider_mi", "VARCHAR(1)", False),
    ("nppes_provider_state", "VARBINARY(2)", False),
    ("nppes_provider_street1", "VARCHAR(55)", False),
    ("nppes_provider_street2", "VARCHAR(55)", False),
    ("nppes_provider_zip", "INT", False),
    ("place_of_service", "VARCHAR(1)", False),
    ("provider_type", "VARCHAR(43)", False),
    ("stdev_Medicare_allowed_amt", "DOUBLE", False),
    ("stdev_Medicare_payment_amt", "DOUBLE", False),
    ("stdev_submitted_chrg_amt", "DOUBLE", False),
]

FILTER_COLUMNS = [
    "hcpcs_description", "nppes_provider_city", "nppes_provider_first_name",
    "nppes_provider_last_org_name", "nppes_provider_state",
]

# composite_v1: one composite per query template over its sargable predicate
# columns, all equality here. Duplicates collapse. An index whose columns
# are a leading prefix of another is omitted. Entries are (name, columns,
# templates). plan=force_composite binds against the template list.
COMPOSITE_INDEXES = [
    ("comp_01", ["nppes_provider_last_org_name",
                "nppes_provider_first_name",
                "nppes_provider_state",
                "hcpcs_description"],
     ["q04", "q05", "q07", "q09", "q10", "q11", "q14", "q17", "q18", "q19"]),
    ("comp_02", ["hcpcs_description", "nppes_provider_state",
                "nppes_provider_city"],
     ["q03", "q12", "q15", "q16", "q20", "q21", "q22"]),
    ("comp_03", ["nppes_provider_last_org_name",
                "nppes_provider_state"],
     ["q01", "q06"]),
    ("comp_04", ["nppes_provider_first_name",
                "nppes_provider_state"],
     ["q08", "q13"]),
]
# q02 has no WHERE and no composite.
COMPOSITE_FOR_QUERY = {f"pbitax_{q}": name
                       for name, _, qs in COMPOSITE_INDEXES for q in qs}

# Row counts stream-counted from the Zenodo files.
EXPECTED_ROWS_BY_INSTANCE = {1: 9_153_273, 2: 9_153_273}


class PbiTaxpayerWorkload(Workload):

    def __init__(self, instance: int = 2):
        self.instance = instance
        self.name = f"pbi_taxpayer{instance}"
        self.src_gz = os.path.join(PBI_DATA, f"Taxpayer_{instance}.csv.gz")
        self.prepared_path = os.path.join(
            PBI_DATA, f"taxpayer{instance}.v{PREP_VERSION}.csv")
        want = EXPECTED_ROWS_BY_INSTANCE.get(instance)
        self.EXPECTED_ROWS = {"taxpayer": want} if want else {}
        self.EXPECTED_TOTAL_ROWS = want

    # ---- Workload interface ------------------------------------------------

    def verify_data(self):
        if not os.path.exists(MANIFEST_PATH):
            raise RuntimeError(
                "no MANIFEST.json — run scripts/prepare_taxpayer.py first")
        with open(MANIFEST_PATH) as f:
            man = json.load(f)
        if man["instance"] != self.instance \
                or man["prep_version"] != PREP_VERSION:
            raise RuntimeError(
                f"MANIFEST pins instance {man['instance']} "
                f"prep v{man['prep_version']}, wanted instance "
                f"{self.instance} prep v{PREP_VERSION}")
        if not os.path.exists(self.prepared_path):
            raise RuntimeError(
                f"{self.prepared_path} missing — run "
                "scripts/prepare_taxpayer.py (data is never auto-downloaded)")
        if file_sha256(self.prepared_path) != man["prepared_sha256"]:
            raise RuntimeError("prepared file sha256 mismatch vs MANIFEST — "
                               "refusing to load unverified data")

    def tables(self):
        return ["taxpayer"]

    def data_file(self, table):
        return self.prepared_path

    def create_table_sql(self, table, engine, index_layout):
        cols = ["    rid BIGINT NOT NULL"]
        cols += [f"    {c} {t}{' NOT NULL' if nn else ''}"
                 for c, t, nn in COLUMNS]
        cols.append("    PRIMARY KEY (rid)")
        sk_cf = SK_CF_COMMENT if engine in ("myrocks", "bitlsm") else ""
        if index_layout in ("sk_v1", "sk_bi_v1"):
            for c in FILTER_COLUMNS:
                cols.append(f"    KEY sk_{c.lower()} ({c}){sk_cf}")
        if index_layout == "composite_v1":
            for name, icols, _ in COMPOSITE_INDEXES:
                cols.append(f"    KEY {name} ({', '.join(icols)}){sk_cf}")
        if index_layout in ("bi_v1", "sk_bi_v1"):
            assert engine == "bitlsm", "bi layouts are bitlsm-engine only"
            cols.append(
                f"    INDEX bi ({', '.join(FILTER_COLUMNS)}) BITLSM_INDEX")
        if index_layout not in ("std", "sk_v1", "bi_v1", "sk_bi_v1",
                                "composite_v1"):
            raise ValueError(f"unknown index_layout: {index_layout}")
        body = ",\n".join(cols)
        return (f"CREATE TABLE {table} (\n{body}\n) "
                f"ENGINE={ENGINE_CLAUSE[engine]}")

    def load_sql(self, table, csv_path):
        cols = ", ".join(["rid"] + [c for c, _, _ in COLUMNS])
        return (f"LOAD DATA LOCAL INFILE '{csv_path}' INTO TABLE {table} "
                f"CHARACTER SET latin1 "
                f"FIELDS TERMINATED BY '|' ESCAPED BY '\\\\' "
                f"LINES TERMINATED BY '\\n' "
                f"({cols})")

    def bi_tables(self, index_layout):
        return {"taxpayer"} if index_layout in ("bi_v1", "sk_bi_v1") else set()

    def secondary_indexes(self, index_layout):
        sks = [f"sk_{c.lower()}" for c in FILTER_COLUMNS]
        if index_layout == "sk_v1":
            return {"taxpayer": sks}
        if index_layout == "composite_v1":
            return {"taxpayer": [n for n, _, _ in COMPOSITE_INDEXES]}
        if index_layout == "bi_v1":
            return {"taxpayer": ["bi"]}
        if index_layout == "sk_bi_v1":
            return {"taxpayer": sks + ["bi"]}
        return {}

    def histogram_columns(self):
        return list(FILTER_COLUMNS)

    def composite_index_for(self, query_id):
        return COMPOSITE_FOR_QUERY.get(query_id)

    # ---- write axis (ingest_run.py) ---------------------------------------

    def insert_columns(self):
        return ["rid"] + [c for c, _, _ in COLUMNS]

    def parse_row(self, line: bytes):
        # The prepared file carries LOAD DATA's NULL token. The client protocol
        # needs None. Values stay bytes: the connector sends them unconverted.
        return tuple(None if v == b"\\N" else v
                     for v in line.rstrip(b"\n").split(b"|"))

    def total_rows(self):
        with open(MANIFEST_PATH) as f:
            return json.load(f)["rows"]

    def queries(self):
        out = {}
        for fname in sorted(os.listdir(QUERY_DIR)):
            if fname.endswith(".sql"):
                with open(os.path.join(QUERY_DIR, fname)) as f:
                    out[f"pbitax_{fname[:-4]}"] = f.read().strip()
        return out


# ---- prep (called by scripts/prepare_taxpayer.py) ---------------------------

def prepare(workload, log=print) -> dict:
    """Deterministic source->prepared transform, byte-transparent. Returns the
    manifest fields."""
    ncols = len(COLUMNS)
    tmp = workload.prepared_path + ".tmp"
    rows = 0
    nulls = 0
    with gzip.open(workload.src_gz, "rb") as fin, open(tmp, "wb") as fout:
        for line in fin:
            fields = line.rstrip(b"\n").split(b"|")
            if len(fields) != ncols:
                raise RuntimeError(
                    f"line {rows + 1}: {len(fields)} fields, "
                    f"expected {ncols}")
            rows += 1
            out = [str(rows).encode()]
            for v in fields:
                if v == NULL_TOKEN:
                    nulls += 1
                    out.append(b"\\N")
                else:
                    out.append(v.replace(b"\\", b"\\\\"))
            fout.write(b"|".join(out) + b"\n")
            if rows % 1_000_000 == 0:
                log(f"  {rows} rows ...")
    os.replace(tmp, workload.prepared_path)
    return {
        "instance": workload.instance,
        "prep_version": PREP_VERSION,
        "rows": rows,
        "null_fields": nulls,
        "source_gz_sha256": file_sha256(workload.src_gz),
        "prepared_sha256": file_sha256(workload.prepared_path),
    }


def file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
