"""Workload interface for the myrocks_integration_test experiments.

A workload = {schema DDL, data source, query set, index layouts}, versioned
as one unit. A new benchmark set is one subclass + vendored queries + an
exp_set entry. Generated sets pin their generator (submodule + params).
Frozen sets pin a checksum MANIFEST.
"""

ENGINE_CLAUSE = {
    "innodb": "InnoDB",
    "myrocks": "ROCKSDB",
    "bitlsm": "ROCKSDB",  # same SE, differs by index layout
}

# Secondary keys get their own CF on the RocksDB engines. The BitLSM
# estimator normalizes selectivity by the key count of the CF holding the
# rows. SK entries there would dilute the estimate. The block cache is shared
# across CFs.
SK_CF = "sk_cf"
SK_CF_COMMENT = f" COMMENT 'cfname={SK_CF}'"


def derive_range_columns(queries: dict, filter_columns) -> set:
    """Filter columns some query compares with a non-equality operator. A BITLSM
    key part on a binary column is kEquality by default and cannot express a
    range. Such columns must be declared ORDERED. Numeric columns are kRange
    already."""
    import re
    found = set()
    for sql in queries.values():
        m = re.search(r"\bWHERE\b(.*?)(\bGROUP BY\b|\bORDER BY\b|;|$)",
                      " ".join(sql.split()), re.I | re.S)
        if not m:
            continue
        where = m.group(1)
        for c in filter_columns:
            if re.search(rf"\b{c}\s+BETWEEN\b", where, re.I) or \
               re.search(rf"\b{c}\s*(<=|>=|<|>)(?!=)", where, re.I):
                found.add(c)
    return found


def check_range_columns(declared: set, queries: dict, filter_columns,
                        binary_columns, where: str) -> None:
    """Raise when the declared ORDERED set and the queries disagree. An
    undeclared range column loses its pruning. A needless declaration changes
    that column's bin layout."""
    needed = {c for c in derive_range_columns(queries, filter_columns)
              if c in binary_columns}
    if declared != needed:
        raise ValueError(
            f"{where}: BITLSM ORDERED declaration is out of date with the "
            f"queries. declared={sorted(declared)} implied={sorted(needed)}. "
            f"Add or remove the column, or change the query that moved.")


class Workload:
    name = None  # e.g. "ssbflat_sf1"

    def verify_data(self):
        """Verify data files against the pinned MANIFEST. Hard-fail on
        mismatch. Never re-download or load unverified data."""
        raise NotImplementedError

    def tables(self) -> list:
        """Table names in load order."""
        raise NotImplementedError

    def create_table_sql(self, table: str, engine: str,
                         index_layout: str) -> str:
        """CREATE TABLE with engine clause and all indexes of the layout
        declared inline. BITLSM_INDEX only supports CREATE TABLE syntax."""
        raise NotImplementedError

    def load_sql(self, table: str, csv_path: str) -> str:
        """LOAD DATA statement for one table."""
        raise NotImplementedError

    def bi_tables(self, index_layout: str) -> set:
        """Tables carrying a BITLSM_INDEX under this layout. These skip
        rocksdb_bulk_load: the bitmap is built on the memtable path."""
        return set()

    def secondary_indexes(self, index_layout: str) -> dict:
        """{table: [secondary index names]} under this layout, PK excluded.
        Drives plan-hint resolution. {} = PK-only layout. Only unhinted plans
        bind there."""
        return {}

    def data_file(self, table: str) -> str:
        raise NotImplementedError

    def insert_columns(self) -> list:
        """Column names for the row-by-row INSERT in ingest_run.py. Order must
        match parse_row()'s tuple."""
        raise NotImplementedError

    def parse_row(self, line: bytes) -> tuple:
        """One line of data_file(), as bytes -> a value tuple for
        insert_columns(). Values stay bytes: the client sends them without
        charset conversion. Owns the delimiter and NULL token."""
        raise NotImplementedError

    def total_rows(self) -> int:
        """Row count of the data source. Used by `rows: "all"`."""
        raise NotImplementedError

    def histogram_columns(self) -> list:
        """Columns for ANALYZE .. UPDATE HISTOGRAM under engine_params
        {"hist": ...}. [] = no histogram set."""
        return []

    def composite_index_for(self, query_id: str) -> str:
        """The composite_v1 index designed for this query template, or None
        when the query has no sargable predicate. Drives plan=force_composite."""
        return None

    def queries(self) -> dict:
        """{stable query_id: SQL text}"""
        raise NotImplementedError

    def identity(self, engine: str, index_layout: str,
                 engine_params: dict = None) -> str:
        """Deterministic DB identity -> datadir name. engine_params fork the
        identity."""
        parts = [self.name, index_layout, engine]
        for k in sorted(engine_params or {}):
            parts.append(f"{k}{engine_params[k]}")
        return "-".join(parts)
