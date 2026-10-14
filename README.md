# BitLSM-experiment

[![License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Experiment code for the paper "BitLSM: Bitmap-Indexed LSM-Tree for Multi-Attribute Conjunctive Queries", covering [BitLSM](https://github.com/SylvesterKwon/BitLSM) and its SQL integration, [BitLSM-mysql](https://github.com/SylvesterKwon/BitLSM-mysql).

This repository contains:

- the baseline index implementations compared against BitLSM (`src/bindings/`)
- the dataset preparation and workload generators (`src/honk/`, `src/myrocks/`, `workloads/`)
- the experiment runners, parameter sets and plotting scripts (`experiments/`)

## Baselines

The native interface experiments run every method over the same RocksDB through one `Binding` interface.

| Method | Binding | Index |
|---|---|---|
| No Index | `no-index` | none, full scan |
| Lazy Updates | `si-lu` | secondary CF of (attr, value) → PK list, merged lazily |
| Composite Keys | `si-ck` | secondary CF of (attr, value, PK) keys |
| Lazy Bitmaps | `lazy-bitmaps` | Roaring bitmap per (attr, bin) in a secondary CF |
| Per-Block Filters | `embedded` | Bloom filter and zone map per data block, inside each SSTable |
| Embedded Postings | `embedded-postings` | RocksDB port of Cassandra's SAI, inside each SSTable |
| BitLSM | `bitlsm` | SABI in each SSTable; `bitlsm-global` is the global-binning ablation |

The SQL experiment runs BitLSM inside MyRocks against MySQL's own indexes on MyRocks and InnoDB.

| Configuration | Engine | Layout | Index |
|---|---|---|---|
| None | `myrocks`, `innodb` | `std` | primary key only, ingestion baseline |
| Single | `myrocks`, `innodb` | `sk_v1` | one secondary key per filter column |
| Composite | `myrocks`, `innodb` | `composite_v1` | one composite index per query template, used through an index hint |
| BitLSM | `bitlsm` | `bi_v1` | `BITLSM_INDEX` over the filter columns |
| Single + BitLSM | `bitlsm` | `sk_bi_v1` | Single plus the BitLSM index; the optimizer picks the access path |

## Data

For native interface experiment:
- **Synthetic** (100M rows): records with 1 to 32 indexed attributes, alternating categorical (1,000 distinct values) and continuous (uniform in [0, 1000)). Ingestion cost only.
- **NYC Yellow Taxi 2024–2025** ([TLC trip records](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page), 1.2 GB, 89.9M rows): trips carry no identifier, so each row gets a synthetic primary key, a random UUID or a ULID whose timestamp is the pickup time (`--pk_mode`). All other native experiments.

For MyRocks integration experiment:
- **Taxpayer** ([Public BI benchmark](https://github.com/cwida/public_bi_benchmark), 1.9 GB): instance `Taxpayer_2`, with the 22 benchmark queries rewritten against one table by `workloads/sql/publicbi_taxpayer/rewrite.py`.
- **SSB-flat** ([ssb-dbgen](https://github.com/eyalroz/ssb-dbgen), scale factor = 10, 6.8 GB): the SSB tables denormalized into `lineorder_flat` on first load, with the 13 SSB queries as in [ClickHouse's SSB guide](https://clickhouse.com/docs/get-started/sample-datasets/star-schema).

## Installation

Requires GCC 11+ (C++20), CMake 3.14+, Ninja and Linux 5.1+ (io_uring).

### 1. Initialize Git Submodules

```bash
git submodule update --init --recursive third_party/BitLSM
```

The SQL experiment also needs the MySQL fork and the SSB generator:

```bash
git submodule update --init third_party/BitLSM-mysql third_party/ssb-dbgen
git -C third_party/BitLSM-mysql submodule update --init rocksdb
git -C third_party/BitLSM-mysql/rocksdb submodule update --init third_party/rocksdb
```

### 2. Install System Dependencies

```bash
sudo apt-get update && sudo apt-get install -y --no-install-recommends \
    build-essential cmake ninja-build git ca-certificates \
    libsnappy-dev liblz4-dev libzstd-dev libjemalloc-dev liburing-dev \
    libgflags-dev zlib1g-dev libbz2-dev bison libncurses-dev libssl-dev
pip install -r src/honk/requirements.txt matplotlib mysql-connector-python
```

### 3. Build

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
ninja -C build
```

The SQL experiment also needs `mysqld`:

```bash
scripts/build_mysqld.sh release             # -> build-mysql/release/
```

## Reproducing the paper

The commands behind each experiment in the paper, one subsection per experiment.

| Experiment | Paper | Code |
|---|---|---|
| Ingestion Performance | §4.3 | `experiments/seq_write/` |
| Query Performance | §4.4 | `experiments/nyc_taxi_seq_write/`, `experiments/nyc_taxi_seq_read/` |
| Queries with Key-Correlated Attributes | §4.5 | same, `*_key_correlation` exp sets and scripts |
| Queries under Concurrent Updates | §4.6 | `experiments/queries_under_concurrent_updates/` |
| Queries under Memory Pressure | §4.7 | `experiments/memory_pressure/` |
| Sensitivity to ρ | §4.8 | `experiments/nyc_taxi_seq_*/`, `*_rho_sensitivity` exp sets and scripts |
| MyRocks Integration | §5.2 | `experiments/myrocks_integration_test/` |

Runner conventions:

- Each runner takes a param set (basically sweep configuration) JSON from its `exp_set/` directory.
- `--hw-reset` drops the page cache and `fstrim`s the DB device between runs. (It needs passwordless `sudo`; leave it out otherwise.)
- Log from every run goes to `logs/`.
- Results go to `results/<timestamp>_<label>/`.
- Each experiment's `summarize.py` reduces one such directory to CSVs and its `plot.py` draws the figure.

### Preparing the Data

```bash
# NYC Yellow Taxi
python3 src/honk/download.py --year 2024-2025 -y
PYTHONPATH=src python3 src/honk/honk_run.py run \
    src/honk/workloads/write_seq_2024-2025_all_uuid.json --output_dir workloads --data_dir data

# Taxpayer
python3 scripts/prepare_taxpayer.py 2
```

### Ingestion Performance

Every method on the synthetic records.

```bash
python3 experiments/seq_write/run.py experiments/seq_write/exp_set/default.json --clean-db --hw-reset --cooldown 300
python3 experiments/seq_write/summarize.py results/<dir>
python3 experiments/seq_write/plot.py results/<dir>/seq_write_default.csv
```

### Query Performance

Builds the UUID-keyed databases of every method, then replays the read workloads.

```bash
python3 experiments/nyc_taxi_seq_write/run.py \
    experiments/nyc_taxi_seq_write/exp_set/write_seq_all_uuid.json --pk_mode uuid --hw-reset
python3 experiments/nyc_taxi_seq_read/run.py \
    experiments/nyc_taxi_seq_read/exp_set/read_seq_r300.json --pk_mode uuid --hw-reset --cooldown 10
python3 experiments/nyc_taxi_seq_read/summarize.py results/<dir>
python3 experiments/nyc_taxi_seq_read/plot.py results/<dir>
```

### Queries with Key-Correlated Attributes

ULID keys carry the pickup time, so the datetime attributes follow key order.

```bash
python3 experiments/nyc_taxi_seq_write/run.py \
    experiments/nyc_taxi_seq_write/exp_set/write_seq_ulid_key_correlation.json --pk_mode ulid --hw-reset --cooldown 60
python3 experiments/nyc_taxi_seq_read/run.py \
    experiments/nyc_taxi_seq_read/exp_set/read_window_ulid_key_correlation.json --pk_mode ulid --hw-reset --cooldown 10
python3 experiments/nyc_taxi_seq_read/count_candidates.py \
    experiments/nyc_taxi_seq_read/exp_set/read_window_ulid_key_correlation.json --pk_mode ulid
python3 experiments/nyc_taxi_seq_read/summarize_key_correlation.py results/<read_dir> results/<candidates_dir>
python3 experiments/nyc_taxi_seq_read/plot_key_correlation.py results/<read_dir>
```

### Queries under Concurrent Updates

One thread overwrites existing records at a fixed rate while queries run.

```bash
PYTHONPATH=src python3 src/honk/honk_run.py overwrite \
    src/honk/workloads/overwrite_uniform_2024-2025_all_uuid_n20M.json --output_dir workloads
python3 experiments/nyc_taxi_seq_write/run.py \
    experiments/queries_under_concurrent_updates/exp_set/write_seq_base_uuid.json --pk_mode uuid --hw-reset
python3 experiments/queries_under_concurrent_updates/run.py \
    experiments/queries_under_concurrent_updates/exp_set/main_sel0.00001_k2.json --hw-reset --cooldown 60
python3 experiments/queries_under_concurrent_updates/run.py \
    experiments/queries_under_concurrent_updates/exp_set/main_sel0.00001_k3.json --hw-reset --cooldown 60
python3 experiments/queries_under_concurrent_updates/plot_latency_vs_w.py results/<k2_dir> results/<k3_dir>
```

### Queries under Memory Pressure

Reuses the query-performance databases; only `bitlsm` and `embedded-postings` are needed (`--methods bitlsm,embedded-postings` on the write runner if you build them for this experiment alone).

```bash
python3 experiments/memory_pressure/run.py \
    experiments/memory_pressure/exp_set/sel0.00001.json --pk_mode uuid --hw-reset --cooldown 60
python3 experiments/memory_pressure/summarize.py results/<dir>
python3 experiments/memory_pressure/plot.py results/<dir>
```

### Sensitivity to ρ

```bash
# ingest at every rho
python3 experiments/nyc_taxi_seq_write/run.py \
    experiments/nyc_taxi_seq_write/exp_set/write_seq_rho_sensitivity_uuid.json --pk_mode uuid --clean-db --hw-reset --cooldown 300
# query databases at every rho, then the read sweep and the candidate counts
python3 experiments/nyc_taxi_seq_write/run.py \
    experiments/nyc_taxi_seq_write/exp_set/write_seq_rho_sensitivity_fixture_uuid.json --pk_mode uuid
python3 experiments/nyc_taxi_seq_read/run.py \
    experiments/nyc_taxi_seq_read/exp_set/read_seq_rho_sensitivity.json --pk_mode uuid --hw-reset --cooldown 10
python3 experiments/nyc_taxi_seq_read/count_candidates.py \
    experiments/nyc_taxi_seq_read/exp_set/read_seq_rho_sensitivity.json --pk_mode uuid
python3 experiments/nyc_taxi_seq_read/summarize_rho_sensitivity.py results/<read_dir> results/<candidates_dir> results/<ingest_dir>
python3 experiments/nyc_taxi_seq_read/plot_rho_sensitivity.py results/<read_dir>
```

### MyRocks Integration

Runs the SSB-flat and Taxpayer workloads over the SQL configurations.

```bash
# fixtures, read latency, plans, ingest
for ds in ssb_flat taxpayer; do
    python3 experiments/myrocks_integration_test/load_run.py   experiments/myrocks_integration_test/exp_set/${ds}_read_perf.json
    python3 experiments/myrocks_integration_test/perf_run.py   experiments/myrocks_integration_test/exp_set/${ds}_read_perf.json
    python3 experiments/myrocks_integration_test/run.py        experiments/myrocks_integration_test/exp_set/${ds}_read_plan.json
    python3 experiments/myrocks_integration_test/ingest_run.py experiments/myrocks_integration_test/exp_set/${ds}_write_perf.json
done
python3 experiments/myrocks_integration_test/summarize_query_performance.py results/<perf_dir>
python3 experiments/myrocks_integration_test/plot_query_strip.py results/<ssb_perf_dir> results/<taxpayer_perf_dir>
python3 experiments/myrocks_integration_test/summarize_ingest.py results/<ingest_dir>
python3 experiments/myrocks_integration_test/plot.py results/<ingest_dir>
```

## Development

### Testing

```bash
for t in sai_test_cont sai_test_index sai_test_ondemand sai_test_plan sai_test_postings sai_test_trie \
         lazy_bitmaps_test_keys lazy_bitmaps_test_merge lazy_bitmaps_test_binner lazy_bitmaps_test_db qui_pacer_test; do
    ./build/bin/$t
done
./build/bin/global_bins_xcheck      # bitlsm-global gate, must print "all checks passed"
python3 -m pytest experiments/queries_under_concurrent_updates src/honk/test_overwrite.py
```

### Updating BitLSM

Move the `third_party/BitLSM` submodule and rebuild. BitLSM applies its RocksDB patch at configure time, so revert the previous commit's patch in the nested RocksDB first. The same applies to the copy under `third_party/BitLSM-mysql/rocksdb` when that submodule moves; rebuild it with `scripts/build_mysqld.sh release --reconfigure`.

```bash
git -C third_party/BitLSM/third_party/rocksdb checkout -- .
git -C third_party/BitLSM fetch origin && git -C third_party/BitLSM checkout <commit>
git -C third_party/BitLSM submodule update --init --recursive
```
