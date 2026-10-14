#pragma once
#include "bit_lsm.h"
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace experiment {

using ::Attr;  // global scope (bit_lsm.h)
using bit_lsm::IndexType;
using bit_lsm::BitLSMOptions;
using bit_lsm::BitLSMQuery;

struct ScanResult {
  uint64_t elapsed_us;  // us, scan wall clock. Drivers record integer ms.
  uint64_t matched;
  // False when the scan stopped on an error. `matched` is then partial and
  // must not be recorded. Bindings without a status leave it true.
  bool ok = true;
};

struct WriteStats {
  uint64_t flush_bytes = 0;
  uint64_t compact_bytes = 0;
};

// Index-I/O totals. `reads`/`bytes` are device requests/bytes for index
// lookups, `cache_hits`/`cache_misses` are index-cache lookups. Absolute,
// process-wide since Open. honk_player deltas them per Scan(). Hit/miss units
// differ across methods (bin vs page/extent). Only rates and bytes compare.
struct IndexIoStats {
  uint64_t reads = 0;
  uint64_t bytes = 0;
  uint64_t cache_hits = 0;
  uint64_t cache_misses = 0;
};

// One sample of the LSM's background state, from RocksDB properties on the
// default column family. Properties need no Statistics object. Counters are
// absolute since Open. A driver deltas them across samples.
struct LsmStats {
  bool ok = false;  // false when the binding has no RocksDB instance
  uint64_t running_flushes = 0;
  uint64_t running_compactions = 0;
  uint64_t flush_pending = 0;            // rocksdb.mem-table-flush-pending (0/1)
  uint64_t compaction_pending = 0;       // rocksdb.compaction-pending (0/1)
  uint64_t pending_compaction_bytes = 0; // rocksdb.estimate-pending-compaction-bytes
  uint64_t l0_files = 0;
  uint64_t memtable_bytes = 0;           // rocksdb.cur-size-all-mem-tables
  uint64_t immutable_memtables = 0;
  uint64_t write_stopped = 0;            // rocksdb.is-write-stopped (0/1)
  uint64_t delayed_write_rate = 0;       // B/s, rocksdb.actual-delayed-write-rate (0 = none)
  uint64_t stall_stops = 0;              // cf-write-stall-stats total stops
  uint64_t stall_delays = 0;             // cf-write-stall-stats total delays
  uint64_t flush_bytes = 0;              // bytes, cfstats compaction.L0.WriteGB
  uint64_t compact_read_bytes = 0;       // bytes, cfstats compaction.Sum.ReadGB
  uint64_t compact_write_bytes = 0;      // bytes, cfstats compaction.Sum.WriteGB (includes flush)
  uint64_t flush_count = 0;              // cfstats compaction.L0.CompCount (flushes + intra-L0)
  uint64_t compaction_count = 0;         // cfstats compaction.Sum.CompCount
};

class Binding {
 public:
  virtual ~Binding() = default;

  virtual void Open(int argc, char* argv[], const std::string& db_path,
                    const BitLSMOptions& opts) = 0;

  virtual void Put(const std::string& pk, const std::vector<Attr>& attrs,
                   const std::string& payload) = 0;

  virtual ScanResult Scan(BitLSMQuery& query) = 0;

  virtual void Close() = 0;

  virtual std::string Name() const = 0;

  virtual std::string ParamSuffix() const { return ""; }

  // Flushes, waits for compactions and returns cumulative flush/compaction
  // write bytes from RocksDB statistics. {0,0} when statistics is off.
  virtual WriteStats GetWriteStats() { return {}; }

  // Absolute index-I/O totals. Each override resets its counters at Open().
  // Default returns zero for bindings with no separate index I/O.
  virtual IndexIoStats GetIndexIoStats() { return {}; }

  // Flushes the memtable and waits for compactions and purges to drain.
  // Schedules no manual compaction. Write experiments call this before
  // Close().
  virtual void WaitForQuiescence() {}

  // Background-state sample. Default returns ok=false for bindings without a
  // RocksDB instance.
  virtual LsmStats SampleLsmStats() { return {}; }
};

std::unique_ptr<Binding> CreateBinding(const std::string& name);

}  // namespace experiment
