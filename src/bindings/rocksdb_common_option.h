#pragma once
// RocksDB I/O and table options shared by every binding.
#include <cstdlib>
#include <memory>

#include <rocksdb/cache.h>
#include <rocksdb/filter_policy.h>
#include <rocksdb/options.h>
#include <rocksdb/statistics.h>
#include <rocksdb/table.h>

#include "block_prefetch_queue.h"

namespace experiment {

// Block-cache tickers for the memory-budget experiment. Off unless
// EXP_CACHE_STATS is set. One process-wide instance shared by every column
// family. The kIndexBlock tickers include the UDI blob.
inline std::shared_ptr<rocksdb::Statistics> SharedCacheStatistics() {
  static std::shared_ptr<rocksdb::Statistics> stats =
      std::getenv("EXP_CACHE_STATS") ? rocksdb::CreateDBStatistics()
                                     : std::shared_ptr<rocksdb::Statistics>();
  return stats;
}

// Direct I/O for user reads and flush/compaction. On unless EXP_DIRECT_IO=0.
// Buffered I/O is not for measurement runs. max_open_files and block_cache
// stay at their RocksDB defaults.
inline void ApplyRocksdbCommonOptions(rocksdb::Options& opts) {
  // io_uring is enabled here, before any DB opens, so every binding's MultiGet
  // uses it. EXP_IO_URING=0 turns it off for an A/B.
  if (const char* e = std::getenv("EXP_IO_URING"); !e || e[0] != '0')
    bit_lsm::EnableRocksDbIOUring();

  bool direct = true;
  if (const char* e = std::getenv("EXP_DIRECT_IO"); e && e[0] == '0')
    direct = false;
  opts.use_direct_reads = direct;
  opts.use_direct_io_for_flush_and_compaction = direct;
  // No age-triggered rewrites. RocksDB's default ttl recompacts every file 30
  // days after it was written, which reshapes a DB that is read long after it
  // was built.
  opts.ttl = 0;
  opts.periodic_compaction_seconds = 0;
  // Write-amplification runs install their own Statistics before calling this.
  // Keep it.
  if (!opts.statistics) opts.statistics = SharedCacheStatistics();
}

// 4 KB data blocks, the RocksDB default. With EXP_BLOCK_CACHE_MB set, one
// process-wide LRU cache of that many MB caps resident data + index + UDI
// bytes. The cache is a function-local static. This runs once per column
// family, and a fresh cache per call would multiply the budget by the CF count.
inline void ApplyRocksdbCommonTableOptions(
    rocksdb::BlockBasedTableOptions& topts) {
  topts.block_size = 4 * 1024;
  if (const char* mb = std::getenv("EXP_BLOCK_CACHE_MB")) {
    static std::shared_ptr<rocksdb::Cache> budget_cache = [&] {
      rocksdb::LRUCacheOptions copts;
      copts.capacity = static_cast<size_t>(std::atoll(mb)) << 20;
      // 16 shards. At a small budget a default shard could not hold one
      // multi-MB UDI blob entry.
      copts.num_shard_bits = 4;
      // The LRUCacheOptions default, restated. Priority::HIGH index entries
      // survive streaming data blocks.
      copts.high_pri_pool_ratio = 0.5;
      return rocksdb::NewLRUCache(copts);
    }();
    topts.block_cache = budget_cache;
    topts.cache_index_and_filter_blocks = true;
  }
}

// Whole-key Bloom, 10 bits/key, on the record CF only.
inline void ApplyRecordCfBloom(rocksdb::BlockBasedTableOptions& topts) {
  topts.filter_policy.reset(rocksdb::NewBloomFilterPolicy(10, false));
}

}  // namespace experiment
