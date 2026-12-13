#pragma once
// Iterator stack for the SAI baseline. An SAIPlan of chosen index facts is
// threaded down to SAITableIterator, which replaces block pruning with posting
// intersection, as in Cassandra SAI: index search -> candidate keys ->
// materialize -> post-filter.
#include <bit_lsm_query.h>
#include <bit_lsm_shadow_check.h>
#include <cstdint>
#include <queue>
#include "bit_lsm_option.h"
#include "bit_lsm_utils.h"
#include "db/column_family.h"
#include "db/db_impl/db_impl.h"
#include "db/memtable.h"
#include "db/version_set.h"
#include "file/readahead_file_info.h"
#include "block_prefetch_queue.h"
#include "sai_index.h"
#include "sai_plan.h"
#include "table/block_based/block_based_table_reader.h"
#include "table/block_based/block_prefetcher.h"

namespace experiment::sai {

// Source level reported for memtable rows.
inline constexpr int kMemtableSourceLevel = -1;

class SAIInternalIterator {
 protected:
  bool valid_ = false;
  // Sticky once non-OK. !Valid() means exhausted when OK and stopped early
  // when not.
  rocksdb::Status status_;

 public:
  virtual ~SAIInternalIterator() {}
  virtual void SeekToFirst() = 0;
  virtual void Next() = 0;
  bool Valid() const { return valid_; }
  virtual rocksdb::Status status() const { return status_; }
  virtual rocksdb::Slice key() const = 0;
  virtual rocksdb::Slice value() const = 0;
  // Provenance of the current row, for SAIIterator's shadow check. Defaults
  // are for a memtable.
  virtual int SourceLevel() const { return kMemtableSourceLevel; }
  virtual uint64_t SourceFileNumber() const { return 0; }
  // True when a newer version of this row exists in the same file. The shadow
  // checker skips the candidate's own file.
  virtual bool SourceHasNewerVersion() const { return false; }
};

class SAIIterator;
class SAIMergingIterator;
class SAILevelIterator;
class SAITableIterator;
class SAIMemTableIterator;

// Memtable scan with full predicate evaluation. Memtables have no index.
class SAIMemTableIterator : public SAIInternalIterator {
 private:
  bit_lsm::BitLSMOptions options_;
  bit_lsm::ValueLayout layout_{options_};  // built once, see SAICodec
  rocksdb::MemTable* mem_;
  bit_lsm::BitLSMQuery query_;
  rocksdb::Arena arena_;
  rocksdb::InternalIterator* iter_ = nullptr;
  void FindNextValidEntry();

 public:
  SAIMemTableIterator(rocksdb::MemTable* mem, bit_lsm::BitLSMOptions options,
                      bit_lsm::BitLSMQuery query);
  ~SAIMemTableIterator() override;
  void SeekToFirst() override;
  void Next() override;
  rocksdb::Slice key() const override;
  rocksdb::Slice value() const override;
};

// Per-SST iterator. Index mode (plan.full_scan == false): intersect posting
// cursors for the chosen facts and fetch candidate rows by (block, ordinal).
// The full-query post-filter runs in SAIIterator's MultiGet cross-check.
// Full-scan mode: scan every block and evaluate the full query.
class SAITableIterator : public SAIInternalIterator {
 private:
  bit_lsm::BitLSMOptions options_;
  bit_lsm::ValueLayout layout_{options_};  // built once, see SAICodec
  rocksdb::BlockBasedTable* bbt_;
  // Pins the SAI entry and its SAIIndexReader for this iterator's lifetime.
  // Declared first so cursors into the reader's blob are destroyed before it.
  rocksdb::CachableEntry<rocksdb::Block_kUserDefinedIndex> udi_entry_;
  SAIIndexReader* idx_ = nullptr;  // points into udi_entry_, null on failure
  bit_lsm::BitLSMQuery query_;
  SAIPlan plan_;

  std::unique_ptr<RowCursor> cursor_;  // index mode: candidate rowId stream
  int32_t cur_block_idx_ = -1;         // full-scan mode block cursor
  // Index mode: the rowId stream drained into parallel (block, ordinal) arrays
  // at construction. cand_pos_ is the scan position.
  std::vector<uint32_t> cand_block_;
  std::vector<uint32_t> cand_ordinal_;
  size_t cand_pos_ = 0;

  std::unique_ptr<rocksdb::DataBlockIter> biter_;
  // RocksDB's adaptive readahead for data block reads. Its buffer is created
  // once accesses turn near-sequential. A sparse candidate set does not
  // trigger it.
  rocksdb::BlockPrefetcher block_prefetcher_;
  // Explicit prefetch of the candidate blocks, all known before the first read.
  std::vector<std::pair<uint32_t, rocksdb::BlockHandle>> prefetch_targets_;
  bit_lsm::BlockPrefetchQueue prefetch_queue_;
  size_t prefetch_pos_ = 0;
  std::vector<rocksdb::PinnableSlice> keys_buf_;
  std::vector<rocksdb::PinnableSlice> values_buf_;
  int32_t buf_idx_ = 0;

  // Record in-file shadowing during the block walk. Only the shadow check
  // needs it.
  bool track_source_versions_ = false;
  int source_level_ = kMemtableSourceLevel;
  uint64_t file_number_ = 0;
  // A range tombstone can cover a row without a point entry. Neither the block
  // walk nor ShadowChecker sees it, so every row of such a file counts as
  // shadowed.
  bool source_has_range_del_ = false;
  // Parallel to keys_buf_. 1 when a newer version of that row was seen earlier
  // in the same block or could not be ruled out.
  std::vector<uint8_t> shadowed_buf_;
  // Previous entry's user key, copied because the block iterator decodes keys
  // in place.
  std::string prev_user_key_;

  void BuildCursor();          // index mode ctor helper
  void MaterializeCandidates();  // index mode: drain cursor to (block, ord)
  void LoadNextBlockScan();    // full-scan mode
  void LoadNextBlockIndexed(); // index mode: next block holding candidates

 public:
  SAITableIterator(rocksdb::BlockBasedTable* bbt, bit_lsm::BitLSMOptions options,
                   bit_lsm::BitLSMQuery query, SAIPlan plan,
                   bool track_source_versions = false,
                   int source_level = kMemtableSourceLevel,
                   uint64_t file_number = 0,
                   bool source_has_range_del = false);
  ~SAITableIterator() override;
  void SeekToFirst() override;
  void Next() override;
  rocksdb::Slice key() const override;
  rocksdb::Slice value() const override;
  int SourceLevel() const override { return source_level_; }
  uint64_t SourceFileNumber() const override { return file_number_; }
  bool SourceHasNewerVersion() const override {
    if (!track_source_versions_) return false;
    return source_has_range_del_ || shadowed_buf_[buf_idx_] != 0;
  }
  // Carry the adaptive-readahead ramp across the files of a level scan.
  void GetReadaheadState(rocksdb::ReadaheadFileInfo* readahead_file_info);
  void SetReadaheadState(rocksdb::ReadaheadFileInfo* readahead_file_info);
};

struct SAIIteratorComparator {
  const rocksdb::InternalKeyComparator* icmp_;
  SAIIteratorComparator(const rocksdb::InternalKeyComparator* icmp = nullptr)
      : icmp_(icmp) {}
  bool operator()(const SAIInternalIterator* a,
                  const SAIInternalIterator* b) const {
    return icmp_->Compare(a->key(), b->key()) > 0;
  }
};

class SAILevelIterator : public SAIInternalIterator {
 private:
  uint32_t level_;
  bit_lsm::BitLSMOptions options_;
  bit_lsm::BitLSMQuery query_;
  SAIPlan plan_;
  rocksdb::SuperVersion* sv_;
  rocksdb::ColumnFamilyData* cfd_;
  rocksdb::Version* v_;
  rocksdb::TableCache* tc_;
  const rocksdb::VersionStorageInfo* storage_info_;
  const rocksdb::InternalKeyComparator* icmp_;
  const rocksdb::MutableCFOptions& cf_opts_;
  const std::vector<rocksdb::FileMetaData*>& files_;
  uint32_t cur_file_idx_;
  rocksdb::TableCache::TypedHandle* cur_table_handle_;
  SAITableIterator* cur_sti_;
  // Readahead state of the last file that built a prefetch buffer, handed to
  // each newly opened file.
  rocksdb::ReadaheadFileInfo readahead_file_info_;
  bool track_source_versions_;
  void LoadFile(size_t idx);

 public:
  SAILevelIterator(rocksdb::SuperVersion* sv, uint32_t level,
                   bit_lsm::BitLSMOptions options, bit_lsm::BitLSMQuery query,
                   SAIPlan plan, bool track_source_versions = false);
  ~SAILevelIterator() override;
  void SeekToFirst() override;
  void Next() override;
  rocksdb::Slice key() const override;
  rocksdb::Slice value() const override;
  int SourceLevel() const override;
  uint64_t SourceFileNumber() const override;
  bool SourceHasNewerVersion() const override;
};

class SAIMergingIterator : public SAIInternalIterator {
 private:
  bit_lsm::BitLSMOptions options_;
  bit_lsm::BitLSMQuery query_;
  SAIPlan plan_;
  rocksdb::SuperVersion* sv_;
  rocksdb::ColumnFamilyData* cfd_;
  rocksdb::Version* v_;
  rocksdb::TableCache* tc_;
  const rocksdb::VersionStorageInfo* storage_info_;
  const rocksdb::InternalKeyComparator* icmp_;
  const rocksdb::MutableCFOptions& cf_opts_;
  std::vector<rocksdb::TableCache::TypedHandle*> l0_handles_;
  std::vector<SAIInternalIterator*> ch_iters_;
  std::priority_queue<SAIInternalIterator*, std::vector<SAIInternalIterator*>,
                      SAIIteratorComparator>
      heap_;

 public:
  SAIMergingIterator(rocksdb::SuperVersion* sv, bit_lsm::BitLSMOptions options,
                     bit_lsm::BitLSMQuery query, SAIPlan plan,
                     bool track_source_versions = false);
  ~SAIMergingIterator() override;
  void SeekToFirst() override;
  void Next() override;
  rocksdb::Slice key() const override;
  rocksdb::Slice value() const override;
  int SourceLevel() const override { return heap_.top()->SourceLevel(); }
  uint64_t SourceFileNumber() const override {
    return heap_.top()->SourceFileNumber();
  }
  bool SourceHasNewerVersion() const override {
    return heap_.top()->SourceHasNewerVersion();
  }
};

// Top-level iterator: global key-order merge, dedup keeping the newest
// version, candidate materialization via MultiGet, full-query re-verification.
class SAIIterator : public SAIInternalIterator {
 private:
  rocksdb::DB* db_;
  rocksdb::DBImpl* db_impl_;
  rocksdb::ColumnFamilyHandle* cfh_;
  const rocksdb::Snapshot* snapshot_;
  rocksdb::ColumnFamilyData* cfd_;
  rocksdb::SuperVersion* sv_;
  SAIMergingIterator* smi_;
  bit_lsm::BitLSMOptions options_;
  bit_lsm::ValueLayout layout_{options_};  // built once, see SAICodec
  bit_lsm::BitLSMQuery query_;
  int intersection_limit_;
  SAIPlan plan_;
  std::vector<std::string> batch_keys_;
  std::vector<std::string> batch_values_;
  uint32_t batch_cur_idx_ = 0;
  std::string latest_user_key_added;

  // Shadow check. Only candidates that may have a newer version outside the
  // scan's view are re-fetched. Every row is still post-filtered.
  std::unique_ptr<bit_lsm::ShadowChecker> checker_;
  // Owns the ScanContext the checker holds by reference.
  std::unique_ptr<bit_lsm::ScanContext> scan_ctx_;
  bool check_enabled_ = false;
  // Set on a settled DB, where no candidate can be shadowed. Batches then skip
  // the re-fetch without per-key probing.
  bool authoritative_scan_ = false;
  // Reused across batches.
  std::vector<std::string> candidate_keys_;
  std::vector<std::string> candidate_values_;
  std::vector<rocksdb::SequenceNumber> candidate_seqnos_;
  std::vector<int> candidate_src_levels_;
  std::vector<uint64_t> candidate_src_files_;
  std::vector<uint8_t> candidate_in_file_shadowed_;
  std::vector<uint32_t> dirty_idx_;
  uint64_t checked_keys_ = 0;
  uint64_t skipped_keys_ = 0;

  void BuildPlan();  // ranking pass, full_scan when no usable facts
  void FetchNextBatch(uint32_t batch_size);

 public:
  SAIIterator(rocksdb::DB* db, rocksdb::ColumnFamilyHandle* cfh,
              bit_lsm::BitLSMOptions options, bit_lsm::BitLSMQuery query,
              int intersection_limit);
  ~SAIIterator() override;
  void SeekToFirst() override;
  void Next() override;
  rocksdb::Slice key() const override;
  rocksdb::Slice value() const override;
  // Shadow-check counters for tests and the skip-rate report.
  uint64_t TEST_SkippedKeys() const { return skipped_keys_; }
  uint64_t TEST_CheckedKeys() const { return checked_keys_; }
  bool TEST_CheckEnabled() const { return check_enabled_; }
  bool TEST_AuthoritativeScan() const { return authoritative_scan_; }
};

}  // namespace experiment::sai
