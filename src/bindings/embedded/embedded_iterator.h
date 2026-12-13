#pragma once
// Iterator stack for the Per-Block Filters baseline. Corresponds class for
// class to BitLSM's bit_lsm_iterator.h, with the predicate swapped to
// EmbeddedCodec::Evaluate.

#include <bit_lsm_query.h>

#include <cstdint>
#include <queue>

#include "bit_lsm_option.h"
#include "bit_lsm_utils.h"
#include "db/column_family.h"
#include "db/db_impl/db_impl.h"
#include "db/memtable.h"
#include <bit_lsm_shadow_check.h>

#include "db/version_set.h"
#include "block_prefetch_queue.h"
#include "embedded_index.h"
#include "file/readahead_file_info.h"
#include "table/block_based/block_based_table_reader.h"
#include "table/block_based/block_prefetcher.h"

namespace experiment::embedded {

// Source level reported for rows from a memtable.
inline constexpr int kMemtableSourceLevel = -1;

// Base class of the scan's internal iterators.
class EmbeddedInternalIterator {
 protected:
  bool valid_ = false;
  // Sticky. Once non-OK it stays non-OK. !Valid() with OK status is exhausted.
  // !Valid() with non-OK status is an error.
  rocksdb::Status status_;

 public:
  virtual ~EmbeddedInternalIterator() {}
  virtual void SeekToFirst() = 0;
  virtual void Next() = 0;
  bool Valid() const { return valid_; }
  virtual rocksdb::Status status() const { return status_; }
  virtual rocksdb::Slice key() const = 0;
  virtual rocksdb::Slice value() const = 0;
  // Provenance of the current row, for EmbeddedIterator's shadow check. The
  // defaults describe a memtable source.
  virtual int SourceLevel() const { return kMemtableSourceLevel; }
  virtual uint64_t SourceFileNumber() const { return 0; }
  // True when a newer version of this row exists in the same file. The shadow
  // checker does not inspect in-file versions.
  virtual bool SourceHasNewerVersion() const { return false; }
};

class EmbeddedIterator;
class EmbeddedMergingIterator;
class EmbeddedLevelIterator;
class EmbeddedTableIterator;
class EmbeddedMemTableIterator;

// Memtable scan.
class EmbeddedMemTableIterator : public EmbeddedInternalIterator {
 private:
  bit_lsm::BitLSMOptions options_;
  bit_lsm::ValueLayout layout_{options_};  // built once
  rocksdb::MemTable* mem_;
  bit_lsm::BitLSMQuery query_;

  // iter_ is allocated in arena_ and destroyed in place.
  rocksdb::Arena arena_;
  rocksdb::InternalIterator* iter_ = nullptr;

  void FindNextValidEntry();

 public:
  EmbeddedMemTableIterator(rocksdb::MemTable* mem, bit_lsm::BitLSMOptions options,
                           bit_lsm::BitLSMQuery query);
  ~EmbeddedMemTableIterator() override;

  void SeekToFirst() override;
  void Next() override;
  rocksdb::Slice key() const override;
  rocksdb::Slice value() const override;
};

// Per-SST scan with block-level pruning. Selects candidate blocks by Bloom
// filter and zone map, then runs every entry of each candidate block through
// EmbeddedCodec::Evaluate.
class EmbeddedTableIterator : public EmbeddedInternalIterator {
 private:
  bit_lsm::BitLSMOptions options_;
  bit_lsm::ValueLayout layout_{options_};  // built once
  rocksdb::BlockBasedTable* bbt_;
  // Holds the index entry and its EmbeddedIndexReader for this iterator's
  // lifetime. A block cache pin when cache_index_and_filter_blocks is on, else
  // an unowned reference to Rep's table-lifetime pin. Valid only while the
  // table reader lives. Declared first so it is destroyed after its users.
  rocksdb::CachableEntry<rocksdb::Block_kUserDefinedIndex> udi_entry_;
  EmbeddedIndexReader* idx_ = nullptr;  // points into udi_entry_, null on failure
  bit_lsm::BitLSMQuery query_;

  // Candidate blocks selected by the flat-AND BF + zone-map predicate.
  std::vector<rocksdb::BlockHandle> candidate_blocks_;
  int32_t cur_block_idx_ = -1;  // current index into candidate_blocks_

  // Kept alive across the buffered matches. It pins the data block the
  // PinSlice() values in values_buf_ point into.
  std::unique_ptr<rocksdb::DataBlockIter> biter_;
  // RocksDB's adaptive readahead for data block reads. Engages only once block
  // access turns near-sequential.
  rocksdb::BlockPrefetcher block_prefetcher_;
  // Explicit block prefetch. candidate_blocks_ is complete before the first
  // read.
  std::vector<std::pair<uint32_t, rocksdb::BlockHandle>> prefetch_targets_;
  bit_lsm::BlockPrefetchQueue prefetch_queue_;
  std::vector<rocksdb::PinnableSlice> keys_buf_;
  std::vector<rocksdb::PinnableSlice> values_buf_;
  int32_t buf_idx_ = 0;  // cursor within the buffered matches

  // Whether the block walk records in-file shadowing, for the shadow check.
  bool track_source_versions_ = false;
  int source_level_ = kMemtableSourceLevel;
  uint64_t file_number_ = 0;
  // A range tombstone can shadow a row without a point entry the block walk or
  // ShadowChecker would see. Every row of such a file is reported as shadowed.
  bool source_has_range_del_ = false;
  // Parallel to keys_buf_. 1 when a newer version of that row was seen earlier
  // in the same block or could not be ruled out.
  std::vector<uint8_t> shadowed_buf_;
  // Previous entry's user key, copied. The block iterator decodes keys in place
  // and Next() overwrites the buffer.
  std::string prev_user_key_;

  // Build candidate_blocks_ from the per-block BF / zone-map regions.
  void SelectCandidateBlocks();
  // Open the next candidate block, scan all entries, buffer exact matches.
  void LoadNextBlock();

 public:
  EmbeddedTableIterator(rocksdb::BlockBasedTable* bbt,
                        bit_lsm::BitLSMOptions options,
                        bit_lsm::BitLSMQuery query,
                        bool track_source_versions = false,
                        int source_level = kMemtableSourceLevel,
                        uint64_t file_number = 0,
                        bool source_has_range_del = false);
  ~EmbeddedTableIterator() override;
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
  // Carry the readahead ramp across the files of a level scan.
  void GetReadaheadState(rocksdb::ReadaheadFileInfo* readahead_file_info);
  void SetReadaheadState(rocksdb::ReadaheadFileInfo* readahead_file_info);
};

// Min-heap comparator for EmbeddedMergingIterator.
struct EmbeddedIteratorComparator {
  const rocksdb::InternalKeyComparator* icmp_;
  EmbeddedIteratorComparator(
      const rocksdb::InternalKeyComparator* icmp = nullptr)
      : icmp_(icmp) {}
  bool operator()(const EmbeddedInternalIterator* a,
                  const EmbeddedInternalIterator* b) const {
    return icmp_->Compare(a->key(), b->key()) > 0;
  }
};

// Per-level SST scan.
class EmbeddedLevelIterator : public EmbeddedInternalIterator {
 private:
  uint32_t level_;
  bit_lsm::BitLSMOptions options_;
  bit_lsm::BitLSMQuery query_;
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
  EmbeddedTableIterator* cur_sti_;
  // Readahead state carried from the previous file.
  rocksdb::ReadaheadFileInfo readahead_file_info_;
  bool track_source_versions_;

  void LoadFile(size_t idx);

 public:
  EmbeddedLevelIterator(rocksdb::SuperVersion* sv, uint32_t level,
                        bit_lsm::BitLSMOptions options,
                        bit_lsm::BitLSMQuery query,
                        bool track_source_versions = false);
  ~EmbeddedLevelIterator() override;
  void SeekToFirst() override;
  void Next() override;
  rocksdb::Slice key() const override;
  rocksdb::Slice value() const override;
  int SourceLevel() const override;
  uint64_t SourceFileNumber() const override;
  bool SourceHasNewerVersion() const override;
};

// Heap merge over memtables, L0 files and L1+ levels.
class EmbeddedMergingIterator : public EmbeddedInternalIterator {
 private:
  bit_lsm::BitLSMOptions options_;
  bit_lsm::BitLSMQuery query_;
  rocksdb::SuperVersion* sv_;
  rocksdb::ColumnFamilyData* cfd_;
  rocksdb::Version* v_;
  rocksdb::TableCache* tc_;
  const rocksdb::VersionStorageInfo* storage_info_;
  const rocksdb::InternalKeyComparator* icmp_;
  const rocksdb::MutableCFOptions& cf_opts_;
  std::vector<rocksdb::TableCache::TypedHandle*> l0_handles_;

  std::vector<EmbeddedInternalIterator*> ch_iters_;
  std::priority_queue<EmbeddedInternalIterator*,
                      std::vector<EmbeddedInternalIterator*>,
                      EmbeddedIteratorComparator>
      heap_;

 public:
  EmbeddedMergingIterator(rocksdb::SuperVersion* sv,
                          bit_lsm::BitLSMOptions options,
                          bit_lsm::BitLSMQuery query,
                          bool track_source_versions = false);
  ~EmbeddedMergingIterator() override;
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

// Top-level iterator. Batches candidates from the merge and verifies them with
// MultiGet unless the shadow check shows no newer version can exist.
class EmbeddedIterator : public EmbeddedInternalIterator {
 private:
  rocksdb::DB* db_;
  rocksdb::DBImpl* db_impl_;
  rocksdb::ColumnFamilyHandle* cfh_;
  const rocksdb::Snapshot* snapshot_;
  rocksdb::ColumnFamilyData* cfd_;
  rocksdb::SuperVersion* sv_;

  EmbeddedMergingIterator* smi_;
  bit_lsm::BitLSMOptions options_;
  bit_lsm::ValueLayout layout_{options_};  // built once
  bit_lsm::BitLSMQuery query_;

  std::vector<std::string> batch_keys_;
  std::vector<std::string> batch_values_;
  uint32_t batch_cur_idx_ = 0;

  std::string latest_user_key_added;

  // Shadow check. A candidate needs the MultiGet re-fetch only if a newer
  // version may exist where the per-SST scan cannot see it.
  std::unique_ptr<bit_lsm::ShadowChecker> checker_;
  // Owns the ScanContext the checker holds by reference.
  std::unique_ptr<bit_lsm::ScanContext> scan_ctx_;
  bool check_enabled_ = false;
  // Settled DB, no candidate can be shadowed. Whole batches skip the re-fetch.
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

  void FetchNextBatch(uint32_t batch_size);

 public:
  EmbeddedIterator(rocksdb::DB* db, rocksdb::ColumnFamilyHandle* cfh,
                   bit_lsm::BitLSMOptions options, bit_lsm::BitLSMQuery query);
  ~EmbeddedIterator() override;
  void SeekToFirst() override;
  void Next() override;
  rocksdb::Slice key() const override;
  rocksdb::Slice value() const override;
  // Shadow-check counters for tests and skip-rate reporting.
  uint64_t TEST_SkippedKeys() const { return skipped_keys_; }
  uint64_t TEST_CheckedKeys() const { return checked_keys_; }
  bool TEST_CheckEnabled() const { return check_enabled_; }
  bool TEST_AuthoritativeScan() const { return authoritative_scan_; }
};

}  // namespace experiment::embedded
