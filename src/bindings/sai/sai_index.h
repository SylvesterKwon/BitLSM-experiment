#pragma once
// SAI per-SSTable index attached through RocksDB's UserDefinedIndex, mirroring
// Cassandra's StorageAttachedIndexWriter and V1 per-column components: dense
// rowIds assigned in key order at flush/compaction, one segment per SSTable.
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>
#include "bit_lsm_option.h"
#include "bit_lsm_utils.h"
#include "rocksdb/user_defined_index.h"
#include "sai_cont_index.h"
#include "sai_plan.h"
#include "sai_postings.h"
#include "sai_trie.h"

namespace experiment::sai {

class SAIIndexBuilder : public rocksdb::UserDefinedIndexBuilder {
 public:
  explicit SAIIndexBuilder(const bit_lsm::BitLSMOptions& options);
  rocksdb::Slice AddIndexEntry(const rocksdb::Slice& last_key_in_current_block,
                               const rocksdb::Slice* first_key_in_next_block,
                               const BlockHandle& block_handle,
                               std::string* separator_scratch) override;
  // ValueType is UserDefinedIndexBuilder's nested enum, not rocksdb::ValueType
  // from dbformat. Do not qualify it.
  void OnKeyAdded(const rocksdb::Slice& key, ValueType type,
                  const rocksdb::Slice& value) override;
  rocksdb::Status Finish(rocksdb::Slice* index_contents) override;

 private:
  bit_lsm::BitLSMOptions options_;
  bit_lsm::ValueLayout layout_{options_};  // built once, see SAICodec
  uint32_t entries_total_ = 0;  // next rowId, counts every entry for psum alignment
  struct BlockEntry { uint32_t psum; uint64_t off; uint64_t size; };
  std::vector<BlockEntry> blocks_;
  // Per-attr accumulators, indexed by attr_idx.
  std::vector<std::map<std::string, PostingsBuilder, std::less<>>> cat_terms_;
  std::vector<ContWriter> cont_;
  std::string blob_;  // owns the serialized result from Finish()
};

class SAIIndexReader : public rocksdb::UserDefinedIndexReader {
 public:
  // metadata_only=false: copies the blob and serves queries from the copy.
  // metadata_only=true: parses only the directory (psum, block handles, region
  // offsets, entries_total) into owned vectors, keeps no pointer into
  // index_block, and reads blob ranges on demand through SetTable's table.
  SAIIndexReader(rocksdb::Slice& index_block,
                 const bit_lsm::BitLSMOptions& options,
                 bool metadata_only = false);
  std::unique_ptr<rocksdb::UserDefinedIndexIterator> NewIterator(
      const rocksdb::ReadOptions&) override {
    return nullptr;  // SAITableIterator drives the scan.
  }
  // Charged to the block cache. Must cover every heap structure the reader
  // keeps: the blob copy in resident mode plus the directory vectors.
  size_t ApproximateMemoryUsage() const override {
    return sizeof(*this) + owned_.capacity() +
           entry_count_psum.capacity() * sizeof(uint32_t) +
           block_handles.capacity() *
               sizeof(rocksdb::UserDefinedIndexBuilder::BlockHandle) +
           region_off_.capacity() * sizeof(uint32_t);
  }
  bool RetainsIndexContents() const override { return !metadata_only_; }
  void SetTable(const rocksdb::BlockBasedTable* table) override {
    table_ = table;
  }

  uint64_t Estimate(const SAIFact& f) const;
  std::unique_ptr<RowCursor> OpenCursor(const SAIFact& f) const;
  void Locate(uint32_t row, uint32_t& block_idx, uint32_t& ordinal) const;
  uint32_t EntriesTotal() const { return entries_total_; }
  // Blob-relative attribute-region offsets. Exposed for sai_test_ondemand.
  const std::vector<uint32_t>& RegionOffsets() const { return region_off_; }

  std::vector<uint32_t> entry_count_psum;  // size B, cumulative through block i
  std::vector<rocksdb::UserDefinedIndexBuilder::BlockHandle> block_handles;

 private:
  const char* Region(uint32_t attr_idx) const { return base_ + region_off_[attr_idx]; }
  bit_lsm::BitLSMOptions options_;
  bool metadata_only_ = false;
  // Metadata mode only, set once via SetTable. Supplies the file, blob handle
  // and cache-key base for on-demand reads. Outlives this reader.
  const rocksdb::BlockBasedTable* table_ = nullptr;
  std::string owned_;             // resident mode: the blob copy
  const char* base_ = nullptr;    // resident mode: owned_.data()
  std::vector<uint32_t> region_off_;
  uint32_t entries_total_ = 0;
};

class SAIIndexFactory : public rocksdb::UserDefinedIndexFactory {
 public:
  explicit SAIIndexFactory(const bit_lsm::BitLSMOptions& options)
      : options_(options) {}
  const char* Name() const override { return "SAIIndexFactory"; }
  rocksdb::UserDefinedIndexBuilder* NewBuilder() const override;
  std::unique_ptr<rocksdb::UserDefinedIndexReader> NewReader(
      rocksdb::Slice& index_block) const override;
  // True when ondemand_index is set. NewReader then makes metadata-only readers
  // and the open path does not cache the raw blob. The blob layout is the same
  // in both modes.
  bool ProducesMetadataOnlyReaders() const override {
    return options_.ondemand_index;
  }

 private:
  bit_lsm::BitLSMOptions options_;
};

}  // namespace experiment::sai
