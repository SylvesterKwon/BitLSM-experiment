#pragma once
// Per-Block Filters index. Per data block, a Bloom filter per categorical
// attribute and a zone map per continuous one, plus file-level zone maps,
// stored as a RocksDB user-defined index in each SSTable. Fills the role of
// BitLSM's SABIBuilder/SABIReader/SABIFactory. The blob is a directory,
// Sections A/B/D and the footer, plus per-block Section C. With --index_mode
// ondemand only the directory is resident and C is read on demand.
#include <cassert>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "blob_source.h"
#include "rocksdb/user_defined_index.h"
#include "bit_lsm_option.h"
#include "bit_lsm_utils.h"

namespace rocksdb {
class BlockBasedTable;
}

namespace experiment::embedded {

struct ZoneMap {
  double min;
  double max;
  bool overlaps(double lo, bool lo_inc, double hi, bool hi_inc) const {
    bool below = lo_inc ? (max < lo) : (max <= lo);
    bool above = hi_inc ? (min > hi) : (min >= hi);
    return !(below || above);
  }
};

class EmbeddedIndexReader : public rocksdb::UserDefinedIndexReader {
 public:
  // With metadata_only=false the reader copies the blob and serves Section C
  // from the copy. With metadata_only=true it parses Sections A/B/D and the
  // footer into owned vectors and keeps no pointer into index_block, which
  // RocksDB frees afterwards. Section C is then read on demand through the
  // table from SetTable.
  EmbeddedIndexReader(rocksdb::Slice& index_block,
                      const bit_lsm::BitLSMOptions& options,
                      uint32_t bloom_bits, bool metadata_only = false);
  std::unique_ptr<rocksdb::UserDefinedIndexIterator> NewIterator(
      const rocksdb::ReadOptions&) override {
    return nullptr;  // pruning is done by EmbeddedTableIterator
  }
  // Charged to the block cache on top of the raw block bytes. Must cover every
  // heap structure kept resident, the blob copy and the parsed vectors. In
  // metadata mode owned_ is empty.
  size_t ApproximateMemoryUsage() const override {
    return sizeof(*this) + owned_.capacity() +
           entry_count_psum.capacity() * sizeof(uint32_t) +
           block_handles.capacity() *
               sizeof(rocksdb::UserDefinedIndexBuilder::BlockHandle) +
           section_c_off_.capacity() * sizeof(uint32_t) +
           file_zone_.capacity() * sizeof(ZoneMap);
  }
  bool RetainsIndexContents() const override { return !metadata_only_; }
  void SetTable(const rocksdb::BlockBasedTable* table) override {
    table_ = table;
  }

  bool MetadataOnly() const { return metadata_only_; }
  // Fresh source over this reader's table for the ondemand path. Requires
  // SetTable() to have run. Build one per query and reuse it across blocks.
  std::unique_ptr<BlobSource> MakeBlobSource() const {
    assert(table_ != nullptr);
    return std::make_unique<FileBlobSource>(table_);
  }

  // Resident mode only, base_ is null otherwise. Section C region of
  // block_idx. Sets len to its byte length.
  const char* BlockFilterRegion(uint32_t block_idx, size_t& len) const {
    len = section_c_off_[block_idx + 1] - section_c_off_[block_idx];
    return base_ + section_c_off_[block_idx];
  }
  // Ondemand equivalent. Reads block_idx's Section C region through `src` into
  // `scratch` and sets `len`. A failed read is reported by src.ok().
  const char* ReadBlockFilterRegion(uint32_t block_idx, BlobSource& src,
                                    std::string& scratch, size_t& len) const {
    len = section_c_off_[block_idx + 1] - section_c_off_[block_idx];
    return src.Read(section_c_off_[block_idx], static_cast<uint32_t>(len),
                    scratch);
  }
  // Section C's extent in the blob, [SectionCBegin, SectionCEnd). Requires at
  // least one block.
  uint32_t SectionCBegin() const { return section_c_off_.front(); }
  uint32_t SectionCEnd() const { return section_c_off_.back(); }
  bool FileZoneOverlaps(uint32_t cont_ordinal, double lo, bool lo_inc,
                        double hi, bool hi_inc) const {
    return file_zone_[cont_ordinal].overlaps(lo, lo_inc, hi, hi_inc);
  }

  std::vector<uint32_t> entry_count_psum;  // size B, cumulative, unused by the scan
  std::vector<rocksdb::UserDefinedIndexBuilder::BlockHandle> block_handles; // size B
  bit_lsm::BitLSMOptions options;
  uint32_t bloom_bits;

 private:
  bool metadata_only_ = false;
  // Metadata mode only, set by SetTable(). The table outlives this reader and
  // backs the on-demand Section C reads.
  const rocksdb::BlockBasedTable* table_ = nullptr;
  const char* base_ = nullptr;
  size_t raw_len_ = 0;
  std::vector<uint32_t> section_c_off_;  // size B+1, absolute offsets into blob
  std::vector<ZoneMap> file_zone_;       // size = #continuous attrs
  std::string owned_;                    // resident mode: the blob copy
};

class EmbeddedIndexBuilder : public rocksdb::UserDefinedIndexBuilder {
 public:
  EmbeddedIndexBuilder(const bit_lsm::BitLSMOptions& options, uint32_t bloom_bits);
  rocksdb::Slice AddIndexEntry(const rocksdb::Slice& last_key_in_current_block,
                               const rocksdb::Slice* first_key_in_next_block,
                               const BlockHandle& block_handle,
                               std::string* separator_scratch) override;
  void OnKeyAdded(const rocksdb::Slice& key, ValueType type,
                  const rocksdb::Slice& value) override;
  rocksdb::Status Finish(rocksdb::Slice* index_contents) override;

 private:
  void FlushCurrentBlock(const BlockHandle& bh);

  bit_lsm::BitLSMOptions options_;
  bit_lsm::ValueLayout layout_{options_};  // built once, not per row
  uint32_t bloom_bits_;
  uint32_t entries_total_ = 0;

  // Per-current-block accumulators, reset on AddIndexEntry.
  std::vector<class BloomBuilder> cat_bloom_;   // one per attr, categorical used
  std::vector<ZoneMap> cont_zone_;              // one per attr, continuous used
  std::vector<bool> cont_seen_;                 // first value flag per attr

  // File-level continuous zone maps + first-seen flags.
  std::vector<ZoneMap> file_zone_;
  std::vector<bool> file_seen_;

  // Section A entries.
  struct BlockEntry { uint32_t psum; uint64_t off; uint64_t size; };
  std::vector<BlockEntry> blocks_;
  // Section C payloads, one serialized string per block.
  std::vector<std::string> block_payloads_;

  // Owns the serialized blob returned by Finish().
  std::string blob_;
};

class EmbeddedIndexFactory : public rocksdb::UserDefinedIndexFactory {
 public:
  EmbeddedIndexFactory(const bit_lsm::BitLSMOptions& options, uint32_t bloom_bits)
      : options_(options), bloom_bits_(bloom_bits) {}
  const char* Name() const override { return "EmbeddedIndexFactory"; }
  rocksdb::UserDefinedIndexBuilder* NewBuilder() const override;
  std::unique_ptr<rocksdb::UserDefinedIndexReader> NewReader(
      rocksdb::Slice& index_block) const override;
  // With ondemand_index set, NewReader makes metadata-only readers and the open
  // path does not cache the raw blob. The blob layout is the same in both
  // modes.
  bool ProducesMetadataOnlyReaders() const override {
    return options_.ondemand_index;
  }

 private:
  bit_lsm::BitLSMOptions options_;
  uint32_t bloom_bits_;
};

}  // namespace experiment::embedded
