#pragma once
// Fork of bit_lsm::SABIBuilder (sabi.h, sabi_builder.cpp at BitLSM 168d595)
// for BitLSM-Global. Verbatim except SetBinningPolicy(), whose no-policy path
// follows the core at fefb6fb. The blob is the core's v8 layout and the
// unmodified SABIReader opens it. global_bins_xcheck checks byte identity.
// Re-run it after every submodule bump.
// With no policy the builder does the core's per-SST binning. With one, bin
// counts and boundaries come from the BinPolicy. kRange boundaries are clamped
// to this SST's [min, max]. kEquality entries list only values present here.
#include <memory>
#include <string>
#include <variant>
#include <vector>

#include "bin_policy.h"
#include "sabi.h"

namespace experiment::global_bins {

using bit_lsm::AttrExtractor;
using bit_lsm::BitmapIndex;
using bit_lsm::BytesList;
using bit_lsm::EncodedAttr;
using bit_lsm::SABISchema;

class GlobalSABIBuilder : public rocksdb::UserDefinedIndexBuilder {
 private:
  SABISchema schema_;
  std::unique_ptr<AttrExtractor> extractor_;
  std::vector<EncodedAttr>
      scratch_;  // per-row extraction buffer, attr_num slots
  // nullptr = the core's per-SST binning.
  std::shared_ptr<const BinPolicy> policy_;

  // Interned buffer for one kEquality attribute. Distinct values are in a
  // string arena, rows store the dense id. value -> id is an open-addressing
  // table.
  struct EqualityAttrBuf {
    struct ValueRef {
      uint32_t offset;
      uint32_t len;
    };
    std::string arena;  // concatenated distinct values
    std::vector<ValueRef> value_by_id;
    std::vector<uint32_t> count_by_id;
    std::vector<uint32_t> row_ids;    // row -> id
    std::vector<uint32_t> bin_by_id;  // id -> bin, set by binning policy

    std::string_view ValueOf(uint32_t id) const {
      const ValueRef& v = value_by_id[id];
      return std::string_view(arena.data() + v.offset, v.len);
    }
    void Intern(std::string_view value);

   private:
    static constexpr size_t kInitSlots = 1024;  // power of two
    std::vector<uint64_t> slot_hash_ = std::vector<uint64_t>(kInitSlots);
    std::vector<uint32_t> slot_id_ =
        std::vector<uint32_t>(kInitSlots, 0);  // id + 1, 0 = empty slot
    size_t used_ = 0;

    void Grow();
  };

  // Dense per-row buffer for one kRange attribute. Sort() fills `sorted`,
  // `run_start` and `distinct` once.
  struct RangeAttrBuf {
    BytesList values;
    std::vector<uint32_t> sorted;     // row positions in value order
    std::vector<uint32_t> run_start;  // equal-value runs in `sorted`, plus n
    uint64_t distinct = 0;
    // Common value length. -2 while empty, -1 once two lengths differ.
    // Uniform 8-byte values sort as okeys.
    int32_t uniform_len = -2;
    // Dense row -> local bin, filled by the range binning policy.
    std::vector<uint32_t> bin_of_row;
    void Push(std::string_view v);
    void Sort();
  };

  // Per-attr value buffer, data rows only. NULL and tombstone rows go to
  // attr_null_rows_ / tombstone_bitmap and push nothing here.
  std::vector<std::variant<EqualityAttrBuf, RangeAttrBuf>> attr_buf_;
  // Per-attr row ids whose value is SQL NULL. They are in no value bin. Empty
  // for non-nullable attrs.
  std::vector<roaring::Roaring> attr_null_rows_;

  uint64_t total_data_entries_size_uncomp_ = 0;  // bytes, keys + values
  uint32_t data_entries_cnt_ = 0;   // KV pairs in this SST
  uint32_t index_entries_cnt_ = 0;  // index entries added
  // Per-attr distinct counts, a directory field.
  std::vector<uint64_t> distinct_cnts_;

  BitmapIndex bitmap_index_;

  std::string index_blob_;

  void SetBinningPolicy();
  void SetEqualityBinningPolicy(uint32_t i);
  void SetRangeBinningPolicy(uint32_t i);
  void CalculateBitmapIndex();
  // Global-bins replacements for the three binning steps above.
  void SetGlobalBinningPolicy();
  void SetGlobalEqualityBinningPolicy(uint32_t i);
  void SetGlobalRangeBinningPolicy(uint32_t i);

 public:
  GlobalSABIBuilder(SABISchema schema, std::unique_ptr<AttrExtractor> extractor,
                    std::shared_ptr<const BinPolicy> policy);
  rocksdb::Slice AddIndexEntry(
      const rocksdb::Slice& last_key_in_current_block,
      const rocksdb::Slice* first_key_in_next_block,
      const rocksdb::UserDefinedIndexBuilder::BlockHandle& block_handle,
      std::string* separator_scratch) override;
  void OnKeyAdded(const rocksdb::Slice& key, ValueType type,
                  const rocksdb::Slice& value) override;
  rocksdb::Status Finish(rocksdb::Slice* index_contents) override;

  // Runs the core's per-SST binning over every row added so far and returns
  // it as a BinPolicy. Only valid without a policy. The builder cannot
  // Finish() afterwards.
  BinPolicy ExportLocalPolicy();
};

}  // namespace experiment::global_bins
