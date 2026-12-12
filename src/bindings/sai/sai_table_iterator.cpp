// Per-SST iterator for the SAI baseline. Full-scan mode: every block scanned,
// SAICodec::Evaluate per entry. Index mode: posting intersection -> candidate
// rowIds -> (block, ordinal) fetch, mirroring Cassandra SAI's per-SSTable
// index search.
#include <bit_lsm_query.h>
#include <cstdint>
#include <limits>
#include "rocksdb/options.h"
#include "table/block_based/block.h"
#include "table/format.h"
#define TEST_CACHE_LINE_SIZE \
  64

#include <iostream>

#include "sai_iterator.h"
#include "scan_profile.h"
#include "sai_value_codec.h"
#include "table/block_based/block_based_table_reader.h"
#include "table/block_based/block_based_table_reader_impl.h"
#include "util/coding.h"

namespace experiment::sai {
using namespace rocksdb;

SAITableIterator::SAITableIterator(BlockBasedTable* bbt,
                                   bit_lsm::BitLSMOptions options,
                                   bit_lsm::BitLSMQuery query, SAIPlan plan,
                                   bool track_source_versions, int source_level,
                                   uint64_t file_number,
                                   bool source_has_range_del)
    : options_(std::move(options)),
      bbt_(bbt),
      query_(std::move(query)),
      plan_(std::move(plan)),
      block_prefetcher_(
          /*compaction_readahead_size=*/0,
          bbt->get_rep()->table_options.initial_auto_readahead_size),
      track_source_versions_(track_source_versions),
      source_level_(source_level),
      file_number_(file_number),
      source_has_range_del_(source_has_range_del),
      prefetch_queue_(bbt, options_.scan_prefetch_depth) {
  bit_lsm::PerfPhaseScope perf_scope(bit_lsm::kPerfIndexEval);
  // Pins the SAI entry for this iterator's lifetime.
  Status s = bbt_->GetUserDefinedIndexReader(ReadOptions(), &udi_entry_);
  if (!s.ok()) {
    // Fatal, NotFound included. There is no fallback scan. Parents stop on
    // status_.
    std::cerr << "Failed to load SAI index: " << s.ToString() << "\n";
    status_ = s;
    return;  // stays !Valid(), SeekToFirst is a no-op
  }
  idx_ = static_cast<SAIIndexReader*>(udi_entry_.GetValue()->reader());

  if (!plan_.full_scan) {
    BuildCursor();
    MaterializeCandidates();
    if (bit_lsm::PerfContext* perf = bit_lsm::GetPerfContext(); perf->enabled)
      perf->candidates += cand_block_.size();

    // Distinct candidate blocks in file order. The queue requires both.
    for (size_t i = 0; i < cand_block_.size(); ++i) {
      if (i > 0 && cand_block_[i] == cand_block_[i - 1]) continue;
      BlockHandle bh;
      bh.set_offset(idx_->block_handles[cand_block_[i]].offset);
      bh.set_size(idx_->block_handles[cand_block_[i]].size);
      prefetch_targets_.push_back({cand_block_[i], bh});
    }
    prefetch_queue_.Prepare(&prefetch_targets_);
  }
}

SAITableIterator::~SAITableIterator() {
  // Free the candidate list under the index phase.
  bit_lsm::PerfPhaseScope perf_scope(bit_lsm::kPerfIndexEval);
  std::vector<uint32_t>().swap(cand_ordinal_);
  std::vector<uint32_t>().swap(cand_block_);
}

void SAITableIterator::MaterializeCandidates() {
  // Drain the intersection up front so the candidate block set is known before
  // the first block read. 8 bytes per candidate.
  while (cursor_ && cursor_->Valid()) {
    uint32_t block, ordinal;
    idx_->Locate(cursor_->Row(), block, ordinal);
    cand_block_.push_back(block);
    cand_ordinal_.push_back(ordinal);
    cursor_->Next();
  }
  cursor_.reset();  // consumed, the materialized pairs replace it
}


void SAITableIterator::BuildCursor() {
  // One posting cursor per chosen predicate, intersected. A predicate empty in
  // this SSTable yields no candidates.
  std::vector<std::unique_ptr<RowCursor>> children;
  for (const SAIFact& f : plan_.chosen) {
    auto c = idx_->OpenCursor(f);
    if (!c || !c->Valid()) {
      cursor_.reset();
      return;
    }
    children.push_back(std::move(c));
  }
  if (children.empty()) {  // BuildPlan guarantees chosen is non-empty
    cursor_.reset();
    return;
  }
  if (children.size() == 1) {
    cursor_ = std::move(children[0]);  // single predicate, no intersection
  } else {
    cursor_ = std::make_unique<IntersectionCursor>(std::move(children));
  }
}

void SAITableIterator::LoadNextBlockScan() {
  const uint32_t B = static_cast<uint32_t>(idx_->block_handles.size());
  while (true) {
    ++cur_block_idx_;
    if (cur_block_idx_ >= static_cast<int32_t>(B)) {
      valid_ = false;
      return;
    }
    keys_buf_.clear();
    values_buf_.clear();
    shadowed_buf_.clear();
    Status s;
    BlockHandle bh;
    bh.set_offset(idx_->block_handles[cur_block_idx_].offset);
    bh.set_size(idx_->block_handles[cur_block_idx_].size);
    // RocksDB's own readahead. The ramp engages once reads look sequential.
    ReadOptions read_options;
    block_prefetcher_.PrefetchIfNeeded(
        bbt_->get_rep(), bh, read_options.readahead_size,
        /*is_for_compaction=*/false, /*no_sequential_checking=*/false,
        read_options, /*readaheadsize_cb=*/nullptr,
        /*is_async_io_prefetch=*/false);
    DataBlockIter* new_biter = bbt_->NewDataBlockIterator<DataBlockIter>(
        read_options, bh, nullptr, BlockType::kData, nullptr, nullptr,
        block_prefetcher_.prefetch_buffer(), false, false, s, true);
    biter_.reset(new_biter);
    if (!s.ok()) {
      // Unreadable block. Stop and propagate the status.
      status_ = s;
      valid_ = false;
      return;
    }
    // prev_known resets per block. The first entry's predecessor is in the
    // previous block.
    bool prev_known = false;
    for (biter_->SeekToFirst(); biter_->Valid(); biter_->Next()) {
      ParsedInternalKey ikey;
      Status ps = rocksdb::ParseInternalKey(biter_->key(), &ikey, false);
      if (!ps.ok()) {
        prev_known = false;  // an unparsable entry breaks the adjacency chain
        continue;
      }
      // Internal keys sort by user key asc, seqno desc. A preceding entry with
      // the same user key makes this an older version. Unknown counts as
      // shadowed.
      bool in_file_shadowed = true;
      if (track_source_versions_) {
        in_file_shadowed =
            !prev_known || rocksdb::Slice(prev_user_key_) == ikey.user_key;
        prev_user_key_.assign(ikey.user_key.data(), ikey.user_key.size());
        prev_known = true;
      }
      if (ikey.sequence > options_.read_seqno) continue;
      if (ikey.type == rocksdb::kTypeDeletion ||
          ikey.type == rocksdb::kTypeSingleDeletion)
        continue;
      if (SAICodec::Evaluate(
              query_,
              std::string_view(biter_->value().data(), biter_->value().size()),
              layout_)) {
        PinnableSlice k;
        k.PinSelf(biter_->key());
        PinnableSlice v;
        v.PinSlice(biter_->value(), nullptr);
        keys_buf_.push_back(std::move(k));
        values_buf_.push_back(std::move(v));
        if (track_source_versions_)
          shadowed_buf_.push_back(in_file_shadowed ? 1 : 0);
      }
    }
    if (!keys_buf_.empty()) {
      buf_idx_ = 0;
      valid_ = true;
      return;
    }
  }
}

void SAITableIterator::LoadNextBlockIndexed() {
  // One data block at a time. All its candidates are fetched in one forward
  // walk, candidates ascending. No predicate evaluation here, SAIIterator's
  // cross-check post-filters.
  while (cand_pos_ < cand_block_.size()) {
    const uint32_t block = cand_block_[cand_pos_];
    // Collect this block's candidate ordinals.
    std::vector<uint32_t> ordinals{cand_ordinal_[cand_pos_]};
    ++cand_pos_;
    while (cand_pos_ < cand_block_.size() && cand_block_[cand_pos_] == block) {
      ordinals.push_back(cand_ordinal_[cand_pos_]);
      ++cand_pos_;
    }
    keys_buf_.clear();
    values_buf_.clear();
    shadowed_buf_.clear();
    Status s;
    BlockHandle bh;
    bh.set_offset(idx_->block_handles[block].offset);
    bh.set_size(idx_->block_handles[block].size);
    ReadOptions read_options;
    // Prefetched by the queue, or else RocksDB's implicit ramp.
    FilePrefetchBuffer* prefetch_buffer =
        prefetch_queue_.BufferFor(prefetch_pos_++);
    if (prefetch_buffer == nullptr) {
      block_prefetcher_.PrefetchIfNeeded(
          bbt_->get_rep(), bh, read_options.readahead_size,
          /*is_for_compaction=*/false, /*no_sequential_checking=*/false,
          read_options, /*readaheadsize_cb=*/nullptr,
          /*is_async_io_prefetch=*/false);
      prefetch_buffer = block_prefetcher_.prefetch_buffer();
    }
    DataBlockIter* new_biter = bbt_->NewDataBlockIterator<DataBlockIter>(
        read_options, bh, nullptr, BlockType::kData, nullptr, nullptr,
        prefetch_buffer, false, false, s, true);
    biter_.reset(new_biter);
    if (!s.ok()) {
      // Unreadable block. Stop and propagate the status.
      status_ = s;
      valid_ = false;
      return;
    }
    size_t want = 0;
    uint32_t walk = 0;
    // Whether the entry just before the next target was observed. The walk
    // visits every entry, so only a block's first row is unresolvable.
    bool prev_known = false;
    for (biter_->SeekToFirst(); biter_->Valid() && want < ordinals.size();
         biter_->Next(), ++walk) {
      if (walk == ordinals[want]) {
        // Older in-file version if the preceding entry has the same user key.
        // Unknown counts as shadowed.
        bool in_file_shadowed = true;
        if (track_source_versions_) {
          in_file_shadowed =
              !prev_known ||
              rocksdb::Slice(prev_user_key_) == ExtractUserKey(biter_->key());
        }
        ++want;
        ParsedInternalKey ikey;
        Status ps = rocksdb::ParseInternalKey(biter_->key(), &ikey, false);
        if (ps.ok() && ikey.sequence <= options_.read_seqno &&
            ikey.type != rocksdb::kTypeDeletion &&
            ikey.type != rocksdb::kTypeSingleDeletion) {
          PinnableSlice k;
          k.PinSelf(biter_->key());
          PinnableSlice v;
          v.PinSlice(biter_->value(), nullptr);
          keys_buf_.push_back(std::move(k));
          values_buf_.push_back(std::move(v));
          if (track_source_versions_)
            shadowed_buf_.push_back(in_file_shadowed ? 1 : 0);
        }
      }
      // Remember this entry only when it immediately precedes the next target.
      // Copied because the key buffer is decoded in place.
      if (track_source_versions_) {
        if (want < ordinals.size() && walk + 1 == ordinals[want]) {
          rocksdb::Slice puk = ExtractUserKey(biter_->key());
          prev_user_key_.assign(puk.data(), puk.size());
          prev_known = true;
        } else {
          prev_known = false;
        }
      }
    }
    if (!keys_buf_.empty()) {
      buf_idx_ = 0;
      valid_ = true;
      return;
    }
    // Every candidate in this block was MVCC/tombstone-skipped. Next block.
  }
  valid_ = false;
}

void SAITableIterator::GetReadaheadState(
    ReadaheadFileInfo* readahead_file_info) {
  if (block_prefetcher_.prefetch_buffer() != nullptr) {
    block_prefetcher_.prefetch_buffer()->GetReadaheadState(
        &(readahead_file_info->data_block_readahead_info));
  }
}

void SAITableIterator::SetReadaheadState(
    ReadaheadFileInfo* readahead_file_info) {
  // Zero readahead_size means no prior file built a buffer. Applying it would
  // disable auto-readahead.
  if (readahead_file_info->data_block_readahead_info.readahead_size > 0) {
    block_prefetcher_.SetReadaheadState(
        &(readahead_file_info->data_block_readahead_info));
  }
}

void SAITableIterator::SeekToFirst() {
  // A failure is sticky.
  if (!status_.ok()) {
    valid_ = false;
    return;
  }
  // The SAI block failed to load in the constructor. Nothing to scan.
  if (idx_ == nullptr) {
    valid_ = false;
    return;
  }
  cur_block_idx_ = -1;
  buf_idx_ = 0;
  keys_buf_.clear();
  values_buf_.clear();
  valid_ = false;
  if (plan_.full_scan) {
    LoadNextBlockScan();
  } else {
    LoadNextBlockIndexed();
  }
}

void SAITableIterator::Next() {
  assert(valid_);
  ++buf_idx_;
  if (buf_idx_ >= static_cast<int32_t>(keys_buf_.size())) {
    valid_ = false;
    if (plan_.full_scan) {
      LoadNextBlockScan();
    } else {
      LoadNextBlockIndexed();
    }
  }
}

Slice SAITableIterator::key() const {
  assert(Valid());
  return keys_buf_[buf_idx_];
}

Slice SAITableIterator::value() const {
  assert(Valid());
  return values_buf_[buf_idx_];
}

}  // namespace experiment::sai
